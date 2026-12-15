"""Score a model on one split and write predictions, metrics and error-analysis overlays.

    python -m src.evaluation.evaluate --model ela --data data/processed/interim_v1 --split dev
    python -m src.evaluation.evaluate --model segformer --ckpt results/checkpoints/A_s0/best.pt \
        --data data/processed/interim_v1 --split test_id --threshold-from results/metrics/<same model dev run>.json

Outputs
  results/predictions/<run>.csv   one row per page: label, editor, role, size_bin, score, pixel F1/IoU ...
  results/metrics/<run>.json      overall + per-editor/role/size metrics, each with a group-bootstrap CI
  results/error_analysis/<run>/   heatmap overlays of the worst false negatives / false positives

Rules that keep comparisons honest
  * thresholds (page and pixel) are fit on DEV and must be passed in for test splits;
  * by default only pair-complete documents are scored (every editor passed QC for
    that receipt), so per-editor numbers are computed on the SAME receipts --
    ``--all-pages`` lifts this and the JSON records which mode was used;
  * memory stays flat: per page we keep only a few numbers per candidate pixel
    threshold; the worst pages are re-predicted at the end for the overlays.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

from src.evaluation.metrics import best_f1_threshold, fpr_threshold, group_bootstrap, page_metrics, page_score
from src.training.dataset import load_banlist, load_pair, load_records

PIXEL_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)


def build_model(name: str, ckpt: str | None, device: str, ela_scale: float = 0.5):
    if name == "ela":
        from src.models.ela import ELABaseline

        return ELABaseline(scale=ela_scale).predict
    if name == "trufor":  # zero-shot; the instance is callable and exposes .last_det (TruFor's own score)
        from src.models.trufor import TruForBaseline

        return TruForBaseline(weights=ckpt, device=device)
    if name == "segformer":
        import torch

        from src.models.segformer import SegFormerTamper, sliding_window_predict

        state = torch.load(ckpt, map_location=device)
        cfg = state["config"]
        model = SegFormerTamper(cfg.get("backbone", "nvidia/mit-b2"), pretrained=cfg.get("pretrained", True),
                                load_weights=False)
        model.load_state_dict(state["model"])
        model.to(device)
        tile = cfg.get("crop", 512)
        return lambda img: sliding_window_predict(model, img, tile=tile, stride=tile * 3 // 4, device=device)
    raise ValueError(name)


def pixel_counts(prob: np.ndarray, mask: np.ndarray | None, grid: np.ndarray) -> np.ndarray:
    """(len(grid), 3) array of tp, fp, fn per threshold -- a few bytes instead of the map."""
    gt = mask > 0 if mask is not None else np.zeros(prob.shape, bool)
    out = np.empty((len(grid), 3))
    for i, t in enumerate(grid):
        pred = prob >= t
        out[i] = ((pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum())
    return out


def overlay(img: np.ndarray, prob: np.ndarray, mask: np.ndarray | None) -> Image.Image:
    heat = np.zeros_like(img)
    heat[..., 0] = (prob * 255).astype(np.uint8)
    out = (0.6 * img + 0.4 * heat).astype(np.uint8)
    if mask is not None and mask.any():  # green outline = ground truth
        import cv2

        cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (0, 200, 0), 2)
    return Image.fromarray(out)


def with_ci(sub: pd.DataFrame, n_boot: int) -> dict:
    if 0 < sub.label.sum() < len(sub):
        y, s = sub.label.to_numpy(), sub.score.to_numpy()
        return group_bootstrap(sub.group_id.to_numpy(), lambda i: roc_auc_score(y[i], s[i]), n_boot=n_boot)
    return {}


def breakdown(df: pd.DataFrame, by: str, thr: float, n_boot: int) -> dict[str, dict]:
    """Per-group metrics; each group's edits are scored against ALL authentic pages (same FPR basis)."""
    auth = df[df.label == 0]
    out = {}
    for key, g in df[df.label == 1].groupby(by):
        sub = pd.concat([g, auth])
        m = page_metrics(sub.label, sub.score, thr)
        m.update(pixel_f1=float(g.pixel_f1.mean()), iou=float(g.iou.mean()), hit_rate=float(g.hit.mean()),
                 auroc_ci=with_ci(sub, n_boot))
        out[str(key)] = m
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["ela", "segformer", "trufor"])
    ap.add_argument("--ckpt")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--editors", nargs="*", help="restrict tampered pages to these editors")
    ap.add_argument("--all-pages", action="store_true", help="also score receipts where some editor failed QC")
    ap.add_argument("--threshold-from", type=Path, help="metrics JSON of the SAME model on DEV; required for test")
    ap.add_argument("--run-name")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-error-examples", type=int, default=8)
    ap.add_argument("--exclude-docs-file", type=Path,
                    help="leakage ban list (scripts/aiforge_overlap.py); use on dev so thresholds match training")
    ap.add_argument("--ela-scale", type=float, default=0.5, help="ELA squashing constant; tune on DEV only")
    ap.add_argument("--threshold-rule", choices=["dev_fpr", "best_f1"], default="dev_fpr",
                    help="how the page threshold is fit on dev (docs/threshold_rule.md); best_f1 = runs before 15 Dec")
    ap.add_argument("--target-fpr", type=float, default=0.05, help="dev false-alarm budget for --threshold-rule dev_fpr")
    args = ap.parse_args()
    if args.split.startswith("test") and not args.threshold_from:
        ap.error("test splits need --threshold-from <dev metrics json> (thresholds are never fit on test)")
    dev_m = json.loads(args.threshold_from.read_text()) if args.threshold_from else None
    if dev_m and (dev_m.get("model") != args.model or dev_m.get("ckpt") != args.ckpt):
        ap.error(f"threshold file is for {dev_m.get('model')}/{dev_m.get('ckpt')}, not {args.model}/{args.ckpt}")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predict = build_model(args.model, args.ckpt, device, args.ela_scale)
    run = args.run_name or f"{args.model}_{args.data.name}_{args.split}"
    recs = load_records(args.data, args.split, args.editors, require_pair_complete=not args.all_pages,
                        exclude_docs=load_banlist(args.exclude_docs_file))
    grid = np.unique(np.append(PIXEL_GRID, dev_m["pixel_threshold"])) if dev_m else PIXEL_GRID

    rows, counts = [], []
    for r in recs:
        img, mask = load_pair(args.data, r)
        prob = predict(img)
        tam = r["label"] == "tampered"
        counts.append(pixel_counts(prob, mask if tam else None, grid))
        rows.append({"sample_id": r["sample_id"], "group_id": r["group_id"], "label": int(tam),
                     "editor": r["editor"], "role": r.get("qc", {}).get("role", "none"),
                     "size_bin": r.get("qc", {}).get("size_bin", "none"), "score": page_score(prob),
                     "n_pixels": prob.size})
        if getattr(predict, "last_det", None) is not None:  # model's own image-level score (TruFor)
            rows[-1]["native_score"] = predict.last_det
    df = pd.DataFrame(rows)
    C = np.stack(counts)                                     # pages x thresholds x (tp, fp, fn)
    f1_grid = 2 * C[..., 0] / np.maximum(2 * C[..., 0] + C[..., 1] + C[..., 2], 1)
    tam_mask = df.label.to_numpy() == 1

    pix_thr = float(dev_m["pixel_threshold"]) if dev_m else float(grid[int(np.argmax(f1_grid[tam_mask].mean(0)))])
    j = int(np.flatnonzero(np.isclose(grid, pix_thr))[0])
    tp, fp, fn = C[:, j, 0], C[:, j, 1], C[:, j, 2]
    df["pixel_f1"] = np.where(tam_mask, f1_grid[:, j], np.nan)
    df["iou"] = np.where(tam_mask, tp / np.maximum(tp + fp + fn, 1), np.nan)
    df["hit"] = np.where(tam_mask, (tp > 0).astype(float), np.nan)
    df["fp_pixel_rate"] = np.where(~tam_mask, fp / df.n_pixels, np.nan)

    if dev_m:
        thr, rule = float(dev_m["threshold"]), dev_m.get("threshold_rule", "best_f1")
    elif args.threshold_rule == "dev_fpr":
        thr, rule = fpr_threshold(df.label.to_numpy(), df.score.to_numpy(), args.target_fpr), f"dev_fpr@{args.target_fpr}"
    else:
        thr, rule = best_f1_threshold(df.label.to_numpy(), df.score.to_numpy()), "best_f1"
    overall = page_metrics(df.label, df.score, thr)
    overall.update(pixel_f1=float(df.pixel_f1.mean()), iou=float(df.iou.mean()), hit_rate=float(df.hit.mean()),
                   fp_pixel_rate=float(df.fp_pixel_rate.mean()), auroc_ci=with_ci(df, args.n_boot))
    if "native_score" in df:  # secondary: the model's own detector score instead of our top-k pooling
        nat = df.assign(score=df.native_score)
        overall.update(native_auroc=float(roc_auc_score(nat.label, nat.score)),
                       native_auroc_ci=with_ci(nat, args.n_boot),
                       native_auroc_by_editor={e: float(roc_auc_score(s.label, s.score)) for e, s in
                                               ((e, pd.concat([g, nat[nat.label == 0]]))
                                                for e, g in nat[nat.label == 1].groupby("editor"))})
    metrics = {"run": run, "model": args.model, "ckpt": args.ckpt,
               "ela_scale": args.ela_scale if args.model == "ela" else None, "data": str(args.data), "split": args.split,
               "pages": "all" if args.all_pages else "pair_complete",
               "threshold": thr, "threshold_rule": rule, "pixel_threshold": pix_thr,
               "threshold_source": str(args.threshold_from) if args.threshold_from else "fit_on_this_split(dev)",
               "overall": overall, "by_editor": breakdown(df, "editor", thr, args.n_boot),
               "by_role": breakdown(df, "role", thr, args.n_boot), "by_size": breakdown(df, "size_bin", thr, args.n_boot)}

    for d in ("results/predictions", "results/metrics"):
        Path(d).mkdir(parents=True, exist_ok=True)
    df.to_csv(f"results/predictions/{run}.csv", index=False)
    Path(f"results/metrics/{run}.json").write_text(json.dumps(metrics, indent=2, default=float))

    # error-analysis overlays: re-predict only the worst pages (cheap, keeps memory flat)
    ea = Path("results/error_analysis") / run
    ea.mkdir(parents=True, exist_ok=True)
    by_id = {r["sample_id"]: r for r in recs}
    worst = [("FN", df[df.label == 1].nsmallest(args.n_error_examples, "score")),
             ("FP", df[df.label == 0].nlargest(args.n_error_examples, "score"))]
    for kind, part in worst:
        for _, row in part.iterrows():
            img, mask = load_pair(args.data, by_id[row.sample_id])
            overlay(img, predict(img), mask if row.label else None).save(ea / f"{kind}_{row.score:.3f}_{row.sample_id}.png")
    print(json.dumps({k: v for k, v in overall.items() if k != "auroc_ci"}, indent=1, default=float))
    print("by editor:", {k: round(v.get("auroc", float("nan")), 3) for k, v in metrics["by_editor"].items()})


if __name__ == "__main__":
    main()
