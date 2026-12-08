"""Midterm audit: recompute every number the midterm deck quotes, from files already on disk.

    .venv\\Scripts\\python.exe scripts/midterm_audit.py --out results/metrics/midterm_audit.json

Reads only existing outputs (metadata.jsonl, the ban list, results/predictions/*.csv). It trains nothing,
evaluates no model, and never touches AIForge-Doc T2/T3. New statistics added here:
  * dataset accounting per split (source receipts, ban, pages per editor) and the receipt with no edit;
  * OCR-readability (CER <= 0.2) of every editor, by size bin and field role;
  * T1 (AnyText) pooled 3-seed paired effect, readability strata, size/role strata with paired CIs;
  * frozen-threshold FP/FN counts per seed and the unique receipts behind them.
Bootstrap = resample near-duplicate groups (all versions of a receipt move together); for the pooled
3-seed effect the SAME resample is applied to all seeds, so it reflects test-set uncertainty only.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.io import read_jsonl  # noqa: E402

SEEDS = (0, 1, 2)
N_BOOT = 2000


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < np.sum(y) < len(y) else float("nan")


def load_preds(kind: str, split: str) -> dict[int, pd.DataFrame]:
    return {s: pd.read_csv(f"results/predictions/seg{kind}_s{s}_{split}.csv") for s in SEEDS}


def paired_pooled(A: dict, B: dict, keep=None, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Per-seed AUROC(B)-AUROC(A) and the 3-seed mean, with a group bootstrap shared across seeds."""
    base = A[0][["sample_id", "group_id", "label"]]
    if keep is not None:
        base = base[base.sample_id.isin(keep)]
    ids = base.sample_id.to_numpy()
    y = base.label.to_numpy()
    sa = {s: A[s].set_index("sample_id").loc[ids, "score"].to_numpy() for s in SEEDS}
    sb = {s: B[s].set_index("sample_id").loc[ids, "score"].to_numpy() for s in SEEDS}
    groups = base.group_id.to_numpy()
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}

    def stat(idx):
        a = [auc(y[idx], sa[s][idx]) for s in SEEDS]
        b = [auc(y[idx], sb[s][idx]) for s in SEEDS]
        return a, b

    a0, b0 = stat(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    per_seed, pooled = [[] for _ in SEEDS], []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        a, b = stat(idx)
        d = np.array(b) - np.array(a)
        if np.all(np.isfinite(d)):
            pooled.append(d.mean())
            for i in range(len(SEEDS)):
                per_seed[i].append(d[i])
    ci = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]  # noqa: E731
    d0 = np.array(b0) - np.array(a0)
    return {"n_pages": int(len(y)), "n_edited": int(y.sum()), "n_authentic": int(len(y) - y.sum()),
            "auroc_A": a0, "auroc_B": b0,
            "auroc_A_mean_sd": [float(np.mean(a0)), float(np.std(a0, ddof=1))],
            "auroc_B_mean_sd": [float(np.mean(b0)), float(np.std(b0, ddof=1))],
            "diff_per_seed": [{"point": float(d0[i]), "ci": ci(per_seed[i])} for i in range(len(SEEDS))],
            "diff_pooled": {"point": float(d0.mean()), "ci": ci(pooled)}, "n_boot_ok": len(pooled)}


def frozen_errors(P: dict, split: str, kind: str) -> dict:
    out = {"per_seed": [], "fn_events": 0, "fp_events": 0}
    fn_ids, fp_ids, fn_rows = Counter(), Counter(), []
    for s in SEEDS:
        m = json.loads(Path(f"results/metrics/seg{kind}_s{s}_{split}.json").read_text())
        thr, df = m["threshold"], P[s]
        fn = df[(df.label == 1) & (df.score < thr)]
        fp = df[(df.label == 0) & (df.score >= thr)]
        out["per_seed"].append({"seed": s, "threshold": thr, "pixel_threshold": m["pixel_threshold"],
                                "fn": len(fn), "fp": len(fp), "n_pos": int(df.label.sum()),
                                "n_neg": int((df.label == 0).sum())})
        fn_ids.update(fn.sample_id)
        fp_ids.update(fp.sample_id)
        fn_rows.append(fn.assign(seed=s))
    fn_all = pd.concat(fn_rows)
    out.update(fn_events=int(sum(fn_ids.values())), fp_events=int(sum(fp_ids.values())),
               fn_unique_receipts=len(fn_ids), fp_unique_receipts=len(fp_ids),
               fn_in_all_3_seeds=sorted(k for k, v in fn_ids.items() if v == 3),
               fp_in_all_3_seeds=sorted(k for k, v in fp_ids.items() if v == 3),
               fp_receipts=dict(fp_ids),
               fn_hit=int(fn_all.hit.sum()), fn_iou_ge_0_5=int((fn_all.iou >= 0.5).sum()),
               fn_iou_gt_0=int((fn_all.iou > 0).sum()),
               fn_score_ge_0_9=int((fn_all.score >= 0.9).sum()),
               fn_role=dict(Counter(fn_all.role)), fn_size=dict(Counter(fn_all.size_bin)),
               fn_quantity_and_hit=int(((fn_all.role == "quantity") & (fn_all.hit == 1)).sum()))
    return out, fn_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/metrics/midterm_audit.json"))
    args = ap.parse_args()
    R: dict = {}

    # ---------------------------------------------------------------- dataset accounting
    meta = list(read_jsonl(Path("data/processed/interim_v1/metadata.jsonl")))
    reg = list(read_jsonl(Path("data/processed/cord/registry.jsonl")))
    banj = json.loads(Path("data/processed/aiforge_banlist.json").read_text())
    ban = set(banj["doc_ids"])
    split_of = {r["doc_id"]: r["split"] for r in reg}
    acct = {}
    for sp in ("train", "dev", "test_id"):
        docs = [d for d, s in split_of.items() if s == sp]
        rows = [r for r in meta if r["split"] == sp]
        kept = [r for r in rows if r["doc_id"] not in ban]
        c = Counter(r["editor"] for r in kept)
        acct[sp] = {"source_receipts": len(docs), "banned": sum(d in ban for d in docs),
                    "eligible": sum(d not in ban for d in docs),
                    "pages_authentic": c["none"], "pages_A": c["text_rerender"], "pages_B": c["glyph_sdxl_inpaint"],
                    "pages_all_before_ban": dict(Counter(r["editor"] for r in rows))}
    docs_editors: dict[str, set] = {}
    for r in meta:
        docs_editors.setdefault(r["doc_id"], set()).add(r["editor"])
    A = {r["doc_id"]: r for r in meta if r["editor"] == "text_rerender"}
    B = {r["doc_id"]: r for r in meta if r["editor"] == "glyph_sdxl_inpaint"}
    R["dataset"] = {
        "pages_total": len(meta), "receipts": len(docs_editors),
        "receipts_without_edit": sorted(d for d, e in docs_editors.items() if len(e) < 3),
        "A_B_same_receipts": set(A) == set(B),
        "A_B_same_field_target_box_postprocess": all(
            A[d]["field_id"] == B[d]["field_id"] and A[d]["target_text"] == B[d]["target_text"]
            and A[d]["roi_bbox"] == B[d]["roi_bbox"] and A[d]["postprocess"] == B[d]["postprocess"] for d in A),
        "ban": {k: banj[k] for k in ("n_queries", "n_matched", "n_ambiguous_banned_all", "n_unmatched",
                                     "max_dist", "banned_groups", "banned_docs", "banned_by_split")},
        "ban_match_dist_median": float(np.median([m["dist"] for m in banj["matches"]])),
        "ban_match_dist_p90": float(np.percentile([m["dist"] for m in banj["matches"]], 90)),
        "groups": len({r["group_id"] for r in reg}),
        "group_sizes": dict(Counter(Counter(r["group_id"] for r in reg).values())),
        "splits": acct,
        "t1_anytext_pages": dict(Counter(r["label"] for r in read_jsonl(
            Path("data/processed/t1_anytext_eval/metadata.jsonl")))),
    }

    # ---------------------------------------------------------------- edit statistics + readability
    ed = pd.DataFrame([{**{k: r[k] for k in ("doc_id", "split", "editor", "original_text", "target_text")},
                        "role": r["qc"]["role"], "size_bin": r["qc"]["size_bin"],
                        "cer": r["qc"]["ocr_cer_target"],
                        "field_area": (r["qc"]["field_bbox"][2] - r["qc"]["field_bbox"][0])
                        * (r["qc"]["field_bbox"][3] - r["qc"]["field_bbox"][1]),
                        "banned": r["doc_id"] in ban} for r in meta if r["label"] == "tampered"])
    any_meta = [r for r in read_jsonl(Path("data/processed/heldout_anytext_test/metadata.jsonl"))
                if r["label"] == "tampered"]
    anyt = pd.DataFrame([{"doc_id": r["doc_id"], "sample_id": r["sample_id"], "split": r["split"],
                          "editor": r["editor"], "role": r["qc"]["role"], "size_bin": r["qc"]["size_bin"],
                          "cer": r["qc"]["ocr_cer_target"], "banned": False} for r in any_meta])
    allq = pd.concat([ed, anyt])
    allq["readable"] = allq.cer <= 0.2

    def rate(df):
        return {"readable": int(df.readable.sum()), "n": int(len(df)), "rate": float(df.readable.mean())}

    q = {}
    for e, g in allq.groupby("editor"):
        q[e] = {"all": rate(g), "by_size": {k: rate(x) for k, x in g.groupby("size_bin")},
                "by_role": {k: rate(x) for k, x in g.groupby("role")},
                "by_split": {k: rate(x) for k, x in g.groupby("split")},
                "train_after_ban": rate(g[(g.split == "train") & (~g.banned)]) if e != "anytext" else None}
    R["readability_cer_le_0_2"] = q
    one = ed[ed.editor == "text_rerender"]
    R["edits"] = {
        "n_per_editor": int(len(one)),
        "role_x_size": {f"{a}|{b}": int(n) for (a, b), n in one.groupby(["role", "size_bin"]).size().items()},
        "field_area_px2_quantiles": [float(v) for v in np.percentile(one.field_area, [0, 25, 50, 75, 100])],
        "len_original_mean_median": [float(one.original_text.str.len().mean()),
                                     float(one.original_text.str.len().median())],
        "len_target_mean_median": [float(one.target_text.str.len().mean()),
                                   float(one.target_text.str.len().median())],
        "len_change_counts": {str(k): int(v) for k, v in
                              Counter(one.target_text.str.len() - one.original_text.str.len()).most_common(6)},
        "t1_role_x_size": {f"{a}|{b}": int(n) for (a, b), n in anyt.groupby(["role", "size_bin"]).size().items()},
    }

    # ---------------------------------------------------------------- T1 and dev: pooled paired effects
    for split in ("dev", "t1_anytext"):
        PA, PB = load_preds("A", split), load_preds("B", split)
        auth_ids = set(PA[0][PA[0].label == 0].sample_id)
        res = {"overall": paired_pooled(PA, PB)}
        tam = PA[0][PA[0].label == 1]
        for col in ("size_bin", "role"):
            res[f"by_{col}"] = {k: paired_pooled(PA, PB, keep=set(g.sample_id) | auth_ids)
                                for k, g in tam.groupby(col)}
        if split == "dev":
            res["by_editor"] = {k: paired_pooled(PA, PB, keep=set(g.sample_id) | auth_ids)
                                for k, g in tam.groupby("editor")}
        if split == "t1_anytext":
            rd = set(anyt[anyt.cer <= 0.2].sample_id)
            ur = set(anyt[anyt.cer > 0.2].sample_id)
            res["readable"] = paired_pooled(PA, PB, keep=rd | auth_ids)
            res["unreadable"] = paired_pooled(PA, PB, keep=ur | auth_ids)
            res["tpr_at_fpr5_note"] = "ROC-derived on this split (sklearn roc_curve, interpolated); not a frozen threshold"
        ea, fnA = frozen_errors(PA, split, "A")
        eb, fnB = frozen_errors(PB, split, "B")
        if split == "t1_anytext":
            cer = anyt.set_index("sample_id").cer
            eb["fn_readable"] = int((fnB.sample_id.map(cer) <= 0.2).sum())
            ea["fn_readable"] = int((fnA.sample_id.map(cer) <= 0.2).sum())
        res["frozen_threshold_errors"] = {"A": ea, "B": eb}
        R[split] = res

    args.out.write_text(json.dumps(R, indent=1, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
