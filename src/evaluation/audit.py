"""Stratified manual audit of edit quality (revision notes, experiment 1).

Why: OCR-readability (CER <= 0.2) is our only automatic quality check, and it is
noisy. Before the matched rebuild we need to know what the edits look like to a
person: correct text, wrong text, garbled, erased, or other. Two raters label
the same blinded sample; their agreement tells us whether the labels can be used
to choose the per-sample quality filter.

Sample: TRAIN split only (the filter is for training; dev and test populations stay
unchanged), leakage-ban receipts removed, pair-complete only. Cells =
editor (A text_rerender / B glyph_sdxl_inpaint) x OCR-readable; cells get equal
quotas as far as their size allows, and inside each cell every role x size_bin
stratum gets an equal share (water-filling). Each item records N and n of its
stratum, so rates can be reweighted to the whole training pool.

    # build: blinded HTML sheet (data/audit/, git-ignored: contains receipt crops) + key (results/audit/)
    .venv\\Scripts\\python.exe -m src.evaluation.audit build --n 200
    # score: agreement (Cohen's kappa), confusion matrix, label rates per cell, reweighted to the pool
    .venv\\Scripts\\python.exe -m src.evaluation.audit score --ratings results/audit/audit_v1_ratings_*.csv

Raters must not open the key: it holds editor and OCR result per item.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

LABELS = [
    ("correct", "Correct", "The intended text is there and a person can read it, even if the font or style differs."),
    ("wrong", "Wrong text", "Readable text, but not the intended text (wrong or missing characters, old text left)."),
    ("garbled", "Garbled", "Text-like marks that a person cannot read reliably."),
    ("erased", "Erased / smudge", "Field is blank, wiped, or a smudge with no text-like content."),
    ("other", "Other", "Anything else (write a note), e.g. text from another field or a broken image."),
]
LABEL_KEYS = [k for k, _, _ in LABELS]
READABLE_CER = 0.2  # the Phase 2 gate threshold


# ---------------------------------------------------------------------------------------------- sampling
def waterfill(sizes: dict, n: int) -> dict:
    """Split ``n`` as equally as possible over groups of the given sizes, never above a group's size.
    Leftover units after equal shares go to the largest remaining groups (deterministic)."""
    alloc = {k: 0 for k in sizes}
    left = min(n, sum(sizes.values()))
    open_ = [k for k in sizes if sizes[k] > 0]
    while left > 0 and open_:
        share = left // len(open_)
        if share == 0:  # fewer units than open groups: one each to the groups with most room
            for k in sorted(open_, key=lambda k: (-(sizes[k] - alloc[k]), str(k)))[:left]:
                alloc[k] += 1
            break
        for k in open_:
            give = min(share, sizes[k] - alloc[k])
            alloc[k] += give
            left -= give
        open_ = [k for k in open_ if alloc[k] < sizes[k]]
    return alloc


def pool_frame(data_dir: Path, banlist: Path | None, split: str = "train") -> pd.DataFrame:
    from src.training.dataset import load_banlist, load_records

    recs = load_records(data_dir, split, None, include_authentic=False, require_pair_complete=True,
                        exclude_docs=load_banlist(banlist))
    rows = []
    for r in recs:
        qc = r.get("qc", {})
        rows.append({"sample_id": r["sample_id"], "doc_id": r["doc_id"], "editor": r["editor"],
                     "ocr_cer": qc.get("ocr_cer_target"), "ocr_text": qc.get("ocr_text"),
                     "readable": bool(qc.get("ocr_cer_target", 1.0) <= READABLE_CER),
                     "role": qc.get("role", "none"), "size_bin": qc.get("size_bin", "none"),
                     "original_text": r.get("original_text"), "target_text": r.get("target_text"),
                     "roi_bbox": r["roi_bbox"], "image_path": r["image_path"]})
    return pd.DataFrame(rows)


def stratified_sample(pool: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pool = pool.copy()
    pool["cell"] = pool.editor + "|" + np.where(pool.readable, "readable", "unreadable")
    pool["stratum"] = pool.cell + "|" + pool.role + "|" + pool.size_bin
    cell_alloc = waterfill(pool.groupby("cell").size().to_dict(), n)
    picked = []
    for cell, n_cell in sorted(cell_alloc.items()):
        sub = pool[pool.cell == cell]
        s_alloc = waterfill(sub.groupby("stratum").size().to_dict(), n_cell)
        for stratum, n_s in sorted(s_alloc.items()):
            g = sub[sub.stratum == stratum]
            take = g.iloc[rng.choice(len(g), size=n_s, replace=False)] if n_s else g.iloc[:0]
            picked.append(take.assign(stratum_N=len(g), stratum_n=n_s))
    out = pd.concat(picked).reset_index(drop=True)
    out["incl_prob"] = out.stratum_n / out.stratum_N
    out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)  # blinded order
    out.insert(0, "item_id", [f"Q{i + 1:03d}" for i in range(len(out))])
    return out


# ---------------------------------------------------------------------------------------------- sheet
def crop_box(bbox, shape, pad_x: int = 60, pad_y: int = 45):
    x0, y0, x1, y1 = bbox
    h, w = shape[:2]
    return max(0, x0 - pad_x), max(0, y0 - pad_y), min(w, x1 + pad_x), min(h, y1 + pad_y)


def to_data_uri(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)  # lossless: raters judge fine detail
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build_items(data_dir: Path, sample: pd.DataFrame) -> list[dict]:
    items = []
    for row in sample.itertuples():
        after = np.asarray(Image.open(data_dir / row.image_path).convert("RGB"))
        auth_path = data_dir / Path(row.image_path).parent / (row.sample_id.split("__")[0] + "__authentic.png")
        before = np.asarray(Image.open(auth_path).convert("RGB"))
        x0, y0, x1, y1 = crop_box(row.roi_bbox, after.shape)
        bx0, by0, bx1, by1 = [int(v) for v in row.roi_bbox]
        items.append({"id": row.item_id, "orig": row.original_text or "", "target": row.target_text or "",
                      "before": to_data_uri(before[y0:y1, x0:x1]), "after": to_data_uri(after[y0:y1, x0:x1]),
                      "box": [bx0 - x0, by0 - y0, bx1 - x0, by1 - y0]})
    return items


def write_sheet(items: list[dict], out: Path, sheet_id: str) -> None:
    html = (Path(__file__).with_name("audit_sheet_template.html").read_text(encoding="utf-8")
            .replace("/*__ITEMS__*/[]", json.dumps(items))
            .replace("/*__LABELS__*/[]", json.dumps([{"key": k, "name": n, "help": h} for k, n, h in LABELS]))
            .replace("__SHEET_ID__", sheet_id))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")


# ---------------------------------------------------------------------------------------------- scoring
def read_ratings(paths: list[Path]) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p, dtype={"note": str}, keep_default_na=False) for p in paths], ignore_index=True)
    df["artifact"] = df.artifact.astype(str).str.lower().isin(["1", "true", "yes"])
    bad = set(df.label) - set(LABEL_KEYS) - {""}
    if bad:
        raise ValueError(f"unknown labels {bad}")
    return df[df.label != ""]


def kappa_with_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    from sklearn.metrics import cohen_kappa_score

    point = float(cohen_kappa_score(a, b)) if len(set(a) | set(b)) > 1 else float("nan")
    rng, boots = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i]) | set(b[i])) > 1:
            k = cohen_kappa_score(a[i], b[i])
            if not math.isnan(k):
                boots.append(k)
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan")))
    return {"kappa": point, "ci_low": float(lo), "ci_high": float(hi), "agreement": float((a == b).mean()),
            "n": int(len(a))}


def label_rates(df: pd.DataFrame, label_col: str = "final") -> dict:
    """Per cell: raw label shares in the sample, and pool estimates weighted by 1 / inclusion probability."""
    out = {}
    for cell, g in df.groupby("cell"):
        w = 1.0 / g.incl_prob
        out[cell] = {"n": int(len(g)),
                     "sample_share": {k: float((g[label_col] == k).mean()) for k in LABEL_KEYS},
                     "pool_share": {k: float(w[g[label_col] == k].sum() / w.sum()) for k in LABEL_KEYS},
                     "artifact_share": float(g.artifact_final.mean()) if "artifact_final" in g else None}
    return out


def score(key: pd.DataFrame, ratings: pd.DataFrame, adjudication: pd.DataFrame | None = None) -> dict:
    raters = sorted(ratings.rater.unique())
    wide = ratings.pivot_table(index="item_id", columns="rater", values=["label", "artifact"], aggfunc="last")
    res: dict = {"raters": raters, "n_items_key": int(len(key)),
                 "n_rated": {r: int((ratings.rater == r).sum()) for r in raters}}
    key = key.assign(cell=key.editor + "|" + np.where(key.readable, "readable", "unreadable"))
    if len(raters) >= 2:
        r1, r2 = raters[:2]
        both = wide.dropna(subset=[("label", r1), ("label", r2)])
        a, b = both[("label", r1)].to_numpy(str), both[("label", r2)].to_numpy(str)
        res["kappa_label"] = kappa_with_ci(a, b)
        res["kappa_artifact"] = kappa_with_ci(both[("artifact", r1)].astype(bool).to_numpy(),
                                              both[("artifact", r2)].astype(bool).to_numpy())
        res["confusion"] = pd.crosstab(pd.Series(a, name=r1), pd.Series(b, name=r2)).to_dict()
        final = pd.Series(np.where(a == b, a, "disagree"), index=both.index)
        if adjudication is not None:
            adj = adjudication.set_index("item_id").label
            final = final.where(final != "disagree", final.index.map(adj).fillna("disagree"))
        art = both[("artifact", r1)].astype(bool) & both[("artifact", r2)].astype(bool)  # both flagged
        res["n_disagree_unresolved"] = int((final == "disagree").sum())
    else:  # one rater so far: descriptive only, no agreement
        r1 = raters[0]
        sub = wide.dropna(subset=[("label", r1)])
        final, art = sub[("label", r1)], sub[("artifact", r1)].astype(bool)
    merged = key.set_index("item_id").join(pd.DataFrame({"final": final, "artifact_final": art}), how="inner")
    merged = merged[merged.final != "disagree"]
    res["label_rates"] = label_rates(merged.reset_index())
    res["ocr_vs_human"] = pd.crosstab(merged.readable.map({True: "ocr_readable", False: "ocr_unreadable"}),
                                      merged.final).to_dict()
    return res


# ---------------------------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", type=Path, default=Path("data/processed/interim_v1"))
    b.add_argument("--banlist", type=Path, default=Path("data/processed/aiforge_banlist.json"))
    b.add_argument("--n", type=int, default=200)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--name", default="audit_v1")
    s = sub.add_parser("score")
    s.add_argument("--name", default="audit_v1")
    s.add_argument("--ratings", type=Path, nargs="+", required=True)
    s.add_argument("--adjudication", type=Path, help="CSV item_id,label resolving disagreements (optional)")
    args = ap.parse_args()

    key_path = Path("results/audit") / f"{args.name}_key.csv"
    if args.cmd == "build":
        sample = stratified_sample(pool_frame(args.data, args.banlist), args.n, args.seed)
        key_path.parent.mkdir(parents=True, exist_ok=True)
        sample.drop(columns=["image_path"]).to_csv(key_path, index=False)
        sheet = Path("data/audit") / f"{args.name}_sheet.html"
        write_sheet(build_items(args.data, sample), sheet, args.name)
        print(f"{len(sample)} items -> {sheet} ({sheet.stat().st_size / 1e6:.1f} MB); key -> {key_path}")
        print(sample.groupby(["editor", "readable"]).size().to_string())
    else:
        key = pd.read_csv(key_path)
        res = score(key, read_ratings(args.ratings),
                    pd.read_csv(args.adjudication) if args.adjudication else None)
        out = Path("results/metrics") / f"{args.name}_summary.json"
        out.write_text(json.dumps(res, indent=2, default=float))
        print(json.dumps({k: res[k] for k in res if k.startswith(("kappa", "n_"))}, indent=1, default=float))
        print(f"-> {out}")


if __name__ == "__main__":
    main()
