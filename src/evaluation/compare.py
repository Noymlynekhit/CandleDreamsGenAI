"""Paired comparison of two models on the SAME pages (the H2 test statistic).

    python -m src.evaluation.compare --a results/predictions/segA_s0_dev.csv \
        --b results/predictions/segB_s0_dev.csv --out results/metrics/compare_A_vs_B_dev.json

Reports AUROC(B) - AUROC(A) overall, per editor and per box size with a group-clustered
paired bootstrap CI. Pages are matched by sample_id; a mismatch in the page sets
is an error, because a difference measured on different pages is not paired.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import paired_auroc_diff_ci


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True, help="predictions CSV of the reference model (e.g. condition A)")
    ap.add_argument("--b", type=Path, required=True, help="predictions CSV of the challenger (e.g. condition B)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    a, b = pd.read_csv(args.a), pd.read_csv(args.b)
    if set(a.sample_id) != set(b.sample_id):
        raise SystemExit(f"page sets differ ({len(set(a.sample_id) ^ set(b.sample_id))} pages): not a paired comparison")
    m = a.merge(b[["sample_id", "score"]], on="sample_id", suffixes=("_a", "_b"))

    def diff(df: pd.DataFrame) -> dict:
        r = paired_auroc_diff_ci(df.label, df.score_a, df.score_b, df.group_id, n_boot=args.n_boot)
        r["n_pages"] = len(df)
        return r

    auth = m[m.label == 0]
    res = {"a": str(args.a), "b": str(args.b), "statistic": "AUROC(B) - AUROC(A)", "overall": diff(m),
           "by_editor": {ed: diff(pd.concat([g, auth])) for ed, g in m[m.label == 1].groupby("editor")}}
    if "size_bin" in m:   # edited pages of one box size vs all authentic pages (same convention as by_editor)
        res["by_size"] = {s: diff(pd.concat([g, auth])) for s, g in m[m.label == 1].groupby("size_bin")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, default=float))
    for k, v in [("overall", res["overall"]), *res["by_editor"].items(), *res.get("by_size", {}).items()]:
        print(f"{k:18s} {v['point']:+.3f}  95% CI [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]  n={v['n_pages']}")


if __name__ == "__main__":
    main()
