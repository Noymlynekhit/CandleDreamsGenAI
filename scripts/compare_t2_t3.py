"""Paired tests on T2/T3 as declared in docs/freeze.md section 3 (run after scripts/run_t2_t3.sh).

For each set (t2, t3) and seed: H2 = AUROC(B) - AUROC(A), H1 = AUROC(B) - AUROC(TruFor), on (i) all receipt
pages and (ii) pages whose source receipt is not a T1 receipt (t1_overlap == false). Writes
results/metrics/compare_fin[_h1]_{t2,t3}[_noT1]_s{0,1,2}.json and prints one summary table.

    python scripts/compare_t2_t3.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

SETS = {"t2": "data/processed/t2_aiforge_v1", "t3": "data/processed/t3_aiforge_v2"}
P, M = Path("results/predictions"), Path("results/metrics")


def subset_csv(run: str, keep: set[str]) -> Path:
    out = P / f"{run}_noT1.csv"
    df = pd.read_csv(P / f"{run}.csv")
    df[df.sample_id.isin(keep)].to_csv(out, index=False)
    return out


def compare(a: Path, b: Path, out: Path) -> dict:
    subprocess.run([sys.executable, "-m", "src.evaluation.compare", "--a", str(a), "--b", str(b), "--out", str(out)],
                   check=True, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())["overall"]


def main() -> None:
    rows = []
    for tag, data in SETS.items():
        meta = [json.loads(line) for line in open(Path(data) / "metadata.jsonl", encoding="utf-8")]
        keep = {r["sample_id"] for r in meta if not r.get("t1_overlap")}
        tru = f"trufor_{tag}"
        tru_sub = subset_csv(tru, keep)
        for s in range(3):
            a, b = f"finA_s{s}_{tag}", f"finB_s{s}_{tag}"
            a_sub, b_sub = subset_csv(a, keep), subset_csv(b, keep)
            for sub, (fa, fb, ft) in {"all": (P / f"{a}.csv", P / f"{b}.csv", P / f"{tru}.csv"),
                                      "noT1": (a_sub, b_sub, tru_sub)}.items():
                sfx = "" if sub == "all" else "_noT1"
                h2 = compare(fa, fb, M / f"compare_fin_{tag}{sfx}_s{s}.json")
                h1 = compare(ft, fb, M / f"compare_fin_h1_{tag}{sfx}_s{s}.json")
                au = {k: roc_auc_score(d.label, d.score) for k, d in
                      (("A", pd.read_csv(fa)), ("B", pd.read_csv(fb)), ("TruFor", pd.read_csv(ft)))}
                rows.append({"set": tag, "subset": sub, "seed": s, "n": h2["n_pages"], **{f"auroc_{k}": v for k, v in au.items()},
                             "B-A": h2["point"], "B-A_lo": h2["ci_low"], "B-A_hi": h2["ci_high"],
                             "B-TruFor": h1["point"], "B-TruFor_lo": h1["ci_low"], "B-TruFor_hi": h1["ci_high"]})
    df = pd.DataFrame(rows)
    out = Path("results/tables/final/t2_t3_compare.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:+.3f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
