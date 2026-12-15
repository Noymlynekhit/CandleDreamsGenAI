"""Apply the pre-registered page-threshold rule (docs/threshold_rule.md) to the saved predictions.

For each model: fit the threshold on its DEV predictions (authentic pages only, FPR <= 5%), apply it
unchanged to its T1-AnyText predictions, and report FPR / TPR / F1 next to the old best-F1 threshold.
No model is re-run: page scores come from results/predictions/<run>.csv.

    .venv\\Scripts\\python.exe scripts/rescore_threshold_rule.py
writes results/metrics/threshold_rule_rescore.json and results/tables/threshold_rule_rescore.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.metrics import fpr_threshold, page_metrics  # noqa: E402

TARGET = 0.05
MODELS = {f"seg{c}_s{s}": (f"seg{c}_s{s}_dev", f"seg{c}_s{s}_t1_anytext") for c in "AB" for s in range(3)}
MODELS.update({"trufor": ("trufor_dev", "trufor_t1_anytext"), "ela": ("ela_dev", None)})


def at(df: pd.DataFrame, thr: float) -> dict:
    m = page_metrics(df.label, df.score, thr)
    return {"threshold": thr, "fpr": m["fpr"], "tpr": 1 - m["fnr"], "f1": m["f1"]}


def main() -> None:
    out, rows = {"rule": f"dev_fpr@{TARGET}", "doc": "docs/threshold_rule.md", "models": {}}, []
    for name, (dev_run, test_run) in MODELS.items():
        dev = pd.read_csv(f"results/predictions/{dev_run}.csv")
        old_thr = json.loads(Path(f"results/metrics/{dev_run}.json").read_text())["threshold"]
        new_thr = fpr_threshold(dev.label.to_numpy(), dev.score.to_numpy(), TARGET)
        res = {"n_dev_authentic": int((dev.label == 0).sum()),
               "dev": {"old_best_f1": at(dev, old_thr), "new_dev_fpr": at(dev, new_thr)}}
        if test_run:
            t1 = pd.read_csv(f"results/predictions/{test_run}.csv")
            res["t1_anytext"] = {"old_best_f1": at(t1, old_thr), "new_dev_fpr": at(t1, new_thr)}
        out["models"][name] = res
        for split in ("dev", "t1_anytext"):
            if split in res:
                o, n = res[split]["old_best_f1"], res[split]["new_dev_fpr"]
                rows.append({"model": name, "set": split, "old thr": round(o["threshold"], 4), "new thr": round(n["threshold"], 4),
                             "old FPR": round(o["fpr"], 3), "new FPR": round(n["fpr"], 3),
                             "old TPR": round(o["tpr"], 3), "new TPR": round(n["tpr"], 3)})
    for c in "AB":  # mean over seeds, T1
        sub = [out["models"][f"seg{c}_s{s}"]["t1_anytext"]["new_dev_fpr"] for s in range(3)]
        out[f"seg{c}_t1_new_mean"] = {k: sum(x[k] for x in sub) / 3 for k in ("fpr", "tpr", "f1")}
    Path("results/metrics/threshold_rule_rescore.json").write_text(json.dumps(out, indent=2, default=float))
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    Path("results/tables/threshold_rule_rescore.md").write_text(pd.DataFrame(rows).to_markdown(index=False) + "\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print({k: {a: round(b, 3) for a, b in v.items()} for k, v in out.items() if k.endswith("_mean")})


if __name__ == "__main__":
    main()
