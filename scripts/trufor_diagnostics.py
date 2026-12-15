"""Two checks behind the TruFor zero-shot result (chance-level AUROC on dev and T1).

1. Paired: for each edited page, is its score above the score of its OWN authentic
   page? Separates "TruFor ignores the edit" from "receipts differ a lot".
2. Splice sanity: paste a JPEG-recompressed 300x300 patch from another receipt
   into authentic dev pages. If TruFor finds that, the setup (weights,
   preprocessing) works and the chance result is about our edits, not a bug.

    .venv\\Scripts\\python.exe scripts/trufor_diagnostics.py
writes results/metrics/trufor_diagnostics.json. Dev pages only (plus the saved
T1 prediction CSV); nothing here is used to choose thresholds.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.metrics import page_score  # noqa: E402
from src.training.dataset import load_banlist, load_pair, load_records  # noqa: E402

RUNS = ["trufor_dev", "trufor_t1_anytext", "segA_s0_dev", "segB_s0_dev", "segA_s0_t1_anytext", "segB_s0_t1_anytext"]


def paired(run: str) -> dict:
    df = pd.read_csv(f"results/predictions/{run}.csv")
    df["doc"] = df.sample_id.str.split("__").str[0]
    out = {}
    for col in ("score", "native_score"):
        if col not in df:
            continue
        auth = df[df.label == 0].drop_duplicates("doc").set_index("doc")[col]
        t = df[df.label == 1].assign(auth=lambda x: x.doc.map(auth)).dropna(subset=["auth"])
        d = t[col] - t.auth
        out[col] = {"pairs": int(len(t)), "p_edit_above_own_authentic": float((d > 0).mean() + 0.5 * (d == 0).mean()),
                    "median_diff": float(d.median())}
    return out


def splice_check(n: int = 8) -> dict:
    import torch

    from src.models.trufor import TruForBaseline

    data = Path("data/processed/interim_v1")
    recs = [r for r in load_records(data, "dev", None, require_pair_complete=True,
                                    exclude_docs=load_banlist(Path("data/processed/aiforge_banlist.json")))
            if r["label"] != "tampered"]
    m = TruForBaseline(device="cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for i in range(n):
        a, _ = load_pair(data, recs[i])
        b, _ = load_pair(data, recs[i + 20])
        buf = io.BytesIO()
        Image.fromarray(b[400:700, 300:600]).save(buf, "JPEG", quality=60)
        s = a.copy()
        s[500:800, 350:650] = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        pa = m.predict(a); det_a = m.last_det
        ps = m.predict(s); det_s = m.last_det
        rows.append({"sample_id": recs[i]["sample_id"], "auth_page_score": page_score(pa), "auth_det": det_a,
                     "splice_page_score": page_score(ps), "splice_det": det_s,
                     "splice_mean_in_patch": float(ps[500:800, 350:650].mean()), "splice_mean_page": float(ps.mean())})
    mean = pd.DataFrame(rows).drop(columns="sample_id").mean().to_dict()
    return {"n": n, "mean": mean, "pages": rows}


def main() -> None:
    res = {"paired": {r: paired(r) for r in RUNS if Path(f"results/predictions/{r}.csv").exists()},
           "splice_sanity": splice_check()}
    Path("results/metrics/trufor_diagnostics.json").write_text(json.dumps(res, indent=2, default=float))
    for r, v in res["paired"].items():
        print(r, {k: round(x["p_edit_above_own_authentic"], 3) for k, x in v.items()})
    print("splice mean:", {k: round(v, 3) for k, v in res["splice_sanity"]["mean"].items()})


if __name__ == "__main__":
    main()
