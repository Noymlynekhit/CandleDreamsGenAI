"""Time per receipt page for our detector (model B, seed 0), on DEV pages (no test page is touched).

    python scripts/measure_latency.py --n 40

Times the full prediction as evaluate.py runs it (image already loaded and resized; includes the copy to and from
the GPU), one page at a time, after warm-up. Writes results/metrics/latency.json. Takes under a minute.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.evaluate import build_model  # noqa: E402
from src.training.dataset import load_banlist, load_pair, load_records  # noqa: E402

DATA = ROOT / "data/processed/final_v1"
CKPT = "results/checkpoints/final_b2_B_glyph_s0/best.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    ban = load_banlist(ROOT / "data/processed/aiforge_banlist_all.json")
    recs = [r for r in load_records(DATA, "dev", exclude_docs=ban) if r["label"] == "authentic"]
    pick = np.random.default_rng(0).choice(len(recs), size=min(args.n, len(recs)), replace=False)
    pages = [load_pair(DATA, recs[i])[0] for i in pick]

    out = {"device": torch.cuda.get_device_name(0), "split": "dev", "n_pages": len(pages),
           "page_px_median": [int(np.median([p.shape[1] for p in pages])), int(np.median([p.shape[0] for p in pages]))],
           "models": {}}
    for name, ckpt in (("segformer", str(ROOT / CKPT)),):
        predict = build_model(name, ckpt, "cuda")
        for p in pages[:3]:  # warm-up
            predict(p)
        torch.cuda.reset_peak_memory_stats()
        secs = []
        for p in pages:
            torch.cuda.synchronize()
            t = time.perf_counter()
            predict(p)
            torch.cuda.synchronize()
            secs.append(time.perf_counter() - t)
        out["models"][name] = {"median_s": float(np.median(secs)), "p90_s": float(np.quantile(secs, 0.9)),
                               "max_s": float(np.max(secs)), "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30}
        print(name, out["models"][name], flush=True)
        del predict
        torch.cuda.empty_cache()
    (ROOT / "results/metrics/latency.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
