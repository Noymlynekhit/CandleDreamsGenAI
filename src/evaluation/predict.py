"""Inference on any receipt image: heatmap, overlay and a page-level verdict.

    python -m src.evaluation.predict --model segformer --ckpt results/checkpoints/segformer_b2_A_s0/best.pt \
        --threshold-from results/metrics/segA_s0_dev.json --image my_receipt.jpg --out results/inference/

Writes <name>_heatmap.png (tamper probability, 0-255), <name>_overlay.png and
<name>.json with the page score, the dev-calibrated threshold and the verdict
("review" / "no evidence of editing"). The score is an uncalibrated suspicion
score for prioritising human review -- not a probability of fraud.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.evaluation.evaluate import build_model, overlay
from src.evaluation.metrics import page_score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["ela", "segformer", "trufor"])
    ap.add_argument("--ckpt")
    ap.add_argument("--threshold-from", type=Path, required=True, help="dev metrics JSON of the same model")
    ap.add_argument("--image", type=Path, required=True, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("results/inference"))
    args = ap.parse_args()

    import torch

    dev = json.loads(args.threshold_from.read_text())
    predict = build_model(args.model, args.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.image:
        img = np.asarray(Image.open(path).convert("RGB"))
        prob = predict(img)
        score = page_score(prob)
        Image.fromarray((prob * 255).astype(np.uint8)).save(args.out / f"{path.stem}_heatmap.png")
        overlay(img, prob, None).save(args.out / f"{path.stem}_overlay.png")
        res = {"image": str(path), "page_score": score, "threshold": dev["threshold"],
               "verdict": "review" if score >= dev["threshold"] else "no evidence of editing",
               "suspicious_pixel_fraction": float((prob >= dev["pixel_threshold"]).mean())}
        (args.out / f"{path.stem}.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res))


if __name__ == "__main__":
    main()
