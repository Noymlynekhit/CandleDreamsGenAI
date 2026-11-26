"""Baseline B0: Error Level Analysis (training-free, classical forensics).

Re-save the page as JPEG at a fixed quality and look at the per-pixel
difference: regions with a different compression history than the rest of the
page tend to stand out. It is a credible, explainable non-learned reference
point (midterm guide: "rules or heuristics" baseline), and it is cheap enough to
run on every split.

Known weakness we expect to see in error analysis: on receipts the strongest
ELA response is on *all* high-contrast text edges, so normalisation by a local
text-edge map matters. Both the raw and edge-normalised variants are exposed.
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image


def ela_map(img: np.ndarray, quality: int = 90, edge_normalise: bool = True, blur: int = 7,
            scale: float = 0.5) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    re = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")).astype(np.float32)
    err = np.abs(img.astype(np.float32) - re).max(axis=2)
    if edge_normalise:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        edges = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        err = err / (cv2.GaussianBlur(edges, (0, 0), 3) + 8.0)
    err = cv2.GaussianBlur(err, (0, 0), blur / 3)
    # FIXED (page-independent) squashing. Per-page min-max scaling would force every
    # page's hottest pixels to 1.0 and make page scores incomparable -- the page-level
    # AUROC would collapse to 0.5 by construction. ``scale`` is a dev-tuned constant.
    return (1.0 - np.exp(-err / scale)).astype(np.float32)


class ELABaseline:
    name = "ela"

    def __init__(self, quality: int = 90, edge_normalise: bool = True, scale: float = 0.5) -> None:
        self.quality, self.edge_normalise, self.scale = quality, edge_normalise, scale

    def predict(self, img: np.ndarray) -> np.ndarray:
        return ela_map(img, self.quality, self.edge_normalise, scale=self.scale)
