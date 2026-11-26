"""Matched post-processing applied to *both* authentic and tampered pages.

If only tampered pages went through e.g. a JPEG re-save, a detector could reach
high AUROC by detecting double compression instead of tampering (shortcut
learning; EDA check #6 "can the model cheat?"). So every output page -- authentic
included -- gets parameters drawn from the same distribution, and the drawn
parameters are stored in the metadata so EDA can verify the label is
independent of them.
"""
from __future__ import annotations

import io
import random
from typing import Any

import numpy as np
from PIL import Image


def sample_postprocess(rng: random.Random, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or {}
    q_lo, q_hi = cfg.get("jpeg_quality", (70, 95))
    return {
        "jpeg_quality": rng.randint(q_lo, q_hi) if rng.random() < cfg.get("p_jpeg", 0.8) else None,
        "rescale": rng.choice(cfg.get("rescale_choices", (1.0, 1.0, 0.9, 0.75))),
        "gauss_sigma": rng.choice(cfg.get("noise_choices", (0.0, 0.0, 1.0, 2.0))),
    }


def apply_postprocess(img: np.ndarray, p: dict[str, Any], seed: int) -> np.ndarray:
    """Rescale down and back up (resampling trace), add sensor-like noise, JPEG.

    The output keeps the input resolution so masks stay aligned.
    """
    h, w = img.shape[:2]
    out = Image.fromarray(img)
    s = p.get("rescale", 1.0)
    if s != 1.0:
        out = out.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    arr = np.asarray(out).astype(np.float32)
    sigma = p.get("gauss_sigma", 0.0)
    if sigma:
        arr += np.random.default_rng(seed).normal(0.0, sigma, arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    q = p.get("jpeg_quality")
    if q:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=int(q))
        arr = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    return arr
