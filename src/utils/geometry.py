"""Box and crop-window geometry used by ROI selection and the diffusion editors."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.data.schema import BBox


def quad_to_bbox(quad: dict[str, float]) -> BBox:
    """CORD stores each word as a 4-point quad {x1,y1,...,x4,y4}."""
    xs = [quad[f"x{i}"] for i in range(1, 5)]
    ys = [quad[f"y{i}"] for i in range(1, 5)]
    return int(np.floor(min(xs))), int(np.floor(min(ys))), int(np.ceil(max(xs))), int(np.ceil(max(ys)))


def union_bbox(boxes: Sequence[BBox]) -> BBox:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def clip_bbox(b: BBox, w: int, h: int) -> BBox:
    return max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])


def pad_bbox(b: BBox, pad: int, w: int, h: int) -> BBox:
    return clip_bbox((b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad), w, h)


def iou(a: BBox, b: BBox) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def context_window(b: BBox, w: int, h: int, size: int) -> BBox:
    """Square ``size`` x ``size`` window centred on ``b``, shifted (not shrunk) to fit the image.

    Diffusion inpainters work at a fixed resolution (512 / 1024). We crop a window
    around the ROI, inpaint it, and paste back *only the masked pixels*, so the
    rest of the page is bit-identical to the source. If the image is smaller than
    ``size`` the window is the whole image along that axis.
    """
    cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
    half = size // 2
    x0 = int(np.clip(cx - half, 0, max(0, w - size)))
    y0 = int(np.clip(cy - half, 0, max(0, h - size)))
    return x0, y0, min(w, x0 + size), min(h, y0 + size)


def bbox_mask(b: BBox, w: int, h: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    x0, y0, x1, y1 = clip_bbox(b, w, h)
    m[y0:y1, x0:x1] = 255
    return m
