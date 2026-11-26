"""Automatic quality control for every generated sample.

Two masks exist per tampered sample (proposal v5, slide 5):
  * semantic mask   = the ROI box we asked the editor to change  -> training/eval label
  * diff mask       = pixels that actually changed (|edited - source| > tau) -> QC only

Checks (each produces a number in the metadata, so filters are auditable and the
rejected samples can be shown in EDA):
  outside_changed_px  must be 0 (guaranteed by paste_masked; asserted here)
  roi_changed_frac    fraction of ROI pixels that changed; too low = "edit did nothing"
  roi_mean_abs_diff   mean |delta| inside ROI
  ocr_cer_target      optional: character error rate of OCR(ROI) vs target text
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.data.schema import BBox


def diff_mask(src: np.ndarray, edited: np.ndarray, tau: int = 12) -> np.ndarray:
    d = np.abs(src.astype(np.int16) - edited.astype(np.int16)).max(axis=2)
    return (d > tau).astype(np.uint8) * 255


def cer(ref: str, hyp: str) -> float:
    """Levenshtein distance / len(ref), whitespace-insensitive."""
    r, h = ref.replace(" ", ""), hyp.replace(" ", "")
    if not r:
        return float(bool(h))
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i]
        for j, hc in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(r)


def run_qc(src: np.ndarray, edited: np.ndarray, edit_mask: np.ndarray, roi: BBox,
           target_text: str | None = None, ocr_fn=None, tau: int = 12,
           min_changed_frac: float = 0.05, max_cer: float | None = None) -> tuple[dict[str, Any], np.ndarray]:
    dm = diff_mask(src, edited, tau)
    inside = edit_mask > 0
    outside_changed = int(((dm > 0) & ~inside).sum())
    x0, y0, x1, y1 = roi
    roi_dm = dm[y0:y1, x0:x1] > 0
    absdiff = np.abs(src.astype(np.int16) - edited.astype(np.int16)).max(axis=2)[y0:y1, x0:x1]
    qc: dict[str, Any] = {
        "outside_changed_px": outside_changed,
        "roi_changed_frac": float(roi_dm.mean()) if roi_dm.size else 0.0,
        "roi_mean_abs_diff": float(absdiff.mean()) if absdiff.size else 0.0,
    }
    reasons = []
    if outside_changed:
        reasons.append("changed_outside_mask")
    if qc["roi_changed_frac"] < min_changed_frac:
        reasons.append("edit_too_weak")
    if ocr_fn is not None and target_text:
        read = ocr_fn(edited[y0:y1, x0:x1])
        qc["ocr_text"] = read
        qc["ocr_cer_target"] = cer(target_text, read)
        if max_cer is not None and qc["ocr_cer_target"] > max_cer:
            reasons.append("target_text_unreadable")
    qc["pass"] = not reasons
    qc["reasons"] = reasons
    return qc, dm
