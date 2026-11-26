"""Optional OCR backends for the target-text readability check (QC) and error analysis."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


def make_ocr(backend: str) -> Callable[[np.ndarray], str]:
    if backend == "easyocr":
        import easyocr

        import torch

        reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
        return lambda patch: " ".join(reader.readtext(patch, detail=0, paragraph=True))
    if backend == "tesseract":
        import pytesseract

        return lambda patch: pytesseract.image_to_string(patch, config="--psm 7").strip()
    raise ValueError(f"unknown OCR backend {backend!r}")
