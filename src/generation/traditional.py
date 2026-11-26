"""Condition A: non-generative ("traditional") field edits.

These are the matched-budget control for the generative edits. Each one edits
the *same* field to the *same* target text as its generative counterpart, so
"edit method" is the only variable that differs between conditions A and B.

TextRerender  -- erase the glyphs (classical inpainting), re-typeset the target
                 text with a matched size / colour / slight blur. This is what a
                 fraudster does in an image editor.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.data.schema import BBox
from src.generation.base import Editor, EditResult, paste_masked
from src.utils.fonts import DEFAULT_TRADITIONAL, find_font
from src.utils.geometry import bbox_mask, pad_bbox

# logical names, resolved per OS by src.utils.fonts (literal paths also accepted)
DEFAULT_FONTS = DEFAULT_TRADITIONAL


def glyph_mask(patch: np.ndarray) -> np.ndarray:
    """Dark-on-light text mask via Otsu, dilated so anti-aliased edges are erased too."""
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)


def ink_colour(patch: np.ndarray, mask: np.ndarray) -> tuple[int, int, int]:
    px = patch[mask > 0]
    if len(px) == 0:
        return (20, 20, 20)
    # glyph cores, not the anti-aliased rim (the rim would make the ink grey)
    dark = px[px.sum(1) <= np.percentile(px.sum(1), 10)]
    return tuple(int(v) for v in np.median(dark if len(dark) else px, axis=0))


def fit_font(text: str, box_w: int, box_h: int, font_path: str) -> ImageFont.FreeTypeFont:
    """Largest font size whose rendered text fits the box (height dominates on receipts)."""
    lo, hi, best = 4, max(6, int(box_h * 1.6)), 4
    while lo <= hi:
        mid = (lo + hi) // 2
        f = ImageFont.truetype(font_path, mid)
        l, t, r, b = f.getbbox(text)
        if (r - l) <= box_w and (b - t) <= box_h:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return ImageFont.truetype(font_path, best)


class TextRerender(Editor):
    name, family, version = "text_rerender", "traditional", "1.0"

    def __init__(self, fonts: tuple[str, ...] = DEFAULT_FONTS, pad: int = 2) -> None:
        resolved = [find_font(f) for f in fonts]
        self.fonts = tuple(dict.fromkeys(p for p in resolved if p))
        if not self.fonts:
            raise FileNotFoundError(f"none of the fonts exist: {fonts}")
        self.pad = pad

    def edit(self, image: np.ndarray, roi: BBox, source_text: str, target_text: str, seed: int) -> EditResult:
        rng = random.Random(seed)
        h, w = image.shape[:2]
        x0, y0, x1, y1 = pad_bbox(roi, self.pad, w, h)
        patch = image[y0:y1, x0:x1].copy()

        # 1) erase glyphs with classical (non-learned) inpainting
        gm = glyph_mask(patch)
        method = rng.choice((cv2.INPAINT_TELEA, cv2.INPAINT_NS))
        clean = cv2.inpaint(patch, gm, inpaintRadius=3, flags=method)

        # 2) re-typeset the target text, size/colour matched to the original.
        # Glyph height comes from the ink rows of the ORIGINAL text, so the new
        # text is no taller/shorter than its neighbours.
        font_path = rng.choice(self.fonts)
        bw, bh = x1 - x0, y1 - y0
        ink_rows = np.where(gm.max(axis=1) > 0)[0]
        ink_h = int(ink_rows[-1] - ink_rows[0] + 1) if len(ink_rows) else bh - 2
        font = fit_font(target_text, bw - 2, min(bh - 2, ink_h + 1), font_path)
        layer = Image.fromarray(clean)
        draw = ImageDraw.Draw(layer)
        l, t, r, b = font.getbbox(target_text)
        # alignment mirrors the receipt layout (and plan_edit_bbox): amounts right-aligned, text left-aligned
        digits = sum(c.isdigit() for c in target_text)
        right = digits > 0 and digits >= 0.5 * len(target_text.replace(" ", ""))
        tx = bw - (r - l) - 1 - self.pad if right else 1 + self.pad
        tx = max(0, tx + rng.randint(-1, 1))
        ty = (bh - (b - t)) // 2 - t
        draw.text((tx - l, ty), target_text, font=font, fill=ink_colour(patch, gm))
        blur = rng.choice((0.0, 0.3, 0.6))
        if blur:
            layer = layer.filter(ImageFilter.GaussianBlur(blur))

        out_full = image.copy()
        out_full[y0:y1, x0:x1] = np.asarray(layer)
        mask = bbox_mask((x0, y0, x1, y1), w, h)
        return EditResult(paste_masked(image, out_full, mask), mask,
                          {"font": Path(font_path).name, "font_size": font.size, "inpaint": int(method), "blur": blur})
