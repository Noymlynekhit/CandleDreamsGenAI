from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from src.generation.base import paste_masked
from src.generation.postprocess import apply_postprocess, sample_postprocess
from src.generation.qc import cer, run_qc
from src.utils.fonts import find_font
from src.utils.geometry import bbox_mask

FONT = find_font("DejaVuSansMono")  # per-OS lookup, see src/utils/fonts.py
requires_font = pytest.mark.skipif(not FONT, reason="DejaVuSansMono not installed")


def _receipt_with_text(text="45,000", xy=(20, 100)):
    """White 200x400 RGB page with black text; returns (image, tight ROI bbox)."""
    img = Image.new("RGB", (200, 400), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, 20)
    draw.text(xy, text, font=font, fill=(0, 0, 0))
    x0, y0, x1, y1 = draw.textbbox(xy, text, font=font)
    return np.asarray(img).copy(), (int(x0), int(y0), int(x1), int(y1))


# --------------------------------------------------------------------------- TextRerender
@requires_font
def test_text_rerender_preserves_shape_and_outside_pixels_exactly():
    from src.generation.traditional import TextRerender

    src, roi = _receipt_with_text("45,000")
    res = TextRerender(fonts=(FONT,)).edit(src, roi, "45,000", "48,000", seed=1)

    assert res.image.shape == src.shape
    assert res.image.dtype == np.uint8
    outside = res.edit_mask == 0
    assert np.array_equal(res.image[outside], src[outside])


@requires_font
def test_text_rerender_then_run_qc_reports_no_outside_change_and_passes():
    from src.generation.traditional import TextRerender

    src, roi = _receipt_with_text("45,000")
    res = TextRerender(fonts=(FONT,)).edit(src, roi, "45,000", "48,000", seed=1)
    qc, _ = run_qc(src, res.image, res.edit_mask, roi, target_text="48,000")

    assert qc["outside_changed_px"] == 0
    assert qc["pass"] is True
    assert qc["reasons"] == []
    assert qc["roi_changed_frac"] >= 0.05


@requires_font
def test_text_rerender_is_deterministic_for_fixed_seed():
    from src.generation.traditional import TextRerender

    src, roi = _receipt_with_text("45,000")
    ed = TextRerender(fonts=(FONT,))
    a = ed.edit(src, roi, "45,000", "48,000", seed=5).image
    b = ed.edit(src, roi, "45,000", "48,000", seed=5).image
    assert np.array_equal(a, b)


# --------------------------------------------------------------------------- paste_masked
def test_paste_masked_leaves_outside_pixels_identical():
    rng = np.random.default_rng(0)
    src = rng.integers(0, 256, (50, 60, 3), dtype=np.uint8)
    gen = rng.integers(0, 256, (50, 60, 3), dtype=np.uint8)
    mask = bbox_mask((10, 10, 30, 20), 60, 50)

    out = paste_masked(src, gen, mask)
    outside = mask == 0
    assert np.array_equal(out[outside], src[outside])
    assert np.array_equal(out[~outside], gen[~outside])


# --------------------------------------------------------------------------- run_qc
def test_run_qc_flags_edit_too_weak_when_edit_is_identity():
    src, roi = _receipt_with_text("45,000")
    mask = bbox_mask(roi, src.shape[1], src.shape[0])
    qc, _ = run_qc(src, src.copy(), mask, roi)

    assert "edit_too_weak" in qc["reasons"]
    assert qc["pass"] is False
    assert qc["outside_changed_px"] == 0


def test_run_qc_flags_change_outside_mask():
    src, roi = _receipt_with_text("45,000")
    mask = bbox_mask(roi, src.shape[1], src.shape[0])
    edited = src.copy()
    edited[300:320, 150:190] = 0          # far from the ROI and outside the mask
    qc, _ = run_qc(src, edited, mask, roi)

    assert qc["outside_changed_px"] > 0
    assert "changed_outside_mask" in qc["reasons"]
    assert qc["pass"] is False


# --------------------------------------------------------------------------- cer
def test_cer_exact_match_is_zero():
    assert cer("abc", "abc") == 0


def test_cer_one_substitution_out_of_three():
    assert cer("abc", "abd") == pytest.approx(1 / 3)


def test_cer_ignores_whitespace():
    assert cer("45 000", "45000") == 0


# --------------------------------------------------------------------------- postprocess
def _noise_img(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (120, 160, 3), dtype=np.uint8)


def test_apply_postprocess_keeps_shape_and_dtype():
    img = _noise_img()
    for p in (
        {"jpeg_quality": 80, "rescale": 0.75, "gauss_sigma": 2.0},
        {"jpeg_quality": None, "rescale": 0.9, "gauss_sigma": 0.0},
        {"jpeg_quality": 70, "rescale": 1.0, "gauss_sigma": 1.0},
    ):
        out = apply_postprocess(img, p, seed=3)
        assert out.shape == img.shape
        assert out.dtype == np.uint8


def test_apply_postprocess_same_seed_and_params_is_identical():
    img = _noise_img()
    p = {"jpeg_quality": 75, "rescale": 0.75, "gauss_sigma": 2.0}
    a = apply_postprocess(img, p, seed=42)
    b = apply_postprocess(img, dict(p), seed=42)
    assert np.array_equal(a, b)


def test_sample_postprocess_is_deterministic_for_fixed_rng_seed():
    import random

    a = sample_postprocess(random.Random(9))
    b = sample_postprocess(random.Random(9))
    assert a == b
