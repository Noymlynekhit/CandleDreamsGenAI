"""Crop / resize / paste-back logic of the diffusion editors, with the model mocked out.

The real pipelines need a GPU and multi-GB weights; what can silently break labels
is the geometry around them, which is fully exercised here.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
from src.generation.diffusion import DiffusionInpaintEditor, GlyphGuidedInpaintEditor, _fit_res  # noqa: E402


class FakePipe:
    """Returns uniform noise at the requested size and records the call."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        w, h = kw["width"], kw["height"]
        assert kw["image"].size == (w, h) and kw["mask_image"].size == (w, h)
        assert w % 8 == 0 and h % 8 == 0
        rng = np.random.default_rng(0)
        return SimpleNamespace(images=[Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))])


def make_editor(cls=DiffusionInpaintEditor, **kw):
    ed = cls(backend="sd_inpaint", model_id="fake/model", device="cpu", **kw)
    inner = ed.diff if isinstance(ed, GlyphGuidedInpaintEditor) else ed
    inner._pipe = FakePipe()
    return ed, inner._pipe


@pytest.mark.parametrize("shape,roi", [((1300, 900, 3), (100, 600, 260, 625)),   # normal page
                                        ((1300, 900, 3), (5, 3, 120, 25)),       # top-left corner
                                        ((300, 400, 3), (50, 100, 150, 120))])   # page smaller than window
def test_outside_mask_untouched_and_mask_matches(shape, roi):
    img = np.full(shape, 240, np.uint8)
    ed, pipe = make_editor()
    res = ed.edit(img, roi, "OLD", "NEW", seed=1)
    assert res.image.shape == img.shape
    m = res.edit_mask > 0
    assert (res.image[~m] == img[~m]).all()
    ys, xs = np.where(m)
    pad = ed.pad
    assert xs.min() == max(0, roi[0] - pad) and ys.min() == max(0, roi[1] - pad)
    assert xs.max() + 1 == min(shape[1], roi[2] + pad) and ys.max() + 1 == min(shape[0], roi[3] + pad)
    assert '"NEW"' in pipe.calls[0]["prompt"]


def test_fit_res_multiple_of_8_and_long_side():
    for cw, ch in [(512, 512), (512, 300), (400, 300), (37, 512)]:
        w, h = _fit_res(cw, ch, 512)
        assert w % 8 == 0 and h % 8 == 0 and max(w, h) == 512


def test_glyph_guided_editor_composes_and_keeps_outside():
    img = np.full((800, 600, 3), 235, np.uint8)
    ed, pipe = make_editor(GlyphGuidedInpaintEditor, strength=0.5)
    res = ed.edit(img, (50, 200, 200, 222), "45,000", "48,000", seed=3)
    m = res.edit_mask > 0
    assert (res.image[~m] == img[~m]).all()
    assert pipe.calls[0]["strength"] == 0.5
    assert ed.family == "generative" and ed.name == "glyph_sd_inpaint"
