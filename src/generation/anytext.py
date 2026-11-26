"""Condition B (text-aware): AnyText scene-text editing (Tuo et al., ICLR 2024; Apache-2.0).

Plain SD/SDXL inpainting rarely renders the *requested* characters. AnyText
conditions on a rendered glyph image of the target string plus its position, so
it can rewrite a field to a specific value -- the realistic fraud case. Runs in
fp16 on GPUs with >8 GB (per the AnyText README), so a free T4 is enough.

The ModelScope pipeline API used below follows the AnyText README
(``pipe(input_data, mode='text-editing', **params)``). Treat the exact input
conventions (mask polarity of ``draw_pos``, output size) as **to be verified in
pilot Phase 1 (20 samples)** -- the adapter asserts on shape and resizes back.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from src.data.schema import BBox
from src.generation.base import Editor, EditResult, paste_masked
from src.utils.geometry import bbox_mask, context_window, pad_bbox

MODEL_ID = "damo/cv_anytext_text_generation_editing"


class AnyTextEditor(Editor):
    name, family = "anytext", "generative"

    def __init__(self, model_id: str = MODEL_ID, model_revision: str = "v1.1.3", font_path: str | None = None,
                 context: int = 512, pad: int = 2, steps: int = 20, strength: float = 1.0, cfg_scale: float = 9.0,
                 use_fp16: bool = True) -> None:
        self.model_id, self.model_revision, self.font_path = model_id, model_revision, font_path
        self.version = f"{model_id}@{model_revision}"
        self.context, self.pad, self.steps, self.strength, self.cfg_scale = context, pad, steps, strength, cfg_scale
        self.use_fp16 = use_fp16
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            from modelscope.pipelines import pipeline

            kw = {"model_revision": self.model_revision, "use_fp16": self.use_fp16}
            if self.font_path:
                kw["font_path"] = self.font_path
            self._pipe = pipeline("my-anytext-task", model=self.model_id, **kw)
        return self._pipe

    def edit(self, image: np.ndarray, roi: BBox, source_text: str, target_text: str, seed: int) -> EditResult:
        h, w = image.shape[:2]
        roi_p = pad_bbox(roi, self.pad, w, h)
        wx0, wy0, wx1, wy1 = context_window(roi_p, w, h, self.context)
        crop = image[wy0:wy1, wx0:wx1]
        cw, ch = wx1 - wx0, wy1 - wy0
        local_mask = bbox_mask((roi_p[0] - wx0, roi_p[1] - wy0, roi_p[2] - wx0, roi_p[3] - wy0), cw, ch)

        input_data = {
            "prompt": f'a printed paper receipt with the text "{target_text}"',
            "seed": int(seed),
            "draw_pos": local_mask,   # white = where the new text goes (verify in Phase 1)
            "ori_image": crop,
        }
        params = {"image_count": 1, "ddim_steps": self.steps, "strength": self.strength,
                  "cfg_scale": self.cfg_scale, "show_debug": False}
        results, rtn_code, rtn_warning, _ = self._load()(input_data, mode="text-editing", **params)
        if rtn_code is not None and rtn_code < 0:
            raise RuntimeError(f"AnyText failed: {rtn_warning}")
        gen = np.asarray(Image.fromarray(results[0]).convert("RGB").resize((cw, ch), Image.LANCZOS))

        full = image.copy()
        full[wy0:wy1, wx0:wx1] = gen
        mask = bbox_mask(roi_p, w, h)
        return EditResult(paste_masked(image, full, mask), mask,
                          {"window": [wx0, wy0, wx1, wy1], "steps": self.steps, "cfg_scale": self.cfg_scale,
                           "warning": rtn_warning or ""})
