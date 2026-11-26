"""Condition B: generative field edits with open diffusion inpainting models.

Lecturer feedback (17 Nov): do not build company-specific templates; take real
receipts and *regenerate a local region* (~100x100 px, e.g. a name or amount)
with a generative model. That is exactly this module.

Mechanics (identical for every backend, so backends are comparable):
  1. take a square context window around the ROI at native resolution
     (``context`` px, default 512) -- the model sees real surrounding paper,
     fonts and lighting;
  2. resize the window to the model's working resolution, inpaint the ROI mask
     with a prompt that names the target text;
  3. resize back and paste **only the masked pixels** into the original page.
     Outside the mask the page is bit-identical to the source, so the label is
     exact by construction (VAE round-trip changes elsewhere are discarded).

Backends (``backend`` key in the config):
  sd_inpaint   -- Stable Diffusion 1.5/2 inpainting; ~4-5 GB fp16, fastest pilot.
  sdxl_inpaint -- diffusers/stable-diffusion-xl-1.0-inpainting-0.1; ~8-10 GB fp16, T4 OK.
  flux_fill    -- FLUX.1-Fill-dev (non-commercial licence, academic use OK);
                  needs 4-bit (bitsandbytes NF4) on a 16 GB T4. Planned as a
                  HELD-OUT generator for the unseen-generator test, not for training.
Model ids are config values; the code never hard-codes one.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from src.data.schema import BBox
from src.generation.base import Editor, EditResult, paste_masked
from src.utils.geometry import bbox_mask, context_window, pad_bbox

PROMPT = ('a photo of a printed paper receipt, the text "{text}" printed in black thermal-printer font, '
          "same font and size as the surrounding text, plain receipt paper background, sharp, realistic")
NEGATIVE = "handwriting, colorful, logo, illustration, blurry, distorted letters, watermark"

# one loaded pipeline per (backend, model_id, dtype, 4bit, device); pipelines are stateless across calls
_PIPE_CACHE: dict[tuple, Any] = {}


def _model_res(backend: str) -> int:
    return 512 if backend == "sd_inpaint" else 1024


def _fit_res(cw: int, ch: int, res: int) -> tuple[int, int]:
    """Scale so the long side == res, both sides multiples of 8 (UNet/VAE constraint)."""
    s = res / max(cw, ch)
    return max(8, int(round(cw * s / 8)) * 8), max(8, int(round(ch * s / 8)) * 8)


class DiffusionInpaintEditor(Editor):
    family = "generative"

    def __init__(self, backend: str, model_id: str, context: int = 512, pad: int = 2,
                 steps: int = 30, guidance: float = 7.5, strength: float = 0.99,
                 device: str = "cuda", dtype: str = "float16", quantize_4bit: bool = False,
                 prompt: str = PROMPT, negative_prompt: str = NEGATIVE, name: str | None = None) -> None:
        self.backend, self.model_id = backend, model_id
        # ``name`` becomes part of sample_id and is what train configs filter on; set it
        # explicitly when two editors share a backend (e.g. a held-out FLUX variant).
        self.name, self.version = name or backend, model_id
        self.context, self.pad = context, pad
        self.steps, self.guidance, self.strength = steps, guidance, strength
        self.device, self.dtype, self.quantize_4bit = device, dtype, quantize_4bit
        self.prompt, self.negative_prompt = prompt, negative_prompt
        self._pipe = None  # lazy: importing diffusers / loading weights is the slow part

    # ------------------------------------------------------------------ loading
    def _load(self):
        if self._pipe is not None:
            return self._pipe
        key = (self.backend, self.model_id, self.dtype, self.quantize_4bit, self.device)
        if key in _PIPE_CACHE:  # editors sharing one model (e.g. sdxl_inpaint + glyph_sdxl_inpaint) share VRAM
            self._pipe = _PIPE_CACHE[key]
            return self._pipe
        import torch

        dtype = getattr(torch, self.dtype)
        if self.backend == "flux_fill":
            from diffusers import FluxFillPipeline

            kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
            if self.quantize_4bit:
                from diffusers import BitsAndBytesConfig, FluxTransformer2DModel

                q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.bfloat16)
                kwargs["transformer"] = FluxTransformer2DModel.from_pretrained(
                    self.model_id, subfolder="transformer", quantization_config=q, torch_dtype=torch.bfloat16)
            pipe = FluxFillPipeline.from_pretrained(self.model_id, **kwargs)
            pipe.enable_model_cpu_offload()  # T4: keeps peak VRAM < 16 GB
        else:
            from diffusers import AutoPipelineForInpainting

            pipe = AutoPipelineForInpainting.from_pretrained(self.model_id, torch_dtype=dtype,
                                                             variant="fp16" if self.dtype == "float16" else None)
            pipe = pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        self._pipe = _PIPE_CACHE[key] = pipe
        return pipe

    # ------------------------------------------------------------------ editing
    def edit(self, image: np.ndarray, roi: BBox, source_text: str, target_text: str, seed: int) -> EditResult:
        import torch

        h, w = image.shape[:2]
        roi_p = pad_bbox(roi, self.pad, w, h)
        wx0, wy0, wx1, wy1 = context_window(roi_p, w, h, self.context)
        crop = image[wy0:wy1, wx0:wx1]
        cw, ch = wx1 - wx0, wy1 - wy0
        local = (roi_p[0] - wx0, roi_p[1] - wy0, roi_p[2] - wx0, roi_p[3] - wy0)
        local_mask = bbox_mask(local, cw, ch)

        rw, rh = _fit_res(cw, ch, _model_res(self.backend))
        img_in = Image.fromarray(crop).resize((rw, rh), Image.LANCZOS)
        # NEAREST keeps the mask binary; any partially covered pixel is inside the label anyway
        mask_in = Image.fromarray(local_mask).resize((rw, rh), Image.NEAREST)

        pipe = self._load()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        prompt = self.prompt.format(text=target_text)
        if self.backend == "flux_fill":
            out = pipe(prompt=prompt, image=img_in, mask_image=mask_in, height=rh, width=rw,
                       num_inference_steps=self.steps, guidance_scale=30.0, generator=gen).images[0]
        else:
            out = pipe(prompt=prompt, negative_prompt=self.negative_prompt, image=img_in, mask_image=mask_in,
                       height=rh, width=rw, num_inference_steps=self.steps, guidance_scale=self.guidance,
                       strength=self.strength, generator=gen).images[0]

        gen_crop = np.asarray(out.convert("RGB").resize((cw, ch), Image.LANCZOS))
        full = image.copy()
        full[wy0:wy1, wx0:wx1] = gen_crop
        mask = bbox_mask(roi_p, w, h)
        return EditResult(paste_masked(image, full, mask), mask,
                          {"prompt": prompt, "window": [wx0, wy0, wx1, wy1], "model_res": [rw, rh],
                           "steps": self.steps, "guidance": self.guidance, "strength": self.strength})


class GlyphGuidedInpaintEditor(Editor):
    """Fallback text-aware generative editor (if AnyText cannot be installed).

    Step 1 typesets the target text classically (TextRerender) so the characters
    are correct; step 2 lets the diffusion model *regenerate* that region at partial
    strength (default 0.55), which re-synthesises texture, ink and paper while
    keeping the glyph layout. The pixels inside the ROI are generator output,
    so this belongs to the generative family -- but it is a different generator
    from pure inpainting and is reported under its own editor name.
    """

    family = "generative"

    def __init__(self, strength: float = 0.55, **diffusion_kw) -> None:
        from src.generation.traditional import TextRerender

        self.glyph = TextRerender()
        self.diff = DiffusionInpaintEditor(strength=strength, **diffusion_kw)
        self.name = f"glyph_{self.diff.backend}"
        self.version = f"{self.diff.version}@s{strength}"

    def edit(self, image: np.ndarray, roi: BBox, source_text: str, target_text: str, seed: int) -> EditResult:
        typed = self.glyph.edit(image, roi, source_text, target_text, seed)
        regen = self.diff.edit(typed.image, roi, source_text, target_text, seed)
        mask = np.maximum(typed.edit_mask, regen.edit_mask)
        return EditResult(paste_masked(image, regen.image, mask), mask,
                          {"glyph": typed.params, **regen.params})
