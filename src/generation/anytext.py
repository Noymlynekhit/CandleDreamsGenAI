"""Condition B (text-aware): AnyText scene-text editing (Tuo et al., ICLR 2024; Apache-2.0).

Plain SD/SDXL inpainting rarely renders the *requested* characters (pilot Phase 1:
2/19 OCR-readable). AnyText conditions on a rendered glyph of the target string plus
its position, so it can rewrite a field to a specific value -- the realistic fraud case.

AnyText pins old libraries, so it runs in its own venv (``.venv-anytext``) as a worker
process (``scripts/anytext_worker.py``) that this editor drives over JSON lines.
Conventions verified in the smoke test (Blackwell GPU, torch 2.11, fp16):
  * mask: uint8, 255 = region to write; image: RGB;
  * AnyText resizes the input to multiples of 64 (max side 768) and regenerates the
    WHOLE crop through its VAE, so we resize back and paste only the ROI pixels
    (hard composite -> the page outside the ROI stays bit-identical, label exact).
"""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.schema import BBox
from src.generation.base import Editor, EditResult, paste_masked
from src.utils.geometry import bbox_mask, context_window, pad_bbox

REPO = Path(__file__).resolve().parents[2]
MODEL_ID = "damo/cv_anytext_text_generation_editing"
PROMPT = 'a printed paper receipt with the text "{text}"'


def _default_python() -> str:
    sub = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return str(REPO / ".venv-anytext" / sub)


class AnyTextEditor(Editor):
    name, family = "anytext", "generative"

    def __init__(self, model_id: str = MODEL_ID, model_revision: str = "v1.1.3", font_path: str | None = None,
                 context: int = 512, pad: int = 2, steps: int = 20, cfg_scale: float = 9.0,
                 python_exe: str | None = None, worker: str | None = None, prompt: str = PROMPT,
                 **_ignored) -> None:
        self.version = f"{model_id}@{model_revision}"
        self.font_path, self.context, self.pad = font_path, context, pad
        self.steps, self.cfg_scale, self.prompt = steps, cfg_scale, prompt
        self.python_exe = python_exe or _default_python()
        self.worker = worker or str(REPO / "scripts" / "anytext_worker.py")
        self._proc: subprocess.Popen | None = None
        self._tmp = Path(tempfile.mkdtemp(prefix="anytext_"))

    # ------------------------------------------------------------------ worker
    def _start(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if not Path(self.python_exe).exists():
            raise FileNotFoundError(f"AnyText venv not found at {self.python_exe} (see README, AnyText setup)")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        if self.font_path:
            env["ANYTEXT_FONT"] = self.font_path
        log = open(self._tmp / "worker.log", "w", encoding="utf-8")
        self._proc = subprocess.Popen([self.python_exe, self.worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=log, text=True, encoding="utf-8", env=env, bufsize=1)
        atexit.register(self.close)
        for line in self._proc.stdout:  # wait for the model to load
            if line.strip().startswith("{") and json.loads(line).get("ready"):
                return self._proc
        raise RuntimeError(f"AnyText worker exited during start-up; see {self._tmp / 'worker.log'}")

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.stdin.close()
            self._proc.wait(timeout=30)

    def _call(self, req: dict) -> dict:
        proc = self._start()
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        for line in proc.stdout:
            if line.strip().startswith("{"):
                return json.loads(line)
        raise RuntimeError(f"AnyText worker died; see {self._tmp / 'worker.log'}")

    # ------------------------------------------------------------------ editing
    def edit(self, image: np.ndarray, roi: BBox, source_text: str, target_text: str, seed: int) -> EditResult:
        h, w = image.shape[:2]
        roi_p = pad_bbox(roi, self.pad, w, h)
        wx0, wy0, wx1, wy1 = context_window(roi_p, w, h, self.context)
        crop = image[wy0:wy1, wx0:wx1]
        cw, ch = wx1 - wx0, wy1 - wy0
        local_mask = bbox_mask((roi_p[0] - wx0, roi_p[1] - wy0, roi_p[2] - wx0, roi_p[3] - wy0), cw, ch)

        stem = f"s{seed}"
        paths = {k: str(self._tmp / f"{stem}_{k}.png") for k in ("crop", "mask", "out")}
        Image.fromarray(crop).save(paths["crop"])
        Image.fromarray(local_mask).save(paths["mask"])
        prompt = self.prompt.format(text=target_text.replace('"', "'"))
        rep = self._call({**paths, "prompt": prompt, "seed": int(seed), "steps": self.steps, "cfg": self.cfg_scale})
        if not rep.get("ok"):
            raise RuntimeError(f"AnyText failed (code {rep.get('code')}): {rep.get('warning')}")
        gen = np.asarray(Image.open(paths["out"]).convert("RGB").resize((cw, ch), Image.LANCZOS))
        for p in paths.values():
            Path(p).unlink(missing_ok=True)

        full = image.copy()
        full[wy0:wy1, wx0:wx1] = gen
        mask = bbox_mask(roi_p, w, h)
        return EditResult(paste_masked(image, full, mask), mask,
                          {"prompt": prompt, "window": [wx0, wy0, wx1, wy1], "steps": self.steps,
                           "cfg_scale": self.cfg_scale, "warning": rep.get("warning", "")})
