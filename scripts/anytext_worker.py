"""AnyText worker: runs inside .venv-anytext and serves edit requests over stdin/stdout.

AnyText (Tuo et al., ICLR 2024) needs pinned old libraries (transformers 4.44, numpy<2,
diffusers 0.30) that conflict with the main env, so it lives in its own venv and the
main pipeline (src/generation/anytext.py) talks to this process with JSON lines:

  request : {"crop": png, "mask": png, "out": png, "prompt": str, "seed": int,
             "steps": int, "cfg": float}
  reply   : {"ok": bool, "code": int, "warning": str}

Mask convention (verified in the smoke test): uint8, 255 = region to write, 0 elsewhere.
Images are RGB. AnyText resizes to multiples of 64 (max 768); the output is saved at the
size AnyText returns and the caller resizes it back. Setup: see README "AnyText".
"""
from __future__ import annotations

import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "AnyText")


def main() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.chdir(ROOT)  # the repo resolves models_yaml/ etc. relative to cwd
    sys.path.insert(0, ROOT)
    import matplotlib
    import numpy as np
    from PIL import Image

    from ms_wrapper import AnyTextModel

    font = os.environ.get("ANYTEXT_FONT") or os.path.join(
        os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSansMono.ttf")
    model_dir = os.environ.get("ANYTEXT_MODEL_DIR") or glob.glob(os.path.expanduser(
        "~/.cache/modelscope/models/damo--cv_anytext_text_generation_editing/snapshots/v1.1.3"))[0]
    model = AnyTextModel(model_dir=model_dir, use_fp16=True, use_translator=False, font_path=font)
    out = sys.stdout
    sys.stdout = sys.stderr  # library prints must not corrupt the protocol stream
    print(json.dumps({"ready": True, "font": os.path.basename(font)}), file=out, flush=True)

    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        try:
            crop = np.asarray(Image.open(req["crop"]).convert("RGB"))
            mask = np.asarray(Image.open(req["mask"]).convert("L"))
            mask = np.where(mask > 127, 255, 0).astype(np.uint8)
            res, code, warn, _ = model(
                {"prompt": req["prompt"], "seed": int(req["seed"]), "draw_pos": mask, "ori_image": crop},
                mode="text-editing", image_count=1, ddim_steps=int(req.get("steps", 20)),
                cfg_scale=float(req.get("cfg", 9.0)), show_debug=False)
            if code is not None and code < 0:
                reply = {"ok": False, "code": int(code), "warning": str(warn)}
            else:
                Image.fromarray(res[0]).save(req["out"])
                reply = {"ok": True, "code": int(code or 0), "warning": str(warn or "")}
        except Exception as e:  # report, keep serving
            reply = {"ok": False, "code": -2, "warning": repr(e)}
        print(json.dumps(reply), file=out, flush=True)


if __name__ == "__main__":
    main()
