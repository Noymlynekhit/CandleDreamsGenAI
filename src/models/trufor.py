"""Baseline B1: TruFor (Guillaro et al., CVPR 2023), pretrained, zero-shot.

The published forensic SOTA reference for H1. We use the authors' code and
weights unchanged (`third_party/TruFor`, not in git; licence: non-profit use):

    git clone --depth 1 https://github.com/grip-unina/TruFor.git third_party/TruFor
    # weights: https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip (MD5 7bee48f3476c75616c3c5721ab256ff8)
    # unzip weights/trufor.pth.tar into third_party/TruFor/TruFor_train_test/pretrained_models/
    uv pip install --python .venv\\Scripts\\python.exe timm yacs

Inference follows the official ``test.py`` exactly: full image, batch 1, RGB
scaled by 1/256, config ``trufor_ph3``; the localisation map is
softmax(logits)[1] at input resolution.

Two scores come out of one forward pass:
  * ``predict(img)`` returns the localisation map, so the page score is our
    usual ``page_score`` (top-500 mean) -- the SAME rule as ELA and SegFormer
    (the primary, pre-specified comparison);
  * ``last_det`` holds TruFor's own integrity score (sigmoid of its detection
    head). evaluate.py records it as ``native_score`` and reports its AUROC as a
    secondary number, so TruFor is not handicapped by our pooling rule.
No parameter of TruFor is fitted on our data; only the page/pixel thresholds
are, on dev, as for every other model.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TRUFOR_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "TruFor" / "TruFor_train_test"
DEFAULT_WEIGHTS = TRUFOR_ROOT / "pretrained_models" / "trufor.pth.tar"


def _load_trufor(weights: Path, device: str):
    import torch

    if not TRUFOR_ROOT.is_dir():
        raise FileNotFoundError(f"TruFor code not found at {TRUFOR_ROOT}; see src/models/trufor.py for setup")
    if not weights.is_file():
        raise FileNotFoundError(f"TruFor weights not found at {weights}; see src/models/trufor.py for setup")
    if str(TRUFOR_ROOT) not in sys.path:
        sys.path.insert(0, str(TRUFOR_ROOT))
    from lib.config import config  # noqa: E402  (TruFor's own yacs config)
    from lib.utils import get_model  # noqa: E402

    cfg = config.clone()
    cfg.defrost()
    cfg.merge_from_file(str(TRUFOR_ROOT / "lib" / "config" / "trufor_ph3.yaml"))
    cfg.merge_from_list(["TEST.MODEL_FILE", str(weights)])
    cfg.freeze()
    model = get_model(cfg)
    state = torch.load(weights, map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval()


class TruForBaseline:
    name = "trufor"

    def __init__(self, weights: str | Path | None = None, device: str = "cpu") -> None:
        self.device = device
        self.weights = Path(weights) if weights else DEFAULT_WEIGHTS
        self.model = _load_trufor(self.weights, device)
        self.last_det: float | None = None
        self.last_conf: np.ndarray | None = None

    def predict(self, img: np.ndarray) -> np.ndarray:
        import torch
        from torch.nn import functional as F

        rgb = torch.tensor(img.transpose(2, 0, 1), dtype=torch.float)[None] / 256.0  # as official TestDataset
        with torch.no_grad():
            pred, conf, det, _ = self.model(rgb.to(self.device))
        prob = F.softmax(pred[0], dim=0)[1].cpu().numpy().astype(np.float32)
        self.last_conf = torch.sigmoid(conf[0, 0]).cpu().numpy().astype(np.float32) if conf is not None else None
        self.last_det = float(torch.sigmoid(det).item()) if det is not None else None
        return prob

    __call__ = predict
