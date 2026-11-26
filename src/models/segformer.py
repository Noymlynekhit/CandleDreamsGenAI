"""SegFormer tampering localiser (primary trained model, proposal v5 slides 11-12).

Encoder: MiT-B2 (ImageNet-pretrained, ``nvidia/mit-b2``), lightweight all-MLP
decoder, one output channel = tamper logit. SegFormer predicts at 1/4 input
resolution; logits are bilinearly upsampled to the input size before the loss,
so thin text-field masks are not lost.

Inference on full receipts uses overlapping sliding windows (receipts are tall
and the edited field is small -- downscaling the whole page would erase it).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class SegFormerTamper(nn.Module):
    def __init__(self, backbone: str = "nvidia/mit-b2", pretrained: bool = True, load_weights: bool = True) -> None:
        """``pretrained=False`` builds a tiny random model (tests / CPU smoke runs).
        ``load_weights=False`` builds the real architecture without downloading
        ImageNet weights -- used when a fine-tuned checkpoint is loaded next."""
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if pretrained and load_weights:
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                backbone, num_labels=1, ignore_mismatched_sizes=True)
        elif pretrained:
            self.net = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(backbone, num_labels=1))
        else:  # used by unit tests / offline smoke runs
            cfg = SegformerConfig(num_labels=1, depths=[1, 1, 1, 1], hidden_sizes=[16, 32, 64, 128],
                                  decoder_hidden_size=64, num_attention_heads=[1, 1, 2, 4])
            self.net = SegformerForSemanticSegmentation(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: Bx3xHxW float in [0,1] -> Bx1xHxW logits."""
        x = (x - IMAGENET_MEAN.to(x)) / IMAGENET_STD.to(x)
        logits = self.net(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, pos_weight: float = 10.0,
                  dice_weight: float = 1.0, eps: float = 1.0) -> torch.Tensor:
    """BCE (pos-weighted: edits cover <1% of pixels) + soft Dice computed on tampered images only.

    Dice on an all-negative crop is undefined/unstable, so it is masked out there;
    BCE alone teaches "no tamper" on authentic crops.
    """
    bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=torch.tensor(pos_weight, device=logits.device))
    has_pos = target.flatten(1).amax(1) > 0
    if not has_pos.any():
        return bce
    p = torch.sigmoid(logits[has_pos]).flatten(1)
    t = target[has_pos].flatten(1)
    dice = 1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)
    return bce + dice_weight * dice.mean()


@torch.no_grad()
def sliding_window_predict(model: nn.Module, img: np.ndarray, tile: int = 512, stride: int = 384,
                           device: str = "cuda", batch: int = 8) -> np.ndarray:
    """HxWx3 uint8 page -> HxW float32 tamper probability (overlaps averaged)."""
    model.eval()
    h, w = img.shape[:2]
    ph, pw = max(h, tile), max(w, tile)
    pad = np.pad(img, ((0, ph - h), (0, pw - w), (0, 0)), mode="reflect" if h > 1 and w > 1 else "edge")
    ys = list(range(0, ph - tile + 1, stride)) or [0]
    xs = list(range(0, pw - tile + 1, stride)) or [0]
    if ys[-1] != ph - tile:
        ys.append(ph - tile)
    if xs[-1] != pw - tile:
        xs.append(pw - tile)
    coords = [(y, x) for y in ys for x in xs]
    acc = np.zeros((ph, pw), np.float32)
    cnt = np.zeros((ph, pw), np.float32)
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        x = torch.from_numpy(np.stack([pad[y:y + tile, x_:x_ + tile] for y, x_ in chunk])).permute(0, 3, 1, 2)
        x = x.float().div(255).to(device)
        with torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
            prob = torch.sigmoid(model(x)).float().squeeze(1).cpu().numpy()
        for (y, x_), p in zip(chunk, prob):
            acc[y:y + tile, x_:x_ + tile] += p
            cnt[y:y + tile, x_:x_ + tile] += 1
    return (acc / np.maximum(cnt, 1))[:h, :w]
