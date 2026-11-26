"""Editor interface. Every manipulation method -- classical or generative -- implements it.

Contract that keeps labels trustworthy:
  * the editor receives the *source* image (uint8 RGB), the ROI and the target text;
  * it returns an image of identical shape in which pixels outside ``edit_mask``
    are bit-identical to the source (enforced by ``paste_masked``);
  * post-processing (JPEG, resampling) is *not* the editor's job -- it is applied
    afterwards, identically to authentic pages (see ``postprocess.py``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.data.schema import BBox, EditFamily


@dataclass
class EditResult:
    image: np.ndarray                 # HxWx3 uint8, same shape as the source
    edit_mask: np.ndarray             # HxW uint8 {0,255}: region the editor was allowed to touch
    params: dict[str, Any] = field(default_factory=dict)


class Editor(ABC):
    name: str = "editor"
    family: EditFamily = "traditional"
    version: str = "0"

    @abstractmethod
    def edit(self, image: np.ndarray, roi: BBox, source_text: str, target_text: str, seed: int) -> EditResult:
        ...

    def describe(self) -> dict[str, Any]:
        return {"editor": self.name, "family": self.family, "version": self.version}


def paste_masked(source: np.ndarray, generated: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Copy ``generated`` into ``source`` only where ``mask`` > 0. No feathering, by design:
    feathering would make the true changed region larger than the label."""
    assert source.shape == generated.shape, (source.shape, generated.shape)
    out = source.copy()
    m = mask > 0
    out[m] = generated[m]
    return out
