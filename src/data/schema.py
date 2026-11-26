"""Typed records shared by every stage of the pipeline.

Design rule: every generated sample must be traceable to (source document,
field, editor, editor config, seed). Nothing downstream may rely on file names
to recover that information -- it lives in these records and is serialised to
``metadata.jsonl`` next to the images.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

BBox = tuple[int, int, int, int]  # (x0, y0, x1, y1), pixel coords, x1/y1 exclusive

Label = Literal["authentic", "tampered"]
EditFamily = Literal["none", "traditional", "generative"]


@dataclass(frozen=True)
class FieldROI:
    """One semantically labelled text field on a source receipt."""

    field_id: str          # stable: f"{doc_id}:{line_idx}"
    category: str          # CORD category, e.g. "menu.nm", "total.total_price"
    text: str              # ground-truth transcription of the field
    bbox: BBox             # tight box around all words of the field

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def is_numeric(self) -> bool:
        digits = sum(c.isdigit() for c in self.text)
        return digits > 0 and digits >= 0.5 * len(self.text.replace(" ", ""))


@dataclass
class SourceDoc:
    """An authentic receipt image with its field annotations."""

    doc_id: str                    # globally unique, e.g. "cord:train:0042"
    dataset: str                   # "cord-v2", "wildreceipt", ...
    official_split: str            # split as published by the dataset authors
    image_path: str                # relative to the data root
    width: int
    height: int
    fields: list[FieldROI] = field(default_factory=list)
    phash: str | None = None       # filled by the registry
    group_id: str | None = None    # near-duplicate cluster id, filled by the registry


@dataclass
class EditRecord:
    """One row of ``metadata.jsonl`` -- a single training/evaluation sample."""

    sample_id: str
    doc_id: str
    group_id: str
    split: str                     # train / dev / test_* -- assigned by the registry
    label: Label
    edit_family: EditFamily
    editor: str                    # e.g. "text_rerender", "sdxl_inpaint", "anytext"
    editor_version: str            # model id / code version
    field_id: str | None
    field_category: str | None
    original_text: str | None
    target_text: str | None
    roi_bbox: BBox | None          # the region we asked the editor to change
    image_path: str
    mask_path: str | None          # semantic mask (primary target, = roi_bbox)
    diff_mask_path: str | None     # actually-changed pixels (QC only)
    postprocess: dict[str, Any] = field(default_factory=dict)
    qc: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
