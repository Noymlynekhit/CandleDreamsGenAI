"""Crop-based training dataset over ``metadata.jsonl``.

Receipts are ~1000x1500+ and the edit is ~100x20 px, so training on whole
downscaled pages would make the target vanish. Instead each item is a random
``crop`` x ``crop`` window; for tampered pages, with probability ``p_roi`` the
window is placed so it contains the edit (otherwise ~99% of crops would be
all-negative and the model would learn "never fire").

Augmentation is deliberately mild and label-safe: flips are NOT used (mirrored
text is out of distribution), only small brightness/contrast jitter. Anything
that changes compression history is excluded here because it is part of the
*controlled* post-processing, not training noise.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.utils.io import derive_seed, read_jsonl


def load_banlist(path: str | Path | None) -> set[str]:
    """doc_ids that must never be trained or tuned on (scripts/aiforge_overlap.py: CORD receipts behind
    AIForge-Doc T2/T3 test images, proposal v5 slide 14). ``None`` -> empty set."""
    if not path:
        return set()
    import json

    return set(json.loads(Path(path).read_text())["doc_ids"])


def load_records(data_dir: Path, split: str | Sequence[str], editors: Sequence[str] | None = None,
                 include_authentic: bool = True, require_pair_complete: bool = True,
                 exclude_docs: set[str] | None = None) -> list[dict]:
    """Records of ``split``. Unknown editor names are an error, not an empty filter:
    a typo (or the AnyText -> glyph fallback without a config change) would otherwise
    silently train on nothing or select checkpoints without generative edits.
    ``exclude_docs`` drops every variant of the listed source receipts (leakage ban list)."""
    splits = {split} if isinstance(split, str) else set(split)
    rows = list(read_jsonl(Path(data_dir) / "metadata.jsonl"))
    if exclude_docs:
        rows = [r for r in rows if r["doc_id"] not in exclude_docs]
    if editors is not None:
        present = {r["editor"] for r in rows if r["label"] == "tampered" and r["split"] in splits}
        missing = set(editors) - present
        if missing:
            raise ValueError(f"editors {sorted(missing)} have no {sorted(splits)} pages in {data_dir}/metadata.jsonl "
                             f"(present: {sorted(present)}). Fix train_editors/dev_editors in the config.")
    out = []
    for r in rows:
        if r["split"] not in splits:
            continue
        if require_pair_complete and not r.get("pair_complete", True):
            continue
        if r["label"] == "authentic":
            if include_authentic:
                out.append(r)
        elif editors is None or r["editor"] in editors:
            out.append(r)
    return out


def sample_groups(records: list[dict], max_records: int, seed: int = 0) -> list[dict]:
    """Deterministic subset of WHOLE groups (all variants of a receipt stay together),
    drawn at random rather than by sort order."""
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(r["group_id"], []).append(r)
    order = sorted(groups, key=lambda g: derive_seed("devsub", g, base=seed))
    out: list[dict] = []
    for g in order:
        if len(out) + len(groups[g]) <= max_records or not out:
            out.extend(groups[g])   # skip groups that would overflow, keep filling with smaller ones
    return out


def load_pair(data_dir: Path, r: dict) -> tuple[np.ndarray, np.ndarray]:
    img = np.asarray(Image.open(Path(data_dir) / r["image_path"]).convert("RGB"))
    if r.get("mask_path"):
        mask = (np.asarray(Image.open(Path(data_dir) / r["mask_path"]).convert("L")) > 127).astype(np.float32)
    else:
        mask = np.zeros(img.shape[:2], np.float32)
    return img, mask


class CropDataset(Dataset):
    def __init__(self, data_dir: Path, records: list[dict], crop: int = 512, p_roi: float = 0.7,
                 crops_per_image: int = 4, seed: int = 0, augment: bool = True) -> None:
        self.data_dir, self.records, self.crop = Path(data_dir), records, crop
        self.p_roi, self.k, self.augment = p_roi, crops_per_image, augment
        self.seed, self.epoch = seed, 0
        self.rng = random.Random(seed)

    def set_epoch(self, epoch: int) -> None:
        """Call once per epoch. Each item gets its own RNG seeded by (seed, epoch, index):
        reproducible, different every epoch, and independent of DataLoader workers
        (a shared RNG would be copied into every worker and repeat the same crops)."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records) * self.k

    def _window(self, h: int, w: int, roi: list[int] | None) -> tuple[int, int]:
        c = self.crop
        if roi is not None and self.rng.random() < self.p_roi:
            x0, y0, x1, y1 = roi
            ys = (max(0, y1 - c), min(max(0, h - c), y0))
            xs = (max(0, x1 - c), min(max(0, w - c), x0))
            return self.rng.randint(min(ys), max(ys)), self.rng.randint(min(xs), max(xs))
        return self.rng.randint(0, max(0, h - c)), self.rng.randint(0, max(0, w - c))

    def __getitem__(self, i: int):
        self.rng = random.Random(derive_seed("crop", self.epoch, i, base=self.seed))
        r = self.records[i // self.k]
        img, mask = load_pair(self.data_dir, r)
        h, w = mask.shape
        c = self.crop
        if h < c or w < c:  # pad tiny pages
            img = np.pad(img, ((0, max(0, c - h)), (0, max(0, c - w)), (0, 0)), mode="edge")
            mask = np.pad(mask, ((0, max(0, c - h)), (0, max(0, c - w))))
            h, w = mask.shape
        y, x = self._window(h, w, r.get("roi_bbox"))
        im = img[y:y + c, x:x + c].astype(np.float32) / 255.0
        m = mask[y:y + c, x:x + c]
        if self.augment:
            a, b = self.rng.uniform(0.9, 1.1), self.rng.uniform(-0.05, 0.05)
            im = np.clip(im * a + b, 0, 1)
        return (torch.from_numpy(im).permute(2, 0, 1).float(),
                torch.from_numpy(m)[None].float(),
                int(r["label"] == "tampered"))
