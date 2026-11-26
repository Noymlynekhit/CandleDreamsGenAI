"""CORD v2 loader (Park et al., 2019; CC BY 4.0) -> ``SourceDoc`` records.

CORD gives every text line a semantic category (``menu.nm``, ``menu.price``,
``total.total_price`` ...) and word-level quads, so we get field-level ROIs
*without* running OCR. That is what makes the "regenerate one field" edit
(lecturer feedback, 17 Nov) cheap and label-exact.

Usage:
    python -m src.data.cord --out data/raw/cord        # downloads from the HF Hub
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator

from src.data.schema import FieldROI, SourceDoc
from src.utils.geometry import clip_bbox, quad_to_bbox, union_bbox
from src.utils.io import write_jsonl

HF_ID = "naver-clova-ix/cord-v2"


def parse_ground_truth(gt: str | dict[str, Any], doc_id: str, img_w: int, img_h: int,
                       out_w: int | None = None, out_h: int | None = None) -> list[FieldROI]:
    """Turn one CORD ``ground_truth`` blob into field ROIs.

    Rescales quads if the shipped image size differs from ``meta.image_size``
    (guards against re-encoded mirrors). ``out_w/out_h`` give the size the page is
    resized to (width normalisation); boxes are returned in that frame. Words flagged
    in ``dontcare`` regions are still kept here -- ROI *selection* decides what is editable.
    """
    if isinstance(gt, str):
        gt = json.loads(gt)
    meta = gt.get("meta", {}).get("image_size", {})
    out_w, out_h = out_w or img_w, out_h or img_h
    sx = out_w / (meta.get("width") or img_w)
    sy = out_h / (meta.get("height") or img_h)
    img_w, img_h = out_w, out_h

    fields: list[FieldROI] = []
    for idx, line in enumerate(gt.get("valid_line", [])):
        words = [w for w in line.get("words", []) if w.get("text", "").strip()]
        if not words:
            continue
        # scale the raw float quad first, then floor/ceil once -> boxes never shrink
        boxes = [quad_to_bbox({k: v * (sx if k.startswith("x") else sy) for k, v in w["quad"].items()})
                 for w in words]
        bbox = clip_bbox(union_bbox(boxes), img_w, img_h)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        fields.append(FieldROI(
            field_id=f"{doc_id}:{idx}",
            category=line.get("category", "unknown"),
            text=" ".join(w["text"] for w in words),
            bbox=bbox,
        ))
    return fields


def normalised_size(w: int, h: int, target_width: int | None) -> tuple[int, int]:
    if not target_width:
        return w, h
    return target_width, max(1, round(h * target_width / w))


def iter_cord(out_dir: Path, splits: tuple[str, ...] = ("train", "validation", "test"),
              target_width: int | None = 1000) -> Iterator[SourceDoc]:
    """Download CORD and write lossless PNGs.

    ``target_width`` (proposal slide 5: pages are 1,000 px wide) resizes every page
    once, *before* any edit, so authentic and edited variants share the same
    resampling and glyph scale is comparable across receipts. ``None`` keeps native size.
    """
    from datasets import load_dataset  # heavy import kept local
    from PIL import Image

    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        ds = load_dataset(HF_ID, split=split)
        for i, row in enumerate(ds):
            doc_id = f"cord:{split}:{i:04d}"
            img = row["image"].convert("RGB")
            w0, h0 = img.size
            nw, nh = normalised_size(w0, h0, target_width)
            if (nw, nh) != (w0, h0):
                img = img.resize((nw, nh), Image.LANCZOS if nw < w0 else Image.BICUBIC)
            rel = Path("images") / f"{split}_{i:04d}.png"   # PNG: lossless, no extra JPEG generation
            img.save(out_dir / rel)
            yield SourceDoc(
                doc_id=doc_id, dataset="cord-v2", official_split=split,
                image_path=str(rel), width=nw, height=nh,
                fields=parse_ground_truth(row["ground_truth"], doc_id, w0, h0, nw, nh),
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/raw/cord"))
    ap.add_argument("--width", type=int, default=1000, help="normalised page width in px (0 = native size)")
    args = ap.parse_args()
    from dataclasses import asdict

    n = write_jsonl(args.out / "sources.jsonl", (asdict(d) for d in iter_cord(args.out, target_width=args.width or None)))
    print(f"wrote {n} source documents to {args.out / 'sources.jsonl'}")


if __name__ == "__main__":
    main()
