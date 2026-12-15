"""WildReceipt loader (Sun et al., 2021; Apache 2.0) -> ``SourceDoc`` records.

Extra receipts for the final training set (the AIForge-Doc ban cut CORD train to 372).
Source: the official OpenMMLab archive, unpacked to ``data/raw/wildreceipt_dl/wildreceipt``:

    curl -L -o data/raw/wildreceipt_dl/wildreceipt.tar https://download.openmmlab.com/mmocr/data/wildreceipt.tar
    tar -xf data/raw/wildreceipt_dl/wildreceipt.tar -C data/raw/wildreceipt_dl
    python -m src.data.wildreceipt                      # -> data/raw/wildreceipt/{images,sources.jsonl}

Each annotation is one text line with a quad and one of 25 KIE classes, so fields
come without OCR, as for CORD. Two quirks decide what is editable (src/data/roi.py):
  * transcriptions have their spaces stripped ("THANKYOUFORSHOPPINGWITHUS!"), so a
    re-rendered item name would lose its spaces -> item names are NOT editable;
  * some currency symbols are mojibake ("\\ufffd") -> non-ASCII fields are not editable.
Editable: prices, subtotal, tax, tips, total and ASCII quantities.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

from src.data.cord import normalised_size
from src.data.schema import FieldROI, SourceDoc
from src.utils.geometry import clip_bbox

CLASSES = ["Ignore", "Store_name_value", "Store_name_key", "Store_addr_value", "Store_addr_key", "Tel_value",
           "Tel_key", "Date_value", "Date_key", "Time_value", "Time_key", "Prod_item_value", "Prod_item_key",
           "Prod_quantity_value", "Prod_quantity_key", "Prod_price_value", "Prod_price_key", "Subtotal_value",
           "Subtotal_key", "Tax_value", "Tax_key", "Tips_value", "Tips_key", "Total_value", "Total_key", "Others"]


SKIPPED: list[str] = []  # images whose size matches the annotation in neither raw nor EXIF orientation


def category(label: int, text: str) -> str:
    """``wildreceipt.<class>``; non-ASCII text gets a ``.nonascii`` suffix so it is never edited."""
    name = f"wildreceipt.{CLASSES[label]}"
    return name if text.isascii() else name + ".nonascii"


def parse_annotations(ann: list[dict], doc_id: str, sx: float, sy: float, out_w: int, out_h: int) -> list[FieldROI]:
    """Quads (x1..y4, any order) -> axis-aligned boxes in the resized frame. Floors/ceils once, never shrinks."""
    import math

    fields = []
    for i, a in enumerate(ann):
        text = (a.get("text") or "").strip()
        if not text:
            continue
        xs, ys = a["box"][0::2], a["box"][1::2]
        bbox = clip_bbox((math.floor(min(xs) * sx), math.floor(min(ys) * sy),
                          math.ceil(max(xs) * sx), math.ceil(max(ys) * sy)), out_w, out_h)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        fields.append(FieldROI(field_id=f"{doc_id}:{i}", category=category(int(a["label"]), text), text=text, bbox=bbox))
    return fields


def iter_wildreceipt(src: Path, out_dir: Path, target_width: int | None = 1000) -> Iterator[SourceDoc]:
    from PIL import Image

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        for i, line in enumerate((src / f"{split}.txt").read_text(encoding="utf-8").splitlines()):
            row = json.loads(line)
            img = Image.open(src / row["file_name"])
            if img.size != (row["width"], row["height"]):  # a few photos: annotated after EXIF rotation
                from PIL import ImageOps

                img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            w0, h0 = img.size
            if (w0, h0) != (row["width"], row["height"]):
                SKIPPED.append(row["file_name"])
                continue
            nw, nh = normalised_size(w0, h0, target_width)
            if (nw, nh) != (w0, h0):
                img = img.resize((nw, nh), Image.LANCZOS if nw < w0 else Image.BICUBIC)
            doc_id = f"wildreceipt:{split}:{i:04d}"
            rel = Path("images") / f"{split}_{i:04d}.png"
            img.save(out_dir / rel)
            yield SourceDoc(doc_id=doc_id, dataset="wildreceipt", official_split=split, image_path=str(rel),
                            width=nw, height=nh,
                            fields=parse_annotations(row["annotations"], doc_id, nw / w0, nh / h0, nw, nh))


def main() -> None:
    from dataclasses import asdict

    from src.utils.io import write_jsonl

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("data/raw/wildreceipt_dl/wildreceipt"))
    ap.add_argument("--out", type=Path, default=Path("data/raw/wildreceipt"))
    ap.add_argument("--width", type=int, default=1000)
    args = ap.parse_args()
    n = write_jsonl(args.out / "sources.jsonl",
                    (asdict(d) for d in iter_wildreceipt(args.src, args.out, args.width or None)))
    print(f"wrote {n} source documents to {args.out / 'sources.jsonl'}; skipped {len(SKIPPED)} "
          f"(size mismatch): {SKIPPED[:5]}")


if __name__ == "__main__":
    main()
