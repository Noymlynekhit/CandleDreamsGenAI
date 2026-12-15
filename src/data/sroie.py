"""SROIE loader (Huang et al., ICDAR 2019; HF copy jsdnrs/ICDAR2019-SROIE, CC BY 4.0) -> ``SourceDoc``.

Extra receipts for the final training set. Scanned Malaysian receipts with line-level
text boxes (task 1) and four key fields per receipt (task 3: company, date, address,
total), but no per-line classes. So categories are derived:
  * ``sroie.total``  -- a line whose text is the receipt's annotated total;
  * ``sroie.amount`` -- any other line that is a single price ("12.50", "RM 3.00", "-1.20");
  * ``sroie.other``  -- everything else (not editable).
Item names and quantities are not labelled in SROIE, so they are never edited here.

    python -m src.data.sroie       # downloads via `datasets` -> data/raw/sroie/{images,sources.jsonl}
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterator

from src.data.cord import normalised_size
from src.data.schema import FieldROI, SourceDoc
from src.utils.geometry import clip_bbox

HF_ID = "jsdnrs/ICDAR2019-SROIE"
PRICE = re.compile(r"^(RM|\$)?\s?-?\d{1,6}[.,]\d{2}$")


def _norm_amount(s: str) -> str:
    return re.sub(r"^(RM|\$)", "", s.replace(" ", "").upper())


def category(text: str, total: str | None) -> str:
    t = text.strip()
    if not t.isascii():
        return "sroie.other"
    if total and PRICE.match(t) and _norm_amount(t) == _norm_amount(total):
        return "sroie.total"
    return "sroie.amount" if PRICE.match(t) else "sroie.other"


def parse_row(words: list[str], bboxes: list[list[int]], total: str | None, doc_id: str,
              sx: float, sy: float, out_w: int, out_h: int) -> list[FieldROI]:
    import math

    fields = []
    for i, (text, b) in enumerate(zip(words, bboxes)):
        text = (text or "").strip()
        if not text:
            continue
        bbox = clip_bbox((math.floor(b[0] * sx), math.floor(b[1] * sy), math.ceil(b[2] * sx), math.ceil(b[3] * sy)),
                         out_w, out_h)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        fields.append(FieldROI(field_id=f"{doc_id}:{i}", category=category(text, total), text=text, bbox=bbox))
    return fields


def iter_sroie(out_dir: Path, target_width: int | None = 1000) -> Iterator[SourceDoc]:
    from datasets import load_dataset
    from PIL import Image

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        for i, row in enumerate(load_dataset(HF_ID, split=split)):
            img = row["image"].convert("RGB")
            w0, h0 = img.size
            if (w0, h0) != (row["image_size"]["width"], row["image_size"]["height"]):
                raise ValueError(f"{row['key']}: image {w0}x{h0} != image_size {row['image_size']}")
            nw, nh = normalised_size(w0, h0, target_width)
            if (nw, nh) != (w0, h0):
                img = img.resize((nw, nh), Image.LANCZOS if nw < w0 else Image.BICUBIC)
            doc_id = f"sroie:{split}:{i:04d}"
            rel = Path("images") / f"{split}_{i:04d}.png"
            img.save(out_dir / rel)
            yield SourceDoc(doc_id=doc_id, dataset="sroie", official_split=split, image_path=str(rel),
                            width=nw, height=nh,
                            fields=parse_row(row["words"], row["bboxes"], (row.get("entities") or {}).get("total"),
                                             doc_id, nw / w0, nh / h0, nw, nh))


def main() -> None:
    from dataclasses import asdict

    from src.utils.io import write_jsonl

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/raw/sroie"))
    ap.add_argument("--width", type=int, default=1000)
    args = ap.parse_args()
    n = write_jsonl(args.out / "sources.jsonl", (asdict(d) for d in iter_sroie(args.out, args.width or None)))
    print(f"wrote {n} source documents to {args.out / 'sources.jsonl'}")


if __name__ == "__main__":
    main()
