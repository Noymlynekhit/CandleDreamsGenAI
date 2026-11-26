"""Render a tiny fake CORD-like source set (no download) for tests, CI and dry runs.

    python scripts/make_toy_sources.py --out data/samples/toy --n 24

Writes images/ + sources.jsonl in the same schema as ``src.data.cord``. The
receipts are obviously synthetic; they exist to exercise the pipeline end to end
on a CPU, never as training data.
"""
from __future__ import annotations

import argparse
import random
import sys
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.schema import FieldROI, SourceDoc  # noqa: E402
from src.utils.fonts import find_font  # noqa: E402
from src.utils.io import write_jsonl  # noqa: E402

ITEMS = ["NASI GORENG", "ES TEH MANIS", "AYAM BAKAR", "KOPI SUSU", "MIE AYAM", "TEMPE", "JUS JERUK", "SATE"]
FONT = find_font("DejaVuSansMono")  # per-OS lookup, see src/utils/fonts.py


def render(doc_id: str, rng: random.Random, w: int = 480, h: int = 720) -> tuple[Image.Image, list[FieldROI]]:
    bg = tuple(rng.randint(230, 250) for _ in range(3))
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, rng.randint(16, 20))
    fields: list[FieldROI] = []
    y, idx, total = 40, 0, 0

    def put(text: str, x: int, cat: str) -> None:
        nonlocal idx
        l, t, r, b = d.textbbox((x, y), text, font=font)
        d.text((x, y), text, font=font, fill=(25, 25, 25))
        fields.append(FieldROI(f"{doc_id}:{idx}", cat, text, (l, t, r, b)))
        idx += 1

    for _ in range(rng.randint(3, 6)):
        price = rng.randint(5, 90) * 1000
        total += price
        put(rng.choice(ITEMS), 30, "menu.nm")
        put(f"{price:,}", 330, "menu.price")
        y += 36
    y += 20
    put("TOTAL", 30, "total.total_price_key")
    put(f"{total:,}", 330, "total.total_price")
    return im, fields


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/samples/toy"))
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    docs = []
    for i in range(args.n):
        split = "test" if i % 6 == 5 else "train"
        doc_id = f"toy:{split}:{i:04d}"
        im, fields = render(doc_id, rng)
        rel = f"images/{i:04d}.png"
        im.save(args.out / rel)
        docs.append(asdict(SourceDoc(doc_id, "toy", split, rel, im.width, im.height, fields)))
    write_jsonl(args.out / "sources.jsonl", docs)
    print(f"wrote {len(docs)} toy sources to {args.out}")


if __name__ == "__main__":
    main()
