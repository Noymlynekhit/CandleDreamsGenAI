"""Convert an AIForge-Doc test set (T2 = v1, T3 = v2) into our metadata.jsonl schema for evaluate.py.

SEALED DATA: run this on the real T2/T3 only after the written freeze (docs/freeze.md) is agreed
by both team members. Its tests use synthetic fixtures; nothing here scores a model.

What it does
  * keeps receipts only (--sources, default cord/wildreceipt/sroie; XFUND forms are out of scope);
  * resizes every page to --width px wide (our pages are 1,000 px wide), masks with nearest-neighbour;
  * edited pages: the AIForge mask is the label; editor = AIForge's generator (assigned_tool);
  * authentic pages: TestingSet/authentic/<source>_*.png of each --authentic-dir (T3 ships none, so the
    freeze names which set's authentic pages it uses);
  * group_id = our source receipt's group (from the ban lists' pHash matches), so the bootstrap keeps
    all images of one source receipt together; ``t1_overlap`` marks images whose source receipt is
    also a T1 (test_id) receipt, for the pre-declared non-overlap subset.

    python scripts/convert_aiforge.py --aiforge data/raw/aiforge_v1 --split test_t2 \
        --authentic-dir data/raw/aiforge_v1 --out data/processed/t2_aiforge_v1
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.roi import EDITABLE_CATEGORIES, size_bin  # noqa: E402
from src.utils.io import read_jsonl, write_jsonl  # noqa: E402

BANLISTS = ["data/processed/aiforge_banlist.json", "data/processed/aiforge_banlist_wildreceipt.json",
            "data/processed/aiforge_banlist_sroie.json"]


def load_matches(banlists: list[Path]) -> dict[tuple[str, str], dict]:
    """(aiforge version dir name, image ref) -> {doc_id, group_id, split} of our matched source receipt."""
    out = {}
    for p in banlists:
        if not Path(p).exists():
            continue
        rep = json.loads(Path(p).read_text())
        for m in rep.get("matches", []):
            out[(m["aiforge"], m["image"])] = {k: m[k] for k in ("doc_id", "group_id", "split")}
        for a in rep.get("ambiguous", []):  # several equally close sources: nearest one; T1 overlap if any is T1
            out[(a["aiforge"], a["image"])] = {
                "doc_id": a["doc_id"], "group_id": a["group_id"],
                "split": "test_id" if any(c["split"] == "test_id" for c in a["candidates"]) else a["split"]}
    return out


def resize(im: Image.Image, width: int, nearest: bool = False) -> Image.Image:
    w, h = im.size
    if w == width:
        return im
    nh = max(1, round(h * width / w))
    return im.resize((width, nh), Image.NEAREST if nearest else (Image.LANCZOS if width < w else Image.BICUBIC))


def role_of(field_name: str | None) -> str:
    if not field_name:
        return "other"
    for prefix in ("", "wildreceipt.", "sroie."):
        if prefix + field_name in EDITABLE_CATEGORIES:
            return EDITABLE_CATEGORIES[prefix + field_name]
    return "other"


def _save(out: Path, rel: Path, im: Image.Image) -> None:
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    im.save(out / rel)


def convert(aiforge: Path, split: str, out: Path, authentic_dirs: list[Path], sources: list[str], width: int,
            matches: dict) -> dict:
    tag = aiforge.name
    base = {"postprocess": {}, "params": {}, "seed": 0, "pair_complete": True, "diff_mask_path": None}
    rows = []
    for m in read_jsonl(aiforge / "metadata.jsonl"):
        if m.get("split") != "testing" or m.get("source_dataset") not in sources:
            continue
        raw = Image.open(aiforge / m["image"]).convert("RGB")
        img = resize(raw, width)
        mask = resize(Image.open(aiforge / m["mask"]).convert("L"), width, nearest=True)
        sx = img.size[0] / raw.size[0]
        sid = f"{tag}_{m['new_id']}"
        ip, mp = Path("images") / split / f"{sid}.png", Path("masks") / split / f"{sid}.png"
        _save(out, ip, img)
        _save(out, mp, mask)
        src = matches.get((tag, m["image"]), {})
        x0, y0, x1, y1 = [round(v * sx) for v in m["bbox_xyxy"]]
        rows.append({**base, "sample_id": sid, "doc_id": src.get("doc_id", f"{tag}:{m['new_id']}"),
                     "group_id": src.get("group_id", f"af-{tag}-{m['new_id']}"), "split": split,
                     "label": "tampered", "edit_family": "generative", "editor": m.get("assigned_tool", "unknown"),
                     "editor_version": tag, "field_id": m.get("spec_id"), "field_category": m.get("field_name"),
                     "original_text": m.get("original_value"), "target_text": m.get("forged_value"),
                     "roi_bbox": [x0, y0, x1, y1], "image_path": ip.as_posix(), "mask_path": mp.as_posix(),
                     "qc": {"role": role_of(m.get("field_name")),
                            "size_bin": size_bin(max(0, x1 - x0) * max(0, y1 - y0)),
                            "source_dataset": m["source_dataset"]},
                     "t1_overlap": src.get("split") == "test_id", "source_matched": bool(src)})
    for adir in authentic_dirs:
        for src_name in sources:
            for p in sorted((adir / "TestingSet" / "authentic").glob(f"{src_name}_*.png")):
                sid = f"{adir.name}_auth_{p.stem}"
                ip = Path("images") / split / f"{sid}.png"
                _save(out, ip, resize(Image.open(p).convert("RGB"), width))
                src = matches.get((adir.name, f"TestingSet/authentic/{p.name}"), {})
                rows.append({**base, "sample_id": sid, "doc_id": src.get("doc_id", f"{adir.name}:auth:{p.stem}"),
                             "group_id": src.get("group_id", f"af-{adir.name}-auth-{p.stem}"), "split": split,
                             "label": "authentic", "edit_family": "none", "editor": "none", "editor_version": "-",
                             "field_id": None, "field_category": None, "original_text": None, "target_text": None,
                             "roi_bbox": None, "image_path": ip.as_posix(), "mask_path": None,
                             "qc": {"source_dataset": src_name}, "t1_overlap": src.get("split") == "test_id",
                             "source_matched": bool(src)})
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "metadata.jsonl", rows)
    info = {"aiforge": str(aiforge), "split": split, "authentic_dirs": [str(a) for a in authentic_dirs],
            "sources": sources, "width": width, "n": len(rows),
            "by_label_editor": {f"{lab}/{e}": n for (lab, e), n in
                                sorted(Counter((r["label"], r["editor"]) for r in rows).items())},
            "t1_overlap": sum(r["t1_overlap"] for r in rows),
            "unmatched_source": sum(not r["source_matched"] for r in rows)}
    (out / "convert_info.json").write_text(json.dumps(info, indent=2))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aiforge", type=Path, required=True)
    ap.add_argument("--split", required=True, help="test_t2 / test_t3 (evaluate.py then demands dev thresholds)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--authentic-dir", type=Path, nargs="*", default=[], help="AIForge dirs whose authentic pages to use")
    ap.add_argument("--sources", nargs="+", default=["cord", "wildreceipt", "sroie"])
    ap.add_argument("--width", type=int, default=1000)
    ap.add_argument("--banlists", type=Path, nargs="*", default=[Path(b) for b in BANLISTS])
    args = ap.parse_args()
    info = convert(args.aiforge, args.split, args.out, args.authentic_dir, args.sources, args.width,
                   load_matches(args.banlists))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
