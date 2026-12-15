"""Leakage control (proposal v5, slide 14): find our CORD receipts that AIForge-Doc test sets were built from.

AIForge-Doc v1/v2 test images (T2/T3) are edits of public receipts, including CORD -- the pool we train on.
Any CORD receipt (and its near-duplicate group) behind a T2/T3 test image must be banned from train/dev.

Matching is by perceptual hash (pHash, 256-bit), which survives AIForge's resizing and a one-field edit:
each AIForge test image tagged source_dataset == "cord" is matched to its nearest CORD source; a match is
accepted when the Hamming distance is <= --max-dist and clearly better than the runner-up.

    python scripts/aiforge_overlap.py --registry data/processed/cord/registry.jsonl --sources-root data/raw/cord \
        --aiforge data/raw/aiforge_v1 data/raw/aiforge_v2 --out data/processed/aiforge_banlist.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.io import read_jsonl  # noqa: E402


def phash(path: Path) -> np.ndarray:
    return imagehash.phash(Image.open(path).convert("L"), hash_size=16).hash.flatten()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", type=Path, required=True)
    ap.add_argument("--sources-root", type=Path, required=True)
    ap.add_argument("--aiforge", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-dist", type=int, default=40)
    ap.add_argument("--source-dataset", default="cord",
                    help="AIForge source_dataset tag to match against this registry: cord / wildreceipt / sroie")
    args = ap.parse_args()

    reg = list(read_jsonl(args.registry))
    H = np.stack([phash(args.sources_root / r["image_path"]) for r in reg])  # (N, 256) bool

    queries: list[tuple[str, str, Path]] = []  # (dataset, image ref, path)
    for root in args.aiforge:
        for m in read_jsonl(root / "metadata.jsonl"):
            if m.get("split") == "testing" and m.get("source_dataset") == args.source_dataset:
                queries.append((root.name, m["image"], root / m["image"]))
        auth = root / "TestingSet" / "authentic"
        if auth.exists():
            queries += [(root.name, f"TestingSet/authentic/{p.name}", p)
                        for p in sorted(auth.glob(f"{args.source_dataset}_*.png"))]

    rotated: dict[int, np.ndarray] = {}  # hashes of 90/180/270-degree rotated sources, built on first need

    def rot_bank(angle: int) -> np.ndarray:
        if angle not in rotated:
            rotated[angle] = np.stack([imagehash.phash(Image.open(args.sources_root / r["image_path"]).convert("L")
                                                       .rotate(angle, expand=True), hash_size=16).hash.flatten()
                                       for r in reg])
        return rotated[angle]

    matches, ambiguous, unmatched = [], [], []
    for ds, ref, path in queries:
        q = phash(path)
        d, angle = (H != q[None]).sum(1), 0
        if d.min() > args.max_dist:
            # AIForge sometimes used the EXIF-rotated photo while our source keeps raw pixels (WildReceipt)
            for a in (90, 180, 270):
                da = (rot_bank(a) != q[None]).sum(1)
                if da.min() < d.min():
                    d, angle = da, a
        i, j = np.argsort(d)[:2]
        rec = {"aiforge": ds, "image": ref, "doc_id": reg[i]["doc_id"], "group_id": reg[i]["group_id"],
               "split": reg[i]["split"], "dist": int(d[i]), "runner_up_dist": int(d[j]), "rotation": angle}
        if d[i] > args.max_dist:
            unmatched.append(rec)
        elif d[j] - d[i] >= 8:
            matches.append(rec)
        else:  # several CORD receipts are equally close (CORD contains exact duplicates): ban them all
            cands = np.where(d <= d[i] + 8)[0]
            rec["candidates"] = [{"doc_id": reg[k]["doc_id"], "group_id": reg[k]["group_id"],
                                  "split": reg[k]["split"], "dist": int(d[k])} for k in cands]
            ambiguous.append(rec)

    banned_groups = sorted({m["group_id"] for m in matches}
                           | {c["group_id"] for a in ambiguous for c in a["candidates"]})
    banned_docs = sorted({r["doc_id"] for r in reg if r["group_id"] in banned_groups})
    by_split = Counter(r["split"] for r in reg if r["doc_id"] in banned_docs)
    report = {"n_queries": len(queries), "n_matched": len(matches), "n_ambiguous_banned_all": len(ambiguous),
              "n_unmatched": len(unmatched),
              "max_dist": args.max_dist, "banned_groups": len(banned_groups), "banned_docs": len(banned_docs),
              "banned_by_split": dict(by_split), "doc_ids": banned_docs, "group_ids": banned_groups,
              "matches": matches, "ambiguous": ambiguous, "unmatched": unmatched}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("doc_ids", "group_ids", "matches", "ambiguous", "unmatched")},
                     indent=1))
    print("match distance quantiles:", np.percentile([m["dist"] for m in matches], [50, 90, 100]) if matches else "-")


if __name__ == "__main__":
    main()
