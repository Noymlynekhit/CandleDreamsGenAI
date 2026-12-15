"""Merge CORD (interim_v1) + WildReceipt + SROIE into one dataset and apply the TRAIN quality filter.

Revision notes, experiment 4 ("matched rebuild"):
  * the filter is per receipt and keeps the pairing: if either edit (A or B) of a TRAIN receipt
    fails it, BOTH edits are dropped and the authentic page is kept;
  * dev and test pages are never filtered, so the evaluation populations do not move.
The filter rule is fixed after the manual audit (results/metrics/audit_v1_summary.json) and
written into build_info.json. Nothing is copied: image/mask paths point into the source
datasets (as data/processed/t1_anytext_eval does).

    .venv\\Scripts\\python.exe scripts/build_final_dataset.py --out data/processed/final_v1 --filter ocr --max-cer 0.5
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.registry import assert_no_leakage  # noqa: E402
from src.utils.io import read_jsonl, write_jsonl  # noqa: E402

SOURCES = ["data/processed/interim_v1", "data/processed/extra_wildreceipt_v1", "data/processed/extra_sroie_v1"]
PATH_KEYS = ("image_path", "mask_path", "diff_mask_path")


def fails(rec: dict, rule: str, max_cer: float) -> bool:
    if rule == "none" or rec["label"] != "tampered":
        return False
    if rule == "ocr":
        cer = rec.get("qc", {}).get("ocr_cer_target")
        return cer is None or cer > max_cer
    raise ValueError(rule)


def merge(sources: list[Path], out: Path, rule: str, max_cer: float) -> tuple[list[dict], dict]:
    rows = []
    for src in sources:
        rel = Path("..") / src.name
        for r in read_jsonl(src / "metadata.jsonl"):
            for k in PATH_KEYS:
                if r.get(k):
                    r[k] = (rel / r[k]).as_posix()
            r["source_dir"] = src.name
            rows.append(r)
    bad_docs = {r["doc_id"] for r in rows if r["split"] == "train" and fails(r, rule, max_cer)}
    # a TRAIN receipt whose other edit was rejected at generation is unpaired: drop its edit too,
    # so conditions A and B train on exactly the same receipts
    editors: dict[str, set] = {}
    for r in rows:
        if r["split"] == "train" and r["label"] == "tampered":
            editors.setdefault(r["doc_id"], set()).add(r["editor"])
    all_editors = set().union(*editors.values()) if editors else set()
    unpaired = {d for d, e in editors.items() if e != all_editors}
    bad_docs |= unpaired
    kept = []
    for r in rows:
        if r["doc_id"] in bad_docs:
            if r["label"] == "tampered":
                continue                       # drop A and B together ...
            r = {**r, "quality_filtered": True}  # ... keep the authentic page
        kept.append(r)
    assert_no_leakage(kept)
    info = {"sources": [str(s) for s in sources], "filter": rule, "max_cer": max_cer if rule == "ocr" else None,
            "train_receipts_filtered": len(bad_docs), "train_receipts_unpaired": len(unpaired),
            "pages": {f"{s}/{e}": n for (s, e), n in sorted(Counter((r["split"], r["editor"]) for r in kept).items())},
            "train_receipts_with_edits": len({r["doc_id"] for r in kept if r["split"] == "train" and r["label"] == "tampered"}),
            "by_source_split": {f"{d}/{s}": n for (d, s), n in sorted(Counter(
                (r["source_dir"], r["split"]) for r in kept if r["label"] == "authentic").items())}}
    return kept, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sources", type=Path, nargs="+", default=[Path(s) for s in SOURCES])
    ap.add_argument("--filter", choices=["none", "ocr"], required=True)
    ap.add_argument("--max-cer", type=float, default=0.2)
    ap.add_argument("--rule-note", default="", help="one line: where the rule comes from (audit result)")
    args = ap.parse_args()
    rows, info = merge(args.sources, args.out, args.filter, args.max_cer)
    info["rule_note"] = args.rule_note
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "metadata.jsonl", rows)
    (args.out / "build_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
