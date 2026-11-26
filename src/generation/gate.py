"""Pilot gate report: QC pass rate, pair completeness and OCR readability per editor.

    python -m src.generation.gate --data data/processed/pilot_phase2 --max-cer 0.2 --min-readable 0.7

"Readable" = OCR character error rate of the edited field vs. the target text <= ``max_cer``.
The gate (proposal v5, slide 10) passes for an editor when its readable share >= ``min_readable``.
Both thresholds are provisional and are recorded in the output, so the slide can quote them.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.utils.io import read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--max-cer", type=float, default=0.2)
    ap.add_argument("--min-readable", type=float, default=0.7)
    args = ap.parse_args()
    ok = [r for r in read_jsonl(args.data / "metadata.jsonl") if r["label"] == "tampered"]
    bad = list(read_jsonl(args.data / "rejects.jsonl")) if (args.data / "rejects.jsonl").exists() else []
    stats: dict[str, dict] = defaultdict(lambda: {"attempted": 0, "passed_qc": 0, "ocr_scored": 0, "readable": 0})
    for r in ok + bad:
        s = stats[r["editor"]]
        s["attempted"] += 1
        s["passed_qc"] += r in ok
        cer = r.get("qc", {}).get("ocr_cer_target")
        if cer is not None:
            s["ocr_scored"] += 1
            s["readable"] += cer <= args.max_cer
    n_docs = len({r["doc_id"] for r in ok + bad})
    n_pairs = len({r["doc_id"] for r in ok if r.get("pair_complete")})
    report = {"max_cer": args.max_cer, "min_readable": args.min_readable, "docs": n_docs,
              "pair_complete_docs": n_pairs, "editors": {}}
    for ed, s in sorted(stats.items()):
        readable = s["readable"] / s["ocr_scored"] if s["ocr_scored"] else None
        s.update(qc_pass_rate=s["passed_qc"] / s["attempted"], readable_rate=readable,
                 gate="n/a (no OCR)" if readable is None else ("PASS" if readable >= args.min_readable else "FAIL"))
        report["editors"][ed] = s
        print(f"{ed:20s} QC pass {s['qc_pass_rate']:.0%}  readable {readable if readable is None else f'{readable:.0%}'}"
              f"  -> {s['gate']}")
    print(f"pair-complete receipts: {n_pairs}/{n_docs}")
    (args.data / "gate_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
