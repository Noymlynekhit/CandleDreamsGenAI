"""Build a (pilot or full) tampering dataset from a source registry.

    python -m src.generation.run --config configs/generate_pilot_phase1.yaml

For every selected source document:
  * one AUTHENTIC sample (post-processed exactly like the edits),
  * one TAMPERED sample per configured editor, all editing the *same field* to
    the *same target text* (paired design),
  * per-document post-processing parameters shared by all of its variants, so
    within a document the edit is the only difference.

Outputs (under ``out_dir``):
  images/<split>/<sample_id>.png, masks/<split>/..., diff_masks/<split>/...
  metadata.jsonl   one EditRecord per sample (label, editor, ROI, QC, params, seed)
  rejects.jsonl    samples that failed QC, with reasons (shown in EDA, never silently dropped)
  run_info.json    config + package versions, for the README's reproducibility section
The run is resumable: finished samples are checkpointed to *.partial.jsonl and skipped on re-run.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.data.registry import assert_no_leakage
from src.data.roi import plan_edits
from src.data.schema import EditRecord, FieldROI, SourceDoc
from src.generation.base import Editor
from src.generation.postprocess import apply_postprocess, sample_postprocess
from src.generation.qc import run_qc
from src.utils.io import config_fingerprint, derive_seed, load_config, read_jsonl, write_jsonl


def build_editor(spec: dict[str, Any]) -> Editor:
    kind = spec["type"]
    kw = {k: v for k, v in spec.items() if k != "type"}
    if kind == "text_rerender":
        from src.generation.traditional import TextRerender

        return TextRerender(**kw)
    if kind == "diffusion":
        from src.generation.diffusion import DiffusionInpaintEditor

        return DiffusionInpaintEditor(**kw)
    if kind == "glyph_diffusion":
        from src.generation.diffusion import GlyphGuidedInpaintEditor

        return GlyphGuidedInpaintEditor(**kw)
    if kind == "anytext":
        from src.generation.anytext import AnyTextEditor

        return AnyTextEditor(**kw)
    raise ValueError(f"unknown editor type {kind!r}")


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def load_registry(path: Path) -> list[tuple[SourceDoc, str]]:
    out = []
    for row in read_jsonl(path):
        split = row.pop("split")
        row["fields"] = [FieldROI(**{**f, "bbox": tuple(f["bbox"])}) for f in row["fields"]]
        out.append((SourceDoc(**row), split))
    return out


def save_png(arr: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)  # PNG: no extra compression generation after post-processing
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    out = Path(cfg["out_dir"])
    src_root = Path(cfg["source_root"])
    seed = int(cfg.get("seed", 0))
    editors = [build_editor(e) for e in cfg["editors"]]
    qc_cfg = cfg.get("qc", {})
    ocr_fn = None
    if qc_cfg.get("ocr"):
        from src.generation.ocr import make_ocr

        ocr_fn = make_ocr(qc_cfg["ocr"])

    by_split: dict[str, list[SourceDoc]] = defaultdict(list)
    for doc, split in load_registry(Path(cfg["registry"])):
        by_split[split].append(doc)

    # Resume: every finished sample is appended to *.partial.jsonl immediately, so a
    # Colab disconnect loses at most the sample in flight.
    out.mkdir(parents=True, exist_ok=True)
    # A resume is only valid with the SAME sample-defining config. Scale keys
    # (splits, max_docs_per_split) may change, so a pilot can be extended in place.
    fp = config_fingerprint(cfg, ignore=("splits", "max_docs_per_split", "out_dir"))
    fp_file = out / "config_fingerprint.txt"
    if fp_file.exists() and fp_file.read_text().strip() != fp:
        raise SystemExit(f"{out} was generated with a different config (fingerprint "
                         f"{fp_file.read_text().strip()} != {fp}). Use a new out_dir or delete this one.")
    fp_file.write_text(fp)
    part_ok, part_bad = out / "metadata.partial.jsonl", out / "rejects.partial.jsonl"
    done: dict[str, dict] = {}
    for f in (part_ok, part_bad):
        if f.exists():
            for r in read_jsonl(f, skip_bad=True):
                # editor crashes (OOM, download hiccup) are transient -> retried; QC rejects are deterministic -> kept
                if any(str(x).startswith("editor_error") for x in r.get("qc", {}).get("reasons", [])):
                    continue
                done[r["sample_id"]] = r
    if done:
        print(f"resuming: {len(done)} samples already processed", flush=True)

    records, rejects = [], []

    def finish(rec: dict, ok: bool) -> None:
        (records if ok else rejects).append(rec)
        write_jsonl(part_ok if ok else part_bad, [rec], append=True)

    t0 = time.time()
    for split in cfg.get("splits", ["train", "dev", "test_id"]):
        docs = sorted(by_split.get(split, []), key=lambda d: d.doc_id)
        limit = cfg.get("max_docs_per_split", {}).get(split)
        rng = random.Random(derive_seed("docs", split, base=seed))
        if limit is not None:
            rng.shuffle(docs)
            docs = sorted(docs[:limit], key=lambda d: d.doc_id)
        # plans are made per split so replacement-name pools never cross splits
        plans = {p.doc_id: p for p in plan_edits(docs, derive_seed("plan", split, base=seed), cfg.get("roles"))}
        print(f"[{split}] {len(docs)} docs, {len(plans)} with an editable field", flush=True)

        for doc in docs:
            src = np.asarray(Image.open(src_root / doc.image_path).convert("RGB"))
            pp_rng = random.Random(derive_seed("pp", doc.doc_id, base=seed))
            pp = sample_postprocess(pp_rng, cfg.get("postprocess"))
            pp_seed = derive_seed("noise", doc.doc_id, base=seed)
            base = dict(doc_id=doc.doc_id, group_id=doc.group_id, split=split, postprocess=pp)

            if cfg.get("include_authentic", True):
                sid = _safe(f"{doc.doc_id}__authentic")
                img_path = out / "images" / split / f"{sid}.png"
                if sid in done:
                    records.append(done[sid])
                else:
                    save_png(apply_postprocess(src, pp, pp_seed), img_path)
                    finish(EditRecord(
                    sample_id=sid, label="authentic", edit_family="none", editor="none", editor_version="-",
                    field_id=None, field_category=None, original_text=None, target_text=None, roi_bbox=None,
                    image_path=str(img_path.relative_to(out)), mask_path=None, diff_mask_path=None,
                    seed=pp_seed, **base).to_dict(), True)

            plan = plans.get(doc.doc_id)
            if plan is None:
                continue
            for ed in editors:
                sid = _safe(f"{doc.doc_id}__{ed.name}")
                if sid in done:
                    (records if done[sid].get("qc", {}).get("pass") else rejects).append(done[sid])
                    continue
                img_path = out / "images" / split / f"{sid}.png"
                mask_path = out / "masks" / split / f"{sid}.png"
                dm_path = out / "diff_masks" / split / f"{sid}.png"
                es = derive_seed("edit", doc.doc_id, ed.name, base=seed)
                rec = dict(sample_id=sid, label="tampered", edit_family=ed.family, editor=ed.name,
                           editor_version=ed.version, field_id=plan.field.field_id,
                           field_category=plan.field.category, original_text=plan.field.text,
                           target_text=plan.target_text, roi_bbox=list(plan.edit_bbox),
                           image_path=str(img_path.relative_to(out)), mask_path=str(mask_path.relative_to(out)),
                           diff_mask_path=str(dm_path.relative_to(out)), seed=es, **base)
                try:
                    res = ed.edit(src, plan.edit_bbox, plan.field.text, plan.target_text, es)
                except Exception as e:  # a failed edit is data, not a crash
                    finish({**rec, "qc": {"pass": False, "reasons": [f"editor_error: {e!r}"]}}, False)
                    continue
                qc, dm = run_qc(src, res.image, res.edit_mask, plan.edit_bbox, plan.target_text, ocr_fn,
                                tau=qc_cfg.get("tau", 12), min_changed_frac=qc_cfg.get("min_changed_frac", 0.05),
                                max_cer=qc_cfg.get("max_cer"))
                qc.update(role=plan.role, size_bin=plan.size_bin, field_bbox=list(plan.field.bbox))
                rec.update(qc=qc, params=res.params)
                if not qc["pass"]:
                    finish(rec, False)
                    continue
                save_png(apply_postprocess(res.image, pp, pp_seed), img_path)
                save_png(res.edit_mask, mask_path)
                save_png(dm, dm_path)
                finish(rec, True)

    # pair completeness: a document's edits are usable for A-vs-B only if *every* editor passed
    passed = Counter(r["doc_id"] for r in records if r["label"] == "tampered")
    for r in records:
        r["pair_complete"] = passed.get(r["doc_id"], 0) == len(editors)

    assert_no_leakage(records)
    write_jsonl(out / "metadata.jsonl", records)
    write_jsonl(out / "rejects.jsonl", rejects)
    info = {"config": cfg, "python": sys.version, "platform": platform.platform(),
            "n_records": len(records), "n_rejects": len(rejects), "seconds": round(time.time() - t0, 1),
            "editors": [e.describe() for e in editors]}
    try:
        import diffusers
        import torch

        info.update(torch=torch.__version__, diffusers=diffusers.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        pass
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    by = Counter((r["split"], r["editor"]) for r in records)
    print(json.dumps({f"{s}/{e}": n for (s, e), n in sorted(by.items())}, indent=1))
    print(f"rejected: {Counter(x for r in rejects for x in r['qc']['reasons'])}")


if __name__ == "__main__":
    main()
