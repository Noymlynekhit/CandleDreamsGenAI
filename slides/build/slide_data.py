"""Collect every number the final deck shows into slides/build/slide_data.json (no number is typed by hand).

    python slides/build/slide_data.py

Sources: results/metrics/*.json (evaluate.py and compare.py outputs), data/processed/*/build_info.json and
convert_info.json, the ban list, and the T2/T3 prediction CSVs. build_deck.js reads only the JSON this writes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
M = ROOT / "results/metrics"
SETS = {"dev": "dev", "t1": "t1_anytext", "t2": "t2", "t3": "t3"}


def jl(p: Path):
    return json.loads(p.read_text())


def page(run: str) -> dict:
    d = jl(M / f"{run}.json")
    o = d["overall"]
    ci = o.get("auroc_ci", {})
    return {"auroc": o["auroc"], "lo": ci.get("ci_low"), "hi": ci.get("ci_high"), "n": o["n"], "n_pos": o["n_pos"],
            "tpr": 1 - o["fnr"], "fpr": o["fpr"], "tpr5": o["tpr_at_fpr5"], "pixel_f1": o["pixel_f1"],
            "iou": o["iou"], "native_auroc": o.get("native_auroc"),
            "by_size": {k: v["auroc"] for k, v in d.get("by_size", {}).items()},
            "by_editor": {k: v["auroc"] for k, v in d.get("by_editor", {}).items()}}


def diff(name: str) -> dict:
    o = jl(M / f"{name}.json")["overall"]
    return {"d": o["point"], "lo": o["ci_low"], "hi": o["ci_high"], "n": o["n_pages"]}


def main() -> None:
    out: dict = {"models": {}, "compare": {}, "h1": {}, "compare_noT1": {}, "h1_noT1": {}}
    for key, suf in SETS.items():
        out["models"][key] = {c: [page(f"fin{c}_s{s}_{suf}") for s in range(3)] for c in "AB"}
        tru = M / f"trufor_{suf}.json"
        if key != "dev" and tru.exists():
            out["models"][key]["TruFor"] = page(f"trufor_{suf}")
        out["compare"][key] = [diff(f"compare_fin_{suf}_s{s}") for s in range(3)]
        if key != "dev":
            out["h1"][key] = [diff(f"compare_fin_h1_{suf}_s{s}") for s in range(3)]
        if key in ("t2", "t3"):
            out["compare_noT1"][key] = [diff(f"compare_fin_{key}_noT1_s{s}") for s in range(3)]
            out["h1_noT1"][key] = [diff(f"compare_fin_h1_{key}_noT1_s{s}") for s in range(3)]
    # baselines measured on the INTERIM dev set (153 pages), reported as such
    out["interim_dev"] = {"ELA": page("ela_dev"), "TruFor": page("trufor_dev")}

    # verdicts with the rule of docs/freeze.md (written 15 Dec, before the final models were trained): mean > 0 and CI excludes 0 in >= 2 of 3 seeds
    def verdict(ds: list[dict]) -> dict:
        mean = float(np.mean([d["d"] for d in ds]))
        k = sum(d["lo"] > 0 for d in ds)
        return {"mean": mean, "seeds_sig": int(k), "met": bool(mean > 0 and k >= 2)}
    out["verdict"] = {"H2": {k: verdict(v) for k, v in out["compare"].items() if k != "dev"},
                      "H1": {k: verdict(v) for k, v in out["h1"].items()},
                      "H2_noT1": {k: verdict(v) for k, v in out["compare_noT1"].items()},
                      "H1_noT1": {k: verdict(v) for k, v in out["h1_noT1"].items()}}

    # ablations (dev, seed 0)
    out["ablation"] = {a: {c: page(f"abl_{a}_{c}_s0_dev") for c in "AB"} for a in ("fixedlen", "smallx3")}
    out["ablation"]["final"] = {c: out["models"]["dev"][c][0] for c in "AB"}
    out["ablation_vs_final"] = {f"{a}_{c}": jl(M / f"compare_abl_{a}_vs_fin_{c}_dev_s0.json")
                                for a in ("fixedlen", "smallx3") for c in "AB"}

    # data
    bi = jl(ROOT / "data/processed/final_v1/build_info.json")
    from src.training.dataset import load_banlist, load_records
    ban = load_banlist(ROOT / "data/processed/aiforge_banlist_all.json")
    tr = load_records(ROOT / "data/processed/final_v1", "train", exclude_docs=ban)
    dv = load_records(ROOT / "data/processed/final_v1", "dev", exclude_docs=ban)
    cnt = lambda rs, ed: sum(r["editor"] == ed for r in rs)  # noqa: E731
    all_rows = [json.loads(x) for x in open(ROOT / "data/processed/final_v1/metadata.jsonl", encoding="utf-8")]
    out["data"] = {
        "receipts_by_source_split": bi["by_source_split"],
        "receipts_total": sum(bi["by_source_split"].values()),
        "train_receipts_filtered": bi["train_receipts_filtered"],
        "filter": f"OCR CER <= {bi['max_cer']}",
        "banned_receipts": len(ban),
        # receipts of OUR data that are sources of AIForge-Doc test images, per split (removed from train/dev)
        "banned_in_data": {s: len({r["doc_id"] for r in all_rows if r["split"] == s and r["doc_id"] in ban})
                           for s in ("train", "dev", "test_id")},
        "train_pages_per_condition": {"authentic": cnt(tr, "none"), "edits": cnt(tr, "text_rerender"),
                                      "edits_B": cnt(tr, "glyph_sdxl_inpaint")},
        "dev_pages": {"authentic": cnt(dv, "none"), "A": cnt(dv, "text_rerender"), "B": cnt(dv, "glyph_sdxl_inpaint")},
        "t1": {"edits": out["models"]["t1"]["A"][0]["n_pos"], "pages": out["models"]["t1"]["A"][0]["n"]},
        "t2": jl(ROOT / "data/processed/t2_aiforge_v1/convert_info.json")["by_label_editor"],
        "t3": jl(ROOT / "data/processed/t3_aiforge_v2/convert_info.json")["by_label_editor"],
    }

    # exploratory (not in the freeze): AUROC within one receipt source on T2 (CORD edits vs CORD authentic)
    meta = pd.DataFrame([json.loads(x) for x in open(ROOT / "data/processed/t2_aiforge_v1/metadata.jsonl")])
    meta["src"] = meta.qc.apply(lambda q: q["source_dataset"])
    within = {}
    for run in [f"fin{c}_s{s}_t2" for c in "AB" for s in range(3)] + ["trufor_t2"]:
        p = pd.read_csv(ROOT / f"results/predictions/{run}.csv").merge(meta[["sample_id", "src"]], on="sample_id")
        cord = p[p.src == "cord"]
        allneg = pd.concat([p[(p.label == 1) & (p.src == "cord")], p[p.label == 0]])
        within[run] = {"cord_within": roc_auc_score(cord.label, cord.score),
                       "cord_vs_all_negatives": roc_auc_score(allneg.label, allneg.score)}
    out["t2_source_check"] = within

    # receipts that have a real page AND both matched edits (the others are real-only pages)
    eds: dict[str, set] = {}
    for r in all_rows:
        eds.setdefault(r["doc_id"], set()).add(r["editor"])
    out["data"]["receipts_with_both_edits"] = sum({"none", "text_rerender", "glyph_sdxl_inpaint"} <= e
                                                  for e in eds.values())

    # T1 on the OCR-readable AnyText edits only (the endpoint named as primary at the midterm), final models
    any_meta = [json.loads(x) for x in open(ROOT / "data/processed/heldout_anytext_test/metadata.jsonl", encoding="utf-8")]
    readable = {r["sample_id"] for r in any_meta if r["label"] == "tampered" and r["qc"]["ocr_cer_target"] is not None
                and r["qc"]["ocr_cer_target"] <= 0.2}
    from src.evaluation.metrics import paired_auroc_diff_ci
    rd = []
    for s in range(3):
        a, b = (pd.read_csv(ROOT / f"results/predictions/fin{c}_s{s}_t1_anytext.csv") for c in "AB")
        j = a.merge(b[["sample_id", "score"]], on="sample_id", suffixes=("_a", "_b"))
        j = j[(j.label == 0) | j.sample_id.isin(readable)]
        c = paired_auroc_diff_ci(j.label, j.score_a, j.score_b, j.group_id, n_boot=2000)
        rd.append({"d": c["point"], "lo": c["ci_low"], "hi": c["ci_high"], "n_edits": int(j.label.sum()),
                   "A": roc_auc_score(j.label, j.score_a), "B": roc_auc_score(j.label, j.score_b)})
    out["t1_readable"] = {"runs": rd, **verdict(rd)}

    # the interim (midterm) models on the same T1 pages: T1 was already looked at on 30 Nov
    out["interim_t1"] = {c: [page(f"seg{c}_s{s}_t1_anytext")["auroc"] for s in range(3)] for c in "AB"}
    out["latency"] = jl(M / "latency.json")  # scripts/measure_latency.py

    dest = ROOT / "slides/build/slide_data.json"
    dest.write_text(json.dumps(out, indent=1, default=float))
    v = out["verdict"]
    print("H2", {k: (round(x["mean"], 3), x["seeds_sig"], x["met"]) for k, x in v["H2"].items()})
    print("H1", {k: (round(x["mean"], 3), x["seeds_sig"], x["met"]) for k, x in v["H1"].items()})
    print("data", out["data"]["train_pages_per_condition"], out["data"]["dev_pages"], out["data"]["receipts_total"])
    print("wrote", dest)


if __name__ == "__main__":
    main()
