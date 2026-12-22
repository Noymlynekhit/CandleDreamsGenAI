"""Images for the final deck (slides/final.pptx), made from our own data and the frozen final models.

    python slides/build/make_assets.py candidates   # contact sheets to pick examples from (scratch output)
    python slides/build/make_assets.py build        # the images the deck uses -> slides/build/assets/

Only our own pages are used (CORD v2, CC BY 4.0, and our edits of them). AIForge-Doc images are never put on a
slide: the dataset is CC BY-NC-SA and gated, and this folder is committed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FINAL = ROOT / "data/processed/final_v1"
T1 = ROOT / "data/processed/t1_anytext_eval"
OUT = ROOT / "slides/build/assets"
AMBER = (232, 163, 61)
EDITORS = [("none", "Authentic"), ("text_rerender", "A: traditional"), ("glyph_sdxl_inpaint", "B: generative"),
           ("anytext", "AnyText (unseen)")]


def rows(data: Path) -> list[dict]:
    return [json.loads(line) for line in open(data / "metadata.jsonl", encoding="utf-8")]


def load(data: Path, rel: str) -> Image.Image:
    return Image.open((data / rel).resolve()).convert("RGB")


def versions(doc_id: str) -> dict[str, tuple[Image.Image, list[int] | None, dict]]:
    """Authentic, A and B (final_v1, test_id) and AnyText (t1_anytext_eval) pages of one test receipt."""
    out = {}
    for r in rows(FINAL):
        if r["doc_id"] == doc_id and r["split"] == "test_id":
            out[r["editor"]] = (load(FINAL, r["image_path"]), r["roi_bbox"], r)
    for r in rows(T1):
        if r["doc_id"] == doc_id and r["label"] == "tampered":
            out[r["editor"]] = (load(T1, r["image_path"]), r["roi_bbox"], r)
    return out


def crop_box(box: list[int], size: tuple[int, int], pad_x: int = 60, pad_y: int = 45) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    return max(0, x0 - pad_x), max(0, y0 - pad_y), min(size[0], x1 + pad_x), min(size[1], y1 + pad_y)


def outline(im: Image.Image, box: list[int], offset: tuple[int, int], width: int = 3) -> Image.Image:
    im = im.copy()
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = box
    d.rectangle([x0 - offset[0] - 4, y0 - offset[1] - 4, x1 - offset[0] + 4, y1 - offset[1] + 4], outline=AMBER, width=width)
    return im


def field_strip(doc_id: str, scale: float = 2.0, mark: bool = True) -> dict[str, Image.Image]:
    """Same crop window (around the edited box) for every version, upscaled for the slide."""
    v = versions(doc_id)
    box = v["text_rerender"][1]
    c = crop_box(box, v["none"][0].size)
    out = {}
    for ed, _ in EDITORS:
        if ed not in v:
            continue
        im = v[ed][0].crop(c)
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        if mark and ed != "none":
            b = [round((p - o) * scale) for p, o in zip(box, (c[0], c[1], c[0], c[1]))]
            im = outline(im, b, (0, 0), width=4)
        out[ed] = im
    return out


def candidates() -> None:
    scratch = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "slides/build/_candidates"
    scratch.mkdir(parents=True, exist_ok=True)
    docs = sorted({r["doc_id"] for r in rows(T1) if r["label"] == "tampered"})
    font = ImageFont.load_default()
    sheets, cur = [], []
    for doc in docs:
        try:
            s = field_strip(doc, scale=1.0)
        except KeyError:
            continue
        r = [x for x in rows(FINAL) if x["doc_id"] == doc and x["editor"] == "text_rerender"][0]
        w = sum(im.width for im in s.values()) + 10 * len(s)
        h = max(im.height for im in s.values()) + 16
        tile = Image.new("RGB", (w, h), "white")
        x = 0
        for im in s.values():
            tile.paste(im, (x, 16))
            x += im.width + 10
        ImageDraw.Draw(tile).text((2, 2), f"{doc}  {r['original_text']} -> {r['target_text']}  "
                                          f"role={r['qc'].get('role')} size={r['qc'].get('size_bin')}", fill="black", font=font)
        cur.append(tile)
        if len(cur) == 12:
            sheets.append(cur)
            cur = []
    if cur:
        sheets.append(cur)
    for i, tiles in enumerate(sheets):
        W = max(t.width for t in tiles)
        H = sum(t.height + 6 for t in tiles)
        sheet = Image.new("RGB", (W, H), (230, 230, 230))
        y = 0
        for t in tiles:
            sheet.paste(t, (0, y))
            y += t.height + 6
        sheet.save(scratch / f"fields_{i:02d}.png")
    print("wrote", len(sheets), "sheets to", scratch)


HEAT = np.array([200, 60, 50], dtype=np.float32)   # model heat (red); the amber outline is the true edited box


def heat_overlay(img: Image.Image, prob: np.ndarray) -> Image.Image:
    a = np.asarray(img, dtype=np.float32)
    alpha = (np.clip(prob, 0, 1) * 0.7)[..., None]
    return Image.fromarray((a * (1 - alpha) + HEAT * alpha).astype(np.uint8))


def thumb(im: Image.Image, width: int) -> Image.Image:
    return im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)


def build() -> None:
    import torch
    from src.evaluation.evaluate import build_model
    from src.evaluation.metrics import page_score

    OUT.mkdir(parents=True, exist_ok=True)
    info: dict = {}

    # 1) Data examples: the same field on one test receipt, authentic / A / B / AnyText (two receipts).
    for tag, doc in [("amount", "cord:test:0015"), ("item", "cord:test:0022")]:
        for ed, im in field_strip(doc, scale=2.0).items():
            im.save(OUT / f"field_{tag}_{ed}.png")
        r = versions(doc)["text_rerender"][2]
        info[f"field_{tag}"] = {"doc_id": doc, "original": r["original_text"], "target": r["target_text"]}

    # 2) Pipeline and error cases: real outputs of the frozen seed-0 models on T1 pages.
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = {c: (build_model("segformer", f"results/checkpoints/{d}_s0/best.pt", dev),
                  json.loads((ROOT / f"results/metrics/fin{c}_s0_dev.json").read_text())["threshold"])
              for c, d in (("A", "final_b2_A"), ("B", "final_b2_B_glyph"))}
    t1 = {r["sample_id"]: r for r in rows(T1)}

    def page(sid: str) -> tuple[Image.Image, list[int] | None]:
        r = t1[sid]
        return load(T1, r["image_path"]), r["roi_bbox"]

    def run(sid: str, cond: str) -> tuple[np.ndarray, float]:
        im, _ = page(sid)
        prob = models[cond][0](np.asarray(im))
        return prob, float(page_score(prob))

    # pipeline: AnyText edit that A misses and B catches (seed 0, frozen dev thresholds)
    sid = "cord_test_0070__anytext"
    im, box = page(sid)
    c = crop_box(box, im.size, pad_x=140, pad_y=110)
    thumb(im, 420).save(OUT / "pipe_page.png")
    outline(im.crop(c), box, (c[0], c[1]), width=3).resize(
        (round((c[2] - c[0]) * 1.6), round((c[3] - c[1]) * 1.6)), Image.LANCZOS).save(OUT / "pipe_input.png")
    info["pipeline"] = {"sample_id": sid, "edit": t1[sid].get("original_text", "") + " -> " + t1[sid].get("target_text", "")}
    for cond in ("A", "B"):
        prob, s = run(sid, cond)
        ov = outline(heat_overlay(im, prob).crop(c), box, (c[0], c[1]), width=3)
        ov.resize((round(ov.width * 1.6), round(ov.height * 1.6)), Image.LANCZOS).save(OUT / f"pipe_heat_{cond}.png")
        info["pipeline"][cond] = {"score": s, "threshold": models[cond][1], "flagged": s >= models[cond][1]}

    # error cases of B seed 0 on T1 (worst misses / false alarms from results/error_analysis/finB_s0_t1_anytext)
    cases = {"miss_digit": "cord_test_0014__anytext", "miss_small_photo": "cord_test_0017__anytext",
             "fa_print": "cord_test_0008__authentic", "fa_stamp": "cord_test_0095__authentic"}
    info["errors"] = {}
    for tag, sid in cases.items():
        im, box = page(sid)
        prob, s = run(sid, "B")
        ov = heat_overlay(im, prob)
        if box:                                  # missed edit: zoom on the true box
            c = crop_box(box, im.size, pad_x=170, pad_y=130)
            ov = outline(ov, box, (0, 0), width=3)
        else:                                    # false alarm: zoom on the hottest region
            ys, xs = np.nonzero(prob >= 0.5 * prob.max())
            hb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            c = crop_box(hb, im.size, pad_x=200, pad_y=150)
        crop = ov.crop(c)
        thumb(crop, 700).save(OUT / f"err_{tag}.png")
        thumb(ov, 260).save(OUT / f"err_{tag}_page.png")
        r = t1[sid]
        info["errors"][tag] = {"sample_id": sid, "score": s, "threshold": models["B"][1],
                               "edit": (r.get("original_text") or "") + " -> " + (r.get("target_text") or ""),
                               "role": r.get("qc", {}).get("role"), "size_bin": r.get("qc", {}).get("size_bin"),
                               "box_px": None if not box else (box[2] - box[0]) * (box[3] - box[1])}
    (OUT / "assets_info.json").write_text(json.dumps(info, indent=2, default=float))
    print(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    {"candidates": candidates, "build": build}[sys.argv[1]]()
