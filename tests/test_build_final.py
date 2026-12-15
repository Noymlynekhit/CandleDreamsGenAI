import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_final_dataset", ROOT / "scripts" / "build_final_dataset.py")
bfd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bfd)


def _row(doc, split, editor, cer=0.0):
    tampered = editor != "none"
    return {"sample_id": f"{doc}__{editor}", "doc_id": doc, "group_id": doc, "split": split,
            "label": "tampered" if tampered else "authentic", "editor": editor,
            "image_path": f"images/{doc}_{editor}.png", "qc": {"ocr_cer_target": cer} if tampered else {}}


def test_merge_drops_unpaired_and_failing_train_edits(tmp_path):
    src = tmp_path / "src_v1"
    src.mkdir()
    rows = []
    for doc in ("ok", "bad", "solo"):
        rows.append(_row(doc, "train", "none"))
    rows += [_row("ok", "train", "text_rerender"), _row("ok", "train", "glyph_sdxl_inpaint"),
             _row("bad", "train", "text_rerender"), _row("bad", "train", "glyph_sdxl_inpaint", cer=0.9),
             _row("solo", "train", "glyph_sdxl_inpaint"),             # A rejected at generation
             _row("dv", "dev", "none"), _row("dv", "dev", "glyph_sdxl_inpaint", cer=0.9)]
    (src / "metadata.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    kept, info = bfd.merge([src], tmp_path / "out", "ocr", 0.5)
    ids = {r["sample_id"] for r in kept}
    assert {"ok__text_rerender", "ok__glyph_sdxl_inpaint"} <= ids
    assert not ids & {"bad__text_rerender", "bad__glyph_sdxl_inpaint", "solo__glyph_sdxl_inpaint"}
    assert {"bad__none", "solo__none"} <= ids                       # authentic pages stay
    assert "dv__glyph_sdxl_inpaint" in ids                          # dev is never filtered
    assert info["train_receipts_unpaired"] == 1 and info["train_receipts_filtered"] == 2
    assert info["pages"]["train/text_rerender"] == info["pages"]["train/glyph_sdxl_inpaint"] == 1
