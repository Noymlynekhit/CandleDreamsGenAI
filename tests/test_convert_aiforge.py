"""scripts/convert_aiforge.py on a SYNTHETIC AIForge-shaped folder (the real T2/T3 stay sealed)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("convert_aiforge", ROOT / "scripts" / "convert_aiforge.py")
ca = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ca)


def _fake_aiforge(root: Path) -> Path:
    af = root / "aiforge_v9"
    for d in ("TestingSet/images", "TestingSet/masks", "TestingSet/authentic"):
        (af / d).mkdir(parents=True)
    rows = []
    for i, src in enumerate(["cord", "xfund", "sroie"], start=1):
        nid = f"{i:09d}"
        Image.fromarray(np.full((400, 500, 3), 200, np.uint8)).save(af / f"TestingSet/images/{nid}.png")
        m = np.zeros((400, 500), np.uint8)
        m[100:120, 50:150] = 255
        Image.fromarray(m).save(af / f"TestingSet/masks/{nid}.png")
        rows.append({"spec_id": nid, "source_dataset": src, "field_name": "menu.price" if src == "cord" else "total",
                     "bbox_xyxy": [50, 100, 150, 120], "assigned_tool": "gen-x", "split": "testing", "new_id": nid,
                     "image": f"TestingSet/images/{nid}.png", "mask": f"TestingSet/masks/{nid}.png",
                     "original_value": "1.00", "forged_value": "7.00"})
    rows.append({**rows[0], "split": "training", "new_id": "000000099"})
    (af / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for name in ("cord_00001.png", "xfund_00001.png"):
        Image.fromarray(np.full((400, 500, 3), 210, np.uint8)).save(af / "TestingSet/authentic" / name)
    return af


def test_convert_receipts_only_resized_and_grouped(tmp_path):
    af = _fake_aiforge(tmp_path)
    ban = tmp_path / "ban.json"
    ban.write_text(json.dumps({"matches": [{"aiforge": "aiforge_v9", "image": "TestingSet/images/000000001.png",
                                            "doc_id": "cord:test:0001", "group_id": "g00901", "split": "test_id"}]}))
    out = tmp_path / "t9"
    info = ca.convert(af, "test_t9", out, [af], ["cord", "wildreceipt", "sroie"], 1000, ca.load_matches([ban]))
    rows = [json.loads(line) for line in (out / "metadata.jsonl").read_text().splitlines()]
    assert info["by_label_editor"] == {"authentic/none": 1, "tampered/gen-x": 2}      # xfund + training row dropped
    edited = {r["sample_id"]: r for r in rows if r["label"] == "tampered"}
    cord = edited["aiforge_v9_000000001"]
    assert cord["group_id"] == "g00901" and cord["t1_overlap"] and cord["qc"]["role"] == "amount"
    assert cord["roi_bbox"] == [100, 200, 300, 240]                                   # scaled x2 with the page
    assert not edited["aiforge_v9_000000003"]["source_matched"]
    img = Image.open(out / cord["image_path"])
    mask = np.asarray(Image.open(out / cord["mask_path"]))
    assert img.size == (1000, 800) and mask.shape == (800, 1000)
    assert set(np.unique(mask)) == {0, 255} and mask[200:240, 100:300].all()           # nearest keeps it binary
    assert all(r["split"] == "test_t9" for r in rows)
