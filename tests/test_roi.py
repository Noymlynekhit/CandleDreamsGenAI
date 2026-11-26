import random
import re

from src.data.roi import (
    is_editable,
    perturb_number,
    plan_edit_bbox,
    plan_edits,
    size_bin,
)
from src.data.schema import FieldROI, SourceDoc


def _f(fid, text, bbox, category="total.total_price"):
    return FieldROI(field_id=fid, category=category, text=text, bbox=bbox)


# --------------------------------------------------------------------------- perturb_number
def test_perturb_number_changes_value_and_keeps_non_digit_characters():
    for seed in range(50):
        out = perturb_number("Rp 45,000", random.Random(seed))
        assert out != "Rp 45,000"
        assert out.startswith("Rp ")
        # the trailing ",000" group is never chosen when there are several groups
        assert out.endswith(",000")
        assert re.fullmatch(r"Rp \d+,000", out), out


def test_perturb_number_keeps_separators_in_dotted_format():
    for seed in range(20):
        out = perturb_number("Rp 12.500", random.Random(seed))
        assert out != "Rp 12.500"
        assert re.fullmatch(r"Rp \d+\.500", out), out


def test_perturb_number_is_deterministic_for_fixed_seed():
    a = perturb_number("Total 1,250,000", random.Random(123))
    b = perturb_number("Total 1,250,000", random.Random(123))
    assert a == b


def test_perturb_number_without_digits_is_identity():
    assert perturb_number("TAX", random.Random(0)) == "TAX"


# --------------------------------------------------------------------------- size bins
def test_size_bin_boundaries():
    assert size_bin(0) == "small"
    assert size_bin(1_499) == "small"
    assert size_bin(1_500) == "medium"
    assert size_bin(5_999) == "medium"
    assert size_bin(6_000) == "large"
    assert size_bin(500_000) == "large"


# --------------------------------------------------------------------------- is_editable
def test_is_editable_accepts_normal_amount_field():
    f = _f("d:0", "45,000", (10, 10, 110, 30))
    assert is_editable(f, 200, 400)


def test_is_editable_rejects_tiny_fields():
    too_short = _f("d:1", "45,000", (10, 10, 110, 18))   # height 8 < 10
    too_narrow = _f("d:2", "45", (10, 10, 25, 30))        # width 15 < 20
    assert not is_editable(too_short, 200, 400)
    assert not is_editable(too_narrow, 200, 400)


def test_is_editable_rejects_non_editable_category_and_empty_text():
    wrong_cat = _f("d:3", "Jl. Merdeka 1", (10, 10, 150, 30), category="store.address")
    blank = _f("d:4", "   ", (10, 10, 110, 30))
    assert not is_editable(wrong_cat, 200, 400)
    assert not is_editable(blank, 200, 400)


def test_is_editable_rejects_fields_covering_too_much_of_the_page():
    huge = _f("d:5", "45,000", (0, 0, 200, 200))          # 40000 px^2 > 0.15 * 80000
    assert not is_editable(huge, 200, 400)


# --------------------------------------------------------------------------- plan_edit_bbox
def test_plan_edit_bbox_never_shrinks_for_shorter_target():
    f = _f("d:0", "45,000", (100, 50, 160, 70))
    x0, y0, x1, y1 = plan_edit_bbox(f, "4", [f], 400)
    assert (x0, y0, x1, y1) == (100, 50, 160, 70)


def test_plan_edit_bbox_grows_for_longer_target():
    f = _f("d:0", "45,000", (100, 50, 160, 70))           # 6 chars, width 60
    x0, y0, x1, y1 = plan_edit_bbox(f, "1,234,567", [f], 400)  # 9 chars -> ratio 1.5
    assert (x0, y0, y1) == (100, 50, 70)
    assert x1 == 190                                       # 100 + ceil(60 * 1.5)


def test_plan_edit_bbox_does_not_extend_into_field_on_same_line():
    f = _f("d:0", "45,000", (100, 50, 160, 70))
    neighbour = _f("d:1", "Rp", (175, 52, 230, 68), category="sub_total.tax_price")
    x0, y0, x1, y1 = plan_edit_bbox(f, "1,234,567", [f, neighbour], 400)
    assert x1 <= 175 - 2
    assert x1 > 160  # still grows, just up to the neighbour


def test_plan_edit_bbox_ignores_neighbour_on_other_line():
    f = _f("d:0", "45,000", (100, 50, 160, 70))
    below = _f("d:1", "Rp", (175, 100, 230, 120), category="sub_total.tax_price")
    _, _, x1, _ = plan_edit_bbox(f, "1,234,567", [f, below], 400)
    assert x1 == 190


# --------------------------------------------------------------------------- plan_edits
def _doc():
    fields = [
        _f("cord:x:0:0", "Nasi Goreng", (20, 40, 140, 60), category="menu.nm"),
        _f("cord:x:0:1", "2", (150, 40, 170, 60), category="menu.cnt"),
        _f("cord:x:0:2", "45,000", (300, 40, 360, 60), category="menu.price"),
        _f("cord:x:0:3", "Es Teh", (20, 80, 100, 100), category="menu.nm"),
        _f("cord:x:0:4", "50,000", (300, 200, 360, 220), category="total.total_price"),
    ]
    return SourceDoc(doc_id="cord:x:0", dataset="cord-v2", official_split="train",
                     image_path="images/x.png", width=400, height=600, fields=fields)


def test_plan_edits_target_always_differs_from_original():
    docs = [_doc() for _ in range(30)]
    for i, d in enumerate(docs):
        d.doc_id = f"cord:x:{i}"
    plans = plan_edits(docs, seed=0)
    assert plans, "expected at least one edit plan"
    for p in plans:
        assert p.target_text != p.field.text
        ex0, ey0, ex1, ey1 = p.edit_bbox
        fx0, fy0, fx1, fy1 = p.field.bbox
        # the edit box always contains the field and only grows horizontally
        assert ex0 <= fx0 and ex1 >= fx1 and (ey0, ey1) == (fy0, fy1)


def test_plan_edits_is_deterministic_for_fixed_seed():
    docs_a = [_doc() for _ in range(10)]
    docs_b = [_doc() for _ in range(10)]
    a = [(p.doc_id, p.field.field_id, p.target_text) for p in plan_edits(docs_a, seed=7)]
    b = [(p.doc_id, p.field.field_id, p.target_text) for p in plan_edits(docs_b, seed=7)]
    assert a == b


def test_plan_edit_bbox_right_aligned_amount_grows_left():
    """A price in the right half of the page keeps its right edge (receipt layout)."""
    from src.data.roi import is_right_aligned
    f = FieldROI("d:1", "menu.price", "5,000", (300, 100, 350, 116))
    assert is_right_aligned(f, img_w=400)
    x0, y0, x1, y1 = plan_edit_bbox(f, "15,000", [], 400)
    assert x1 == 350 and x0 < 300 and (y0, y1) == (100, 116)


def test_plan_edit_bbox_right_aligned_stops_at_left_neighbour():
    f = FieldROI("d:1", "menu.price", "5,000", (300, 100, 350, 116))
    left = FieldROI("d:0", "menu.nm", "NASI GORENG PANJANG", (40, 101, 290, 115))
    x0, _, x1, _ = plan_edit_bbox(f, "1,215,000", [left], 400)
    assert x1 == 350 and x0 >= 292
