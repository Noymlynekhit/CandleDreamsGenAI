"""Field parsing for the extra receipt sources (src/data/wildreceipt.py, src/data/sroie.py). No downloads."""
from src.data.roi import EDITABLE_CATEGORIES, is_editable
from src.data.schema import FieldROI
from src.data.sroie import category as sroie_category
from src.data.sroie import parse_row
from src.data.wildreceipt import category as wr_category
from src.data.wildreceipt import parse_annotations


def test_wildreceipt_categories_and_editability():
    assert wr_category(15, "3.99") == "wildreceipt.Prod_price_value"
    assert wr_category(23, "�5459.10") == "wildreceipt.Total_value.nonascii"   # mojibake currency
    assert EDITABLE_CATEGORIES["wildreceipt.Total_value"] == "total"
    assert "wildreceipt.Prod_item_value" not in EDITABLE_CATEGORIES                # spaces stripped in source
    assert "wildreceipt.Total_value.nonascii" not in EDITABLE_CATEGORIES


def test_wildreceipt_quad_to_scaled_box():
    ann = [{"box": [550.0, 190.0, 937.0, 190.0, 937.0, 104.0, 550.0, 104.0], "text": "12.50", "label": 15},
           {"box": [0, 0, 1, 0, 1, 1, 0, 1], "text": "  ", "label": 25}]
    (f,) = parse_annotations(ann, "wildreceipt:train:0000", 0.5, 0.5, 800, 600)
    assert f.bbox == (275, 52, 469, 95) and f.field_id == "wildreceipt:train:0000:0"


def test_sroie_total_and_amount_lines():
    assert sroie_category("9.00", "9.00") == "sroie.total"
    assert sroie_category("RM 9.00", "9.00") == "sroie.total"
    assert sroie_category("3.50", "9.00") == "sroie.amount"
    assert sroie_category("-1.20", None) == "sroie.amount"
    assert sroie_category("TOTAL 9.00", "9.00") == "sroie.other"
    assert sroie_category("25/12/2018", "9.00") == "sroie.other"


def test_sroie_rows_scale_and_become_editable():
    fields = parse_row(["TOTAL", "9.00"], [[10, 100, 60, 115], [300, 100, 340, 116]], "9.00",
                       "sroie:train:0000", 2.0, 2.0, 1000, 2000)
    assert [f.category for f in fields] == ["sroie.other", "sroie.total"]
    total = fields[1]
    assert total.bbox == (600, 200, 680, 232)
    assert is_editable(total, 1000, 2000)
    assert not is_editable(FieldROI("x", "sroie.other", "TOTAL", (0, 0, 100, 30)), 1000, 2000)
