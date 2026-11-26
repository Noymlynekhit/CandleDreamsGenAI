import json

from src.data.cord import parse_ground_truth


def _quad(x0, y0, x1, y1):
    return {"x1": x0, "y1": y0, "x2": x1, "y2": y0, "x3": x1, "y3": y1, "x4": x0, "y4": y1}


def _gt(size_meta=(200, 400)):
    return {
        "meta": {"version": "v2", "image_size": {"width": size_meta[0], "height": size_meta[1]}},
        "valid_line": [
            {
                "category": "menu.nm",
                "words": [
                    {"text": "Nasi", "quad": _quad(10, 20, 50, 30)},
                    {"text": "Goreng", "quad": _quad(60, 22, 90, 32)},
                ],
            },
            {
                "category": "menu.price",
                "words": [{"text": "", "quad": _quad(10, 100, 20, 110)},
                          {"text": "   ", "quad": _quad(30, 100, 40, 110)}],
            },
        ],
    }


def test_parse_ground_truth_returns_union_bbox_and_joined_text():
    fields = parse_ground_truth(_gt(), "cord:train:0000", 200, 400)
    assert len(fields) == 1  # the all-empty line is skipped
    f = fields[0]
    assert f.bbox == (10, 20, 90, 32)
    assert f.text == "Nasi Goreng"
    assert f.category == "menu.nm"
    assert f.field_id == "cord:train:0000:0"


def test_parse_ground_truth_accepts_json_string():
    fields = parse_ground_truth(json.dumps(_gt()), "d", 200, 400)
    assert len(fields) == 1 and fields[0].text == "Nasi Goreng"


def test_parse_ground_truth_rescales_when_image_size_differs_from_meta():
    # annotations were written for a 400x800 image; the shipped image is 200x400
    fields = parse_ground_truth(_gt(size_meta=(400, 800)), "d", 200, 400)
    assert len(fields) == 1
    # raw union (10,20,90,32) scaled by 0.5 in both axes
    assert fields[0].bbox == (5, 10, 45, 16)


def test_parse_ground_truth_skips_lines_whose_words_are_all_empty():
    gt = {"meta": {"image_size": {"width": 100, "height": 100}},
          "valid_line": [{"category": "menu.nm",
                          "words": [{"text": "  ", "quad": _quad(1, 1, 5, 5)}]}]}
    assert parse_ground_truth(gt, "d", 100, 100) == []


def test_parse_ground_truth_maps_boxes_into_width_normalised_frame():
    # page shipped at 200x400 (= meta), resized to 1000 px wide -> x5 in both axes
    from src.data.cord import normalised_size

    nw, nh = normalised_size(200, 400, 1000)
    assert (nw, nh) == (1000, 2000)
    fields = parse_ground_truth(_gt(), "d", 200, 400, nw, nh)
    assert fields[0].bbox == (50, 100, 450, 160)


def test_normalised_size_none_keeps_native():
    from src.data.cord import normalised_size

    assert normalised_size(864, 1296, None) == (864, 1296)
