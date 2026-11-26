from src.utils.geometry import clip_bbox, context_window, iou, pad_bbox, quad_to_bbox, union_bbox


def test_quad_to_bbox_floors_min_and_ceils_max():
    quad = {"x1": 10.2, "y1": 20.0, "x2": 20.7, "y2": 20.5, "x3": 20.7, "y3": 30.9, "x4": 10.2, "y4": 30.9}
    assert quad_to_bbox(quad) == (10, 20, 21, 31)


def test_union_bbox_covers_all_boxes():
    assert union_bbox([(5, 5, 10, 10), (0, 8, 3, 20), (7, 1, 12, 6)]) == (0, 1, 12, 20)


def test_pad_bbox_clips_at_image_borders():
    # padding past the top-left corner is clipped to 0
    assert pad_bbox((0, 0, 10, 10), 5, 100, 100) == (0, 0, 15, 15)
    # padding past the bottom-right corner is clipped to the image size
    assert pad_bbox((90, 90, 100, 100), 5, 100, 100) == (85, 85, 100, 100)
    # interior box grows symmetrically
    assert pad_bbox((40, 40, 60, 60), 5, 100, 100) == (35, 35, 65, 65)


def test_clip_bbox_never_leaves_image():
    assert clip_bbox((-5, -5, 300, 300), 200, 100) == (0, 0, 200, 100)


def test_iou_identical_is_one():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_disjoint_is_zero():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_partial_overlap():
    # intersection 5*10=50, union 100+100-50=150
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9


def _inside(win, w, h):
    x0, y0, x1, y1 = win
    return 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h


def test_context_window_centred_and_inside_image():
    win = context_window((450, 350, 550, 450), 1000, 800, 256)
    # ROI centre (500, 400); half window 128
    assert win == (372, 272, 628, 528)
    assert _inside(win, 1000, 800)


def test_context_window_shifted_not_shrunk_near_corners():
    size = 512
    tl = context_window((0, 0, 20, 20), 1000, 800, size)
    assert tl == (0, 0, size, size)

    br = context_window((980, 780, 1000, 800), 1000, 800, size)
    assert br == (1000 - size, 800 - size, 1000, 800)
    assert br[2] - br[0] == size and br[3] - br[1] == size


def test_context_window_is_image_extent_when_image_smaller_than_window():
    assert context_window((10, 10, 20, 20), 300, 200, 512) == (0, 0, 300, 200)
