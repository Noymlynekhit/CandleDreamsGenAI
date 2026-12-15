"""Tests for evaluation metrics, pixel counts and dataset record selection.

Covers src/evaluation/metrics.py, the pixel_counts helper in src/evaluation/evaluate.py,
and sample_groups / load_records in src/training/dataset.py. Nothing here touches the
network or a GPU; every fixture is a tiny hand-built array or a file in tmp_path.
"""
import json
import math

import numpy as np
import pytest

from src.evaluation import metrics as M
from src.evaluation.evaluate import pixel_counts
from src.training.dataset import load_records, sample_groups

# sklearn warns (and returns NaN) when a bootstrap resample holds one class; group_bootstrap drops those.
pytestmark = pytest.mark.filterwarnings("ignore:Only one class is present")


# ============================================================================ page_score
def test_page_score_k1_is_max():
    prob = np.array([[0.1, 0.9], [0.3, 0.2]])
    assert M.page_score(prob, k=1) == pytest.approx(0.9)


@pytest.mark.parametrize("shape", [(100, 100), (2000, 1000)])
def test_page_score_fixed_k_is_independent_of_page_size(shape):
    """A 500 px edit (20 x 25) scores 1.0 at k=500 whatever the page size."""
    prob = np.zeros(shape)
    prob[10:30, 10:35] = 1.0
    assert int(prob.sum()) == 500
    assert M.page_score(prob, k=500) == 1.0


def test_page_score_k_larger_than_image_does_not_crash():
    prob = np.array([[0.0, 1.0], [0.5, 0.5]])
    assert M.page_score(prob, k=10) == pytest.approx(0.5)  # mean of all four pixels


# ============================================================================ best_f1_threshold
def test_best_f1_threshold_separable_scores_give_f1_one():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    t = M.best_f1_threshold(y, s)
    assert M.page_metrics(y, s, t)["f1"] == pytest.approx(1.0)


def test_best_f1_threshold_all_tied_returns_that_score():
    y = np.array([0, 1, 0, 1, 1, 0])
    s = np.full(6, 0.5)
    assert M.best_f1_threshold(y, s) == pytest.approx(0.5)


def test_best_f1_threshold_matches_brute_force_max_f1():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    s = rng.random(200)
    t = M.best_f1_threshold(y, s)
    brute = max(M.page_metrics(y, s, u)["f1"] for u in np.unique(s))
    assert M.page_metrics(y, s, t)["f1"] == pytest.approx(brute)


# ============================================================================ page_metrics
def test_page_metrics_ranking_keys_present_only_with_both_classes():
    both = M.page_metrics([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert {"auroc", "auprc", "tpr_at_fpr5"} <= both.keys()

    one_class = M.page_metrics([1, 1, 1], [0.1, 0.2, 0.3])
    assert "auroc" not in one_class
    assert "auprc" not in one_class
    assert "tpr_at_fpr5" not in one_class
    assert one_class["n"] == 3 and one_class["n_pos"] == 3


def test_page_metrics_fpr_fnr_on_hand_made_example():
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    s = [0.1, 0.6, 0.2, 0.3, 0.9, 0.4, 0.7, 0.8]
    m = M.page_metrics(y, s, threshold=0.5)
    # predicted positive: 0.6 (FP), 0.9, 0.7, 0.8 (TP); missed: 0.4 (FN)
    assert m["fpr"] == pytest.approx(1 / 4)
    assert m["fnr"] == pytest.approx(1 / 4)
    assert m["f1"] == pytest.approx(6 / (6 + 1 + 1))
    assert m["threshold"] == 0.5


# ============================================================================ pixel_scores
def test_pixel_scores_authentic_page_returns_only_fp_rate():
    prob = np.zeros((10, 10))
    prob[0, :] = 0.9                                  # 10 of 100 pixels above 0.5
    out = M.pixel_scores(prob, None)
    assert set(out) == {"fp_pixel_rate"}
    assert out["fp_pixel_rate"] == pytest.approx(0.1)


def test_pixel_scores_perfect_prediction_gives_f1_and_iou_one():
    mask = np.zeros((4, 4), np.float32)
    mask[:2, :2] = 1
    out = M.pixel_scores(mask.copy(), mask)           # prob == mask, so pred == gt
    assert out["pixel_f1"] == pytest.approx(1.0)
    assert out["iou"] == pytest.approx(1.0)
    assert out["hit"] == 1.0


def test_pixel_scores_disjoint_prediction_gives_zero_and_no_hit():
    mask = np.zeros((4, 4), np.float32)
    mask[3, 3] = 1
    prob = np.zeros((4, 4))
    prob[0, 0] = 1.0
    out = M.pixel_scores(prob, mask)
    assert out["pixel_f1"] == 0.0
    assert out["iou"] == 0.0
    assert out["hit"] == 0.0


# ============================================================================ group_bootstrap
def test_group_bootstrap_len_stat_has_finite_ci():
    groups = ["a", "a", "b"]
    res = M.group_bootstrap(groups, lambda idx: float(len(idx)), n_boot=300, seed=2)
    assert res["point"] == 3.0
    assert math.isfinite(res["ci_low"]) and math.isfinite(res["ci_high"])
    assert 2.0 <= res["ci_low"] <= res["ci_high"] <= 4.0
    assert res["n_boot_ok"] == 300


def test_group_bootstrap_resamples_whole_groups_only():
    """Group 'a' (indices 0, 1) is drawn as a unit, so 0 and 1 always appear equally often.
    With two unique groups the resample length is 4 (aa), 3 (ab/ba) or 2 (bb)."""
    groups = ["a", "a", "b"]
    seen = []

    def stat(idx):
        seen.append(np.sort(idx))
        return float(len(idx))

    M.group_bootstrap(groups, stat, n_boot=300, seed=1)
    assert len(seen) == 301                            # point estimate + 300 resamples
    for idx in seen[1:]:
        assert np.count_nonzero(idx == 0) == np.count_nonzero(idx == 1)
    assert {len(idx) for idx in seen[1:]} == {2, 3, 4}


def test_group_bootstrap_skips_resamples_where_stat_raises_valueerror():
    calls = {"n": 0}

    def flaky(idx):
        calls["n"] += 1
        if calls["n"] % 2 == 0:
            raise ValueError("single class")
        return 1.0

    res = M.group_bootstrap(["a", "b", "c"], flaky, n_boot=20, seed=0)
    assert res["n_boot_ok"] == 10
    assert res["ci_low"] == 1.0 and res["ci_high"] == 1.0


# ============================================================================ paired_auroc_diff_ci
def test_paired_auroc_diff_identical_scores_is_zero_with_zero_ci():
    y = [0, 1, 0, 1]
    s = [0.1, 0.8, 0.4, 0.6]
    res = M.paired_auroc_diff_ci(y, s, s, ["g1", "g2", "g3", "g4"], n_boot=200, seed=0)
    assert res["point"] == 0.0
    assert res["ci_low"] == 0.0
    assert res["ci_high"] == 0.0


# ============================================================================ evaluate.pixel_counts
def _grid_example():
    prob = np.array([
        [0.9, 0.9, 0.2, 0.0],
        [0.9, 0.4, 0.0, 0.0],
        [0.0, 0.0, 0.7, 0.0],
        [0.0, 0.0, 0.0, 0.1],
    ])
    mask = np.zeros((4, 4), np.float32)
    mask[:2, :2] = 1                                  # ground truth: top-left 2x2
    return prob, mask


def test_pixel_counts_tp_fp_fn_at_two_thresholds():
    prob, mask = _grid_example()
    grid = np.array([0.5, 0.3])
    counts = pixel_counts(prob, mask, grid)
    assert counts.shape == (2, 3)
    # thr 0.5 predicts {(0,0),(0,1),(1,0),(2,2)}: tp=3, fp=1 (2,2), fn=1 (1,1)
    assert counts[0].tolist() == [3, 1, 1]
    # thr 0.3 also predicts (1,1): tp=4, fp=1, fn=0
    assert counts[1].tolist() == [4, 1, 0]


def test_pixel_counts_mask_none_has_no_tp_or_fn():
    prob, _ = _grid_example()
    grid = np.array([0.3, 0.5])
    counts = pixel_counts(prob, None, grid)
    assert np.all(counts[:, 0] == 0)                  # tp
    assert np.all(counts[:, 2] == 0)                  # fn
    assert counts[:, 1].tolist() == [5, 4]            # fp = number of predicted pixels


# ============================================================================ dataset.sample_groups
def _records(group_sizes):
    out, n = [], 0
    for g, size in group_sizes.items():
        for _ in range(size):
            out.append({"sample_id": f"s{n:03d}", "group_id": g})
            n += 1
    return out


def test_sample_groups_never_splits_a_group():
    sizes = {"g1": 3, "g2": 2, "g3": 4, "g4": 1, "g5": 2, "g6": 3}
    recs = _records(sizes)
    out = sample_groups(recs, max_records=6, seed=0)
    counts = {}
    for r in out:
        counts[r["group_id"]] = counts.get(r["group_id"], 0) + 1
    for g, n_out in counts.items():
        assert n_out == sizes[g], f"group {g} was split: {n_out} of {sizes[g]}"


def test_sample_groups_respects_max_records():
    recs = _records({f"g{i}": 1 for i in range(20)})
    assert len(sample_groups(recs, max_records=5, seed=0)) == 5


def test_sample_groups_oversized_first_group_is_kept_whole():
    """If the first group alone exceeds max_records it is still returned whole, and nothing else fits."""
    recs = _records({f"g{i}": 7 for i in range(4)})
    out = sample_groups(recs, max_records=5, seed=0)
    assert len(out) == 7
    assert len({r["group_id"] for r in out}) == 1


def test_sample_groups_is_deterministic():
    recs = _records({f"g{i}": (i % 3) + 1 for i in range(15)})
    a = [r["sample_id"] for r in sample_groups(recs, max_records=10, seed=7)]
    b = [r["sample_id"] for r in sample_groups(recs, max_records=10, seed=7)]
    assert a == b


# ============================================================================ dataset.load_records
def _write_metadata(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "metadata.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return root


def _row(sid, split, label, editor, group="g0", pair_complete=True):
    return {"sample_id": sid, "doc_id": f"doc:{group}", "group_id": group, "split": split,
            "label": label, "editor": editor, "pair_complete": pair_complete}


def test_load_records_unknown_editor_raises(tmp_path):
    root = _write_metadata(tmp_path / "data", [
        _row("a0", "dev", "authentic", "none"),
        _row("t0", "dev", "tampered", "text_rerender"),
    ])
    with pytest.raises(ValueError, match="Fix train_editors"):
        load_records(root, "dev", editors=["glyph_fallback"])


def test_load_records_known_editor_returns_its_tampered_pages(tmp_path):
    root = _write_metadata(tmp_path / "data", [
        _row("a0", "dev", "authentic", "none"),
        _row("t0", "dev", "tampered", "text_rerender"),
        _row("t1", "dev", "tampered", "other_editor"),
    ])
    out = load_records(root, "dev", editors=["text_rerender"])
    assert {r["sample_id"] for r in out} == {"a0", "t0"}


def test_load_records_editor_check_is_scoped_to_requested_split(tmp_path):
    root = _write_metadata(tmp_path / "data", [
        _row("a0", "dev", "authentic", "none"),
        _row("t_train", "train", "tampered", "anytext"),
    ])
    with pytest.raises(ValueError):
        load_records(root, "dev", editors=["anytext"])


def test_sample_groups_keeps_filling_after_an_overflowing_group():
    from src.training.dataset import sample_groups
    recs = [{"group_id": g, "i": i} for g, n in (("big", 4), ("big2", 4), ("small", 1)) for i in range(n)]
    for seed in range(20):
        out = sample_groups(recs, 5, seed=seed)
        assert len(out) == 5       # a 4-group + the 1-group always fit


def test_load_records_exclude_docs_drops_every_variant_of_banned_receipt(tmp_path):
    root = _write_metadata(tmp_path / "data", [
        _row("a0", "train", "authentic", "none", group="g0"),
        _row("t0", "train", "tampered", "text_rerender", group="g0"),
        _row("a1", "train", "authentic", "none", group="g1"),
        _row("t1", "train", "tampered", "text_rerender", group="g1"),
    ])
    out = load_records(root, "train", exclude_docs={"doc:g0"})
    assert {r["sample_id"] for r in out} == {"a1", "t1"}


# ============================================================================ fpr_threshold (docs/threshold_rule.md)
def test_fpr_threshold_flags_at_most_k_authentic_pages():
    y = np.array([0] * 51 + [1] * 10)
    s = np.concatenate([np.linspace(0.0, 0.9, 51), np.ones(10)])
    thr = M.fpr_threshold(y, s, 0.05)                       # k = floor(0.05 * 51) = 2
    assert int((s[y == 0] >= thr).sum()) == 2
    assert thr > np.sort(s[y == 0])[::-1][2]                 # strictly above the 3rd-highest authentic score


def test_fpr_threshold_ignores_edited_pages_and_ties():
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.5, 0.5, 0.5, 0.1, 1.0, 0.2])
    thr = M.fpr_threshold(y, s, 0.25)                       # k = 1, but the top authentic scores tie
    assert int((s[y == 0] >= thr).sum()) == 0                # ties are never split: flags none rather than 3
    assert M.fpr_threshold(y, s, 0.25) == M.fpr_threshold(y, np.where(y == 1, 0.0, s), 0.25)


def test_fpr_threshold_zero_target_is_above_every_authentic_score():
    y = np.array([0, 0, 1])
    s = np.array([0.3, 0.7, 0.7])
    assert M.fpr_threshold(y, s, 0.0) > 0.7
