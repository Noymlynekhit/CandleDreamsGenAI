"""Tests for the manual-audit sampler and scorer (src/evaluation/audit.py). CPU only, synthetic data."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation.audit import LABEL_KEYS, score, stratified_sample, waterfill


def test_waterfill_equal_when_room():
    assert waterfill({"a": 100, "b": 100, "c": 100, "d": 100}, 200) == {"a": 50, "b": 50, "c": 50, "d": 50}


def test_waterfill_caps_small_group_and_redistributes():
    alloc = waterfill({"small": 23, "b": 300, "c": 200, "d": 221}, 200)
    assert alloc["small"] == 23 and sum(alloc.values()) == 200
    assert max(alloc[k] for k in "bcd") - min(alloc[k] for k in "bcd") <= 1


def test_waterfill_never_exceeds_pool():
    assert waterfill({"a": 3, "b": 2}, 50) == {"a": 3, "b": 2}


def _pool(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"sample_id": [f"s{i}" for i in range(n)],
                         "editor": rng.choice(["text_rerender", "glyph_sdxl_inpaint"], n),
                         "readable": rng.random(n) < 0.7,
                         "role": rng.choice(["amount", "total", "item_name"], n),
                         "size_bin": rng.choice(["small", "large"], n)})


def test_stratified_sample_is_reproducible_blinded_and_weighted():
    pool = _pool()
    a, b = stratified_sample(pool, 80, seed=0), stratified_sample(pool, 80, seed=0)
    assert a.sample_id.tolist() == b.sample_id.tolist()
    assert len(a) == 80 and a.sample_id.is_unique
    assert a.item_id.tolist() == [f"Q{i:03d}" for i in range(1, 81)]
    # inverse-probability weights recover the pool size of each sampled stratum
    w = a.groupby("stratum").apply(lambda g: (1 / g.incl_prob).sum(), include_groups=False)
    assert np.allclose(w.to_numpy(), a.groupby("stratum").stratum_N.first().loc[w.index].to_numpy())


def _key():
    return pd.DataFrame({"item_id": ["Q001", "Q002", "Q003", "Q004"],
                         "editor": ["text_rerender", "text_rerender", "glyph_sdxl_inpaint", "glyph_sdxl_inpaint"],
                         "readable": [True, False, True, False], "incl_prob": [0.5, 1.0, 0.25, 1.0]})


def _ratings(rater, labels, artifacts):
    return pd.DataFrame({"item_id": ["Q001", "Q002", "Q003", "Q004"], "rater": rater,
                         "label": labels, "artifact": artifacts, "note": ""})


def test_score_perfect_agreement():
    labels = ["correct", "garbled", "correct", "erased"]
    r = pd.concat([_ratings("x", labels, [False, True, False, True]),
                   _ratings("y", labels, [False, True, False, True])])
    res = score(_key(), r)
    assert res["kappa_label"]["kappa"] == pytest.approx(1.0)
    assert res["kappa_label"]["agreement"] == 1.0
    assert res["n_disagree_unresolved"] == 0
    cell = res["label_rates"]["glyph_sdxl_inpaint|unreadable"]
    assert cell["sample_share"]["erased"] == 1.0 and set(cell["sample_share"]) == set(LABEL_KEYS)


def test_score_disagreement_and_adjudication():
    r = pd.concat([_ratings("x", ["correct", "garbled", "correct", "erased"], [False] * 4),
                   _ratings("y", ["correct", "wrong", "correct", "erased"], [False] * 4)])
    res = score(_key(), r)
    assert res["kappa_label"]["agreement"] == 0.75 and res["n_disagree_unresolved"] == 1
    adj = pd.DataFrame({"item_id": ["Q002"], "label": ["wrong"]})
    res2 = score(_key(), r, adj)
    assert res2["n_disagree_unresolved"] == 0
    assert res2["label_rates"]["text_rerender|unreadable"]["sample_share"]["wrong"] == 1.0


def test_score_single_rater_is_descriptive_only():
    res = score(_key(), _ratings("x", ["correct", "garbled", "correct", "erased"], [False] * 4))
    assert "kappa_label" not in res and res["raters"] == ["x"]
