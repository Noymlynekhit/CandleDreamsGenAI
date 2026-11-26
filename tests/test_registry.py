import pytest

from src.data.registry import assert_no_leakage, assign_splits, group_near_duplicates, hamming
from src.data.schema import SourceDoc


def _doc(i, phash=None, official="train", group=None):
    return SourceDoc(
        doc_id=f"cord:train:{i:04d}", dataset="cord-v2", official_split=official,
        image_path=f"images/{i}.png", width=100, height=100, phash=phash, group_id=group,
    )


# --------------------------------------------------------------------------- hamming
def test_hamming_counts_differing_bits():
    assert hamming("0", "0") == 0
    assert hamming("0", "1") == 1
    assert hamming("ff", "00") == 8
    assert hamming("0" * 64, "f" * 64) == 256


# --------------------------------------------------------------------------- grouping
def test_group_near_duplicates_merges_identical_and_separates_distant():
    a = _doc(0, phash="a" * 64)
    b = _doc(1, phash="a" * 64)                  # identical pHash -> same group
    c = _doc(2, phash="0" * 64)                  # 128 bits away -> different group
    d = _doc(3, phash="a" * 63 + "b")            # 1 bit away from a -> same group
    group_near_duplicates([a, b, c, d])

    assert a.group_id == b.group_id == d.group_id
    assert c.group_id != a.group_id


def test_group_near_duplicates_ignores_docs_without_phash():
    a, b = _doc(0, phash=None), _doc(1, phash=None)
    group_near_duplicates([a, b])
    assert a.group_id != b.group_id


# --------------------------------------------------------------------------- splits
def _groups(n, official=None):
    docs = []
    for i in range(n):
        off = "test" if official and i in official else "train"
        docs.append(_doc(i, official=off, group=f"g{i:05d}"))
    return docs


def test_assign_splits_is_deterministic_and_order_independent():
    docs = _groups(60)
    first = assign_splits(docs)
    second = assign_splits(docs)
    reversed_order = assign_splits(list(reversed(docs)))
    assert first == second == reversed_order


def test_assign_splits_gives_every_group_exactly_one_valid_split():
    docs = _groups(80)
    out = assign_splits(docs)
    assert set(out) == {d.group_id for d in docs}
    assert set(out.values()) <= {"train", "dev", "test_id"}


def test_assign_splits_sends_official_test_groups_to_test_id():
    docs = _groups(120, official={3, 17, 42})
    # one group has two members, one of which is official test: whole group goes to test_id
    extra = _doc(999, official="test", group="g00005")
    docs.append(extra)
    out = assign_splits(docs)

    test_groups = {g for g, s in out.items() if s == "test_id"}
    assert test_groups == {"g00003", "g00017", "g00042", "g00005"}
    # no other group may land in test_id when the dataset ships its own test split
    assert all(out[g] in {"train", "dev"} for g in out if g not in test_groups)


def test_assign_splits_without_official_test_uses_all_three_splits():
    docs = _groups(200)
    out = assign_splits(docs)
    assert set(out.values()) == {"train", "dev", "test_id"}
    counts = {s: list(out.values()).count(s) for s in ("train", "dev", "test_id")}
    # default 70/15/15 with 200 groups: each split should be well populated
    assert counts["train"] > counts["dev"] and counts["train"] > counts["test_id"]
    assert counts["dev"] > 0 and counts["test_id"] > 0


# --------------------------------------------------------------------------- leakage
def test_assert_no_leakage_raises_when_group_spans_two_splits():
    records = [
        {"group_id": "g1", "doc_id": "d1", "split": "train"},
        {"group_id": "g1", "doc_id": "d2", "split": "dev"},
    ]
    with pytest.raises(AssertionError, match="LEAKAGE"):
        assert_no_leakage(records)


def test_assert_no_leakage_raises_when_doc_spans_two_splits():
    records = [
        {"group_id": "g1", "doc_id": "d1", "split": "train"},
        {"group_id": "g2", "doc_id": "d1", "split": "test_id"},
    ]
    with pytest.raises(AssertionError):
        assert_no_leakage(records)


def test_assert_no_leakage_passes_on_clean_records():
    records = [
        {"group_id": "g1", "doc_id": "d1", "split": "train"},
        {"group_id": "g1", "doc_id": "d1", "split": "train"},   # same group, same split is fine
        {"group_id": "g2", "doc_id": "d2", "split": "dev"},
        {"group_id": "g3", "doc_id": "d3", "split": "test_id"},
    ]
    assert_no_leakage(records)
