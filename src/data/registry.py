"""Source registry: near-duplicate grouping, group-level splits, leakage assertion.

Leakage rule (proposal v5, slide 14): every variant of a receipt -- authentic,
traditional edit, generative edit -- inherits the *group* of its source, and
splits are assigned per group, never per sample. Near-duplicate sources (same
receipt photographed twice, same template + same items) are merged into one
group via perceptual-hash clustering *before* any synthetic data is created.

``assert_no_leakage`` is called by the training entry point and refuses to start
if any group appears in more than one split.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path

from src.data.schema import FieldROI, SourceDoc
from src.utils.io import read_jsonl, write_jsonl

DEFAULT_SPLIT = {"train": 0.70, "dev": 0.15, "test_id": 0.15}


# --------------------------------------------------------------------------- hashing
def compute_phash(image_path: Path, hash_size: int = 16) -> str:
    import imagehash
    from PIL import Image

    with Image.open(image_path) as im:
        return str(imagehash.phash(im.convert("L"), hash_size=hash_size))


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def group_near_duplicates(docs: Sequence[SourceDoc], max_hamming: int = 24) -> list[SourceDoc]:
    """Assign ``group_id`` by single-linkage clustering on pHash distance.

    O(n^2) is fine for a few thousand receipts (CORD: 1,000). ``max_hamming`` is in
    bits out of 256 (hash_size=16); 24 (~9%) catches re-photographed receipts while
    keeping distinct receipts of one store layout apart. EDA reports the cluster
    size distribution, so the threshold is auditable.
    """
    uf = _UnionFind(len(docs))
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            if docs[i].phash and docs[j].phash and hamming(docs[i].phash, docs[j].phash) <= max_hamming:
                uf.union(i, j)
    for i, d in enumerate(docs):
        d.group_id = f"g{uf.find(i):05d}"
    return list(docs)


# --------------------------------------------------------------------------- splits
def _bucket(group_id: str, salt: str) -> float:
    """Deterministic uniform [0,1) from the group id -- independent of ordering."""
    return int(hashlib.sha256(f"{salt}:{group_id}".encode()).hexdigest()[:12], 16) / 16**12


def assign_splits(
    docs: Iterable[SourceDoc],
    ratios: dict[str, float] | None = None,
    salt: str = "finshield-v1",
    respect_official_test: bool = True,
) -> dict[str, str]:
    """Return ``group_id -> split``.

    If ``respect_official_test`` and any member of a group is in the dataset's
    official test split, the whole group goes to ``test_id`` -- so our numbers stay
    comparable with published CORD results and nobody tunes on the official test.
    """
    ratios = ratios or DEFAULT_SPLIT
    assert abs(sum(ratios.values()) - 1.0) < 1e-6, ratios
    groups: dict[str, list[SourceDoc]] = defaultdict(list)
    for d in docs:
        assert d.group_id, f"{d.doc_id} has no group_id; run group_near_duplicates first"
        groups[d.group_id].append(d)

    official = {m.official_split for ms in groups.values() for m in ms} if respect_official_test else set()
    has_official_test = "test" in official
    has_official_val = "validation" in official
    # When the dataset ships its own splits, they win (comparability with published
    # work; CORD -> 800/100/100): official test -> test_id, official validation -> dev.
    # A group touching several official splits takes the most held-out one.
    # Only the remaining groups are divided with (renormalised) ratios.
    pool = {k: v for k, v in ratios.items()
            if not (has_official_test and k == "test_id") and not (has_official_val and k == "dev")}
    total = sum(pool.values())
    names, cum, acc = list(pool), [], 0.0
    for k in names:
        acc += pool[k] / total
        cum.append(acc)
    cum[-1] = 1.0 + 1e-12  # guard against float round-off

    out: dict[str, str] = {}
    for gid, members in groups.items():
        if has_official_test and any(m.official_split == "test" for m in members):
            out[gid] = "test_id"
            continue
        if has_official_val and any(m.official_split == "validation" for m in members):
            out[gid] = "dev"
            continue
        u = _bucket(gid, salt)
        out[gid] = next(n for n, c in zip(names, cum) if u < c)
    return out


def assert_no_leakage(records: Iterable[dict]) -> None:
    """Hard stop if a group (or a source doc) spans more than one split."""
    seen_g: dict[str, str] = {}
    seen_d: dict[str, str] = {}
    for r in records:
        for key, seen in ((r["group_id"], seen_g), (r["doc_id"], seen_d)):
            prev = seen.setdefault(key, r["split"])
            if prev != r["split"]:
                raise AssertionError(f"LEAKAGE: {key} appears in both '{prev}' and '{r['split']}'")


# --------------------------------------------------------------------------- io
def load_sources(path: Path) -> list[SourceDoc]:
    docs = []
    for row in read_jsonl(path):
        row["fields"] = [FieldROI(**{**f, "bbox": tuple(f["bbox"])}) for f in row["fields"]]
        docs.append(SourceDoc(**row))
    return docs


def main() -> None:
    ap = argparse.ArgumentParser(description="Hash, group and split source documents.")
    ap.add_argument("--sources", type=Path, required=True, help="sources.jsonl from a loader")
    ap.add_argument("--out", type=Path, required=True, help="registry.jsonl to write")
    ap.add_argument("--max-hamming", type=int, default=24)
    ap.add_argument("--group-prefix", default="",
                    help="prefix for group ids (e.g. 'wr-') so registries of several datasets can be merged")
    ap.add_argument("--ratios", default=None, help="e.g. train=0.85,dev=0.15 (default 0.70/0.15/0.15)")
    ap.add_argument("--ignore-official-test", action="store_true",
                    help="split every group by --ratios, ignoring the dataset's own test split")
    args = ap.parse_args()

    root = args.sources.parent
    docs = load_sources(args.sources)
    for d in docs:
        d.phash = compute_phash(root / d.image_path)
    group_near_duplicates(docs, args.max_hamming)
    for d in docs:
        d.group_id = f"{args.group_prefix}{d.group_id}"
    ratios = {k: float(v) for k, v in (kv.split("=") for kv in args.ratios.split(","))} if args.ratios else None
    split_of = assign_splits(docs, ratios, respect_official_test=not args.ignore_official_test)
    rows = [{**asdict(d), "split": split_of[d.group_id]} for d in docs]
    write_jsonl(args.out, rows)
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["split"]] += 1
    sizes = sorted((sum(1 for d in docs if d.group_id == g) for g in split_of), reverse=True)
    print(f"{len(rows)} docs, {len(split_of)} groups -> {dict(counts)}; largest groups: {sizes[:5]}")
    if sizes and sizes[0] >= 5 and sizes[0] > 0.02 * len(docs):
        print(f"WARNING: a near-duplicate group holds {sizes[0]} docs (>2%): single-linkage chaining? "
              f"Inspect it and consider a lower --max-hamming.")


if __name__ == "__main__":
    main()
