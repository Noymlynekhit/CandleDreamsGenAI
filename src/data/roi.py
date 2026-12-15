"""Pick which field to edit and what to change it to.

The selection is *attribute-controlled* (synthetic-data guide, Phase 1 steps 2-4):
field category, numeric vs. text, and ROI size bin are sampled to hit target
proportions instead of taking whatever the editor happens to succeed on. The
same (doc, field, target_text) triple is reused across edit families, which is
what makes the A-vs-B comparison paired (proposal v5, slide 9).
"""
from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.data.schema import FieldROI, SourceDoc

# CORD categories worth tampering with in a credit / expense workflow.
EDITABLE_CATEGORIES: dict[str, str] = {
    "menu.nm": "item_name",
    "menu.price": "amount",
    "menu.unitprice": "amount",
    "menu.cnt": "quantity",
    "sub_total.subtotal_price": "amount",
    "sub_total.tax_price": "amount",
    "total.total_price": "total",
    "total.cashprice": "amount",
    "total.changeprice": "amount",
    # WildReceipt (src/data/wildreceipt.py): item names excluded -- their transcriptions have spaces stripped
    "wildreceipt.Prod_price_value": "amount",
    "wildreceipt.Subtotal_value": "amount",
    "wildreceipt.Tax_value": "amount",
    "wildreceipt.Tips_value": "amount",
    "wildreceipt.Total_value": "total",
    "wildreceipt.Prod_quantity_value": "quantity",
    # SROIE (src/data/sroie.py): only the annotated total and single-price lines are known
    "sroie.total": "total",
    "sroie.amount": "amount",
}

SIZE_BINS = (("small", 0, 1_500), ("medium", 1_500, 6_000), ("large", 6_000, 10**9))  # px^2


def size_bin(area: int) -> str:
    return next(name for name, lo, hi in SIZE_BINS if lo <= area < hi)


@dataclass(frozen=True)
class EditPlan:
    doc_id: str
    field: FieldROI
    role: str          # item_name / amount / quantity / total
    size_bin: str
    target_text: str
    edit_bbox: tuple[int, int, int, int]   # region every editor may change == the label


def plan_edit_bbox(f: FieldROI, target: str, others: Sequence[FieldROI], img_w: int) -> tuple[int, int, int, int]:
    """Widen the field box so the target text fits at the *original* glyph size.

    Receipt text is near-monospace, so width scales with character count. Without
    this, a longer replacement gets a smaller font -- a visible cue a detector could
    learn instead of real tampering traces. Alignment follows the receipt layout:
    numeric fields in the right half of the page are right-aligned (prices,
    totals), so their box grows to the LEFT; everything else grows to the right.
    The box never grows into another field on the same text line.
    """
    x0, y0, x1, y1 = f.bbox
    ratio = len(target.strip()) / max(1, len(f.text.strip()))
    grow = int(np.ceil((x1 - x0) * max(1.0, ratio))) - (x1 - x0)
    if grow <= 0:
        return f.bbox

    def same_line(o: FieldROI) -> bool:
        oy0, oy1 = o.bbox[1], o.bbox[3]
        return o.field_id != f.field_id and min(y1, oy1) - max(y0, oy0) > 0.5 * min(y1 - y0, oy1 - oy0)

    if is_right_aligned(f, img_w):
        limit = max([o.bbox[2] + 2 for o in others if same_line(o) and o.bbox[2] <= x0] + [0])
        return min(x0, max(x0 - grow, limit)), y0, x1, y1
    limit = min([o.bbox[0] - 2 for o in others if same_line(o) and o.bbox[0] >= x1] + [img_w])
    return x0, y0, max(x1, min(x1 + grow, limit)), y1


def is_right_aligned(f: FieldROI, img_w: int) -> bool:
    return f.is_numeric and (f.bbox[0] + f.bbox[2]) / 2 > 0.5 * img_w


def is_editable(f: FieldROI, img_w: int, img_h: int, min_h: int = 10, max_frac: float = 0.15) -> bool:
    if f.category not in EDITABLE_CATEGORIES or not f.text.strip():
        return False
    if f.height < min_h or f.width < 2 * min_h:
        return False
    return f.area <= max_frac * img_w * img_h


# --------------------------------------------------------------------------- target text
_NUM = re.compile(r"\d+")


def perturb_number(text: str, rng: random.Random) -> str:
    """Change the value but keep the *format* (separators, digit grouping, prefix).

    "45,000" -> "48,000" / "145,000"; "Rp 12.500" -> "Rp 19.500". Format-preserving
    edits are the realistic threat (an altered amount must still parse) and keep the
    edit local, so the ROI mask stays a faithful label.
    """
    groups = list(_NUM.finditer(text))
    if not groups:
        return text
    g = groups[0] if len(groups) == 1 else rng.choice(groups[:-1] or groups)  # avoid only-cents edits
    digits = list(g.group())
    for _ in range(20):
        new = digits.copy()
        if rng.random() < 0.25 and new[0] != "0":
            new.insert(0, str(rng.randint(1, 9)))           # order-of-magnitude change
        else:
            k = rng.randrange(len(new))
            choices = [d for d in "0123456789" if d != new[k] and not (k == 0 and d == "0")]
            new[k] = rng.choice(choices)
        cand = text[: g.start()] + "".join(new) + text[g.end():]
        if cand != text:
            return cand
    return text


def replace_name(text: str, pool: Sequence[str], rng: random.Random) -> str:
    """Swap an item name for another item name of similar length from the *same split*."""
    n = len(text)
    close = [p for p in pool if p != text and 0.6 * n <= len(p) <= 1.4 * n]
    return rng.choice(close or [p for p in pool if p != text] or [text[::-1]])


def make_target_text(f: FieldROI, role: str, name_pool: Sequence[str], rng: random.Random) -> str:
    if role == "item_name" and not f.is_numeric:
        return replace_name(f.text, name_pool, rng)
    return perturb_number(f.text, rng)


# --------------------------------------------------------------------------- selection
def plan_edits(
    docs: Sequence[SourceDoc],
    seed: int,
    role_weights: dict[str, float] | None = None,
) -> list[EditPlan]:
    """One edit plan per document, with roles drawn to match ``role_weights``.

    Documents with no editable field of the drawn role fall back to any editable
    field; documents with none at all are skipped (and counted in EDA).
    """
    role_weights = role_weights or {"amount": 0.4, "total": 0.2, "item_name": 0.3, "quantity": 0.1}
    rng = random.Random(seed)
    name_pool = sorted({f.text for d in docs for f in d.fields if f.category == "menu.nm"})
    roles, weights = zip(*role_weights.items())

    plans: list[EditPlan] = []
    for d in docs:
        cands = [f for f in d.fields if is_editable(f, d.width, d.height)]
        if not cands:
            continue
        want = rng.choices(roles, weights=weights)[0]
        pick_from = [f for f in cands if EDITABLE_CATEGORIES[f.category] == want] or cands
        f = rng.choice(pick_from)
        role = EDITABLE_CATEGORIES[f.category]
        target = make_target_text(f, role, name_pool, rng)
        if target == f.text:
            continue
        plans.append(EditPlan(d.doc_id, f, role, size_bin(f.area), target,
                              plan_edit_bbox(f, target, d.fields, d.width)))
    return plans
