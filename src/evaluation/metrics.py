"""Evaluation metrics (proposal v5, slide 16).

Positive class = tampered. Two levels:
  * page level   -- score = top-k mean of the pixel probability map; AUROC (primary),
                    AUPRC, TPR at a fixed FPR, F1 at a dev-calibrated threshold;
  * pixel level  -- on tampered pages: per-image F1 and IoU of the thresholded map
                    against the semantic mask, averaged over images (so small ROIs
                    count as much as large ones); on authentic pages: false-positive
                    pixel rate.
Uncertainty: bootstrap that resamples *groups* (all variants of a receipt move
together), and a paired version for "system X minus system Y" on the same pages.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


# ----------------------------------------------------------------------------- page level
def page_score(prob: np.ndarray, k: int = 500) -> float:
    """Mean of the ``k`` highest pixel probabilities.

    Max-pooling is noisy (one hot pixel decides); a full-page mean drowns a 100x20
    ROI in a 1M-pixel page. A FIXED k (not a fraction of the page) keeps the score
    independent of page size: a fully detected 2,000 px edit scores the same on a
    short and a tall receipt. k = 500 px is about a quarter of the smallest
    expected edit; tune it on dev only.
    """
    flat = prob.ravel()
    k = min(k, len(flat))
    return float(np.partition(flat, -k)[-k:].mean())


def tpr_at_fpr(y: np.ndarray, s: np.ndarray, fpr_target: float = 0.05) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold maximising F1 -- computed on DEV only, then frozen for test.

    Uses sklearn's precision-recall curve, which only places thresholds at
    distinct score values, so tied scores are never split apart (a saturated
    baseline cannot claim an F1 it would not achieve with ``score >= thr``).
    """
    from sklearn.metrics import precision_recall_curve

    p, r, thr = precision_recall_curve(np.asarray(y), np.asarray(s, float))
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


def fpr_threshold(y: np.ndarray, s: np.ndarray, target_fpr: float = 0.05) -> float:
    """Dev-only threshold with dev FPR <= ``target_fpr`` (docs/threshold_rule.md).

    Uses authentic pages only: with n of them, k = floor(target_fpr * n); the threshold is the
    smallest float strictly above the (k+1)-th highest authentic score, so ``score >= thr`` flags
    at most k authentic pages (ties at that score are not flagged)."""
    neg = np.sort(np.asarray(s, float)[np.asarray(y) == 0])[::-1]
    if len(neg) == 0:
        raise ValueError("fpr_threshold needs authentic pages")
    k = int(np.floor(target_fpr * len(neg) + 1e-9))
    if k >= len(neg):
        return float(-np.inf)
    return float(np.nextafter(neg[k], np.inf))


def page_metrics(y: Sequence[int], s: Sequence[float], threshold: float | None = None) -> dict[str, float]:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    out = {"n": int(len(y)), "n_pos": int(y.sum())}
    if 0 < y.sum() < len(y):
        out.update(auroc=float(roc_auc_score(y, s)), auprc=float(average_precision_score(y, s)),
                   tpr_at_fpr5=tpr_at_fpr(y, s, 0.05))
    if threshold is not None:
        pred = s >= threshold
        tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
        out.update(threshold=threshold, f1=2 * tp / max(1, 2 * tp + fp + fn),
                   fpr=fp / max(1, int((y == 0).sum())), fnr=fn / max(1, int(y.sum())))
    return out


# ----------------------------------------------------------------------------- pixel level
def pixel_scores(prob: np.ndarray, mask: np.ndarray | None, thr: float = 0.5) -> dict[str, float]:
    pred = prob >= thr
    if mask is None or not mask.any():           # authentic page
        return {"fp_pixel_rate": float(pred.mean())}
    gt = mask > 0
    tp = float((pred & gt).sum())
    fp = float((pred & ~gt).sum())
    fn = float((~pred & gt).sum())
    return {"pixel_f1": 2 * tp / max(1.0, 2 * tp + fp + fn), "iou": tp / max(1.0, tp + fp + fn),
            "hit": float(tp > 0)}            # "did any predicted pixel land on the edit?"


# ----------------------------------------------------------------------------- uncertainty
def group_bootstrap(groups: Sequence[str], stat: Callable[[np.ndarray], float],
                    n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict[str, float]:
    """Percentile CI of ``stat(indices)`` resampling whole groups with replacement."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    point = stat(np.arange(len(groups)))
    vals = []
    import warnings

    with warnings.catch_warnings():  # one-class resamples: sklearn warns + returns NaN -> discarded below
        warnings.simplefilter("ignore")
        for _ in range(n_boot):
            idx = np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
            try:
                v = stat(idx)
            except ValueError:          # older sklearn raises instead
                continue
            if np.isfinite(v):
                vals.append(v)
    lo, hi = (np.quantile(vals, [alpha / 2, 1 - alpha / 2]) if vals else (np.nan, np.nan))
    return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi), "n_boot_ok": len(vals)}


def auroc_ci(y, s, groups, **kw) -> dict[str, float]:
    y, s = np.asarray(y), np.asarray(s, float)
    return group_bootstrap(groups, lambda i: roc_auc_score(y[i], s[i]), **kw)


def paired_auroc_diff_ci(y, s_a, s_b, groups, **kw) -> dict[str, float]:
    """CI for AUROC(B) - AUROC(A) on the *same* pages -- the H2 test statistic."""
    y, a, b = np.asarray(y), np.asarray(s_a, float), np.asarray(s_b, float)
    return group_bootstrap(groups, lambda i: roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]), **kw)
