# Page-threshold rule (written 15 Dec 2026, before any re-scoring)

Revision notes, experiment 3: "dev-only threshold rule, written down before re-scoring".
This file is committed before `scripts/rescore_threshold_rule.py` is run, so the rule cannot
have been chosen by looking at its test results.

## Problem with the old rule
Page thresholds were chosen by maximising F1 on dev. SegFormer page scores saturate: 79-92% of
edited dev pages score exactly 1.0, so best-F1 always picks the threshold 1.0. That gives
0 dev false alarms but is fragile: on T1-AnyText the same thresholds gave 2-6% false alarms
and the miss rate is whatever share of edits happens to reach exactly 1.0.

## The rule
For every model, the page threshold is fit on the **dev authentic pages only**:

- Target false-alarm rate **alpha = 0.05** (matches the TPR @ 5% FPR we already report).
- Let `n` = number of dev authentic pages and `k = floor(alpha * n)`. Sort their scores in
  descending order, `a[0] >= a[1] >= ...`. Threshold `t` = the smallest float strictly
  above `a[k]`; a page is flagged when `score >= t`.
  So at most `k` dev authentic pages are flagged (dev FPR <= alpha). With 51 dev authentic
  pages, `k = 2`.
- Edited pages play no role in the threshold. The pixel threshold is unchanged
  (best mean pixel F1 on dev edits).
- Test splits always reuse the dev threshold (`--threshold-from`), as before.

## Why this rule
- The operating point of a review tool is its false-alarm budget, and an FPR target does not
  depend on how many edits a set contains.
- It cannot sit on the saturated tie at 1.0 unless the authentic pages themselves saturate.
- It is the same rule for every model (ELA, TruFor, SegFormer A and B).

## What gets reported
For each model and seed: dev and T1-AnyText FPR, TPR (1 - miss rate) and F1 at the new
threshold, next to the old best-F1 numbers. These are **diagnostics**: AUROC stays the primary
metric, and the A vs B conclusion does not depend on thresholds. Small-sample caveat: with 51
dev authentic pages the FPR target is coarse (steps of about 2%), so achieved test FPR will
scatter around 5%.

From now on `evaluate.py` uses this rule by default (`--threshold-rule dev_fpr --target-fpr 0.05`);
`--threshold-rule best_f1` reproduces the old runs.
