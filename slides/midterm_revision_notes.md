# Midterm deck, revision 3 (8 Dec 2026): final targeted corrections

23 slides: 18 timed (17 content + takeaway), references, 4 backup slides. Only these changes; no new experiments.

| # | Change | Evidence |
|---|---|---|
| 1 | Slide 4 leakage row: 527 flagged, **462 removed** from train/dev (401 + 61), 65 kept in T1 | `aiforge_banlist.json` banned_by_split |
| 2 | Source-level overlap acknowledged (slides 3, 17, backup A1, notes): 65 T1 receipts are AIForge-Doc sources; **66 T2/T3 images** (v1 45, v2 21) share source receipts with T1. Labels and scores stay sealed. Plan: write the T2/T3 protocol before opening, and report all images plus the non-overlap subset | computed from the ban list's match metadata only (no labels, masks or scores) |
| 3 | Slide 13 relabelled. The **pre-specified primary** is the 39 OCR-readable edits (`configs/generate_heldout_anytext.yaml`, committed 26 Nov in c95f1c6, before the 30 Nov T1 run): A 0.964, B 0.994, Δ +0.030 [+0.003, +0.073], with per-seed CIs excluding zero in 1 of 3. **Supplementary**: all 115 edits (0.989 vs 0.961, Δ +0.028 [+0.009, +0.048], 2 of 3) and the 76 unreadable edits (+0.026 [+0.006, +0.048]). The primary was computed after the fact from saved predictions, with no model change. Slides 2, 18 and the notes updated to match | git history, `midterm_audit.json` |
| 4 | B OCR failure split: 34.5% of all 999 B edits; **34.1% (127/372)** of eligible training edits; small eligible training edits 11/29 readable (slides 7, 9, 10, A4) | `interim_v1/metadata.jsonl` + ban list |
| 5 | Absolute shortcut claims softened (slide 4 "Processing" row, slide 11 notes): matched processing removes processing differences we control; tested nuisance features show no shortcut; other artifacts still possible | EDA shortcut check |
| 6 | TruFor checked against its original (arXiv 2212.10957, Table 2): mean image AUC 0.857 over 7 sets; **NIST16 0.760**, not the 0.96 quoted in AIForge-Doc. Slide 5 now uses the original value and says so. DocTamper's original was still not accessible (HTTP 403), so its values stay attributed to AIForge-Doc Table 2 (marked *) | arXiv HTML v3 |
| 7 | Lower density: slides 4, 5, 11, 12, 16, 17 have shorter cells and larger fonts (8.5-9.5 pt where they were 7.5-8); details moved to notes and backup A3 | renders |
| 8 | New takeaway slide 18 (Built / Found / Next) before References | |
| 9 | Appendix slides renamed **Backup A1-A4**, tagged "Backup · for questions", outside the timed talk | |
| 10 | Timing and visual QA: every slide rendered and inspected; fixed a wrapped header (slide 17) and a two-line chart title (slide 13); 0 em dashes. Speaker notes for slides 1-18 are about 3,050 words, **about 22 minutes** at 140 words per minute (20-23 minutes at 130-150). The course guide states no time limit | |

Revision 2 notes follow; where they conflict, revision 3 wins.

---

# Midterm deck, revision 2 (8 Dec 2026): changelog, limitations, open experiments, checklist

Deck: `slides/midterm.pptx` (22 slides: 17 talk slides, references, 4 appendix slides) and `slides/midterm.pdf`.
Speaker notes: in the PPTX, and as text in `slides/midterm_speaker_notes.md`.
Every new number comes from `scripts/midterm_audit.py`, which writes `results/metrics/midterm_audit.json`. The script only
reads existing metadata and prediction files: it trains nothing, evaluates no model, and does not touch AIForge-Doc T2/T3.

## 1. What the audit changed or corrected

| Claim in revision 1 | What the repository shows | Now on the slides |
|---|---|---|
| "authentic, A and B for every receipt" | 999 receipts have all three versions. `cord:train:0714` has only an authentic page: the planner picked a field containing only "=", so the new text equalled the old text and the receipt was skipped. It is on the ban list, so the post-ban sets are unaffected | 2,998 = 1,000 + 999 + 999, with the reason |
| 527 banned vs (773−372)+(112−51) = 462 | 527 = 401 train + 61 dev + 65 test_id. The 65 test receipts stay in T1, which is our own test | Appendix A1 split table |
| "JPEG, rescale, blur on every page" | One draw per receipt: JPEG q 70-95 with p = 0.8, down-up rescale 1 / 0.9 / 0.75, **Gaussian noise** σ 0 / 1 / 2 (not blur). The same draw applies to the receipt's authentic, A and B pages | Slides 4 and 8, appendix A2 |
| "0 false alarms on dev" | True only for some seeds. Dev false alarms at frozen thresholds: A 0/1/1, B 0/1/0. Dev thresholds range from 0.871 to 0.99997 | Slide 12, appendix A3 |
| "21 of 25 B misses had the heat on the right field" | 21 have at least one pixel above the dev pixel threshold inside the box (a loose criterion). Only 7 have IoU ≥ 0.5; 15 scored ≥ 0.9 | Slide 16, with the definition |
| Quantity misses and threshold misses shown as separate causes | They overlap: of the 9 quantity misses, 3 scored ≥ 0.9 and 6 had a hot pixel in the box. Counts are events across 3 seeds (B: 25 misses on 14 receipts, 10 false alarms on 6) | Slide 16 |
| Dev miss rate at 0 FPR, A 0.21 ± 0.03 | Recomputed from the dev ROC curves: A 0.23 ± 0.02, B 0.09 ± 0.01 | Slide 12, labelled ROC-derived |
| "Caught at 5% false alarms" | `tpr_at_fpr5` is interpolated from each split's own ROC curve. It describes ranking quality on that split, not a deployed operating point | Slides 3 and 13, appendix A3 |
| "Not driven by garbled edits" | Readable (n = 39): A 0.964, B 0.994, Δ +0.030 [+0.003, +0.073]. Unreadable (n = 76): A 0.960, B 0.986, Δ +0.026 [+0.006, +0.048]. Similar gains, but a small n and a rough proxy | Slide 13: "encouraging but preliminary" |
| "B 0.994 vs 0.986" as the only stratum evidence | Replaced by the paired A-vs-B table above | Slide 13 |
| "One B edit in three looks like this (smudge)" | 34.5% of B edits fail the OCR criterion. No manual inspection exists, so the share that are smudges is unknown | Slide 10 |
| "QC only checked pixels outside the box" | QC also requires ≥ 5% of the box to change (threshold 12 grey levels). OCR CER was recorded but `max_cer: null`, so nothing was rejected on it | Slide 10, appendix A2 |
| cord_train_0627 "(dev split)" | It is a dev receipt but on the ban list, so it is not in the dev evaluation | Slide 10 caption |
| Pipeline example "A 0.52, not flagged" | Seed 0 only: A seed 2 scores this page 1.00 | Slide 8 |
| Privacy-blur false alarm | Only B seed 0 flags cord_test_0090 (seeds 1 and 2 do not). The link to smudged training edits is a hypothesis | Slide 15 |
| Strength sweep 11/20, 15/20, 19/20 (from the config comment) | Re-read from metadata: 0.55 → 10/20, 0.45 → 14/20, 0.35 → 19/20 | Appendix A2. The mismatch is listed under limitations |
| "If B wins, the training data is the reason" | A gap is evidence that the edit condition matters, but edit quality and synthetic artifacts may confound it | Slide 3 |
| "Nobody has compared…" | Replaced with the requested wording. OSTF (cited in AIForge-Doc and FSTS) is flagged as not yet reviewed | Slide 6 |
| "Across all five, detectors are trained and tested on the same forgery type" | Wrong for TGIF2, which explicitly tests cross-generator transfer | Slide 5 summary box |
| FSTS: "F1, IoU", "structured synthetic" | FSTS reports pixel F1 and AUC (no IoU), and its synthesis is Photoshop-style (traditional), not diffusion. Added Table 2: average real-world F1 for TruFor 0.198 → 0.477 | Slide 5 |
| TGIF2: qualitative only | Added Tables 4-5: TruFor F1 0.14 → 0.75 after fine-tuning; an SD2-trained model gets F1 0.21-0.40 on FLUX.1; object bias reported | Slides 5 and 18 |
| DocTamper "170k documents", "IoU 0.71" | 170k could not be verified, so it was removed. AUC 0.98 and IoU 0.71 are quoted from AIForge-Doc Table 2 (DTD under the authors' own protocol) | Slide 5 |
| AIForge-Doc v1 numbers | Verified in the PDF (Table 2): 812 forged + 812 authentic test images, TruFor AUC 0.751 / IoU 0.358, DTD 0.563 / 0.020, GPT-4o 0.509, all zero-shot | Slide 5 |

## 2. Slide-by-slide changelog

1. **Title.** The research question now uses the requested wording, plus a "done / pending" line.
2. **Midterm in one picture.** Page arithmetic made exact (999 edited receipts and why). The headline adds Δ +0.028 with its pooled 95% CI and "2 of 3 per-seed CIs exclude zero". The status line separates completed, preliminary and pending.
3. **Recap.** The causal wording is softened. The metric box makes TPR@5%FPR descriptive. New evaluation-protocol diagram: Train → Dev → T1 (diagnostic from now on) → T2/T3 (sealed). H1/H2/H3 carry status labels: pending, preliminary support, exploratory. Acronyms are defined.
4. **What changed.** Processing row corrected (noise, per-receipt draw), new "Test protocol" row, scope moved into the callout, pointer to the lecturer-feedback appendix.
5. **Previous work.** Every number re-checked against its source. Quantitative results added for FSTS and TGIF2; unverifiable numbers removed; source tables cited; a note that the benchmarks are not comparable.
6. **What we took.** Novelty wording replaced; the review is marked as not exhaustive (OSTF).
7. **Dataset.** The chart now shows pilot vs full-build readability. New "a gate is not a filter" box. Exact page arithmetic, the missing receipt, what the masks are, and that unique IDs do not mean unique content (80 near-duplicate pairs).
8. **Pipeline.** Steps match the code (field sampling, text rule, QC, per-receipt processing, tiled inference, how the threshold is chosen, page score as a fixed design choice). Example labels name the seed, score and threshold; heatmap scale stated.
9. **EDA.** Exact counts and bin definitions; the size/role confound; readability with denominators; OCR failure ≠ smudge; the nuisance-classifier claim reworded, with its features and protocol.
10. **Hard samples.** Smudge claim corrected, QC described correctly, ban status of the example noted.
11. **Baselines.** ELA settings; training table extended (init, seeds, normalisation, optimiser, schedule, clipping, selection, actual-vs-maximum budget, inference tiling).
12. **Dev results.** 3-seed mean paired effect added; miss-rate column corrected and labelled; per-seed dev false alarms; the 3/51 upper bound; seed SD vs bootstrap CI explained.
13. **AnyText.** Title and claims softened; pooled effect added; readability-stratified A/B table with paired CIs; frozen-threshold FP/FN counts; T1 now described as diagnostic.
14. **Per group.** Denominators in the labels; pooled CIs; size/role confound (all 5 small boxes are quantities); the mechanism claim now labelled a hypothesis, with a planned test.
15. **Error examples.** Receipt ID, label, seed, score and threshold for each case; shared heatmap scale; the blur explanation marked as a hypothesis.
16. **Error table.** Precise definitions; events vs unique receipts; overlaps; manual-inspection source; deployable fixes only (crop from a detector; blur masking as a diagnostic).
17. **Completion plan.** Added the quality audit, a written threshold rule, the matched rebuild rule (drop a receipt's A and B together, keep its authentic page, never change the evaluation sets), dev-only ablations, a written freeze, and no tuning after T2/T3. The fallback is now decided on dev. A negative result is explicitly valid. The spoken conclusion is in the notes.
18. **References.** Full author lists, arXiv IDs, TGIF2 title, FSTS venue track.
19-22. **New appendix:** A1 dataset accounting and leakage; A2 edit generation (controlled vs changed factors, checkpoint, prompt, negative prompt, parameters, pilot chain, AnyText setup); A3 per-run training facts, thresholds, metric and bootstrap definitions; A4 lecturer feedback → action → evidence → remaining issue.

## 3. Remaining limitations and missing evidence

- **One unseen generator.** H2 evidence comes from AnyText only, on 115 receipts; one of three per-seed CIs crosses zero.
- **Synthetic-edit quality is unvalidated by eye.** 34.5% of B training edits fail OCR (60% for small boxes), and there are no manual labels. B may partly learn synthetic artifacts.
- **T1 is no longer clean.** Its errors now inform the plan, so future T1 numbers are diagnostic. Only T2/T3 can confirm generalisation.
- **Calibration.** F1-best dev thresholds sit near 1.0 for some runs and transfer poorly (2-7 false alarms per 115 authentic T1 pages). Dev has only 51 authentic pages, so a true FPR up to about 6% is consistent with zero dev false alarms.
- **Unequal actual training.** The maximum budget is matched, but the selected checkpoints range from 1 to 8 epochs (372-2,976 updates).
- **Untuned design choices.** The page score (top-500 mean), the ELA settings and the pixel-threshold grid were fixed, not chosen on dev.
- **Subgroups are tiny and confounded.** T1 has 5 small boxes (all quantities) and 7 quantities.
- **Localisation is measured against the whole field box,** not the changed pixels.
- **Primary T1 endpoint.** The pre-specified primary (39 readable edits) was first computed at the midterm, from saved predictions; per-seed CIs exclude zero in 1 of 3. All 115 edits are supplementary.
- **Source-level overlap.** 65 T1 receipts are AIForge-Doc sources (66 T2/T3 images). Report T2/T3 on all images and on the non-overlap subset, defined before opening.
- **Pilot sweep counts.** The config comment (11/15/19 of 20) disagrees with the metadata (10/14/19). Possibly OCR non-determinism or a re-run; not resolved.
- **Leakage checks.** Automated pHash only. No manual verification of AIForge matches; near-duplicate grouping uses a single Hamming threshold.
- **Literature.** TruFor is now checked against its original (arXiv). DocTamper's original is still not accessible, so its numbers are quoted via AIForge-Doc. OSTF has not been reviewed.
- **Missing baseline.** TruFor (H1) has not been run.
- **Talk length.** The course guide states no time limit. The notes for the 18 timed slides run about 22 minutes at 140 words per minute.

## 4. Experiments still needed, in priority order

1. **Stratified manual audit** of about 200 edits: A/B × OCR-readable/unreadable × role × size. Labels: readable correct text / wrong text / plausible but OCR-unreadable / smudge or erased / other artifact. Two raters, report agreement. This decides the filter rule.
2. **TruFor zero-shot** on dev and T1 (H1).
3. **Dev-only threshold rule** (for example a target dev FPR), written down before re-scoring; report the achieved T1 FPR/TPR as diagnostics.
4. **Matched rebuild** with a per-sample quality filter (drop A and B of a receipt together, keep its authentic page); retrain A and B with 3 seeds; dev and evaluation populations unchanged.
5. **Dev ablations, the same for A and B:** fixed-length training vs early stopping, small-box oversampling, analysis by size × role (to test the "repainting texture" hypothesis).
6. **More receipts and authentic negatives** (WildReceipt/SROIE not in any AIForge test; cluttered backgrounds); receipt crop via a page detector that needs no annotations.
7. **Written freeze, then T2/T3 once,** with no tuning afterwards; per-generator error analysis.

## 5. Checklist against the course midterm guide

| Guide item | Where | Status |
|---|---|---|
| Project definition refined; changes since the proposal explained | Slides 1-4, A4 | done |
| ≥ 3 papers in a comparison table (task, methods, data, metrics, results, limitations, relation) | Slide 5 (5 papers), slide 6 | done, numbers verified against sources |
| Review shapes decisions (methods, baselines, data/metrics, limitation addressed) | Slide 6 | done |
| Dataset obtained or created, with sizes, labels, splits | Slides 7, 9, A1 | done |
| EDA interpreted and tied to decisions | Slide 9 (each finding → decision), slide 10 | done |
| Credible baseline with architecture, training config, preprocessing, data, metrics, results | Slide 11, A3 | done (ELA, A); TruFor pending |
| Clean tables and graphs of initial results | Slides 12-14 | done |
| Errors grouped by cause, with frequency, impact and fix | Slides 15-16 | done |
| Trained or fine-tuned model planned or under way | A and B fine-tuned; slide 17 | done |
| Concrete examples of data, model input/output and errors | Slides 1, 7, 8, 10, 15 | done |
| Realistic completion plan with owners and dates; last row = final presentation and repository submission | Slide 17 | done (owners and dates still to confirm with Noy) |
| No test set used during development | Slide 3 protocol; T1 declared diagnostic; T2/T3 sealed | done |
