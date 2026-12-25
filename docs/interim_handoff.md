# Project handoff: interim results, final models, dev ablations and the AIForge-Doc test

Status on 22 Dec 2026: **experiments complete and frozen.** Sections 5-8 are the interim results (CORD only,
1 Dec-15 Dec); section 9 the final models on `final_v1`; section 10 the dev ablations; section 11 the one-time
AIForge-Doc T2/T3 test after the agreed freeze (`docs/freeze.md`). What is left (writing, slides): section 4.
Repo rules and setup: `CLAUDE.md`. Every number below comes from files in `results/` or `data/processed/`.

**Headline (final):** B (trained on generative edits) beats A (traditional edits) on every unseen-generator test
set: T1-AnyText +0.026, AIForge-Doc v1 (T2) +0.047, v2 (T3) +0.130 page AUROC (H2 met on all three). B beats
zero-shot TruFor on T1 and T3 but not on T2 (H1). Outside our own pipeline B drops to 0.68-0.74 AUROC.

*Interim headline (1 Dec, CORD only, superseded):* B beat A on dev (AUROC 0.983 vs 0.953) and on AnyText
(0.989 vs 0.961) in all 3 seeds.

## 1. What exists

| Item | Path | Notes |
|---|---|---|
| Source receipts | `data/raw/cord/` (1.5 GB) | CORD v2, all 1,000, resized to 1,000 px wide |
| Registry + splits | `data/processed/cord/registry.jsonl` | 920 near-duplicate groups; train 773 / dev 112 / test_id 115 |
| **Interim dataset** | `data/processed/interim_v1/` (3.8 GB) | per receipt: authentic + A `text_rerender` + B `glyph_sdxl_inpaint` (strength 0.45); 3,000 samples, 0 QC rejects |
| Held-out generator test | `data/processed/heldout_anytext_test/` | AnyText edits of the 115 test_id receipts, same field/target/box as A and B |
| **Leakage ban list** | `data/processed/aiforge_banlist.json` | 527 CORD receipts behind AIForge-Doc T2/T3 test images; excluded from train/dev |
| AIForge-Doc test sets | `data/raw/aiforge_v1/`, `data/raw/aiforge_v2/` | T2/T3. Opened once on 22 Dec after the freeze (section 11); CC BY-NC-SA, never committed |
| Pilot results | `results/metrics/pilot_phase2_gate.txt`, `visuals/result_figures/pilot_phase1_editors.png` | editor choice evidence |
| EDA | `visuals/result_figures/eda_interim_v1/` | 8 checks; interpretations still to write (TODO lines) |
| Baseline ELA (dev) | `results/metrics/ela_dev.json` | AUROC 0.502 (chance), pixel IoU 0.01 |

After the ban: **train 372 receipts, dev 51**, test_id 115 (T1 is our own test and needs no ban).

## 2. Decisions made (and why), for the "changes since proposal" slide

1. **Edit region = the text field's box** (widened to fit the new text), label = that whole box, pages normalised to 1,000 px.
   Proposal slide 5 had fixed squares. The field box matches AIForge-Doc's whole-field masks (our T2/T3).
2. **Plain SDXL inpainting dropped**: OCR read the intended text in 2/19 pilot edits (it erases fields).
3. **B = glyph-guided SDXL** (render the text, regenerate at strength 0.45): the proposal's named fallback
   (slide 10). Strength sweep on 20 receipts: 0.55 → 11/20, 0.45 → 15/20, 0.35 → 19/20 OCR-readable.
   0.45 passes the gate while keeping more generative regeneration than 0.35.
4. **AnyText failed the Phase 2 gate** (34% readable at CER ≤ 0.2 on 200 receipts; A 94%, glyph-SDXL 73%).
   It is therefore not trained on; it is a **held-out test generator** for an early unseen-generator check on T1.
5. **AIForge-Doc overlap**: 527 of 1,000 CORD receipts are sources of T2/T3 test images (pHash match, median
   distance 2/256; CORD also contains exact duplicates across its own splits). Banned from train/dev now; for the
   final, add WildReceipt/SROIE receipts that are not in any AIForge test set to restore the budget.

## 3. Commands (from `finshield-ai/`, main env `.venv`)

Train A and B (seed 0 first; seeds 1 and 2 for the final). Both configs use the ban list and identical settings:
```powershell
.venv\Scripts\python.exe -m src.training.train --config configs/train_segformer_A.yaml --seed 0
.venv\Scripts\python.exe -m src.training.train --config configs/train_segformer_B_glyph.yaml --seed 0
```
Evaluate on dev (thresholds are fit here and frozen for test):
```powershell
.venv\Scripts\python.exe -m src.evaluation.evaluate --model segformer --ckpt results/checkpoints/segformer_b2_A_s0/best.pt --data data/processed/interim_v1 --split dev --exclude-docs-file data/processed/aiforge_banlist.json --run-name segA_s0_dev
.venv\Scripts\python.exe -m src.evaluation.evaluate --model segformer --ckpt results/checkpoints/segformer_b2_B_glyph_s0/best.pt --data data/processed/interim_v1 --split dev --exclude-docs-file data/processed/aiforge_banlist.json --run-name segB_s0_dev
```
Evaluate on a test set with the dev thresholds frozen (here the held-out AnyText set; seeds 1 and 2 the same way):
```powershell
.venv\Scripts\python.exe -m src.evaluation.evaluate --model segformer --ckpt results/checkpoints/segformer_b2_B_glyph_s0/best.pt --data data/processed/t1_anytext_eval --split test_id --threshold-from results/metrics/segB_s0_dev.json --run-name segB_s0_t1_anytext
```
Paired A vs B difference (H2 statistic) and tables:
```powershell
.venv\Scripts\python.exe -m src.evaluation.compare --a results/predictions/segA_s0_dev.csv --b results/predictions/segB_s0_dev.csv --out results/metrics/compare_dev.json
.venv\Scripts\python.exe scripts/make_tables.py --metrics results/metrics/*.json --out results/tables
```

## 4. Open items

| Task | Owner | Status / what "done" means |
|---|---|---|
| SegFormer A and B, 3 seeds, dev | Sean | done (section 5) |
| Held-out AnyText test (T1) | Sean | done (section 6) |
| GitHub push | Sean | done 1 Dec and 22 Dec: `Noymlynekhit/CandleDreamsGenAI`, branch `main` (code, configs, results; no data or checkpoints) |
| Share data + checkpoints (list below) | Sean | only needed if Noy re-runs anything locally; Sean ran every experiment on his PC |
| TruFor zero-shot baseline | Sean | done 15 Dec (section 7): chance on dev (0.486) and T1-AnyText (0.482) |
| **Manual edit audit** | Sean | **not used for the filter (21 Dec)**: Sean's single rating read "Wrong text" as "text was changed" (all 59 OCR-readable A edits rated wrong, incl. exact matches), so the train filter is OCR-only, CER <= 0.2 (`docs/filter_rule.md`). Sheet built 15 Dec: 200 blinded train edits, stratified by A/B x OCR-readable x role x size (`results/audit/audit_v1_key.csv`; raters must not open it). Each rater opens `data/audit/audit_v1_sheet.html` (25 MB, git-ignored, share directly), rates all 200, exports the CSV into `results/audit/`. Then `python -m src.evaluation.audit score --ratings results/audit/audit_v1_ratings_*.csv` -> kappa + label rates. Kept for the record only; it did not set any filter |
| **Final slides / report** | both | deck built (`slides/final.pptx`, `final.pdf`, speaker notes), checked against the course guide 25 Dec; **open**: Sean's and Noy's review, who presents what |
| Error-analysis slide | both | **open**: overlays saved locally in `results/error_analysis/<run>/` (worst FN/FP per run, incl. T2/T3; git-ignored); pick 3-4 and explain |
| EDA interpretations (one sentence per plot) | both | **open**: one TODO line left in `visuals/result_figures/eda_interim_v1/summary.md` |
| ≥ 3 papers table | both | **open**: interim guide part 2; the README's related-work table lists the candidates |
| README team responsibilities | both | **open**: the Team table in `README.md` still says TODO |
| AIForge-Doc T2/T3 evaluation | Sean | done 22 Dec after the freeze was agreed (section 11): H2 met on T2 and T3, H1 met on T3 but not on T2 |
| Restore the train budget for the final | Sean | done: WildReceipt + SROIE edits generated 15 Dec, `final_v1` built 21 Dec (`final_v1`, section 9); 2,526 train pages per condition after the ban |
| Optional: lower LR / longer warm-up | later | several runs peaked at epoch 0-3; tune on dev only, same change for A and B. Dev ablations (fixed length, small-box oversampling) done 22 Dec: section 10 |

Sharing the data: `data/` and checkpoints are not in git (size, licences). Zip these, keeping the paths, to a
shared drive (about 4.6 GB): `data/processed/interim_v1`, `data/processed/heldout_anytext_test`,
`data/processed/t1_anytext_eval`, `data/processed/aiforge_banlist.json`, `data/processed/cord/`, and
`results/checkpoints/segformer_b2_*` (6 x 105 MB). AIForge-Doc must be downloaded by each person with their own
Hugging Face account (CC BY-NC-SA, gated); do not share it.

## 5. First results: SegFormer A vs B, seed 0, DEV (51 receipts, 153 pages)

Sources: `results/metrics/segA_s0_dev.json`, `segB_s0_dev.json`, `compare_dev.json`, curves in
`results/experiment_logs/segformer_b2_{A,B_glyph}_s0.csv`. About 3.5 min per epoch on the RTX 5060 Ti.

| Model | Page AUROC (all) | AUROC on A edits | AUROC on B edits (glyph-SDXL) | Pixel F1 | IoU |
|---|---|---|---|---|---|
| ELA (training-free) | 0.502 | - | - | - | 0.01 |
| SegFormer A (traditional only) | 0.954 [0.927, 0.979] | 1.000 | 0.909 [0.854, 0.959] | 0.744 | 0.648 |
| SegFormer B (generative only) | **0.988** [0.974, 0.999] | 1.000 | **0.976** [0.947, 0.998] | **0.875** | **0.809** |

Paired bootstrap, AUROC(B) - AUROC(A): **+0.034 [+0.010, +0.060]** overall, **+0.067 [+0.021, +0.119]** on glyph-SDXL
edits, 0.000 on traditional edits. B learns the traditional edits for free; A misses ~22% of generative edits at 0 FPR.

Caveats to state on the slide:
- DEV numbers. Checkpoints were selected and thresholds fit on this same split, so they are optimistic for both.
- Glyph-SDXL is B's *training* generator, so B's dev advantage on it is in-distribution. H2 needs unseen
  generators: the held-out AnyText set (T1) and AIForge-Doc T2/T3, still sealed.
- A early-stopped with its best dev score at epoch 0 (dev includes generative edits A never sees); B peaked at epoch 7.
- Weakest for both: small boxes and the `quantity` field (10 positives each, wide CIs).
- Seeds 1 and 2 are now done; see the three-seed table below.

### Three seeds (0, 1, 2), DEV, mean ± SD

| Model | Page AUROC (all) | AUROC on glyph-SDXL edits | Miss rate on glyph-SDXL at 0 FPR | Pixel F1 | IoU |
|---|---|---|---|---|---|
| SegFormer A (traditional only) | 0.953 ± 0.004 | 0.906 ± 0.008 | 0.21 ± 0.03 | 0.765 ± 0.021 | 0.678 ± 0.028 |
| SegFormer B (generative only) | **0.983 ± 0.005** | **0.967 ± 0.010** | **0.09 ± 0.01** | **0.836 ± 0.045** | **0.750 ± 0.065** |

Both reach AUROC 1.000 on traditional (text_rerender) edits in every seed.

Paired bootstrap per seed, AUROC(B) - AUROC(A) (`results/metrics/compare_dev{,_s1,_s2}.json`):

| Seed | All pages | Glyph-SDXL edits |
|---|---|---|
| 0 | +0.034 [+0.010, +0.060] | +0.067 [+0.021, +0.119] |
| 1 | +0.027 [+0.005, +0.054] | +0.055 [+0.010, +0.108] |
| 2 | +0.029 [+0.009, +0.053] | +0.059 [+0.019, +0.105] |

B > A in all three seeds with every 95% CI above zero. The dev caveats above still apply (in-distribution for B,
selection and thresholds on dev). Small boxes stay hard for both (AUROC A 0.85 ± 0.03, B 0.87 ± 0.02).
Several runs peaked at epoch 0-3 and early-stopped, so a lower learning rate or more data may help; tune on dev only.

## 6. Held-out generator test (T1-AnyText): unseen generator, test_id (115 receipts, 230 pages)

AnyText was never used for training or model selection. Test set = the 115 authentic test_id pages + the 115 AnyText
edits of the same receipts (same box, target text and post-processing as A/B). Built as
`data/processed/t1_anytext_eval/metadata.jsonl` (paths point into `interim_v1` and `heldout_anytext_test`).
Page and pixel thresholds are frozen from each model's own dev run (`--threshold-from`); nothing is fit on test.
Run 30 Nov. Files: `results/metrics/seg{A,B}_s{0,1,2}_t1_anytext.json`, `compare_t1_anytext_s{0,1,2}.json`.

Mean ± SD over 3 seeds:

| Model | Page AUROC | TPR @ 5% FPR | Miss rate (dev thr.) | False-alarm rate (dev thr.) | Pixel F1 | IoU | AUROC, small boxes |
|---|---|---|---|---|---|---|---|
| SegFormer A (traditional only) | 0.961 ± 0.007 | 0.89 ± 0.05 | 0.13 ± 0.05 | 0.035 ± 0.023 | 0.714 ± 0.023 | 0.602 ± 0.021 | 0.67 ± 0.11 |
| SegFormer B (generative only) | **0.989 ± 0.005** | **0.93 ± 0.02** | **0.07 ± 0.02** | 0.029 ± 0.013 | **0.813 ± 0.049** | **0.713 ± 0.061** | **0.89 ± 0.06** |

Paired bootstrap AUROC(B) - AUROC(A): seed 0 **+0.026 [+0.005, +0.049]**, seed 1 **+0.038 [+0.013, +0.066]**,
seed 2 +0.019 [-0.002, +0.039]. B is ahead in all three seeds; the CI excludes zero in two of three.

Notes for the slides:
- First evidence for H2 on an unseen generator: training on glyph-SDXL edits transfers to AnyText better than
  training on traditional edits, mostly on small boxes and in localisation (pixel F1 +0.10).
- Only 39/115 AnyText edits are OCR-readable (CER <= 0.2). Both models score about the same on readable and
  unreadable edits (B 0.994 vs 0.986, A 0.964 vs 0.960), so the result is not driven by garbled edits.
- Dev thresholds transfer imperfectly: 0 false alarms on dev, 2-6% on test. Report AUROC as the main number.
- Small boxes have few positives, hence the wide SD. AIForge-Doc T2/T3 (other generators, other receipts) are still sealed.

## 7. TruFor zero-shot baseline (B1, H1): dev and T1-AnyText

TruFor (Guillaro et al., CVPR 2023) with the authors' code and released weights, unchanged (`src/models/trufor.py`;
setup in its docstring, code + weights in git-ignored `third_party/TruFor/`). Inference as the official `test.py`
(full page, batch 1). Page score = our usual top-500 mean of the map (same rule as ELA/SegFormer);
TruFor's own integrity score is kept as `native_score` (secondary). Page and pixel thresholds fit on dev, frozen for T1.
Run 15 Dec on Sean's PC (RTX 5060 Ti, about 0.6 s/page). Files: `results/metrics/trufor_{dev,t1_anytext}.json`,
`results/metrics/trufor_diagnostics.json` (`scripts/trufor_diagnostics.py`).

| Set | Page AUROC [95% CI] | AUROC, TruFor's own score | TPR @ 5% FPR | Pixel F1 | IoU | False-alarm rate (dev thr.) |
|---|---|---|---|---|---|---|
| Dev (153 pages) | 0.486 [0.469, 0.492] | 0.481 | 0.05 | 0.068 | 0.037 | 0.96 |
| T1-AnyText (230 pages) | 0.482 [0.468, 0.490] | 0.487 | 0.04 | 0.073 | 0.040 | 0.99 |

For reference (seed 0): SegFormer B 0.988 dev / 0.991 T1, A 0.954 / 0.965, ELA 0.502 dev.

What the diagnostics show:
- **Setup works**: a JPEG-recompressed patch from another receipt pasted into 8 authentic dev pages is found
  (mean map 0.97 inside the patch vs 0.11 on the page; integrity score 0.82 -> 0.99).
- **Authentic receipts already look "forged" to TruFor**: page score 0.995 and integrity score 0.82 on average
  for authentic pages, so its scores are saturated by the receipt itself (photo, print, text texture).
- **It does not respond to our edits**: the edited page scores above its *own* authentic page in only 25% of
  pairs on dev (23-27% on T1; SegFormer A/B 97-99%). The edits make the page slightly *less* suspicious,
  which is why the AUROC CIs sit just below 0.5.
- The pixel threshold fit on dev is the lowest grid value (0.05), i.e. no useful localisation threshold exists.

H1 reading: a strong general-purpose forensic detector, zero-shot, is at chance on generative text edits in
receipts, on seen-type (dev) and unseen (AnyText) generators. Consistent with AIForge-Doc's TruFor AUC 0.751 being
far below TruFor's natural-image numbers, and lower still on our tighter, same-receipt pairing.

## 8. Dev-only threshold rule (pre-registered) applied to the saved predictions

Rule in `docs/threshold_rule.md`, committed (dc468c5) before this re-scoring: page threshold fit on the dev
authentic pages only, dev FPR <= 5% (k = 2 of 51). Now the default in `evaluate.py`. Files:
`results/metrics/threshold_rule_rescore.json`, `results/tables/threshold_rule_rescore.md`
(`scripts/rescore_threshold_rule.py`, no model re-run).

| T1-AnyText, mean of 3 seeds | FPR old (best-F1) | FPR new (dev FPR 5%) | TPR old | TPR new |
|---|---|---|---|---|
| SegFormer A | 0.035 | 0.090 | 0.875 | 0.928 |
| SegFormer B | 0.029 | 0.113 | 0.928 | 0.957 |

- Dev FPR is 0.039 for every model by construction; on T1 it ranges 0.035-0.165 across seeds, i.e. the
  false-alarm rate does **not** transfer from 51 dev authentic pages to the 115 T1 authentic pages.
- So thresholds are diagnostics only; AUROC stays primary. A larger dev set (new receipts) is the fix.
- TruFor/ELA: the rule flags 2 dev authentic pages and almost no edits (TPR 0.05 / 0.04), as expected at chance.

## 9. Final models (final_v1): SegFormer-B2 A vs B, 3 seeds, dev and T1-AnyText (22 Dec)

Data `data/processed/final_v1` = CORD (interim_v1) + WildReceipt + SROIE, train filter OCR-only CER <= 0.2
(`docs/filter_rule.md`, committed b78fa50 before training). After the AIForge ban (`aiforge_banlist_all.json`)
each condition trains on 2,526 pages (1,691 authentic + 835 edits); dev = 936 pages (312 authentic, 312 A + 312 B
edits). Configs `configs/train_final_{A,B_glyph}.yaml` (differ only in train_editors/run_name), early stop on
dev AUROC over both edit types, ~11 min/epoch, 55-140 min/run. Thresholds: dev-only rule (dev FPR <= 5%), frozen
for T1 (`--threshold-from`). Tables: `results/tables/final/{overall,by_editor}.md` (generated, do not hand-edit).

| page AUROC [95% CI] | dev s0 | dev s1 | dev s2 | T1-AnyText s0 | T1-AnyText s1 | T1-AnyText s2 |
|---|---|---|---|---|---|---|
| A (text_rerender) | 0.917 [0.901, 0.930] | 0.910 [0.894, 0.925] | 0.915 [0.900, 0.930] | 0.942 [0.908, 0.969] | 0.942 [0.913, 0.970] | 0.970 [0.946, 0.990] |
| B (glyph SDXL) | 0.972 [0.961, 0.982] | 0.970 [0.960, 0.979] | 0.974 [0.963, 0.984] | 0.981 [0.963, 0.994] | 0.977 [0.957, 0.994] | 0.973 [0.946, 0.993] |

Paired group bootstrap AUROC(B) - AUROC(A) (`results/metrics/compare_fin_{dev,t1_anytext}_s{0,1,2}.json`):

| set | s0 | s1 | s2 | mean | H2 rule (mean > 0, CI excl. 0 in >= 2/3 seeds) |
|---|---|---|---|---|---|
| dev, all edits | +0.055 [+0.041, +0.070] | +0.060 [+0.045, +0.075] | +0.059 [+0.043, +0.074] | +0.058 | met (3/3) |
| dev, A-type edits only | -0.005 [-0.014, +0.003] | -0.001 [-0.010, +0.007] | -0.004 [-0.014, +0.006] | -0.003 | n/a: B is not worse on A's own edits |
| dev, B-type edits only | +0.116 | +0.121 | +0.121 | +0.119 | in-distribution for B |
| **T1-AnyText (unseen generator)** | **+0.039 [+0.011, +0.070]** | **+0.035 [+0.007, +0.063]** | +0.003 [-0.020, +0.023] | **+0.026** | **met (2/3)** |

- H1 on T1-AnyText (B - TruFor, `compare_fin_h1_t1_anytext_s*.json`): +0.500 [0.480, 0.518], +0.496 [0.474, 0.517],
  +0.491 [0.463, 0.517]: TruFor is at chance (0.482), B is near ceiling.
- Secondary on T1 at the frozen threshold: TPR A 0.843/0.843/0.904, B 0.930/0.930/0.930; FPR A 0.070/0.026/0.009,
  B 0.061/0.009/0.026 (corrected 22 Dec: the TPR values first written here, A 0.817/0.870/0.922 and B
  0.913/0.939/0.948, are TPR at 5% FPR read off the test ROC, not TPR at the frozen threshold); pixel F1 A 0.648/0.686/0.764, B 0.824/0.803/0.834.
- Compared with the interim models (CORD only, section 6), T1-AnyText AUROC is a bit lower for both conditions
  (interim A 0.953-0.965, B 0.983-0.992) and the B - A gap is about the same on average (+0.026 vs +0.028 interim
  mean of per-seed differences), but seed 2 is now at 0. T1 is CORD-only, so adding WildReceipt/SROIE dilutes
  in-domain training; this is a candidate explanation, not tested.
- These are dev/T1 numbers only. T2/T3 (AIForge-Doc) stay sealed until the freeze is agreed (`docs/freeze.md`).
- TruFor's dev row in `results/tables/final/overall.md` is on the interim dev set (153 pages), not final_v1 dev.
- **T1 on the 39 OCR-readable AnyText edits only** (the primary T1 endpoint of `configs/generate_heldout_anytext.yaml`
  and the midterm; added 25 Dec from the saved predictions, `t1_readable` in `slides/build/slide_data.json`):
  AUROC A 0.957/0.944/0.966, B 0.988/0.976/0.973; B - A +0.031 [-0.002, +0.075], +0.032 [-0.017, +0.083],
  +0.007 [-0.042, +0.054], mean +0.023: **H2 not met there (0/3)**. Same direction as on all 115 edits.
- T1 is a development check, not a sealed test: first scored 30 Nov (interim models), its errors guided changes, and
  the final models were scored on it on 22 Dec before the freeze commit. Only T2/T3 were opened once after the freeze.

## 10. Dev ablations (seed 0, dev only, 22 Dec)

Two training changes, each applied identically to A and B, everything else = the final config; checked on
final_v1 dev only (no test set was evaluated with these models). Configs `configs/ablation_{fixedlen,smallx3}_{A,B_glyph}.yaml`,
metrics `results/metrics/abl_*_s0_dev.json`, paired tests `results/metrics/compare_abl_*_dev_s0.json`.
- **fixedlen**: 8 epochs, the last checkpoint is used (no early stopping, no dev-based checkpoint choice).
- **smallx3**: edits with a small box repeated 3x per epoch (`oversample_small: 3`), early stopping as final.

The final runs chose early checkpoints: A s0/s1 at epoch 0, A s2 at epoch 2, B s0/s1 at epoch 3 (B s2 at 8).
A's dev AUROC on generative edits falls as it trains on traditional edits, so early stopping on both edit types
picks A's first epoch.

| dev page AUROC [95% CI] | final s0 | fixedlen s0 | smallx3 s0 |
|---|---|---|---|
| A | 0.917 [0.901, 0.930] | 0.907 [0.892, 0.922] | 0.912 [0.898, 0.927] |
| B | 0.972 [0.961, 0.982] | 0.973 [0.963, 0.983] | 0.972 [0.962, 0.981] |
| B - A (paired) | +0.055 [+0.041, +0.070] | +0.067 [+0.051, +0.081] | +0.061 [+0.046, +0.075] |
| B - A, small boxes | +0.026 [-0.040, +0.090] | +0.102 [+0.041, +0.160] | +0.064 [+0.010, +0.116] |

Paired change vs the final model of the same condition (ablation - final, dev):

| | overall | small boxes | medium | large |
|---|---|---|---|---|
| A fixedlen | -0.010 [-0.021, +0.003] | -0.021 [-0.074, +0.030] | -0.012 | +0.001 |
| A smallx3 | -0.005 [-0.014, +0.005] | +0.015 [-0.022, +0.055] | -0.009 | -0.004 |
| B fixedlen | +0.002 [-0.006, +0.009] | **+0.055 [+0.006, +0.102]** | -0.006 | -0.007 |
| B smallx3 | +0.000 [-0.007, +0.008] | **+0.052 [+0.011, +0.100]** | -0.006 | -0.011 [-0.021, -0.003] |

Small-box rows (dev, at the dev threshold): B small-box AUROC 0.852 (final) -> 0.907 (fixedlen) / 0.905 (smallx3),
TPR@5%FPR 0.61 -> 0.79 / 0.67, pixel F1 0.56 -> 0.64 / 0.63. A small-box AUROC 0.826 / 0.805 / 0.841.

Reading:
- Neither change moves overall dev AUROC (all within +/-0.01, CIs include 0), and the B - A gap stays positive
  under both, so the H2 result does not hinge on early stopping or on box-size balance.
- Small boxes are the weak spot (A 0.83, B 0.85 in the final models). Both changes lift B on small boxes by about
  +0.05, at a small cost on medium/large boxes. Because fixed-length training (no oversampling) helps as much as
  oversampling, the gain looks like "train B past epoch 3" more than "show more small boxes". A does not gain.
- Limits: one seed, dev only, small-box edits are 82 of 624 edited dev pages, and dev was also used to pick the
  final checkpoints. These are design hints for future work, not results; the frozen final models stay the
  early-stopped ones in section 9.

## 11. AIForge-Doc T2/T3, opened once after the freeze (22 Dec)

Protocol `docs/freeze.md` (agreed by both, committed f88dec3 before any AIForge image was converted). Sets built by
`scripts/convert_aiforge.py` (receipts only, 1,000 px wide): **T2** = v1 TestingSet, 728 edits (gemini-nano 681,
qwen-inpaint 47) + 550 v1 authentic (CORD 168, WildReceipt 382; v1 has no SROIE authentic); **T3** = v2
TestingSet, 530 edits (openai-gpt-image-2) + the same 550 v1 authentic (option a). Run with
`scripts/run_t2_t3.sh` (frozen dev thresholds, `--threshold-from`), tests with `scripts/compare_t2_t3.py`.
Files: `results/metrics/{finA,finB}_s*_{t2,t3}.json`, `trufor_{t2,t3}.json`,
`compare_fin[_h1]_{t2,t3}[_noT1]_s*.json`, summary `results/tables/final/t2_t3_compare.csv`.

| page AUROC | A s0 / s1 / s2 | B s0 / s1 / s2 | TruFor (native score) |
|---|---|---|---|
| T2 (v1) | 0.636 / 0.664 / 0.651 | 0.703 / 0.682 / 0.707 | 0.674 (0.614) |
| T3 (v2) | 0.562 / 0.583 / 0.597 | 0.716 / 0.676 / 0.739 | 0.578 (0.546) |

Paired group bootstrap, per seed, 95% CI (rule: mean > 0 and CI excludes 0 in >= 2/3 seeds):

| test | set | s0 | s1 | s2 | mean | verdict |
|---|---|---|---|---|---|---|
| **H2** B - A | T2 all | +0.067 [+0.036, +0.099] | +0.018 [-0.011, +0.047] | +0.056 [+0.029, +0.084] | +0.047 | **met (2/3)** |
| H2 B - A | T2 no T1 receipts | +0.059 [+0.027, +0.093] | +0.014 [-0.016, +0.043] | +0.052 [+0.024, +0.080] | +0.042 | met (2/3) |
| **H2** B - A | T3 all | +0.154 [+0.120, +0.189] | +0.093 [+0.061, +0.125] | +0.142 [+0.110, +0.174] | +0.130 | **met (3/3)** |
| H2 B - A | T3 no T1 receipts | +0.156 [+0.119, +0.194] | +0.097 [+0.062, +0.133] | +0.143 [+0.109, +0.179] | +0.132 | met (3/3) |
| **H1** B - TruFor | T2 all | +0.029 [-0.007, +0.065] | +0.008 [-0.029, +0.046] | +0.033 [-0.003, +0.068] | +0.023 | **not met (0/3)** |
| H1 B - TruFor | T2 no T1 receipts | +0.016 [-0.023, +0.052] | -0.003 [-0.044, +0.035] | +0.021 [-0.013, +0.056] | +0.011 | not met (0/3) |
| **H1** B - TruFor | T3 all | +0.138 [+0.100, +0.179] | +0.098 [+0.058, +0.136] | +0.161 [+0.124, +0.199] | +0.132 | **met (3/3)** |
| H1 B - TruFor | T3 no T1 receipts | +0.140 [+0.098, +0.182] | +0.098 [+0.057, +0.140] | +0.159 [+0.120, +0.198] | +0.132 | met (3/3) |

Secondary (frozen dev thresholds):
- Authentic false alarms stayed near the dev budget: FPR A 0.045/0.055/0.022, B 0.040/0.027/0.024 on both sets
  (same 550 pages). TruFor's dev threshold does not transfer (FPR 0.676).
- Few edits are caught: TPR on T2 A 0.14-0.17, B 0.25-0.33; on T3 A 0.13-0.14, B 0.22-0.33.
- Localisation (pixel F1 on edited pages): T2 A 0.07-0.11, B 0.14-0.24, TruFor 0.22; T3 A 0.05-0.09,
  B 0.14-0.26, TruFor 0.06.
- Per generator (T2): gemini-nano A 0.63-0.65, B 0.67-0.70; qwen-inpaint (47 edits) A 0.79-0.84, B 0.78-0.85,
  i.e. no B advantage on Qwen.
- Size: AIForge boxes are all medium or large (no small bin); role: most AIForge field names map to "other"
  (T2 548/728), so the per-role split is not informative.

Exploratory, not declared in the freeze (computed from the prediction CSVs + `metadata.jsonl` source field):
the negatives mix sources (WildReceipt 382, CORD 168, no SROIE), so pooled AUROC partly measures how a model
scores each receipt dataset. Within CORD (CORD edits vs CORD authentic) B stays close to its pooled CORD value
(T2 0.85/0.78/0.86 vs 0.86/0.83/0.90 pooled) while TruFor falls from 0.85 to 0.53, so part of TruFor's T2
signal is a source effect. On WildReceipt every model is weak (B 0.60-0.64, A 0.57-0.61 within source).

Reading:
- H2 holds on all three test sets (T1-AnyText, T2, T3), on both declared subsets: training on generative edits
  transfers to unseen generators better than training on traditional edits, and the gap grows with the newest
  generator (T3 +0.13).
- H1 holds on T1 and T3 but **not on T2**: on AIForge v1, B is not significantly better than zero-shot TruFor.
- In absolute terms the detectors do not transfer well to AIForge-Doc (B 0.68-0.74 page AUROC, 22-33% of
  edits caught at 2-4% false alarms), against 0.97-0.98 on T1-AnyText. AIForge edits come from other generators
  and AIForge's own editing pipeline, unlike the edits we train on and the AnyText edits of T1 (both made by our
  pipeline on our receipts), so T1 overstates performance on edits made elsewhere.
- No number here was used to change anything; per the freeze these are final.
