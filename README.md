# FinShield AI: detecting AI-edited fields on receipts

**Can a tampering detector trained on generative (diffusion) edits of real receipts localise edits made by image generators it never saw, better than one trained on traditional edits?**

GenAI course project, HIT, 2026–27. Team: Sean Egorov, Noy Mlynek.

> **Status (22 Dec 2026): experiments complete and frozen.** Final models (3 seeds per condition), the dev
> ablations and the one-time AIForge-Doc test (T2/T3) are done; see *Results* below. The full record, with every
> decision and its evidence, is `docs/interim_handoff.md` (sections 9-11); the agreed protocol is `docs/freeze.md`.

---

## 1. Project motivation
Expense claims, loan applications and refunds still rely on photos of receipts and similar documents. Open image
editors can now rewrite a single field (an amount, an item name) so that it matches the page's font, ink and paper.
Published zero-shot detectors drop to near chance on such edits: AIForge-Doc (arXiv 2602.20569) reports a
document-tampering detector at AUC 0.563 on AI-edited fields. Fine-tuning on generative edits is left open there.
We test whether it helps, and whether it **generalises to unseen generators**.

## 2. Problem statement
| | |
|---|---|
| **Input** | Photo or scan of a receipt (RGB, any size) |
| **Output** | Per-pixel tamper probability map, plus a page-level suspicion score with a dev-calibrated threshold |
| **Task** | Binary segmentation of edited regions (primary) and page classification (derived) |
| **User** | An analyst who reviews flagged receipts. The system supports a human decision and does not replace it. |
| **Constraint** | Visual forensics only: the system cannot tell whether a figure is *true*, only whether the pixels were edited |

Lecturer feedback on the proposal is built in: no synthetic company templates. Instead we take **real receipts** and
**regenerate one local field (~100×20–100×100 px)** with a generative model, then compare trained against untrained detectors.

## 3. Visual abstract
```mermaid
flowchart LR
  A[Real receipt<br/>CORD v2, WildReceipt, SROIE] --> B[Registry<br/>pHash groups,<br/>group-level splits]
  B --> C[Field ROI + target text<br/>attribute-controlled]
  C --> D1[A: traditional edit<br/>erase + re-typeset]
  C --> D2[B: generative edit<br/>glyph-guided SDXL]
  C --> D0[Authentic copy]
  D0 & D1 & D2 --> E[Matched post-processing<br/>JPEG / resample / noise]
  E --> F[QC: outside-mask = 0,<br/>edit strength, OCR]
  F --> G[SegFormer-B2<br/>fine-tuned]
  G --> H[Pixel map → page score<br/>→ analyst review]
  F -.held-out.-> T[Unseen generators:<br/>AnyText T1, AIForge-Doc T2/T3]
```
*TODO (interim):* export as `visuals/visual_abstract.png` with real input/output examples.

## 4. Datasets
| Dataset | Role | Size (reported) | Labels used | Licence | Status |
|---|---|---|---|---|---|
| CORD v2 (`naver-clova-ix/cord-v2`) | Source receipts (train/dev/test_id) | 800 / 100 / 100 | Line-level category + word quads → field ROIs | CC BY 4.0 | Used (`src/data/cord.py`) |
| WildReceipt, SROIE | Extra train/dev source receipts (numeric fields only), added for the final | 731 + 620 train, 167 + 99 dev | Field boxes | Each dataset's own terms (public research datasets) | Used |
| AIForge-Doc v1/v2 (HF, gated) | **External test only** (T2 = v1, T3 = v2), unseen generators | T2 1,278 / T3 1,080 receipt pages | Field masks | CC BY-NC-SA, never committed | Opened once, 22 Dec |
| Generated: `final_v1` | Our own edits: train/dev + T1 (`test_id`) | train 2,124 authentic + 1,091 per editor; dev 378 + 373; test_id 115 each | Semantic mask = edited box | Inherits source licences + generator terms | Built (train filter OCR CER ≤ 0.2, `docs/filter_rule.md`) |

Receipts that are sources of AIForge-Doc test images (pHash match) are banned from train and dev
(`data/processed/aiforge_banlist_all.json`), which leaves 2,526 train pages per condition and 936 dev pages.

**Splits.** Near-duplicate receipts (pHash, Hamming ≤ 24/256) are merged into one group *before* any edit is made.
Splits are assigned per group. CORD's official splits are kept (train → `train`, validation → `dev`, test → `test_id`),
so the 800/100/100 sizes and comparability with published CORD work are preserved. The registry warns if one
near-duplicate group grows suspiciously large. All variants of a receipt (authentic, A, B) share its split, and
`assert_no_leakage` runs before every training job and every generation run.

**Not committed:** raw and processed images (size). The repository keeps metadata, sample images in `data/samples/`, and
the scripts that rebuild everything.

## Related work (interim table: slides)
| Work | What it gives this project |
|---|---|
| AIForge-Doc v1/v2 (arXiv 2602.20569, 2604.25213) | The gap (zero-shot detectors near chance on AI-edited fields) and our external unseen-generator test |
| DocTamper / DTD (Qu et al., CVPR 2023) | Standard document-tampering detector and dataset; same mask convention |
| TruFor (Guillaro et al., CVPR 2023) | Strongest pretrained forensic baseline |
| AnyText (Tuo et al., ICLR 2024) | Text-aware generator used to write a *specified* value |
| SegFormer (Xie et al., NeurIPS 2021) | Our trained localisation model |

## 5. Models and pipeline
| Component | Model | Why |
|---|---|---|
| Traditional editor (A) | OpenCV inpainting + font-matched re-typesetting | Matched-budget control: the edit method is the only variable |
| Generative editor (B, used) | Glyph-guided SDXL inpainting (re-typeset, then regenerate at strength 0.45) | Writes the specified text and passed the pilot gate. Plain SDXL inpainting was dropped (it erased fields). |
| Held-out generator (T1) | AnyText (ICLR 2024, Apache-2.0) | Failed the readability gate for training, so it became the unseen-generator test on `test_id` |
| Held-out generators (T2/T3) | AIForge-Doc v1 (Gemini-Nano, Qwen-inpaint), v2 (GPT-image-2) | External unseen-generator test, opened once after the freeze |
| Baseline B0 | Error Level Analysis | Training-free classical forensics: chance on dev (0.502) |
| Baseline B1 | TruFor (pretrained, zero-shot) | Published SOTA reference (H1) |

FLUX.1-Fill was planned as a held-out generator; it is supported in `src/generation/diffusion.py` but was not run,
because AnyText and AIForge-Doc already cover the unseen-generator tests.
| Main model | SegFormer-B2 (MiT-B2 ImageNet init) | Hierarchical encoder keeps small-region detail; ~27M params; fits a 16 GB GPU |

Inference uses overlapping 512 px sliding windows (receipts are tall and the edit is small). The page score is the
mean of the 500 highest pixel probabilities (`page_score` in `src/evaluation/metrics.py`).

## 6. Data augmentation and generation
*Code:* `src/generation/`. *Configs:* `configs/generate_*.yaml`. *Per-sample record:* `metadata.jsonl`.

- **Attribute control.** Field role (amount / total / item name / quantity), ROI size bin and target text are sampled
  to fixed proportions (`src/data/roi.py`). Amounts are perturbed in a format-preserving way (`45,000 → 48,000`). Names are
  swapped with names from the *same split*.
- **Pairing.** Every editor rewrites the *same field* to the *same target text* inside the *same edit box*. The box is widened so
  longer text keeps its original glyph size.
- **Exact labels.** Diffusion runs on a 512 px context window, and only the masked pixels are pasted back. Outside the mask the page
  is bit-identical to the source (asserted by QC).
- **Shortcut control.** Authentic pages get the same post-processing distribution (JPEG quality, resampling, noise),
  shared per document. EDA check 6 trains a tree on these nuisance variables and expects AUC ≈ 0.5.
- **QC and filtering.** `outside_changed_px = 0`, `roi_changed_frac ≥ 0.05`, and optional OCR readability of the target text.
  Rejected samples are kept in `rejects.jsonl` with reasons, never silently dropped.
- **Staged scale-up.** Pilot Phase 1 (20 receipts, every sample inspected), then Phase 2 (200, pass-rate gate), then the full set.
  The gate report is produced by `python -m src.generation.gate --data <dir>`.

**Known design caveats (reported, not hidden):**
- Per-pixel footprint differs by editor. Diffusion editors regenerate every pixel in the box (VAE round trip). The
  traditional editor changes glyph pixels plus inpainted background. The label is the whole box for all editors, and EDA
  check 5 reports the changed-pixel fraction per editor.
- Condition A's checkpoint is selected on dev pages that include generative edits (no single generator is favoured).
  The clean unseen-generator claim therefore rests on the held-out generators (AnyText on `test_id`, AIForge-Doc),
  not on dev.
- Amount fields are re-typeset right-aligned and text fields left-aligned, as on CORD receipts. Fonts are open
  substitutes (DejaVu/Liberation), not the printers' fonts, which is a realistic cue for a manual forgery.

## 7. Training process
`python -m src.training.train --config configs/train_final_A.yaml --seed 0` (and `train_final_B_glyph.yaml`; the two
configs differ only in `train_editors` and `run_name`)

AdamW (lr 6e-5, wd 0.01), poly schedule, 15 epochs, early stop (patience 4), batch 8 × 512² crops, BCE (pos_weight 10)
+ Dice on tampered crops, AMP on an RTX 5060 Ti 16 GB (about 11 min per epoch on `final_v1`). On tampered pages 70% of crops are placed over the edit. With the 1:1
authentic:tampered ratio, about 35% of all crops therefore contain edited pixels. Crop randomness is seeded per
(seed, epoch, item), so it is reproducible and does not repeat across DataLoader workers. Checkpoints are selected on **dev** page-AUROC, and the test
splits are never loaded. Seeds 0/1/2 are used for the final report. Hardware and time are logged to `train_summary.json`.

## 8. Evaluation and metrics
`python -m src.evaluation.evaluate --model segformer --ckpt <best.pt> --data <dir> --split dev`

- **Page level:** AUROC (primary), AUPRC, TPR@5%FPR, and F1 at a threshold fit on dev and frozen for test.
- **Pixel level:** per-image F1 and IoU (pixel threshold fit on dev), hit rate, and false-positive pixel rate on authentic pages.
- **Breakdowns:** by editor, field role and ROI size. Each group is scored against all authentic pages.
- **Same pages for every method:** by default only *pair-complete* receipts are scored, so every editor passed QC on the
  same receipts. Per-editor numbers are then computed on the same documents (`--all-pages` lifts this, and the JSON records it).
- **Uncertainty:** group-clustered bootstrap CIs for every overall and per-group AUROC. The paired bootstrap for
  AUROC(B) − AUROC(A) on the same pages is the H2 statistic:
  `python -m src.evaluation.compare --a results/predictions/<A>.csv --b results/predictions/<B>.csv --out results/metrics/compare.json`.
- **Error analysis:** heatmap overlays of the worst false negatives and false positives in `results/error_analysis/<run>/`.
- **Tables:** `python scripts/make_tables.py --metrics results/metrics/*.json --out results/tables` writes the markdown
  tables and the per-editor chart used in the README and slides.

**Inference on a new image:**
```bash
python -m src.evaluation.predict --model segformer --ckpt results/checkpoints/segformer_b2_A_s0/best.pt \
    --threshold-from results/metrics/segA_s0_dev.json --image receipt.jpg --out results/inference
# -> receipt_heatmap.png, receipt_overlay.png, receipt.json {page_score, threshold, verdict, suspicious_pixel_fraction}
```
The page score is an uncalibrated suspicion score for prioritising review. It is not a fraud probability.

## 9. Results
Final models: SegFormer-B2 on `final_v1`, seeds 0/1/2 per condition, page threshold fit on dev (FPR ≤ 5%) and
frozen for every test set. Generated tables: `results/tables/final/overall.md`, `by_editor.md`,
`t2_t3_compare.csv`; paired tests: `results/metrics/compare_fin*.json`. Details and caveats:
`docs/interim_handoff.md` sections 9–11.

**Page AUROC, per seed (s0 / s1 / s2):**

| Test set | A (traditional edits) | B (generative edits) | TruFor (zero-shot) |
|---|---|---|---|
| Dev (our edits, both types) | 0.917 / 0.910 / 0.915 | 0.972 / 0.970 / 0.974 | – |
| T1: AnyText on `test_id` | 0.942 / 0.942 / 0.970 | 0.981 / 0.977 / 0.973 | 0.482 |
| T2: AIForge-Doc v1 | 0.636 / 0.664 / 0.651 | 0.703 / 0.682 / 0.707 | 0.674 |
| T3: AIForge-Doc v2 | 0.562 / 0.583 / 0.597 | 0.716 / 0.676 / 0.739 | 0.578 |

**Hypotheses** (paired group bootstrap per seed; a test is met if the mean difference is > 0 and the 95% CI
excludes 0 in at least 2 of 3 seeds):

| | T1 (AnyText) | T2 (AIForge v1) | T3 (AIForge v2) |
|---|---|---|---|
| **H2**: B − A | +0.026, met (2/3) | +0.047, met (2/3) | +0.130, met (3/3) |
| **H1**: B − TruFor | +0.495, met (3/3) | +0.023, **not met** (0/3) | +0.132, met (3/3) |

T1 is a **development check, not a sealed test**: it was first scored on 30 Nov with the interim models, its errors
helped plan later changes, and the final models were scored on it before the freeze. T2 and T3 were opened once,
after the freeze. On only the 39 OCR-readable T1 edits (the primary T1 endpoint named at the midterm) H2 has the
same direction but is **not met**: mean +0.023, CI excludes 0 in 0/3 seeds.

What this means:
- Training on generative edits transfers to unseen generators better than training on traditional edits, on all
  three test sets, and the gap is largest on the newest generator (GPT-image-2, T3).
- On AIForge-Doc v1, B is not significantly better than zero-shot TruFor.
- Absolute performance drops sharply outside our own pipeline: B goes from 0.97–0.98 on T1 to 0.68–0.74 on
  AIForge-Doc and catches 22–33% of edited pages at a 2–4% false-alarm rate. False alarms on authentic pages stay
  near the dev budget, so the dev thresholds transfer; detection rate is what falls.
- Dev ablations (fixed-length training, small-box oversampling; seed 0) leave overall dev AUROC unchanged and
  lift B on small boxes by about +0.05 (handoff section 10). They did not change the frozen models.

## Reproducibility
```bash
pip install -r requirements.txt                        # Python 3.11, see environment.yml
python -m pytest -q tests                              # unit tests, CPU, a few seconds
rm -rf data/samples/toy_generated                      # generation resumes from an existing out_dir; start clean
python scripts/make_toy_sources.py                      # CPU dry run of the whole pipeline
python -m src.data.registry --sources data/samples/toy/sources.jsonl --out data/samples/toy/registry.jsonl
python -m src.generation.run --config configs/generate_toy.yaml
python -m src.eda.analysis --data data/samples/toy_generated --out visuals/result_figures/eda_toy
python -m src.training.train --config configs/train_smoke.yaml
```
GPU steps (CORD, generators, SegFormer) run in `notebooks/00_colab_gpu_runbook.ipynb`. Gated models (FLUX.1-Fill) and
AIForge-Doc need a Hugging Face token. Run `huggingface-cli login`, or export `HF_TOKEN` (see `.env.example` for the
variables). Nothing in the code reads a `.env` file, and secrets are never committed.

**Generation runs are resumable and guarded.** Finished samples are checkpointed to `*.partial.jsonl`. Crashed edits
(OOM, download errors) are retried on re-run. A re-run with a different sample-defining config into the same `out_dir`
is refused, because records would otherwise mix configs.

## Repository structure
```
configs/        generation, training, smoke-test configs (YAML)
src/data/       CORD loader, schema, registry (groups, splits, leakage check), ROI planning
src/generation/ editors (traditional, diffusion, AnyText, glyph fallback), post-processing, QC, OCR, run.py, gate.py
src/eda/        8-check EDA for synthetic datasets
src/models/     ELA baseline, SegFormer
src/training/   crop dataset, training loop
src/evaluation/ metrics (bootstrap CIs), evaluate.py, compare.py (paired A vs B), predict.py (inference)
notebooks/      00 GPU runbook (Colab), 01 data exploration
scripts/        toy-data generator, build_final_dataset.py, convert_aiforge.py (T2/T3), run_t2_t3.sh,
                compare_t2_t3.py, make_tables.py (README/slide tables from results JSON)
docs/           interim_handoff.md (full record), freeze.md (agreed T2/T3 protocol), filter_rule.md, threshold_rule.md
tests/          unit tests (geometry, registry, ROI, editors, QC, CORD parsing, diffusion geometry)
slides/         proposal / midterm / final (PPTX + PDF)
data/ results/ visuals/   samples + metadata / metrics, predictions, logs / figures
```

## Team
| Member | Responsibilities |
|---|---|
| Sean Egorov | TODO (filled at interim from the completion-plan table) |
| Noy Mlynek | TODO |

AI assistance (Claude) was used for code scaffolding and review. All design decisions and results are the team's own,
as the course's how-to-use-AI guide requires.
