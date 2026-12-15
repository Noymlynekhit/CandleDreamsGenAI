# FinShield AI: detecting AI-edited fields on receipts

**Can a tampering detector trained on generative (diffusion) edits of real receipts localise edits made by image generators it never saw, better than one trained on traditional edits?**

GenAI course project, HIT, 2026–27. Team: Sean Egorov, Noy Mlynek.

> **Status (18 Nov 2026):** the pipeline code is in place and tested on CPU (unit tests + toy-data dry runs).
> GPU generation on CORD and the baselines are the work for the **interim presentation (week 9)**. Every number in
> *Results* will be filled in from `results/metrics/*.json`, never typed by hand.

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
  A[Real receipt<br/>CORD v2] --> B[Registry<br/>pHash groups,<br/>group-level splits]
  B --> C[Field ROI + target text<br/>attribute-controlled]
  C --> D1[A: traditional edit<br/>erase + re-typeset]
  C --> D2[B: generative edit<br/>SDXL inpaint / AnyText]
  C --> D0[Authentic copy]
  D0 & D1 & D2 --> E[Matched post-processing<br/>JPEG / resample / noise]
  E --> F[QC: outside-mask = 0,<br/>edit strength, OCR]
  F --> G[SegFormer-B2<br/>fine-tuned]
  G --> H[Pixel map → page score<br/>→ analyst review]
  F -.held-out.-> T[Unseen generators:<br/>FLUX.1-Fill, AIForge-Doc]
```
*TODO (interim):* export as `visuals/visual_abstract.png` with real input/output examples.

## 4. Datasets
| Dataset | Role | Size (reported) | Labels used | Licence | Status |
|---|---|---|---|---|---|
| CORD v2 (`naver-clova-ix/cord-v2`) | Source receipts for all training and dev edits | 800 / 100 / 100 | Line-level category + word quads → field ROIs | CC BY 4.0 | Loader ready (`src/data/cord.py`) |
| AIForge-Doc v1/v2 (HF `Scam-AI/...`) | **External test only**, unseen generators | v2: 2,453 / 613 pairs | Field masks | Access request | Request in week 1 |
| Generated: `interim_v1` | Train/dev/test of our own edits | ≈1,000 authentic + ≈1,000 per editor | Semantic mask = edited box | Inherits CC BY 4.0 + generator terms | To generate (week 1–2) |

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
| Generative editor (B1) | SDXL inpainting 0.1 (`diffusers`) | Strong open inpainter that fits a T4. Text-agnostic. |
| Generative editor (B2) | AnyText (ICLR 2024, Apache-2.0) | Writes a *specified* string: the realistic fraud case |
| Fallback (B2′) | Glyph-guided SDXL (re-typeset, then regenerate at strength 0.55) | Used if AnyText cannot be installed |
| Held-out generator | FLUX.1-Fill-dev, 4-bit | Unseen-generator test. Non-commercial licence, academic use. |
| Baseline B0 | Error Level Analysis | Training-free classical forensics |
| Baseline B1 | TruFor (pretrained, zero-shot) | Published SOTA reference: done, chance-level on our receipts (see `docs/interim_handoff.md` section 7) |
| Main model | SegFormer-B2 (MiT-B2 ImageNet init) | Hierarchical encoder keeps small-region detail; ~27M params; fits a 16 GB GPU |

Inference uses overlapping 512 px sliding windows (receipts are tall and the edit is small). The page score is the
mean of the top 0.1% of pixel probabilities.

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
  The clean unseen-generator claim therefore rests on `test_id` and the held-out generators (FLUX.1-Fill, AIForge-Doc),
  not on dev.
- Amount fields are re-typeset right-aligned and text fields left-aligned, as on CORD receipts. Fonts are open
  substitutes (DejaVu/Liberation), not the printers' fonts, which is a realistic cue for a manual forgery.

## 7. Training process
`python -m src.training.train --config configs/train_segformer_A.yaml --seed 0`

AdamW (lr 6e-5, wd 0.01), poly schedule, 15 epochs, early stop (patience 4), batch 8 × 512² crops, BCE (pos_weight 10)
+ Dice on tampered crops, AMP on a T4. On tampered pages 70% of crops are placed over the edit. With the 1:1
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
*Pending interim (week 9).* Tables will be generated from `results/metrics/*.json`.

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
scripts/        toy-data generator, make_tables.py (README/slide tables from results JSON)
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
