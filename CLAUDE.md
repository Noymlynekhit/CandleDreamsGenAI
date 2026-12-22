# CLAUDE.md: FinShield (GenAI course, HIT, Sean Egorov + Noy Mlynek)

Detect and localise AI-edited text fields on receipts. Research question (H2): does SegFormer-B2 fine-tuned on
**generative** edits (condition B) beat the same model fine-tuned on **traditional** edits (condition A), and
zero-shot detectors, on **unseen** generators?

**Start here: `docs/interim_handoff.md`.** It has the current status, every decision since the proposal with its
evidence, the results (interim 5-8, final 9-11) and the open items (section 4). Numbers there come from files in `results/`.

## Hard rules (do not break these, they are what makes the results valid)
- Thresholds and checkpoints are chosen on **dev only**. Test evaluation always passes
  `--threshold-from results/metrics/<same model>_dev.json`; `evaluate.py` refuses test splits without it.
- **AIForge-Doc T2/T3 were opened once on 22 Dec** under the agreed freeze (`docs/freeze.md`). Their results
  are final: never tune, re-select or re-threshold anything on them.
- Train and dev always use `exclude_docs_file: data/processed/aiforge_banlist.json` (527 CORD receipts are the
  sources of AIForge test images). `test_id` (T1) needs no ban.
- A and B configs differ **only** in `train_editors` (and `run_name`). Any other change goes into both.
- AIForge-Doc is CC BY-NC-SA and gated: never commit or share it. Each person downloads it with their own HF account.
- `data/`, `results/checkpoints/`, `results/error_analysis/` are git-ignored (size, licences). Never commit secrets.
- Ask before running long GPU jobs on a teammate's machine, and before pushing.

## Environment (Windows 11, RTX 5060 Ti 16 GB = Blackwell, needs CUDA 12.8 wheels)
```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m pytest -q tests          # 103 tests, CPU, should all pass
```
Sean's working versions: Python 3.11.18, torch 2.11.0+cu128. `.venv-anytext` (separate, old transformers/diffusers)
is only needed to *regenerate* AnyText edits via `scripts/anytext_worker.py`; evaluation does not need it.

## Data and checkpoints (not in git; copy from Sean)
Keep these relative paths (`t1_anytext_eval` points into its two sibling folders):
```
data/processed/interim_v1/            3.8 GB  train/dev/test_id: authentic + text_rerender (A) + glyph_sdxl_inpaint (B)
data/processed/heldout_anytext_test/  159 MB  AnyText edits of the 115 test_id receipts (unseen generator)
data/processed/t1_anytext_eval/       metadata only: authentic test_id + AnyText edits, for evaluation
data/processed/aiforge_banlist.json   leakage ban list
data/processed/cord/                  registry + splits
results/checkpoints/segformer_b2_{A,B_glyph}_s{0,1,2}/best.pt   105 MB each
```

## Commands (run from the repo root)
```powershell
# train (about 3.5 min/epoch, 15 epochs max, early stop patience 4)
.venv\Scripts\python.exe -m src.training.train --config configs/train_segformer_B_glyph.yaml --seed 0
# evaluate on dev (fits thresholds)
.venv\Scripts\python.exe -m src.evaluation.evaluate --model segformer --ckpt results/checkpoints/segformer_b2_B_glyph_s0/best.pt --data data/processed/interim_v1 --split dev --exclude-docs-file data/processed/aiforge_banlist.json --run-name segB_s0_dev
# evaluate on a test set with FROZEN dev thresholds (ckpt string must match the dev JSON exactly)
.venv\Scripts\python.exe -m src.evaluation.evaluate --model segformer --ckpt results/checkpoints/segformer_b2_B_glyph_s0/best.pt --data data/processed/t1_anytext_eval --split test_id --threshold-from results/metrics/segB_s0_dev.json --run-name segB_s0_t1_anytext
# paired A vs B bootstrap
.venv\Scripts\python.exe -m src.evaluation.compare --a results/predictions/segA_s0_dev.csv --b results/predictions/segB_s0_dev.csv --out results/metrics/compare_dev.json
```

## Practical gotchas on Windows
- Long runs: launch detached and log with `cmd /c "... > file.out 2>&1"` plus `PYTHONUNBUFFERED=1`.
  Windows PowerShell 5.1 `*>` writes UTF-16 logs that grep cannot read.
- Set `PYTHONIOENCODING=utf-8` (cp1252 crashes on some library prints).
- Disable sleep during training (`powercfg /change standby-timeout-ac 0`); a sleeping PC silently stalls epochs.
- Each epoch's result is written to `results/experiment_logs/<run>.csv`; trust that file over console output.
