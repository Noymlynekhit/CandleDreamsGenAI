# Training quality filter (written 21 Dec 2026, before building final_v1 and before any final training)

Revision notes, experiment 4 ("matched rebuild"). Decided by Sean on 21 Dec: OCR rule only.

## The rule
- Applies to the **TRAIN split only**. Dev, test_id and every test set are never filtered, so the
  evaluation populations do not move.
- An edit passes if EasyOCR reads back the intended text with character error rate
  `qc.ocr_cer_target <= 0.2` (the same readability gate used since Phase 2). A missing CER fails.
- The filter is per receipt and keeps the A/B pairing: if **either** edit (A = text_rerender,
  B = glyph_sdxl_inpaint) of a train receipt fails, **both** edits are dropped and the receipt's
  authentic page is kept (flag `quality_filtered: true`). A train receipt whose other edit was
  rejected at generation is dropped the same way, so A and B train on exactly the same receipts.
- Implemented in `scripts/build_final_dataset.py --filter ocr --max-cer 0.2`; the rule and the
  resulting counts are written into `data/processed/final_v1/build_info.json`.

## Effect (merge of CORD interim_v1 + WildReceipt + SROIE, dry runs on 17 Dec)
| filter | train receipts with A+B edits | train authentic pages |
|---|---|---|
| none | 2,091 | 2,124 |
| **CER <= 0.2 (chosen)** | **1,091** | 2,124 |
| CER <= 0.3 | 1,345 | 2,124 |
| CER <= 0.5 | 1,660 | 2,124 |

## Why OCR only, and not the manual audit
The plan was to set the cut-off from the 200-item blinded audit (`src/evaluation/audit.py`).
The single completed rating (Sean, 21 Dec) cannot be used for that: the "Wrong text" label was
read as "the text was changed" rather than "differs from the intended text". All 59 OCR-readable
A edits were rated "wrong", including exact matches such as intended "Total 14,000" read back by
OCR as "Total 14,000". The ratings are kept (`results/audit/audit_v1_ratings_Sean.csv`) but not used.
So the filter rests on OCR alone, at the pre-existing gate value; no threshold was tuned.

## Limitations to report
- OCR is an imperfect judge of readability: it misses some edits a person can read and passes a
  few that are wrong (the audit was meant to measure this and could not).
- The filter keeps about half of the generated train pairs (1,091 of 2,091), so the final models
  train on the edits that render the intended text best, for both A and B equally.
