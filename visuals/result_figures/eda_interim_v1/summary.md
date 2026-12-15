# EDA summary: `data\processed\interim_v1`

Samples: 2998 | rejects: 0

_Interpretation lines were drafted from the tables below; re-running `src/eda/analysis.py` regenerates this file with TODO lines, so copy them over if you rerun it._

## 1. Sanity

| split   | label     | editor             |   n |
|:--------|:----------|:-------------------|----:|
| dev     | authentic | none               | 112 |
| dev     | tampered  | glyph_sdxl_inpaint | 112 |
| dev     | tampered  | text_rerender      | 112 |
| test_id | authentic | none               | 115 |
| test_id | tampered  | glyph_sdxl_inpaint | 115 |
| test_id | tampered  | text_rerender      | 115 |
| train   | authentic | none               | 773 |
| train   | tampered  | glyph_sdxl_inpaint | 772 |
| train   | tampered  | text_rerender      | 772 |

- missing images: 0; masks: 0; diff masks: 0

- duplicate sample_ids: 0

- tampered samples with empty mask: 0; authentic samples with a mask: 0

Image size (px):

| index   |   img_w |   img_h |
|:--------|--------:|--------:|
| min     |    1000 |  1000   |
| mean    |    1000 |  1544.9 |
| max     |    1000 |  2960   |

![01_sanity.png](01_sanity.png)

**Interpretation (draft, 15 Dec; check and reword before submission):** All 2,998 pages and their masks are present with no duplicates, and pages are 1,000 px wide but 1,000-2,960 px tall, so models score the full page with a sliding window instead of squashing it to a square.

## 2. Coverage

Role x size bin x editor:

| qc.role   | qc.size_bin   | editor             |   n |
|:----------|:--------------|:-------------------|----:|
| amount    | large         | glyph_sdxl_inpaint | 239 |
| amount    | large         | text_rerender      | 239 |
| amount    | medium        | glyph_sdxl_inpaint | 152 |
| amount    | medium        | text_rerender      | 152 |
| amount    | small         | glyph_sdxl_inpaint |   7 |
| amount    | small         | text_rerender      |   7 |
| item_name | large         | glyph_sdxl_inpaint | 274 |
| item_name | large         | text_rerender      | 274 |
| item_name | medium        | glyph_sdxl_inpaint |  45 |
| item_name | medium        | text_rerender      |  45 |
| item_name | small         | glyph_sdxl_inpaint |   2 |
| item_name | small         | text_rerender      |   2 |
| quantity  | medium        | glyph_sdxl_inpaint |  13 |
| quantity  | medium        | text_rerender      |  13 |
| quantity  | small         | glyph_sdxl_inpaint |  61 |
| quantity  | small         | text_rerender      |  61 |
| total     | large         | glyph_sdxl_inpaint | 205 |
| total     | large         | text_rerender      | 205 |
| total     | medium        | glyph_sdxl_inpaint |   1 |
| total     | medium        | text_rerender      |   1 |

Field categories:

| field_category           |   n |
|:-------------------------|----:|
| menu.nm                  | 642 |
| total.total_price        | 412 |
| menu.price               | 346 |
| menu.cnt                 | 148 |
| sub_total.subtotal_price | 120 |
| total.changeprice        | 108 |
| menu.unitprice           |  98 |
| total.cashprice          |  86 |
| sub_total.tax_price      |  38 |

![02_coverage.png](02_coverage.png)

**Interpretation (draft, 15 Dec; check and reword before submission):** Small boxes are rare (9 of 719 amount and item-name edits) and quantities are almost always small, so small-box results have wide intervals; oversampling small boxes is one of the planned dev ablations.

## 3. Realism

ROI vs same-size region elsewhere (per editor; mean/std over samples):

| editor             |   roi_mean_mean |   roi_mean_std |   ref_mean_mean |   ref_mean_std |   roi_std_mean |   roi_std_std |   ref_std_mean |   ref_std_std |
|:-------------------|----------------:|---------------:|----------------:|---------------:|---------------:|--------------:|---------------:|--------------:|
| glyph_sdxl_inpaint |          155.15 |          31.38 |          149.49 |          46.28 |          34.45 |         15.57 |          18.22 |         17.28 |
| text_rerender      |          155.56 |          31.75 |          149.13 |          47.53 |          34.72 |         15.86 |          18.21 |         16.62 |

![03_realism_stats.png](03_realism_stats.png)
![03_roi_crops.png](03_roi_crops.png)

**Interpretation (draft, 15 Dec; check and reword before submission):** A and B change the field's brightness and contrast by the same amount (ROI std 34.7 vs 34.5), so the two conditions are matched in low-level statistics and differ in how the text is made, which is what H2 needs.

## 4. Variability

Near-duplicate pHash pairs between different source docs (Hamming <= 6) within each split:

| split   |   n_images |   near_dup_pairs |
|:--------|-----------:|-----------------:|
| dev     |        336 |              135 |
| test_id |        345 |              135 |
| train   |       2317 |              450 |

- unique target_text: 889 of 1998 tampered samples

![04_roi_area.png](04_roi_area.png)

**Interpretation (draft, 15 Dec; check and reword before submission):** Receipts repeat (450 near-duplicate image pairs in train), so near-duplicates are grouped before splitting and every confidence interval resamples whole groups.

## 5. Label quality

Semantic vs diff mask:

| editor             |   iou_mean |   iou_min |   changed_frac_mean |   changed_frac_min |
|:-------------------|-----------:|----------:|--------------------:|-------------------:|
| glyph_sdxl_inpaint |      0.359 |     0.052 |               0.359 |              0.052 |
| text_rerender      |      0.319 |     0.055 |               0.319 |              0.055 |

QC reject reasons:

_(empty)_

![05_label_quality.png](05_label_quality.png)

**Interpretation (draft, 15 Dec; check and reword before submission):** Only about a third of the field box actually changes (IoU 0.32-0.36 with the changed pixels), so pixel F1 against the whole box understates localisation; we keep the box as the label because AIForge-Doc (T2/T3) uses whole-field masks.

## 6. Leakage / shortcuts

- split leakage: OK: no doc_id or group_id spans more than one split

- nuisance-only decision tree, grouped CV by group_id: ROC AUC = 0.500 (ok; ~0.5 expected)

![06_shortcuts.png](06_shortcuts.png)

**Interpretation (draft, 15 Dec; check and reword before submission):** A decision tree on nuisance features only (size, compression, noise) is at chance (AUROC 0.500, grouped CV), so post-processing does not give the label away and needs no change.

## 7. Bias & balance

Label per split:

| split   |   authentic |   tampered |
|:--------|------------:|-----------:|
| dev     |         112 |        224 |
| test_id |         115 |        230 |
| train   |         773 |       1544 |

Role per split (tampered):

| split   |   amount |   item_name |   quantity |   total |
|:--------|---------:|------------:|-----------:|--------:|
| dev     |       90 |          76 |         18 |      40 |
| test_id |       84 |          78 |         14 |      54 |
| train   |      622 |         488 |        116 |     318 |

Editor per split (tampered):

| split   |   glyph_sdxl_inpaint |   text_rerender |
|:--------|---------------------:|----------------:|
| dev     |                  112 |             112 |
| test_id |                  115 |             115 |
| train   |                  772 |             772 |

![07_balance.png](07_balance.png)

**Interpretation (draft, 15 Dec; check and reword before submission):** Each condition trains on a 1:1 mix (authentic + its own edits) and roles land near the target mix (train: amount 40%, item name 32%, total 21%, quantity 8% vs 10% planned, because receipts without a quantity field fall back to another role).

## 8. Difficulty

Edit-strength statistics per editor:

| editor             |   mean_abs_diff_count |   mean_abs_diff_mean |   mean_abs_diff_std |   mean_abs_diff_min |   mean_abs_diff_median |   mean_abs_diff_max |   changed_frac_count |   changed_frac_mean |   changed_frac_std |   changed_frac_min |   changed_frac_median |   changed_frac_max |
|:-------------------|----------------------:|---------------------:|--------------------:|--------------------:|-----------------------:|--------------------:|---------------------:|--------------------:|-------------------:|-------------------:|----------------------:|-------------------:|
| glyph_sdxl_inpaint |                   999 |               28.044 |              12.368 |               5.467 |                 27.072 |              80.896 |                  999 |               0.396 |              0.123 |              0.061 |                 0.396 |              0.924 |
| text_rerender      |                   999 |               25.108 |              12.214 |               3.48  |                 23.837 |             106.168 |                  999 |               0.352 |              0.105 |              0.065 |                 0.346 |              0.888 |

10 most subtle tampered samples:

| sample_id                           | editor             |   qc.roi_mean_abs_diff |   qc.roi_changed_frac | original_text    | target_text      |
|:------------------------------------|:-------------------|-----------------------:|----------------------:|:-----------------|:-----------------|
| cord_train_0627__text_rerender      | text_rerender      |                3.48045 |             0.121745  | Total: 12,750    | Total: 16,750    |
| cord_train_0576__text_rerender      | text_rerender      |                3.76071 |             0.125326  | 1 Total 23,000   | 1 Total 63,000   |
| cord_test_0039__text_rerender       | text_rerender      |                4.40088 |             0.0647096 | 5 PCS            | 1 PCS            |
| cord_train_0032__text_rerender      | text_rerender      |                4.42243 |             0.153458  | 36,000           | 46,000           |
| cord_train_0115__text_rerender      | text_rerender      |                5.04344 |             0.14716   | Subtotal 40,455  | Subtotal 90,455  |
| cord_train_0777__text_rerender      | text_rerender      |                5.09667 |             0.145185  | 42,000           | 942,000          |
| cord_validation_0096__text_rerender | text_rerender      |                5.15116 |             0.175237  | SubTotal: 13,636 | SubTotal: 93,636 |
| cord_train_0112__text_rerender      | text_rerender      |                5.41772 |             0.101165  | Tunai 20,000     | Tunai 70,000     |
| cord_test_0039__glyph_sdxl_inpaint  | glyph_sdxl_inpaint |                5.46654 |             0.0606061 | 5 PCS            | 1 PCS            |
| cord_train_0535__text_rerender      | text_rerender      |                5.60258 |             0.202584  | 14,000           | 74,000           |

![08_difficulty.png](08_difficulty.png)

**Interpretation (draft, 15 Dec; check and reword before submission):** B changes slightly more of the box than A (39.6% vs 35.2% of pixels), while the subtlest edits are A's one-digit changes in long fields, so the size x role analysis and the manual audit are needed before reading B's advantage as a pure generator effect.
