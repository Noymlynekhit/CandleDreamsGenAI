# EDA summary: `data\processed\pilot_phase2_local`

Samples: 800 | rejects: 0

## 1. Sanity

| split   | label     | editor             |   n |
|:--------|:----------|:-------------------|----:|
| train   | authentic | none               | 200 |
| train   | tampered  | anytext            | 200 |
| train   | tampered  | glyph_sdxl_inpaint | 200 |
| train   | tampered  | text_rerender      | 200 |

- missing images: 0; masks: 0; diff masks: 0

- duplicate sample_ids: 0

- tampered samples with empty mask: 0; authentic samples with a mask: 0

Image size (px):

| index   |   img_w |   img_h |
|:--------|--------:|--------:|
| min     |    1000 |  1179   |
| mean    |    1000 |  1527.3 |
| max     |    1000 |  2735   |

![01_sanity.png](01_sanity.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)

## 2. Coverage

Role x size bin x editor:

| qc.role   | qc.size_bin   | editor             |   n |
|:----------|:--------------|:-------------------|----:|
| amount    | large         | anytext            |  49 |
| amount    | large         | glyph_sdxl_inpaint |  49 |
| amount    | large         | text_rerender      |  49 |
| amount    | medium        | anytext            |  29 |
| amount    | medium        | glyph_sdxl_inpaint |  29 |
| amount    | medium        | text_rerender      |  29 |
| item_name | large         | anytext            |  58 |
| item_name | large         | glyph_sdxl_inpaint |  58 |
| item_name | large         | text_rerender      |  58 |
| item_name | medium        | anytext            |   6 |
| item_name | medium        | glyph_sdxl_inpaint |   6 |
| item_name | medium        | text_rerender      |   6 |
| quantity  | medium        | anytext            |   3 |
| quantity  | medium        | glyph_sdxl_inpaint |   3 |
| quantity  | medium        | text_rerender      |   3 |
| quantity  | small         | anytext            |  11 |
| quantity  | small         | glyph_sdxl_inpaint |  11 |
| quantity  | small         | text_rerender      |  11 |
| total     | large         | anytext            |  44 |
| total     | large         | glyph_sdxl_inpaint |  44 |
| total     | large         | text_rerender      |  44 |

Field categories:

| field_category           |   n |
|:-------------------------|----:|
| menu.nm                  | 192 |
| total.total_price        | 132 |
| menu.price               |  96 |
| menu.cnt                 |  42 |
| total.changeprice        |  36 |
| total.cashprice          |  30 |
| menu.unitprice           |  27 |
| sub_total.tax_price      |  24 |
| sub_total.subtotal_price |  21 |

![02_coverage.png](02_coverage.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)

## 3. Realism

ROI vs same-size region elsewhere (per editor; mean/std over samples):

| editor             |   roi_mean_mean |   roi_mean_std |   ref_mean_mean |   ref_mean_std |   roi_std_mean |   roi_std_std |   ref_std_mean |   ref_std_std |
|:-------------------|----------------:|---------------:|----------------:|---------------:|---------------:|--------------:|---------------:|--------------:|
| anytext            |          154.91 |          34.15 |          151.12 |          40.45 |          38.32 |         15.25 |          19.61 |         16.07 |
| glyph_sdxl_inpaint |          155.57 |          29.21 |          156.83 |          38.65 |          35.17 |         14.71 |          18.85 |         16.54 |
| text_rerender      |          155.37 |          29.51 |          147.05 |          46.48 |          36.26 |         15.8  |          17.45 |         15.46 |

![03_realism_stats.png](03_realism_stats.png)
![03_roi_crops.png](03_roi_crops.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)

## 4. Variability

Near-duplicate pHash pairs between different source docs (Hamming <= 6) within each split:

| split   |   n_images |   near_dup_pairs |
|:--------|-----------:|-----------------:|
| train   |        800 |               48 |

- unique target_text: 189 of 600 tampered samples

![04_roi_area.png](04_roi_area.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)

## 5. Label quality

Semantic vs diff mask:

| editor             |   iou_mean |   iou_min |   changed_frac_mean |   changed_frac_min |
|:-------------------|-----------:|----------:|--------------------:|-------------------:|
| anytext            |      0.436 |     0.085 |               0.436 |              0.085 |
| glyph_sdxl_inpaint |      0.348 |     0.063 |               0.348 |              0.063 |
| text_rerender      |      0.31  |     0.136 |               0.31  |              0.136 |

QC reject reasons:

_(empty)_

![05_label_quality.png](05_label_quality.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)

## 6. Leakage / shortcuts

- split leakage: OK: no doc_id or group_id spans more than one split

- nuisance-only decision tree, grouped CV by group_id: ROC AUC = 0.500 (ok; ~0.5 expected)

![06_shortcuts.png](06_shortcuts.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)

## 7. Bias & balance

Label per split:

| split   |   authentic |   tampered |
|:--------|------------:|-----------:|
| train   |         200 |        600 |

Role per split (tampered):

| split   |   amount |   item_name |   quantity |   total |
|:--------|---------:|------------:|-----------:|--------:|
| train   |      234 |         192 |         42 |     132 |

Editor per split (tampered):

| split   |   anytext |   glyph_sdxl_inpaint |   text_rerender |
|:--------|----------:|---------------------:|----------------:|
| train   |       200 |                  200 |             200 |

![07_balance.png](07_balance.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)

## 8. Difficulty

Edit-strength statistics per editor:

| editor             |   mean_abs_diff_count |   mean_abs_diff_mean |   mean_abs_diff_std |   mean_abs_diff_min |   mean_abs_diff_median |   mean_abs_diff_max |   changed_frac_count |   changed_frac_mean |   changed_frac_std |   changed_frac_min |   changed_frac_median |   changed_frac_max |
|:-------------------|----------------------:|---------------------:|--------------------:|--------------------:|-----------------------:|--------------------:|---------------------:|--------------------:|-------------------:|-------------------:|----------------------:|-------------------:|
| anytext            |                   200 |               29.856 |              11.529 |               8.809 |                 28.268 |              66.532 |                  200 |               0.467 |              0.177 |              0.089 |                 0.453 |              0.964 |
| glyph_sdxl_inpaint |                   200 |               27.926 |              11.079 |               5.381 |                 27.345 |              65.754 |                  200 |               0.383 |              0.11  |              0.072 |                 0.395 |              0.787 |
| text_rerender      |                   200 |               25.45  |              11.822 |               4.471 |                 24.053 |              76.77  |                  200 |               0.342 |              0.086 |              0.153 |                 0.339 |              0.71  |

10 most subtle tampered samples:

| sample_id                           | editor             |   qc.roi_mean_abs_diff |   qc.roi_changed_frac | original_text      | target_text        |
|:------------------------------------|:-------------------|-----------------------:|----------------------:|:-------------------|:-------------------|
| cord_train_0032__text_rerender      | text_rerender      |                4.4714  |             0.152897  | 36,000             | 37,000             |
| cord_train_0534__text_rerender      | text_rerender      |                5.25438 |             0.156221  | 14.500,00          | 314.500,00         |
| cord_train_0344__glyph_sdxl_inpaint | glyph_sdxl_inpaint |                5.38115 |             0.0724344 | 99,000.00          | 90,000.00          |
| cord_train_0344__text_rerender      | text_rerender      |                6.08432 |             0.189308  | 99,000.00          | 90,000.00          |
| cord_train_0029__glyph_sdxl_inpaint | glyph_sdxl_inpaint |                6.11794 |             0.13912   | 1                  | 81                 |
| cord_train_0534__glyph_sdxl_inpaint | glyph_sdxl_inpaint |                6.18157 |             0.0728111 | 14.500,00          | 314.500,00         |
| cord_train_0040__text_rerender      | text_rerender      |                6.95824 |             0.253978  | BURGER CHIC DECKER | Kwetiaw Ayam Jamur |
| cord_train_0040__glyph_sdxl_inpaint | glyph_sdxl_inpaint |                7.37831 |             0.185834  | BURGER CHIC DECKER | Kwetiaw Ayam Jamur |
| cord_train_0032__glyph_sdxl_inpaint | glyph_sdxl_inpaint |                7.46206 |             0.140187  | 36,000             | 37,000             |
| cord_train_0260__text_rerender      | text_rerender      |                7.6798  |             0.19775   | Total 258,500      | Total 268,500      |

![08_difficulty.png](08_difficulty.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)
