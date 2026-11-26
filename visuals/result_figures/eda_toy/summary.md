# EDA summary: `data\samples\toy_generated`

Samples: 48 | rejects: 0

## 1. Sanity

| split   | label     | editor        |   n |
|:--------|:----------|:--------------|----:|
| dev     | authentic | none          |   5 |
| dev     | tampered  | text_rerender |   5 |
| test_id | authentic | none          |   4 |
| test_id | tampered  | text_rerender |   4 |
| train   | authentic | none          |  15 |
| train   | tampered  | text_rerender |  15 |

- missing images: 0; masks: 0; diff masks: 0

- duplicate sample_ids: 0

- tampered samples with empty mask: 0; authentic samples with a mask: 0

Image size (px):

| index   |   img_w |   img_h |
|:--------|--------:|--------:|
| min     |     480 |     720 |
| mean    |     480 |     720 |
| max     |     480 |     720 |

![01_sanity.png](01_sanity.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)

## 2. Coverage

Role x size bin x editor:

| qc.role   | qc.size_bin   | editor        |   n |
|:----------|:--------------|:--------------|----:|
| amount    | small         | text_rerender |  10 |
| item_name | medium        | text_rerender |   1 |
| item_name | small         | text_rerender |   9 |
| total     | small         | text_rerender |   4 |

Field categories:

| field_category    |   n |
|:------------------|----:|
| menu.nm           |  10 |
| menu.price        |  10 |
| total.total_price |   4 |

![02_coverage.png](02_coverage.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)

## 3. Realism

ROI vs same-size region elsewhere (per editor; mean/std over samples):

| editor        |   roi_mean_mean |   roi_mean_std |   ref_mean_mean |   ref_mean_std |   roi_std_mean |   roi_std_std |   ref_std_mean |   ref_std_std |
|:--------------|----------------:|---------------:|----------------:|---------------:|---------------:|--------------:|---------------:|--------------:|
| text_rerender |          189.19 |          14.38 |          238.44 |           7.55 |           62.4 |         13.76 |           3.01 |         12.53 |

![03_realism_stats.png](03_realism_stats.png)
![03_roi_crops.png](03_roi_crops.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)

## 4. Variability

Near-duplicate pHash pairs between different source docs (Hamming <= 6) within each split:

| split   |   n_images |   near_dup_pairs |
|:--------|-----------:|-----------------:|
| dev     |         10 |               24 |
| test_id |          8 |                4 |
| train   |         30 |              110 |

- unique target_text: 20 of 24 tampered samples

![04_roi_area.png](04_roi_area.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)

## 5. Label quality

Semantic vs diff mask:

| editor        |   iou_mean |   iou_min |   changed_frac_mean |   changed_frac_min |
|:--------------|-----------:|----------:|--------------------:|-------------------:|
| text_rerender |      0.418 |     0.084 |               0.418 |              0.084 |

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
| dev     |           5 |          5 |
| test_id |           4 |          4 |
| train   |          15 |         15 |

Role per split (tampered):

| split   |   amount |   item_name |   total |
|:--------|---------:|------------:|--------:|
| dev     |        3 |           1 |       1 |
| test_id |        2 |           2 |       0 |
| train   |        5 |           7 |       3 |

Editor per split (tampered):

| split   |   text_rerender |
|:--------|----------------:|
| dev     |               5 |
| test_id |               4 |
| train   |              15 |

![07_balance.png](07_balance.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)

## 8. Difficulty

Edit-strength statistics per editor:

| editor        |   mean_abs_diff_count |   mean_abs_diff_mean |   mean_abs_diff_std |   mean_abs_diff_min |   mean_abs_diff_median |   mean_abs_diff_max |   changed_frac_count |   changed_frac_mean |   changed_frac_std |   changed_frac_min |   changed_frac_median |   changed_frac_max |
|:--------------|----------------------:|---------------------:|--------------------:|--------------------:|-----------------------:|--------------------:|---------------------:|--------------------:|-------------------:|-------------------:|----------------------:|-------------------:|
| text_rerender |                    24 |               63.911 |              18.622 |              10.369 |                 68.555 |              88.486 |                   24 |               0.541 |              0.136 |              0.109 |                 0.558 |              0.817 |

10 most subtle tampered samples:

| sample_id                     | editor        |   qc.roi_mean_abs_diff |   qc.roi_changed_frac | original_text   | target_text   |
|:------------------------------|:--------------|-----------------------:|----------------------:|:----------------|:--------------|
| toy_test_0023__text_rerender  | text_rerender |                10.3688 |              0.108796 | 25,000          | 28,000        |
| toy_train_0009__text_rerender | text_rerender |                35.7019 |              0.372381 | 86,000          | 286,000       |
| toy_train_0008__text_rerender | text_rerender |                38.9775 |              0.419048 | 118,000         | 128,000       |
| toy_train_0019__text_rerender | text_rerender |                41.5224 |              0.427551 | 153,000         | 653,000       |
| toy_train_0012__text_rerender | text_rerender |                46.2202 |              0.39418  | 38,000          | 438,000       |
| toy_train_0004__text_rerender | text_rerender |                47.4978 |              0.512554 | 82,000          | 882,000       |
| toy_train_0013__text_rerender | text_rerender |                57.4943 |              0.504286 | 6,000           | 1,000         |
| toy_train_0010__text_rerender | text_rerender |                61.9456 |              0.667778 | 29,000          | 25,000        |
| toy_train_0014__text_rerender | text_rerender |                63.6918 |              0.501299 | 260,000         | 210,000       |
| toy_test_0005__text_rerender  | text_rerender |                67.8015 |              0.545082 | KOPI SUSU       | NASI GORENG   |

![08_difficulty.png](08_difficulty.png)

**Interpretation:** TODO (students: one sentence - what does this tell us, and what would we change?)
