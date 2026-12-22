# Freeze and T2/T3 protocol (drafted 15 Dec 2026, FINAL and agreed 22 Dec 2026)

T2/T3 (AIForge-Doc v1/v2 test sets) are opened **once**, after this file is final and **both team
members have agreed to it** (CLAUDE.md). After opening: no tuning, no re-selection, no new thresholds;
every number is reported, including negative results. Items marked **[DECIDE]** need both of us.

## 1. What is frozen
- **Models**: `final_b2_A_s{0,1,2}` and `final_b2_B_glyph_s{0,1,2}` (`configs/train_final_*.yaml`,
  data `data/processed/final_v1`), checkpoint = the one `train.py` selected on dev. Zero-shot
  reference: TruFor (`src/models/trufor.py`). ELA is not run (chance on dev).
- **Dev ablations do not change the frozen models.** They are reported as dev analyses (fixed length,
  small-box oversampling); the frozen recipe is the default one used for all three seeds.
- **Thresholds**: page threshold by the pre-registered rule (`docs/threshold_rule.md`, dev FPR 5%),
  pixel threshold = best dev pixel F1, both from each model's own dev run (`--threshold-from`).
- **Score**: page score = mean of the 500 highest pixel probabilities (`page_score`), for every model.
  TruFor's own integrity score is reported as a secondary column.

## 2. Test sets (built by `scripts/convert_aiforge.py`, receipts only)
- **T2** = AIForge-Doc v1 TestingSet, receipts from CORD, WildReceipt, SROIE (XFUND forms excluded,
  out of scope). Edited pages: AIForge masks are the labels. Authentic pages: v1 `TestingSet/authentic`
  (CORD + WildReceipt; v1 ships no SROIE authentic pages).
- **T3** = AIForge-Doc v2 TestingSet (GPT-image-2), same source filter. **v2 ships no authentic pages.**
  **Decided 22 Dec: (a)**, the proposed option: T3 negatives = the v1 `TestingSet/authentic` pages
  (CORD + WildReceipt receipts, 550 pages), so T3 page AUROC = v2 edits vs v1 authentic pages.
  Localisation on the edited pages (option b: pixel F1 / IoU) is reported as well, as for every set.
  Considered and rejected: (b) alone, which would give no page-level H2 test on the newest generator.
- Expected sizes (from the metadata, before opening any image): T2 = 728 edited receipts (gemini-nano
  681, qwen-inpaint 47) + 550 authentic; T3 = 530 edited (openai-gpt-image-2) + the same 550 authentic.
- All pages resized to 1,000 px wide (our training resolution), masks nearest-neighbour.

## 3. Metrics and statistics
- **Primary (H2)**: page AUROC, B vs A, paired group bootstrap of AUROC(B) - AUROC(A) per seed
  (`src.evaluation.compare`), groups = our source receipt (pHash match), reported per seed and as the
  mean over seeds. H2 holds on a set if the mean difference is > 0 and the CI excludes 0 in at least
  2 of 3 seeds (the rule already used for T1).
- **H1**: B vs TruFor, same statistic on the same pages.
- **Secondary**: TPR and FPR at the frozen threshold, pixel F1 / IoU against AIForge masks, per
  generator (`assigned_tool`), per role, per size bin.
- **Subsets declared now**: (i) all receipt images; (ii) images whose source receipt is **not** a T1
  receipt (`t1_overlap == false`, from the ban-list matches). Both are reported.

## 4. Known limitations stated before opening
- Our training labels are whole field boxes; AIForge masks are whole-field masks too, but drawn by
  their pipeline, so pixel metrics measure agreement with their box definition.
- The extra training receipts (WildReceipt, SROIE) are edited only on numeric fields (amounts,
  totals, quantities): item-name edits come from CORD only.
- Thresholds did not transfer from dev to T1 (dev FPR 3.9%, T1 3.5-16.5%); T2/T3 FPR may differ too.

## 5. Sign-off
| Who | Agreed (date) |
|---|---|
| Sean | 22 Dec 2026 |
| Noy | 22 Dec 2026 (agreement relayed by Sean) |

Frozen before opening T2/T3: this file, the final models (section 9 of `docs/interim_handoff.md`) and the
dev ablations (section 10) are all committed before `scripts/convert_aiforge.py` is run on the real data.
