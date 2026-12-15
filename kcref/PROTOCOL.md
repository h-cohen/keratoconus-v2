# Clean re-analysis protocol (branch `clean-rethink`)

> **Historical log.** This file records every experiment in the order it was run (2026-11-06 to 2026-11-13).
> Scripts and paths named here (`rethink/…`, `harness.py`, `expNN_*.py`) now live in `kcref/archive/`.
> The final model is `kcref/model.py`; its runs are `E28_noH_blend` and `E28_H_blend`.


Frozen 2026-11-06, before any new experiment was run. Changes to this file after the freeze are
logged at the bottom with a date and reason.

## Goal

Find the best legitimate predictor of CXL referral from Pentacam data, aiming for **ROC-AUC ≥ 0.70**,
and make the number that goes in the paper hold up to review. "By any means" covers models,
features, encoders and pipelines. It does not cover anything below that would inflate the estimate.

## Why the submitted 0.708 doesn't count

1. XGBoost early stopping used the test fold (`src/engine.py`, `src/evaluation.py`).
2. CV was split by eye, so the two eyes of one patient could land in different folds.
3. 53 of 220 positive scans were taken after the eye had already been cross-linked.
4. Units were scans, but the paper called them eyes.

## Cohort (frozen, `prepare_data.py`)

- Legacy inclusion: all four maps, no missing numerics, `Km F (D):` ≤ 55. This is kept for
  comparability. Note that the filter is on mean front K, not on KMax.
- Excluded: CXL-labelled scans taken on/after the CXL date, and scans taken on/after keratoplasty.
- Result: **944 scans, 523 eyes, 385 patients, 167 positive scans (17.7%), 125/523 positive eyes.**
- Names, national IDs and dates of birth are dropped. Patients are keyed by a salted hash (`pid`).

## Splits

- **Lockbox**: 25% of patients (96 patients, 134 eyes, 231 scans, 42 positive scans), drawn once
  with a fixed seed, stratified by patient label. sha256 of `lockbox_pids.csv`:
  `f875b78075576864c9b8acf25cbdd87d2700647dbfbd93105af37043dca04956`.
  **Touched once only**, for the final pre-declared model(s). Re-drawing it is forbidden.
- **Development set**: the remaining 289 patients (713 scans). All experimentation happens here.

## Evaluation (`harness.py`)

- 5-fold `StratifiedGroupKFold` by patient, repeated 5× (seeds 2026–2030).
- All preprocessing is fitted inside the training fold: scaling, feature selection, imputation,
  early stopping (inner patient-grouped split) and hyper-parameter tuning (nested).
- Primary metric: pooled out-of-fold AUC over all dev scans (predictions averaged over repeats),
  with a 95% CI from a patient-cluster bootstrap.
- Co-primary: AUC on **first-visit scans only** (one per eye). This is the "single visit at
  presentation" claim in the paper.
- Every run is appended to `results/experiments.csv`. Rows are never deleted, so the full
  number of configurations tried can be reported.

## Allowed inputs

Allowed: anything measurable at the index visit. That covers the index-scan numerics and maps,
age, and the **fellow eye's scan from the same visit**. It also covers prior scans of the same
patient. Models that use prior scans are reported as a separate "visit + history" model, not as
"single visit".

**Forbidden** (leakage or label proxies):
- scan year or calendar date
- number of scans or follow-up length
- any information dated after the index scan, including future fellow-eye CXL
- `months_to_cxl`, `visit_idx` and `legacy_row` used as model inputs
- free-text comments

## What "beating 0.70" means

A model is declared a success only if **all** of the following hold:

1. dev repeated-CV AUC ≥ 0.70;
2. a paired bootstrap shows it beats age-only logistic regression (ΔAUC CI excludes 0);
3. its lockbox AUC is reported as the headline, whatever it turns out to be.

At most **3** pre-declared candidates are scored on the lockbox.

## Reference points (E00, dev set)

| model | AUC [95% CI] | first-visit AUC |
|---|---|---|
| age only (LR) | 0.656 [0.584–0.724] | 0.680 |
| 55 numerics, L2-LR | 0.624 | 0.666 |
| 55 numerics, XGB | 0.609 | 0.618 |
| v15 multimodal, clean | 0.575 | 0.592 |
| v15 multimodal without age | 0.448 | 0.484 |
| frozen R18 images only | 0.468 | 0.497 |

## Change log
- 2026-11-06 frozen.
- 2026-11-06 (during E03): `harness.summarise` returns NaN for first-visit AUC when a subset has no
  first-visit scans. Needed for the history subset; does not change any existing number.
- 2026-11-06: added `rethink/compare.py` (paired cluster bootstrap of ΔAUC vs a reference run),
  which the protocol's success criterion 2 requires.
- 2026-11-06 **Lockbox candidates declared (3, max allowed)**, before any lockbox score:
  1. `E06b_fellow_mono_lgbm` (E02 fellow-eye features + age, monotone LightGBM) — primary;
  2. `E06a_fellow_dino_lr` (E02 features + E04 DINOv2 PCA10 + age, L2 LR);
  3. `E02_fellow_lr` (E02 features + age, L2 LR).
  Each is fitted once on the full dev set (713 scans) with seed 2026 and scored once on the lockbox
  (231 scans). The lockbox is spent after this step; any later experiment is judged on dev only.

- 2026-11-10 **E23 pre-declared (after E22 results were seen; reported as such).** User goal: first-visit AUC
  ≥ 0.80. Declared once, before any E23 run; no E23 variant is added after seeing E23 results.
  1. Weighting: first-visit cohort scans weight 2 in every learner's fit, all other rows weight 1.
  2. Stacking: in each outer training fold, non-negative logistic stacker on the 4-fold inner OOF predictions of
     the candidate pool, replacing single-winner selection.
  3. Fine-tuned encoder L: in each (outer and inner) training fold, L's last-epoch weights + linear head trained
     on referral, 20 epochs, AdamW lr 1e-4, wd 0.05, pretraining augmentations, last epoch kept; no early
     stopping, no AUC-based choice. Own and mirrored-fellow composites; its probability enters the stack.
  Runs: E23n_H (pool = 21 E22 candidates + fine-tuned L, with block H) and E23n_noH (same without H). Primary
  metric for this addendum: first-visit AUC; also pooled AUC, paired dAUC vs E22_ref_single_num and E22n_nested.

### 2026-11-11 — E24 pre-declared (after E23 results were seen)

**Reason.** The user wants the most training data in every model. In E22/E23, only the bn_aug candidates use the extra labelled exams.

**Change.** E24 = E23 exactly, except every one of the 21 candidates adds the extra exams (`extra_exams.parquet`) to its training rows. As before, they are used in training only, and a cohort patient's extras only when that patient is in the training fold. The extra exams have no composite image, so their image blocks are missing and flagged.

**Unchanged.** ftL stays as in E23, because it needs images. Same seeds, folds, stacker and first-visit weight 2.

**Runs.** E24n_H and E24n_noH, each run once. Whatever the result, it is reported. No further variants.

**History route.** A visit + history E25 was considered and not run: E03 and E11 already tested it and found nothing.

### 2026-11-11 — E25 pre-declared: more from the images (after E24 results were seen)

**Reason.** The user asked to try harder with the images.

**Pool.** The E24 pool plus 6 image candidates. All of them use the extra exams and first-visit weight 2, and each is fitted with lr and lgbm:
- **bi_R:** block R (`radiomics.py`), 96 label-free measurements of the decoded maps. These are ring × quadrant means, extremum value and location, I−S and N−T asymmetry, SD within 3 mm, and thickness progression around the thinnest point. Own, fellow and own − fellow; standardised, no PCA.
- **bi_probe:** for each of Z, D, L, X, T and R, a ridge-logistic probe (C = 0.01, fixed in advance) of the label on the own-composite embedding. It is fitted in fold. Training composites get 5-fold patient-grouped cross-fitted scores. The features are the own score, the fellow score and their difference.
- **bi_multi:** PCA(10) of Z, D, L, X and T side by side.

**Dropped before running.** Flip/rotation test-time averaging of the embeddings. Flips destroy the inferior–superior and nasal–temporal asymmetry, which is diagnostic in keratoconus.

**Runs.**
- Stack runs: E25n_H and E25n_noH, with the same stacker, folds and seeds as E23/E24.
- Each new candidate is also evaluated alone with block H (E25_bi_*), for the record.
- All are run once and reported whatever the result.

The number of configurations rises accordingly. The best model so far was selected among many, so the paper must report the count.

### 2026-11-11 — E26 and E27 pre-declared (user: an ML/deep-learning image arm; use all available information)

**E26, images alone.**
- Features: only one image representation, for the own eye, the fellow eye and own − fellow, plus has_fellow_image. No numerics, no age, no block H.
- Model: LR with inner CV over C.
- Rows: cohort scans only.
- Run once each for Z, D, L, X, T, R and probe, and for G0 and G once trained.
- Purpose: do the images carry referral signal of their own? Age alone ≈ 0.66 is the bar.

**E27, position-aware SSL** (`pretrain_geo.py`; fixed configuration in its docstring, written before training).
- **G0:** LeJEPA as L, with three changes:
  - coordinate channels warped with the maps;
  - gentle global views (scale 0.85–1, rotation ±5°, shift ±0.3 mm, no flips);
  - 11 input channels.
- **G:** G0 plus an auxiliary linear head that predicts the 96 label-free block R measurements (MU = 0.1).
- Training: 300 epochs; the last epoch is kept; labels are never read.
- Evaluation:
  - E26 image-only, for G0 and G;
  - standalone bi_G_lgbm and bi_G0_lgbm (block H, extra exams, first-visit weight 2);
  - stacks E27n_H and E27n_noH: the E25 pool plus bi_G0_{lr,lgbm} and bi_G_{lr,lgbm}, with the same stacker, folds and seeds.
- Every run is executed once and reported whatever the result.

### 2026-11-12 — lockbox dropped (user decision)
The user decided not to score the lockbox. All results are reported on all 944 scans with the repeated patient-grouped
CV (`harness.evaluate`). Consequence for reporting: the best of many configurations is selected on the same data it is
reported on, so the top AUCs carry selection optimism. Report the number of configurations tried next to them.

### 2026-11-12 — E28 pre-declaration: learner variants of the final non-stack model
Final model family (user decision): bi_R = numerics + fellow + age + R map measurements, no stacker. E28 tries 7
learner variants on the same input (`exp28_tricks.py`: xgb, lgbm_deep, lgbm_bag, et, lr_en, svm, blend = fixed equal-rank
mean of xgb / lgbm_bag / lr_en). All tuning by inner patient-grouped CV in the training fold; harness seeds fixed.
noH first (primary), H after. Selection rule: the highest noH first-visit AUC among E25_noH_bi_R_lgbm and the E28 variants
becomes the final model; report the number of variants tried (7 + 1) and the paired delta against E25_noH_bi_R_lgbm.

### 2026-11-13 — E28 addendum
Three input-side noH variants added to `exp28_tricks.py` (lgbm_nan: native NaN instead of median imputation;
lgbm_nofel: R without the fellow copy; pca_lr: PCA(k) + L2 logistic, k and C tuned in fold). The E28 count becomes
7 + 3 + 1 = 11 noH configurations. H arm: the 7 learner variants, run for the two-arm rule (CLAUDE.md).

### 2026-11-13 — E29 pre-declaration: feature-block ladder, explanation pass, matched pairs
Design: `docs/superpowers/specs/2026-11-13-explainability-evaluation-design.md`. None of these results changes the
frozen model; they describe it.
- **Ladder.** The final blend (`model.py`, unchanged learners, tuning, training rows and folds) is refitted on column
  subsets, for both arms (the H arm adds block H to every rung):
  - L1 is own eye only: age + 54 numerics + 11 indices (66 columns, the previous paper's information);
  - L2 is block N (205);
  - L2b is L1 + own-eye R (96) + own_image (163);
  - final is `E28_{arm}_blend`.

  The six new runs are logged as `E29_ladder_{L1,L2,L2b}_{arm}`. Paired first-visit deltas (patient-cluster
  bootstrap): L1→L2, L2→final, L1→L2b, L2b→final. Age only is a reference line, with no delta.
- **Explanation pass.** The 25 final-model fits are re-run per arm to store exact out-of-fold SHAP:
  - XGBoost and LightGBM through native TreeSHAP, the LR through linear SHAP;
  - the blend attribution is the mean of the members' SHAP, each divided by the SD of its test-fold margin.

  The pass must reproduce `E28_{arm}_blend` OOF exactly. It is not a new configuration and adds no experiments.csv row.
- **Matched pairs (S1).** Pool: first-visit eyes with both images. Pairing rule:
  1. For each referred eye, take its nearest non-referred eye on standardised (Km F, age), from the same stage A and a
     different patient. Matching is greedy, by increasing distance, and each eye is used once.
  2. Report the number of pairs and the fraction ordered correctly by L1 vs by the final noH model, with a two-sided
     sign test on the discordant pairs.

  Case figures are ranked by (final gap − L1 gap), and stay local (not in the repository).

### 2026-11-15 — E30 pre-declaration: age groups, operating characteristics (user: complete report)
Descriptive analyses of the frozen E28 blends and the E29 ladder OOF scores, both arms. No model is refitted and no
experiments.csv row is added. Declared before any per-group number was computed (only the first-visit age
distribution and referral rate per 5-year band were looked at to choose the groups).
- **Age groups.** Cut points are the first-visit age quartiles, rounded: < 22, 22–26, 27–33, ≥ 34 years. Fixed here;
  no other grouping is reported. Per group, first visit:
  - n, referred, referral rate (Wilson 95% CI); age × stage A counts and referral rates;
  - AUC (patient-cluster bootstrap CI; no CI when < 10 referred or < 10 not referred) for age only, L1, L2 and final,
    per arm; ROC curves of the final model per group;
  - share of each information source in |grouped SHAP| per group; SHAP of the age column against age.
- **Age-adjusted AUC.** AUC counted only over referred / not-referred pairs from the same age group (pairs weighted
  equally), patient-cluster bootstrap CI, for age only, L1, L2, L2b and final, both arms. Age alone scores near 0.5 on
  this measure by construction; it answers "how well does the model rank eyes of similar age".
- **Operating characteristics.** First visit, both arms and L1: thresholds set at sensitivity 0.80, 0.90 and 0.95 on
  the pooled OOF scores; report specificity, PPV, NPV and the number of eyes flagged, with patient-cluster bootstrap
  CIs of specificity at the fixed threshold. The thresholds are chosen on the same data (optimistic; descriptive only).
  Precision-recall curves with average precision; score distributions by label. Calibration is not reported: blend
  scores are within-fold ranks, not probabilities.

### 2026-11-15 — E31 pre-declaration: derived-index ablation (user: are the ratio features redundant?)
Question: do the 11 engineered indices of `features.engineer` (ratios, differences, progression summaries) add
discrimination beyond the raw numerics they are computed from? Concern: they split SHAP credit with their inputs, and
`pachy_min_per_age` (thinnest pachymetry / age, SHAP rank 2) mixes age into a corneal feature.
- **Variants** (final blend, same 5 × 5 CV, seeds, preprocessing and inner tuning; only columns removed), both arms:
  - `E31_noeng_{arm}`: drop the 11 indices for the own eye, the fellow (`fel_`), own − fellow (`asym_`) and
    `worse_prog_max` (34 columns);
  - `E31_noagepachy_{arm}`: drop `pachy_min_per_age`, `fel_pachy_min_per_age`, `asym_pachy_min_per_age` (3 columns).
  4 configurations, logged in experiments.csv.
- **Comparison.** First-visit and pooled AUC difference vs `E28_{arm}_blend`, paired patient-cluster bootstrap CI
  (1000), each arm.
- **Decision rule (fixed now).** A variant is "equivalent" if the first-visit AUC difference is ≥ −0.005 and its 95%
  CI includes 0; otherwise the indices are kept. The final model stays frozen either way; replacing it with an
  equivalent simpler variant is a user decision, reported with the configuration count. If the indices are kept, the
  SHAP source grouping counts `pachy_min_per_age` (all prefixes) under age as a sensitivity view.
- **Amendment (2026-11-15, user, before any E31 result): prefer explainability.** "If the results are only slightly
  worse prefer that so we can provide better explainability." Fixed tolerance: a variant is adopted as the new final
  model if its noH (primary) first-visit AUC is at most 0.010 below `E28_noH_blend` (point estimate). `noeng` is
  preferred over `noagepachy` when both qualify; if neither does, E28 stays final. The same feature set is used in both
  arms (H follows the noH decision; its difference is reported). On adoption: the explanation pass, the E29 ladder
  rungs (same columns removed), the frozen model and the report are redone on the adopted feature set, and the
  configuration count includes all E31 runs.

### 2026-11-16 — E31 adoption and re-run after the working-copy loss
- **Decision (pre-declared rule applied).** First E31 runs (2026-11-15/16): noH first-visit AUC `noeng` 0.786 vs
  E28 0.790 (Δ −0.004, paired 95% CI −0.010 to +0.003): within the 0.010 tolerance, so `noeng` is adopted as the
  final feature set for both arms (`model.FINAL_DROP`). H: 0.808 vs 0.813 (Δ −0.005, CI −0.012 to +0.001).
- **Re-run.** An outside script then wiped the working copy (built data, OOF scores, logs, SHAP, frozen model and the
  unpushed commits; the code was recovered from the session log). The data are rebuilt from `data/` with the same
  code and fixed salt, and these runs are repeated with unchanged configuration (appended to experiments.csv; the lost
  rows are not re-created by hand):
  - `E28_{arm}_blend` (`--drop none`, all columns; the comparison), `E31_noeng_{arm}` (the final model),
    `E31_noagepachy_{arm}`;
  - ladder rungs on the final feature set: `E31_ladder_{L1,L2,L2b}_{arm}` (E29 rungs had all columns);
  - explanation pass (`explain.py shap`) checked against `E31_noeng_{arm}`, then `model.py freeze`.
- The adoption stands on the first runs; the re-run numbers are reported as the results. If the re-run noH Δ falls
  outside the tolerance this is reported, not used to reverse the decision.
- `E22_ref_single_num` and `E25_*_bi_R_lgbm` OOF scores were lost and their archive scripts no longer run; the report
  drops those two paired comparisons (their logged AUCs remain in experiments.csv) and adds the E28 comparison.

### 2026-12-15 — E32: cohort without the Km F ≤ 55 D inclusion filter (user decision)
- **Why.** The Km F ≤ 55 D filter was inherited from the first study without a recorded reason. It removed 20 eligible
  scans (15 eyes, 14 patients; 12 CXL-labelled scans in 9 eyes before the post-CXL rule), so most removed eyes were in
  fact cross-linked, and stage A4 is near-empty. The user decided (2026-12-15) to re-run the whole analysis with
  these scans included; the result replaces the E31 numbers in the report and the paper figures.
- **Change.** `prepare_data.py` and `prepare_extra.py` drop the `Km F (D): <= 55` rule; all other rules unchanged
  (four maps, complete numerics, scans before CXL / keratoplasty). Model, feature set (`FINAL_DROP = 'noeng'`),
  folds (StratifiedGroupKFold by patient, seeds 2026–2030), tuning and evaluation are unchanged.
- **Runs** (appended to experiments.csv under the same names, description prefixed `E32 cohort (no Km F filter)`, so
  the report code reads them unchanged; the E31-cohort rows stay as they are): `E31_noeng_{noH,H}`,
  `E28_{noH,H}_blend`, `E31_ladder_{L1,L2,L2b}_{noH,H}`; then `explain.py shap` for both arms and `model.py freeze`.
  E31 outputs are kept in git history (commit b798657) and the built E31 data in `kcref/data/backup_E31_kmf55/`.
- **Reporting.** The report and figures are rebuilt on the new cohort; the previous cohort's headline numbers
  (first-visit AUC 0.786 [0.741–0.830], 523 eyes) are given as a sensitivity result. The configuration count includes
  the E32 runs.
