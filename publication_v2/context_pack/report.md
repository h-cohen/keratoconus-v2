<!-- Context pack generated from publication_v2/report.html by context_pack.py. Figures are referenced as [FIGURE: figures/<topic>/<name>.jpg]; the JPEGs are in context_pack/figures/<topic>/, and the executive-summary figures are also copied to figures/00_executive_summary/. -->

# Predicting referral for corneal cross-linking from a single Pentacam visit


Methods and results note for the algorithmic part of the paper. Generated 2026-11-17 by `publication_v2/build_report.py` from the logged results. Every number below is recomputed on each build. Aggregate data only.


**Headline.** The model sees one Pentacam visit, i.e. both eyes' numerics, both eyes' four maps, and age. It predicts whether a keratoconic eye will be referred for corneal cross-linking (CXL). First-visit AUC: **0.786** (noH, primary). With the fellow eye's treatment history added (H, auxiliary), first-visit AUC is **0.808**.


## Executive summary


**In one paragraph.** From a single Pentacam visit (both eyes' numerics and four maps, and age) the model predicts whether a keratoconic eye will be referred for corneal cross-linking. In 944 scans of 523 eyes (385 patients, 167 referred scans), cross-validated by patient, the final model reaches a first-visit ROC-AUC of **0.786** (single visit, primary) and **0.808** with the fellow eye's treatment history (auxiliary), against 0.680 for age alone. The gain comes from the **fellow eye**: adding it to a single-eye model adds +0.094 [+0.044, +0.147] AUC. Within an age group the final model still separates referred eyes (age-adjusted AUC 0.721), where a single-eye model is near chance. SHAP explanations point to elevation maps (front elevation nasal in the fellow eye, back elevation in the scanned eye) and to the fellow eye's vertical-asymmetry indices.


**Key findings** (first visit, noH primary; H in brackets)

1. **Discrimination.** First-visit AUC 0.786 (0.808), against 0.680 for age alone and 0.673 for the single-eye numerics of the previous paper (§13, §15).
2. **The fellow eye carries the gain.** Adding the fellow eye to the single-eye model: ΔAUC +0.094 [+0.044, +0.147] (+0.073 [+0.031, +0.119]). Adding the own eye's maps instead: +0.011 [-0.017, +0.041]. Maps on top of both eyes' numerics: +0.018 [+0.001, +0.036], a small, borderline increment (§15).
3. **More than age.** Among eyes of the same age group, the single-eye model is near chance (age-adjusted AUC 0.515); the final model keeps 0.721 (0.753) (§21).
4. **Matched pairs.** In 76 pairs matched on stage, Km F and age, the final model orders 76.3% correctly against 48.7% for the single-eye model (sign test p = 0.0001) (§20).
5. **What it uses.** By information source, age and fellow-derived numerics carry the most SHAP. Among map measurements, elevation dominates: the top regions are Front elevation, inferior − superior, 2–4 mm, own − fellow; Front elevation, 1–2 mm nasal, fellow; Back elevation, nasal − temporal, 2–4 mm, own (§16–§17).
6. **Operating point.** At sensitivity 0.90 the final noH model has specificity 0.467 [0.417–0.519] and flags 325/523 eyes; the single-eye model flags 360/523 (§13.4).



### ES.1 Data: from exports to the analysis cohort


Every scan passes the same inclusion filters; extra exams (no label at the visit) are used for training only, never scored.


[FIGURE: figures/01_data_and_model/diagram_filtering.jpg]

**How to read it.** Read each panel from top to bottom. Every step shows how many rows remain and how many a rule removed, with the reason. Panel a is the study cohort: these scans are scored and evaluated. Panel b is the extra exams: they have no label at the visit, so they are used for training only and never scored.


### ES.2 The model


Both eyes of one visit → numerics (block N, 171 columns) + 96 map measurements per eye (block R, 288) [+ fellow treatment history, H] → three learners (XGBoost, LightGBM bag, elastic-net LR) tuned inside each training fold → equal-weight rank blend. Evaluation: 5-fold patient-grouped CV × 5 repeats, patient-cluster bootstrap CIs.


[FIGURE: figures/01_data_and_model/diagram_dataflow.jpg]

**How to read it.** Read from left to right. One visit gives both eyes' numerics, the four maps and age. Encoding turns these into column blocks (the sizes are in the boxes). The design matrix is preprocessed inside the training fold only. Three learners are tuned inside that fold, and their test-fold scores are rank-blended into one referral score. No step uses the test patients while fitting.


### ES.3 Final results


| arm | model | AUC, all scans [95% CI] | AUC, first visit [95% CI] | per-repeat AUC (mean ± SD) |
|---|---|---|---|---|
| noH — single visit (primary) | E31_noeng_noH | 0.763 [0.709–0.813] | 0.786 [0.741–0.830] | 0.757 ± 0.013 |
| H — visit + fellow-eye treatment history (auxiliary) | E31_noeng_H | 0.808 [0.760–0.852] | 0.808 [0.764–0.849] | 0.801 ± 0.008 |
| reference | age only (logistic, same folds) | 0.661 [0.598–0.723] | 0.680 [0.621–0.734] | — |



[FIGURE: figures/02_performance/roc_final.jpg]

**How to read it.** Each curve plots sensitivity (y) against 1 − specificity (x) as the decision threshold sweeps over the score. Up and to the left is better; the diagonal is chance. The AUC in the legend is the probability that a random referred eye scores above a random not-referred eye. The band is the 95% patient-cluster bootstrap CI (solid curves only). The panel titles give the scope: first visit is the primary population.


**Paired comparisons** (same scans, patient bootstrap). The second row per arm is the simplification that removed 11 derived indices for interpretability (pre-declared tolerance 0.010).


| arm | final blend minus | ΔAUC all [95% CI] | ΔAUC first visit [95% CI] | P(Δ>0), first visit |
|---|---|---|---|---|
| noH | age only | +0.102 [+0.039, +0.165] | +0.107 [+0.050, +0.164] | 1.00 |
| noH | E28 blend, all columns incl. derived indices | -0.005 [-0.011, +0.001] | -0.004 [-0.010, +0.003] | 0.10 |
| H | age only | +0.148 [+0.084, +0.210] | +0.129 [+0.071, +0.184] | 1.00 |
| H | E28 blend, all columns incl. derived indices | -0.005 [-0.011, +0.001] | -0.005 [-0.012, +0.001] | 0.05 |



**By visit scope.** First visit is the primary population; follow-up visits are harder and fewer.


| arm | scans | n | positive | patients | AUC [95% CI] |
|---|---|---|---|---|---|
| noH | first visit (one per eye) | 523 | 125 | 385 | 0.786 [0.741–0.830] |
| noH | follow-up visits only | 421 | 42 | 179 | 0.733 [0.644–0.826] |
| noH | all scans | 944 | 167 | 385 | 0.763 [0.709–0.813] |
| H | first visit (one per eye) | 523 | 125 | 385 | 0.808 [0.764–0.849] |
| H | follow-up visits only | 421 | 42 | 179 | 0.790 [0.709–0.868] |
| H | all scans | 944 | 167 | 385 | 0.808 [0.760–0.852] |



### ES.4 Where the gain comes from: the fellow eye


Same model, nested column sets. Fellow eye (L1 → L2): +0.094 [+0.044, +0.147] noH, +0.073 [+0.031, +0.119] H. Own maps instead (L1 → L2b): +0.011 [-0.017, +0.041]. Maps on top of both eyes' numerics (L2 → final): +0.018 [+0.001, +0.036].


[FIGURE: figures/02_performance/ladder.jpg]

**How to read it.** Each row is one model; its column set grows from the top row to the bottom row. Dot = first-visit AUC, bar = 95% CI. Blue is noH, red is H, and the dotted line is age alone. To compare two rows, use the paired Δ printed on the right, not the overlap of the bars. The Δ is computed on the same eyes, so its CI is much narrower. If the Δ interval excludes 0, the step adds real discrimination.


### ES.5 Performance by disease stage and beyond age


[FIGURE: figures/02_performance/stage_auc_A.jpg]

[FIGURE: figures/02_performance/stage_auc_B.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a 95% CI whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: it shows a point estimate only, so do not interpret it. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.


[FIGURE: figures/03_age/age_adjusted.jpg]

**How to read it.** Open circle = crude AUC over all first-visit eyes. Filled dot = age-adjusted AUC: only referred and not-referred eyes of the same age group are compared. The numbers on the right read crude → adjusted. The drop is the part of the discrimination that comes from age. Age alone falls to 0.500 by construction. A filled dot well to the right of 0.5 means the model separates eyes beyond what age explains.


### ES.6 What the model uses (SHAP)


Mean |SHAP| by information source, and the leading features with the direction of their effect (first visit; the same ranking holds over all scans, Spearman ρ ≥ 0.99, Appendix D).


[FIGURE: figures/04_shap/shap_sources.jpg]

**How to read it.** Bar length = mean |SHAP| of a group of columns. A group's SHAP is summed per eye, made absolute, then averaged. It is how much that group moves the referral score on average, in either direction. Blue is noH, red is H. Panel a groups the columns by information source, panel b by encoded family. A longer bar means the model uses that group more. It shows neither the direction of the effect nor a cause.


[FIGURE: figures/04_shap/shap_beeswarm_noH.jpg]

**How to read it.** One row per feature, ranked by mean |SHAP|; the top row is the most used. Each dot is one eye. Its horizontal position is how much this feature pushed that eye's score: right raises referral, left lowers it. Colour is the eye's value of the feature as a percentile (red high, blue low). Red on the right means higher values raise referral; red on the left means higher values lower it. A wide spread means a strong effect. The chip is the Belin ABCD category (A anterior curvature, B posterior surface, C thickness); grey means none. SHAP units are member-standardised: compare sizes within one figure, not as probabilities.


### ES.7 Where on the cornea to look


The five leading corneal sectors for the referral decision (noH, first visit):

1. **Front elevation**, 1–2 mm nasal (fellow eye): higher → referral
2. **Front elevation**, 2–3 mm nasal (fellow eye): higher → referral
3. **Back elevation**, 2–3 mm temporal (own eye): lower → referral
4. **Back elevation**, 3–4 mm superior (own eye): higher → referral
5. **Front elevation**, 0–1 mm superior (own − fellow): higher → referral


[FIGURE: figures/06_reading_atlas/reading_map_noH.jpg]

**How to read it.** The 10 most-used corneal sectors over all four maps, numbered by rank (1 = most used). Colour = mean |SHAP| summed over own eye, fellow eye and own − fellow. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. The list gives, for each sector: the map, ring and quadrant; which side carries most of it (own, fellow or own − fellow); and the direction (higher or lower → referral, with ρ). ρ near ±1 means a consistent direction; ρ near 0 means non-monotone.


[FIGURE: figures/05_cornea/cornea_mean_maps_all.jpg]

**How to read it.** One row per map. The first two columns are the average map of referred and of not-referred eyes, on one shared colour scale. The third column is their difference (referred − not referred): red is higher in referred eyes, blue is lower, white is equal. Outlines are the top 3 own-eye sectors by SHAP importance (noH). Check whether the sectors the model uses lie where the two groups differ. The differences are small (a few µm, or tenths of a dioptre) because they are averages over many eyes.


[FIGURE: figures/06_reading_atlas/r_gallery_noH.jpg]

**How to read it.** The 12 corneal map measurements with the highest mean |SHAP|, one panel each, in rank order. x = the measured value (µm, D or mm) for the side named under the axis: own eye, fellow eye or own − fellow. y = SHAP. Navy dots are referred eyes, grey not referred; the black line is a rolling median. The red dashed line and number mark where the trend crosses 0: there the measurement switches from lowering to raising the score. The locator shows the sector in navy, or "whole map" for a non-sector measurement. The crossing value describes the model; it is not a validated clinical cut-off.


### ES.8 Operating point


At sensitivity 0.90 (thresholds set on the same out-of-fold scores, so descriptive), for first-visit eyes (one scan per eye, the primary population) and for every scan of the cohort (all visits; a threshold set over all scans):


| scope | method | sensitivity | specificity [95% CI] | PPV | NPV | flagged |
|---|---|---|---|---|---|---|
| first visit (523 eyes) | Final, noH | 0.904 | 0.467 [0.417–0.519] | 0.348 | 0.939 | 325/523 |
| first visit (523 eyes) | Final, H | 0.904 | 0.535 [0.488–0.589] | 0.379 | 0.947 | 298/523 |
| first visit (523 eyes) | Single-eye numerics (L1), noH | 0.904 | 0.379 [0.320–0.436] | 0.314 | 0.926 | 360/523 |
| first visit (523 eyes) | Age only | 0.904 | 0.405 [0.345–0.465] | 0.323 | 0.931 | 350/523 |
| all scans (944, all visits) | Final, noH | 0.904 | 0.420 [0.365–0.479] | 0.251 | 0.953 | 602/944 |
| all scans (944, all visits) | Final, H | 0.904 | 0.529 [0.474–0.588] | 0.292 | 0.963 | 517/944 |
| all scans (944, all visits) | Single-eye numerics (L1), noH | 0.904 | 0.364 [0.299–0.431] | 0.234 | 0.946 | 645/944 |
| all scans (944, all visits) | Age only | 0.904 | 0.393 [0.323–0.459] | 0.242 | 0.950 | 623/944 |



[FIGURE: figures/02_performance/operating.jpg]

**How to read it.** a: precision–recall. For each sensitivity (x), y is the share of flagged eyes that were truly referred. The dotted line is the prevalence, which random flagging would achieve; AP is the area under the curve. b, c: the final score of not-referred (light) and referred (dark) eyes, one panel per arm. The dashed line is the threshold that catches 90% of referred eyes. Eyes right of it are flagged, so light area right of the line is false positives. Scores are within-fold ranks, so the threshold is a rank, not a probability. It is set on the same scores, so it is descriptive, not validated.


[FIGURE: figures/07_all_scans/operating_allscans.jpg]



**Caveats.** One centre, retrospective; the label is the clinic's referral decision, not progression. The model was selected and evaluated on cross-validation of the same cohort (no external or held-out set). SHAP describes what the model uses, not causes. Full methods, every analysis for both arms and the development record follow below.


### Contents

Executive summary (above)


1. Task, label and cohort
2. Two arms: noH and H
3. Pipeline overview
4. Fellow eye at the same visit
5. Block N: numerics
6. Map decoding
7. Block R: map measurements
8. Block H: fellow-eye treatment history
9. Training rows and weighting
10. In-fold preprocessing
11. Learners and the blend
12. Evaluation protocol
13. Results
14. Stage and age strata
15. Feature-block ladder
16. What the model uses (SHAP)
17. Where on the cornea
18. Explanations by stage
19. Robustness and clinical anchoring
20. Matched pairs
21. Age: more than age?
22. Frozen model and scoring new scans
23. Reproducibility
24. Notes for writing

1. Appendix A: development record
2. Appendix B: R feature dictionary
3. Appendix C: clinical reading atlas
4. Appendix D: explanations over all scans


## 1. Task, label and cohort


**Task.** Given one Pentacam examination of a keratoconic eye, estimate the probability that the eye will be referred for corneal cross-linking. The prediction is per scan. The clinical claim is for the **first visit**, i.e. the earliest scan of each eye in the cohort.


**Label.** `y = 1` if the eye was cross-linked at any time according to the clinic's treatment sheet. Positive scans are those taken before the CXL date. Scans taken after an eye's CXL are excluded from the cohort. Positive scans fall 0–6 months before CXL (91), 6–12 months (41), 12–24 months (24) and more than 24 months (11).


**Cohort.** 944 scans, 523 eyes, 385 patients, 167 positive scans. First visit: 523 eyes, 125 positive. Age 28.9 ± 9.5 years (range 15–69). Inclusion follows the original study: keratoconus, complete numerics, a four-map composite image, and front mean keratometry `Km F ≤ 55 D`. Scan dates are parsed from the image file, because the export's own date field has day/month swaps. Patients are keyed by a pseudonymous hash. No identifying fields are used.


### Cohort and training-row filtering


Rows removed at each rule and why: (a) the evaluated study cohort; (b) the extra labelled exams, which enter training folds only.


[FIGURE: figures/01_data_and_model/diagram_filtering.jpg]

**How to read it.** Read each panel from top to bottom. Every step shows how many rows remain and how many a rule removed, with the reason. Panel a is the study cohort: these scans are scored and evaluated. Panel b is the extra exams: they have no label at the visit, so they are used for training only and never scored.


**(a) Study cohort** (unit: scans)


| step | scans | eyes | patients | CXL-labelled | removed | reason for removal |
|---|---|---|---|---|---|---|
| Image export, all scans | 1218 | 677 | 481 | 283 | <NA> | — |
| All four maps present | 1017 | 574 | 413 | 232 | 201 | one or more of the four maps missing in the composite |
| Complete numerics | 1017 | 574 | 413 | 232 | 0 | missing Pentacam numeric (none) |
| Km F ≤ 55 D | 997 | 560 | 401 | 220 | 20 | inclusion range of the original study (advanced cones) |
| Study cohort | 944 | 523 | 385 | 167 | 53 | scan on/after the eye’s CXL date (already treated) |



**(b) Extra training exams** (unit: exams; eyes not tracked in the raw export)


| step | exams | eyes | patients | CXL-labelled | removed | reason for removal |
|---|---|---|---|---|---|---|
| Raw Pentacam export | 11760 | <NA> | <NA> | <NA> | <NA> | — |
| Patients of the CXL clinic | 4683 | <NA> | <NA> | <NA> | 7077 | patient not followed in the CXL clinic: label not comparable |
| Complete numerics, Km F ≤ 55 D | 4167 | <NA> | <NA> | <NA> | 516 | same rules as the cohort |
| Before CXL / keratoplasty | 2431 | <NA> | <NA> | <NA> | 1736 | exam on/after CXL or keratoplasty, or CXL undated |
| Extra training exams | 1487 | <NA> | 503 | 299 | 944 | exam is one of the 944 cohort scans |



## 2. Two arms: noH (primary) and H (auxiliary)


Every analysis is run and reported for both arms, side by side. They differ in one input block:


- **noH: single visit (primary result).** Only what the Pentacam measures at the visit: both eyes' numerics and maps, plus age.
- **H: visit + fellow-eye treatment history (auxiliary).** noH plus block H, which records whether the other eye was already treated before the visit date (§8). H is clinical history taken from the treatment sheet, not the scanner, so the H arm is labelled "visit + fellow-eye treatment history".


## 3. Pipeline overview




**1 · Visit**Scanned eye: 55 numerics (incl. age) and a four-map composite. Fellow eye: same-day exam.


**2 · Decode maps**Colour → physical units (µm, D) on a 145×145 grid. Left eyes are mirrored.


**3 · Features**N (171), R (96 × own / fellow / own−fellow = 288), 2 image flags; [+ H (5)].


**4 · In-fold prep**Fit R standardisation, clip at the 0.5/99.5% quantiles, median imputation.


**5 · Three learners**XGBoost, LightGBM (5-seed bag), elastic-net LR; each tuned by inner patient CV.


**6 · Blend**Equal-weight mean of the members' percentile ranks.



The noH input has 461 columns (171 N + 288 R + 2 flags). The H input has 466 (+ 5 H).


### Data flow with tensor sizes


[FIGURE: figures/01_data_and_model/diagram_dataflow.jpg]

**How to read it.** Read from left to right. One visit gives both eyes' numerics, the four maps and age. Encoding turns these into column blocks (the sizes are in the boxes). The design matrix is preprocessed inside the training fold only. Three learners are tuned inside that fold, and their test-fold scores are rank-blended into one referral score. No step uses the test patients while fitting.


## 4. Fellow eye at the same visit


For each scan, the fellow is the other eye's examination on the **same calendar day**. It is found in the full raw Pentacam export of the clinic, about 11,760 exams. When several exams exist, the one with status "OK" is preferred, then the one with the fewest missing numerics. The fellow is chosen **without reading any label, CXL or keratoplasty field**. A fellow that was already treated contributes its measured numerics like any other.


- Fellow numerics: available for 941 of 944 scans.
- Fellow map image: a same-day four-map composite of the other eye exists for 563 of 944 scans. Where it is missing, the fellow R columns are missing (§10).


## 5. Block N: bilateral numerics (171 columns)


Per eye, N uses the scanner's 54 numerics plus age. Earlier versions (up to E28) also used 11 engineered indices, each a pure function of one scan (listed below). **E31 removed them** (pre-declared ablation, §13.2): they re-express numerics already in N, split SHAP credit with their inputs, and one (Pachy Min / age) mixed age into a corneal feature. Removing them cost 0.004 first-visit AUC in noH, inside the pre-declared tolerance of 0.010, so the simpler set was adopted for both arms. Removed indices:
 kmax_minus_km = KMax − Km F pachy_min_over_apex = Pachy Min / Pachy Apex pachy_min_over_pupil = Pachy Min / Pachy Pupil pachy_min_per_age = Pachy Min / age prog_mean, prog_max = mean / max of the D*mm pachymetric progression indices pachy_drop_4mm = D0mm Pachy − D4mm Pachy ecc_front_back = Num. Ecc. F − Num. Ecc. B asph_ratio = Asph. Q F / Asph. Q B elev_ratio = Rf F / Rf B cvol_ratio = C.Vol D 3mm / C.Vol D 10mm

| part | columns | content |
|---|---|---|
| own | 55 | age and 54 numerics of the scanned eye |
| fel | 54 | the same 54 non-age values for the fellow eye |
| asym | 54 | own − fellow |
| worse_* | 7 | 1 if the scanned eye is worse than its fellow: steeper KMax, steeper K2, higher ISV, KI, IHD or IVA; thinner Pachy Min |
| has_fellow | 1 | whether a same-day fellow exam exists |



In the LightGBM member, age is constrained to be **monotone decreasing**: younger patients are referred more often.


## 6. Map decoding: colour maps to physical values


Each examination exports a "4 Maps Selectable" composite with four colour-coded maps on absolute scales: corneal thickness, sagittal front curvature, front elevation and back elevation (both relative to the best-fit sphere). Each map carries its own 31-step colour bar. The decoder samples the bar of every image, then assigns each map pixel the value of the nearest palette colour. Pixels far from every palette colour (text, symbols, axis marks) become missing.


| map | scale |
|---|---|
| thickness T | 300 + 20k µm, k = 0…30 |
| sagittal front curvature K | labelled steps 60, 50, 48 … 17.5 D, with midpoints between them |
| front / back elevation EF, EB | −75 + 5k µm vs BFS |



The map boxes are those of `preprocessing/3_improved_crop_script.py`. Values are 2×2-pixel block medians on a 145 × 145 grid, about 0.069 mm per cell (28.9 px per mm), centred on the corneal vertex. **Left eyes are mirrored**, so +x is nasal and +y is superior for both eyes. Decoding reads no labels.


## 7. Block R: map measurements (96 per eye → 288 columns)


R is computed from the decoded maps with fixed, label-free formulas, within the central 8 mm (radius ≤ 4 mm). Rings and quadrants are on the mirrored grid. Quadrants: superior 45°–135°, inferior −135° to −45°, nasal |θ| ≤ 45°, temporal |θ| > 135°.


| group | count | definition |
|---|---|---|
| ring × quadrant means | 64 | 4 maps × rings 0–1, 1–2, 2–3, 3–4 mm × 4 quadrants |
| extremum | 16 | 4 maps × (value, x, y, distance from centre) of the thinnest point (T) or the maximum (K, EF, EB) within 4 mm |
| asymmetry | 8 | 4 maps × (inferior − superior, nasal − temporal) mean on the 2–4 mm annulus |
| dispersion | 4 | 4 maps × standard deviation within 3 mm |
| thickness progression | 4 | mean thickness on 1, 2 and 3 mm rings (±0.25 mm) around the thinnest point minus the thinnest value; the 3 mm / 1 mm ratio |



A region is set to missing when more than 30% of its cells are undecodable. The full dictionary is in the Appendix.


**Bilateral use.** Inside each training fold, the 96 measurements are standardised with mean and SD fitted on the training rows' own maps. No PCA is applied. The fellow's maps (mirrored the same way) are transformed with the same scaler. Three copies enter the model: `R_own*`, `R_fel*` and `R_asym* = own − fellow`. Two flags mark availability: `own_image` and `has_fellow_image`.


## 8. Block H: fellow-eye treatment history (H arm only, 5 columns)


The source is the clinic's treatment sheet, which gives per-eye CXL and keratoplasty dates. Only dates **strictly before** the visit date count: a fellow CXL on the visit day is "not yet treated".


| column | definition |
|---|---|
| fellow_cxl_before_visit | 1 if the other eye had CXL before the visit date |
| years_since_fellow_cxl | time since that CXL, in years |
| fellow_kp_before_visit | 1 if the other eye had keratoplasty before the visit date |
| fellow_cxl_unknown | the CXL cell is filled but has no parsable date. It is never treated as past. |
| fellow_tx_missing | the patient is not in the sheet. The other columns are then missing. |



In the cohort, 244 of 944 scans have a fellow eye cross-linked before the visit. **Direction:** a treated fellow lowers the predicted referral probability. This is consistent with clinical practice: a second eye is not referred by default just because the first was treated.


## 9. Training rows and weighting


- **Cohort rows** of the training fold.
- **Extra labelled exams**, used for training only and never scored. These are 1,487 additional single-visit exams (299 positive, 503 patients) from the raw export. They follow the cohort rules: complete numerics, Km F ≤ 55, CXL eyes only before their CXL date, nothing on or after keratoplasty. Each extra exam has its own same-day fellow. Extras from cohort patients (900 rows) are used **only when that patient is in the training fold**. Extras have no map images, so their R columns are missing and `own_image = 0`.
- **First-visit weight.** Cohort first-visit scans get sample weight 2 in the final fit of every member. All other rows get weight 1.


## 10. In-fold preprocessing


Everything below is fitted on the training rows of the fold and then applied to the test rows:


1. R standardisation (§7).
2. Each column is clipped to the training rows' 0.5% and 99.5% quantiles.
3. Missing values are filled with the training-row median of the clipped column. Any column with no observed value is filled with 0.


## 11. Learners and the blend


All hyper-parameters are chosen by **4-fold patient-grouped stratified inner CV inside the training fold**, by mean inner AUC. The chosen setting is then refitted on all training rows with the sample weights of §9.


| member | fixed settings | tuned grid |
|---|---|---|
| XGBoost | η 0.03, subsample 0.8, colsample 0.5, min_child_weight 5, λ 1, scale_pos_weight = neg/pos, hist | max_depth {2, 3} × trees {200, 500} |
| LightGBM (5-seed bag) | η 0.03, max_depth 2, min_child_samples 20, subsample 0.8, colsample 0.7, scale_pos_weight, age monotone decreasing; the tuned setting is refitted with 5 seeds and averaged | trees {100, 300} × leaves {2, 4} |
| Elastic-net logistic | standardised inputs, saga solver, class_weight balanced | C {0.01, 0.03, 0.1, 0.3} × l1_ratio {0.2, 0.5, 0.8} |



**Blend.** Within each test fold, each member's predicted probabilities are converted to ranks divided by the number of test scans. The final score is the **unweighted mean** of the three. No weights are fitted. The members are complementary: two tree ensembles and one sparse linear model.


## 12. Evaluation protocol


- **Outer CV:** 5-fold `StratifiedGroupKFold` grouped by patient, so both eyes and all visits of a patient stay in the same fold. Repeated 5 times with seeds 2026–2030.
- **Pooled score:** each scan's out-of-fold score is averaged over the 5 repeats. The AUC is computed on these 944 averaged scores. The per-repeat AUC mean ± SD is also reported.
- **First-visit AUC:** the same scores restricted to the earliest cohort scan of each eye (523 eyes).
- **95% CI:** patient-cluster bootstrap, 1,000 resamples of patients.
- **Paired comparisons:** the same patient bootstrap applied to the AUC difference of two models scored on the same scans.
- No test-fold information reaches training: preprocessing, tuning, R scaling and the extra exams all respect the fold.


## 13. Results


### 13.1 Headline


| arm | model | scans | positive scans | AUC, all scans [95% CI] | AUC, first visit [95% CI] | per-repeat AUC (mean ± SD) |
|---|---|---|---|---|---|---|
| noH — single visit (primary) | E31_noeng_noH | 944 | 167 | 0.763 [0.709–0.813] | 0.786 [0.741–0.830] | 0.757 ± 0.013 |
| H — visit + fellow-eye treatment history (auxiliary) | E31_noeng_H | 944 | 167 | 0.808 [0.760–0.852] | 0.808 [0.764–0.849] | 0.801 ± 0.008 |
| reference | age only (logistic, same folds) | 944 | 167 | 0.661 [0.598–0.723] | 0.680 [0.621–0.734] | — |



[FIGURE: figures/02_performance/roc_final.jpg]

**How to read it.** Each curve plots sensitivity (y) against 1 − specificity (x) as the decision threshold sweeps over the score. Up and to the left is better; the diagonal is chance. The AUC in the legend is the probability that a random referred eye scores above a random not-referred eye. The band is the 95% patient-cluster bootstrap CI (solid curves only). The panel titles give the scope: first visit is the primary population.


### 13.2 Paired comparisons (patient-cluster bootstrap)


The second row of each arm is the E31 ablation: the final model minus the E28 blend, which also used the 11 derived indices (§5). The decision rule was fixed before the result (PROTOCOL.md, E31): adopt the simpler set if the noH first-visit AUC is at most 0.010 lower. The ablation that dropped only Pachy Min / age (E31_noagepachy) scored 0.785 / 0.807 first visit (noH / H).


| arm | final blend minus | ΔAUC all [95% CI] | ΔAUC first visit [95% CI] | P(Δ>0), first visit |
|---|---|---|---|---|
| noH | age only | +0.102 [+0.039, +0.165] | +0.107 [+0.050, +0.164] | 1.00 |
| noH | E28 blend, all columns incl. derived indices | -0.005 [-0.011, +0.001] | -0.004 [-0.010, +0.003] | 0.10 |
| H | age only | +0.148 [+0.084, +0.210] | +0.129 [+0.071, +0.184] | 1.00 |
| H | E28 blend, all columns incl. derived indices | -0.005 [-0.011, +0.001] | -0.005 [-0.012, +0.001] | 0.05 |



### 13.3 Blend members alone


Members of the E28 blend (all columns, including the derived indices); member runs were not repeated on the E31 set.


| arm | member | AUC all | AUC first visit |
|---|---|---|---|
| noH | XGBoost | 0.752 [0.695–0.801] | 0.775 [0.724–0.823] |
| noH | LightGBM (5-seed bag) | 0.757 [0.702–0.807] | 0.781 [0.732–0.825] |
| noH | Elastic-net logistic | 0.749 [0.692–0.801] | 0.777 [0.729–0.821] |
| H | XGBoost | 0.794 [0.744–0.841] | 0.794 [0.747–0.837] |
| H | LightGBM (5-seed bag) | 0.804 [0.756–0.848] | 0.803 [0.756–0.846] |
| H | Elastic-net logistic | 0.794 [0.742–0.840] | 0.799 [0.756–0.839] |



### 13.4 Operating characteristics


First visit (E30, pre-declared). (a) Precision–recall curves; the dotted line is the prevalence (a random model). Average precision (AP) with 95% patient-cluster bootstrap CI is in the first table. (b, c) Score distributions of referred and not-referred eyes, with the threshold that keeps sensitivity at 0.90. The second table gives specificity, PPV, NPV and the number of eyes flagged at sensitivity 0.80, 0.90 and 0.95. Thresholds are chosen on the same out-of-fold scores, so these numbers are descriptive and slightly optimistic; a deployed threshold must be set on new data. Calibration is not reported: blend scores are within-fold ranks (the frozen model outputs a cohort percentile), not probabilities.


[FIGURE: figures/02_performance/operating.jpg]

**How to read it.** a: precision–recall. For each sensitivity (x), y is the share of flagged eyes that were truly referred. The dotted line is the prevalence, which random flagging would achieve; AP is the area under the curve. b, c: the final score of not-referred (light) and referred (dark) eyes, one panel per arm. The dashed line is the threshold that catches 90% of referred eyes. Eyes right of it are flagged, so light area right of the line is false positives. Scores are within-fold ranks, so the threshold is a rank, not a probability. It is set on the same scores, so it is descriptive, not validated.


| method | average precision [95% CI] | prevalence |
|---|---|---|
| Final, noH | 0.485 [0.401–0.588] | 0.239 |
| Final, H | 0.552 [0.465–0.645] | 0.239 |
| Single-eye numerics (L1) | 0.350 [0.277–0.444] | 0.239 |
| Age only | 0.327 [0.261–0.412] | 0.239 |



| method | target sensitivity | sensitivity | specificity [95% CI] | PPV | NPV | eyes flagged |
|---|---|---|---|---|---|---|
| Final, noH | 0.80 | 0.800 | 0.663 [0.616–0.712] | 0.427 | 0.913 | 234/523 |
| Final, noH | 0.90 | 0.904 | 0.467 [0.417–0.519] | 0.348 | 0.939 | 325/523 |
| Final, noH | 0.95 | 0.952 | 0.394 [0.344–0.443] | 0.331 | 0.963 | 360/523 |
| Final, H | 0.80 | 0.800 | 0.711 [0.664–0.762] | 0.465 | 0.919 | 215/523 |
| Final, H | 0.90 | 0.904 | 0.535 [0.488–0.589] | 0.379 | 0.947 | 298/523 |
| Final, H | 0.95 | 0.952 | 0.397 [0.343–0.448] | 0.331 | 0.963 | 359/523 |
| Single-eye numerics (L1), noH | 0.80 | 0.800 | 0.495 [0.440–0.552] | 0.332 | 0.887 | 301/523 |
| Single-eye numerics (L1), noH | 0.90 | 0.904 | 0.379 [0.320–0.436] | 0.314 | 0.926 | 360/523 |
| Single-eye numerics (L1), noH | 0.95 | 0.952 | 0.329 [0.275–0.386] | 0.308 | 0.956 | 386/523 |
| Age only | 0.80 | 0.800 | 0.518 [0.459–0.576] | 0.342 | 0.892 | 292/523 |
| Age only | 0.90 | 0.904 | 0.405 [0.345–0.465] | 0.323 | 0.931 | 350/523 |
| Age only | 0.95 | 0.952 | 0.307 [0.251–0.364] | 0.301 | 0.953 | 395/523 |

#### All scans (944 scans, all visits)

The same analysis over every cohort scan; the threshold is set over all scans, and CIs are patient-cluster bootstrap.

[FIGURE: figures/07_all_scans/operating_allscans.jpg]



| method | target sensitivity | sensitivity | specificity [95% CI] | PPV | NPV | scans flagged |
|---|---|---|---|---|---|---|
| Final, noH | 0.80 | 0.802 | 0.633 [0.578–0.695] | 0.320 | 0.937 | 419/944 |
| Final, noH | 0.90 | 0.904 | 0.420 [0.365–0.479] | 0.251 | 0.953 | 602/944 |
| Final, noH | 0.95 | 0.952 | 0.318 [0.261–0.371] | 0.231 | 0.969 | 689/944 |
| Final, H | 0.80 | 0.802 | 0.659 [0.603–0.717] | 0.336 | 0.939 | 399/944 |
| Final, H | 0.90 | 0.904 | 0.529 [0.474–0.588] | 0.292 | 0.963 | 517/944 |
| Final, H | 0.95 | 0.952 | 0.412 [0.359–0.466] | 0.258 | 0.976 | 616/944 |
| Single-eye numerics (L1), noH | 0.80 | 0.802 | 0.468 [0.403–0.533] | 0.245 | 0.917 | 547/944 |
| Single-eye numerics (L1), noH | 0.90 | 0.904 | 0.364 [0.299–0.431] | 0.234 | 0.946 | 645/944 |
| Single-eye numerics (L1), noH | 0.95 | 0.952 | 0.295 [0.237–0.360] | 0.225 | 0.966 | 707/944 |
| Age only | 0.80 | 0.802 | 0.502 [0.431–0.572] | 0.257 | 0.922 | 521/944 |
| Age only | 0.90 | 0.904 | 0.393 [0.323–0.459] | 0.242 | 0.950 | 623/944 |
| Age only | 0.95 | 0.952 | 0.292 [0.234–0.358] | 0.224 | 0.966 | 709/944 |



## 14. Stage and age strata


First-visit AUC per stage, one panel per method (bars: AUC; whiskers: 95% patient-cluster bootstrap CI; hatched: fewer than 10 referred or 10 not-referred eyes, no CI). Two staging approaches are reported side by side. **A:** front mean keratometry Km F. Stage 4 (≥ 55 D) is almost empty by construction, because the cohort inclusion filter is Km F ≤ 55. **B:** back mean radius Rm B. Intervals are half-open in the parameter's own direction. Age strata in the table are the pre-declared groups of §21 (< 22, 22–26, 27–33, ≥ 34 years). Collapsed under the figures, per arm: each ladder rung (age, L1, L2, final) by stage A and B, and the matching ROC curves. A dash means the stratum has fewer than 3 positive scans or only one class.


[FIGURE: figures/02_performance/stage_auc_A.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a 95% CI whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: it shows a point estimate only, so do not interpret it. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.

[FIGURE: figures/02_performance/stage_auc_B.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a 95% CI whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: it shows a point estimate only, so do not interpret it. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.

**noH arm: ladder rungs per stage and ROC**

[FIGURE: figures/02_performance/stage_auc_A_ladder_noH.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a 95% CI whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: it shows a point estimate only, so do not interpret it. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.

[FIGURE: figures/02_performance/stage_auc_B_ladder_noH.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a 95% CI whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: it shows a point estimate only, so do not interpret it. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.

[FIGURE: figures/02_performance/roc_ladder_noH.jpg]

**How to read it.** Each curve plots sensitivity (y) against 1 − specificity (x) as the decision threshold sweeps over the score. Up and to the left is better; the diagonal is chance. The AUC in the legend is the probability that a random referred eye scores above a random not-referred eye. The band is the 95% patient-cluster bootstrap CI (solid curves only). The panel titles give the scope: first visit is the primary population.

**H arm: ladder rungs per stage and ROC**

[FIGURE: figures/02_performance/stage_auc_A_ladder_H.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a 95% CI whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: it shows a point estimate only, so do not interpret it. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.

[FIGURE: figures/02_performance/stage_auc_B_ladder_H.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a 95% CI whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: it shows a point estimate only, so do not interpret it. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.

[FIGURE: figures/02_performance/roc_ladder_H.jpg]

**How to read it.** Each curve plots sensitivity (y) against 1 − specificity (x) as the decision threshold sweeps over the score. Up and to the left is better; the diagonal is chance. The AUC in the legend is the probability that a random referred eye scores above a random not-referred eye. The band is the 95% patient-cluster bootstrap CI (solid curves only). The panel titles give the scope: first visit is the primary population.



| stratification | stratum | scans | n | positive | AUC noH [95% CI] | AUC H [95% CI] | AUC age only |
|---|---|---|---|---|---|---|---|
| A (Km F, D) | 1: < 48 | all scans | 712 | 129 | 0.746 [0.684–0.806] | 0.800 [0.745–0.853] | 0.612 [0.544–0.679] |
| A (Km F, D) | 1: < 48 | first visit | 393 | 100 | 0.772 [0.716–0.824] | 0.798 [0.746–0.844] | 0.637 [0.576–0.699] |
| A (Km F, D) | 2: 48–53 | all scans | 188 | 30 | 0.797 [0.687–0.891] | 0.823 [0.740–0.908] | 0.775 [0.630–0.885] |
| A (Km F, D) | 2: 48–53 | first visit | 105 | 18 | 0.810 [0.719–0.898] | 0.826 [0.736–0.912] | 0.781 [0.671–0.880] |
| A (Km F, D) | 3: 53–55 | all scans | 39 | 8 | 0.891 [0.759–0.978] | 0.887 [0.750–0.980] | 0.964 [0.892–1.000] |
| A (Km F, D) | 3: 53–55 | first visit | 22 | 7 | 0.876 [0.700–1.000] | 0.895 [0.735–1.000] | 0.952 [0.850–1.000] |
| A (Km F, D) | 4: ≥ 55 | all scans | 5 | 0 | — | — | — |
| A (Km F, D) | 4: ≥ 55 | first visit | 3 | 0 | — | — | — |
| B (Rm B, mm) | 1: ≥ 5.70 | all scans | 649 | 118 | 0.755 [0.695–0.817] | 0.813 [0.760–0.864] | 0.612 [0.546–0.678] |
| B (Rm B, mm) | 1: ≥ 5.70 | first visit | 361 | 91 | 0.780 [0.720–0.832] | 0.802 [0.747–0.851] | 0.638 [0.576–0.695] |
| B (Rm B, mm) | 2: 5.15–5.70 | all scans | 188 | 36 | 0.750 [0.627–0.865] | 0.740 [0.627–0.859] | 0.688 [0.543–0.816] |
| B (Rm B, mm) | 2: 5.15–5.70 | first visit | 102 | 24 | 0.778 [0.656–0.888] | 0.795 [0.691–0.893] | 0.708 [0.577–0.834] |
| B (Rm B, mm) | 3: 4.95–5.15 | all scans | 63 | 5 | 0.769 [0.565–0.952] | 0.903 [0.774–0.990] | 0.850 [0.671–1.000] |
| B (Rm B, mm) | 3: 4.95–5.15 | first visit | 35 | 5 | 0.780 [0.614–0.942] | 0.860 [0.702–0.993] | 0.830 [0.625–1.000] |
| B (Rm B, mm) | 4: < 4.95 | all scans | 44 | 8 | 0.885 [0.778–0.989] | 0.858 [0.705–0.974] | 0.967 [0.900–1.000] |
| B (Rm B, mm) | 4: < 4.95 | first visit | 25 | 5 | 0.890 [0.762–1.000] | 0.850 [0.693–0.979] | 0.945 [0.861–1.000] |
| age group (years) | 1: < 22 | all scans | 217 | 57 | 0.651 [0.520–0.758] | 0.760 [0.647–0.849] | 0.406 [0.294–0.529] |
| age group (years) | 1: < 22 | first visit | 120 | 44 | 0.632 [0.521–0.740] | 0.690 [0.589–0.787] | 0.378 [0.267–0.491] |
| age group (years) | 2: 22–26 | all scans | 253 | 63 | 0.676 [0.584–0.776] | 0.717 [0.628–0.814] | 0.452 [0.346–0.554] |
| age group (years) | 2: 22–26 | first visit | 133 | 44 | 0.714 [0.619–0.803] | 0.731 [0.633–0.824] | 0.497 [0.383–0.605] |
| age group (years) | 3: 27–33 | all scans | 221 | 37 | 0.784 [0.687–0.875] | 0.822 [0.732–0.900] | 0.636 [0.506–0.750] |
| age group (years) | 3: 27–33 | first visit | 132 | 29 | 0.817 [0.733–0.902] | 0.844 [0.765–0.920] | 0.610 [0.499–0.728] |
| age group (years) | 4: ≥ 34 | all scans | 253 | 10 | 0.691 [0.497–0.913] | 0.740 [0.523–0.937] | 0.518 [0.287–0.813] |
| age group (years) | 4: ≥ 34 | first visit | 138 | 8 | 0.754 [0.605–0.926] | 0.780 [0.614–0.927] | 0.590 [0.388–0.858] |



## 15. Feature-block ladder: where the gain comes from


The same blend, training rows, inner tuning and folds, refitted on nested column sets (E29 design, pre-declared; re-run on the E31 set as E31_ladder_*). Only the columns change. **L1** is the own eye only (age + 54 numerics, 55 columns), the information of the previous single-eye paper. **L2** adds the fellow eye and own − fellow differences (block N, 171). **L2b** adds the own eye's maps to L1 instead (152). **Final** is N + R (+ H). The H arm adds block H to every rung. Paired Δ uses the same patient-cluster bootstrap on first-visit eyes. Causal statements about what each block adds come from this ladder, not from SHAP.


[FIGURE: figures/02_performance/ladder.jpg]

**How to read it.** Each row is one model; its column set grows from the top row to the bottom row. Dot = first-visit AUC, bar = 95% CI. Blue is noH, red is H, and the dotted line is age alone. To compare two rows, use the paired Δ printed on the right, not the overlap of the bars. The Δ is computed on the same eyes, so its CI is much narrower. If the Δ interval excludes 0, the step adds real discrimination.


| arm | step | d | lo | hi | p_gt0 |
|---|---|---|---|---|---|
| noH | L1→L2 | 0.094 | 0.044 | 0.147 | 1.000 |
| noH | L2→final | 0.018 | 0.001 | 0.036 | 0.980 |
| noH | L1→L2b | 0.011 | -0.017 | 0.041 | 0.765 |
| noH | L2b→final | 0.102 | 0.054 | 0.154 | 1.000 |
| H | L1→L2 | 0.073 | 0.031 | 0.119 | 1.000 |
| H | L2→final | 0.021 | 0.000 | 0.042 | 0.977 |
| H | L1→L2b | 0.004 | -0.022 | 0.030 | 0.617 |
| H | L2b→final | 0.090 | 0.047 | 0.139 | 1.000 |



## 16. What the model uses (SHAP)


Out-of-fold SHAP from the 25 cross-validation fits per arm (XGBoost and LightGBM: exact TreeSHAP; elastic-net: exact linear SHAP). Each member's attribution is divided by the SD of its margin and the three are averaged, matching the equal-weight blend; each scan's value is averaged over the 5 repeats. The fits reproduce the logged OOF scores exactly. Summaries use first-visit eyes; map (R) attributions only count eyes whose map exists. Own, fellow and own − fellow columns are linear combinations of each other, so SHAP credit between them depends on the encoding. Panel a therefore groups by information source (own eye vs fellow-derived, numerics vs maps); panel b shows the encoded families.


[FIGURE: figures/04_shap/shap_sources.jpg]

**How to read it.** Bar length = mean |SHAP| of a group of columns. A group's SHAP is summed per eye, made absolute, then averaged. It is how much that group moves the referral score on average, in either direction. Blue is noH, red is H. Panel a groups the columns by information source, panel b by encoded family. A longer bar means the model uses that group more. It shows neither the direction of the effect nor a cause.

[FIGURE: figures/04_shap/shap_beeswarm_noH.jpg]

**How to read it.** One row per feature, ranked by mean |SHAP|; the top row is the most used. Each dot is one eye. Its horizontal position is how much this feature pushed that eye's score: right raises referral, left lowers it. Colour is the eye's value of the feature as a percentile (red high, blue low). Red on the right means higher values raise referral; red on the left means higher values lower it. A wide spread means a strong effect. The chip is the Belin ABCD category (A anterior curvature, B posterior surface, C thickness); grey means none. SHAP units are member-standardised: compare sizes within one figure, not as probabilities.

[FIGURE: figures/04_shap/shap_dependence_noH.jpg]

**How to read it.** One panel per leading feature. x = feature value, y = its SHAP (push on the score), each dot one eye coloured by stage A; black line = rolling median. Where the line crosses 0 the feature switches from lowering to raising the score. A steep step is a threshold-like effect; a flat stretch means no further effect. If all stage colours follow the same line, the effect does not depend on stage.

**H arm: top features and dependence**

[FIGURE: figures/04_shap/shap_beeswarm_H.jpg]

**How to read it.** One row per feature, ranked by mean |SHAP|; the top row is the most used. Each dot is one eye. Its horizontal position is how much this feature pushed that eye's score: right raises referral, left lowers it. Colour is the eye's value of the feature as a percentile (red high, blue low). Red on the right means higher values raise referral; red on the left means higher values lower it. A wide spread means a strong effect. The chip is the Belin ABCD category (A anterior curvature, B posterior surface, C thickness); grey means none. SHAP units are member-standardised: compare sizes within one figure, not as probabilities.

[FIGURE: figures/04_shap/shap_dependence_H.jpg]

**How to read it.** One panel per leading feature. x = feature value, y = its SHAP (push on the score), each dot one eye coloured by stage A; black line = rolling median. Where the line crosses 0 the feature switches from lowering to raising the score. A steep step is a threshold-like effect; a flat stretch means no further effect. If all stage colours follow the same line, the effect does not depend on stage.



## 17. Where on the cornea


Block R is defined on named regions: 4 rings (0–1 … 3–4 mm) × 4 quadrants per map, plus extremum, asymmetry and spread measures (Appendix). The dartboards draw mean |SHAP| (first figure) and the Spearman correlation between a region's value and its SHAP (second figure: red means a higher value raises the referral score) on the cornea, for the own eye, the fellow eye and their difference. Left eyes are mirrored, so nasal is to the right for both eyes. The third figure shows group-mean maps of referred and not-referred first-visit eyes with the top own-eye regions outlined. These are group means only; no individual eye is shown.


[FIGURE: figures/05_cornea/cornea_importance_noH.jpg]

**How to read it.** Each dartboard is one map seen from the front. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. Colour = mean |SHAP| of the sector's value: darker means the model uses that sector more (direction not shown). Rows: own eye, fellow eye, own − fellow difference. A black outline marks the top 3 sectors of each panel. The heat strips below hold the non-sector measurements of each map (thinnest point, location of the maximum, asymmetries); their columns are own, fellow and own − fellow.

[FIGURE: figures/05_cornea/cornea_signed_noH.jpg]

**How to read it.** Same layout as the importance dartboards, but colour shows direction: Spearman ρ between the sector's value and its SHAP. Red = a higher value raises the referral score; blue = a higher value lowers it; white = no consistent direction. The outline marks the 3 sectors with the largest |ρ| in each panel. Read it next to the importance figure: a strong colour on a sector the model hardly uses matters little.

[FIGURE: figures/05_cornea/cornea_mean_maps.jpg]

**How to read it.** One row per map. The first two columns are the average map of referred and of not-referred eyes, on one shared colour scale. The third column is their difference (referred − not referred): red is higher in referred eyes, blue is lower, white is equal. Outlines are the top 3 own-eye sectors by SHAP importance (noH). Check whether the sectors the model uses lie where the two groups differ. The differences are small (a few µm, or tenths of a dioptre) because they are averages over many eyes.

**H arm: corneal importance**

[FIGURE: figures/05_cornea/cornea_importance_H.jpg]

**How to read it.** Each dartboard is one map seen from the front. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. Colour = mean |SHAP| of the sector's value: darker means the model uses that sector more (direction not shown). Rows: own eye, fellow eye, own − fellow difference. A black outline marks the top 3 sectors of each panel. The heat strips below hold the non-sector measurements of each map (thinnest point, location of the maximum, asymmetries); their columns are own, fellow and own − fellow.

[FIGURE: figures/05_cornea/cornea_signed_H.jpg]

**How to read it.** Same layout as the importance dartboards, but colour shows direction: Spearman ρ between the sector's value and its SHAP. Red = a higher value raises the referral score; blue = a higher value lowers it; white = no consistent direction. The outline marks the 3 sectors with the largest |ρ| in each panel. Read it next to the importance figure: a strong colour on a sector the model hardly uses matters little.



## 18. Explanations by stage


Share of each information source in the total |grouped SHAP|, per stage, first-visit eyes. Read with §14: what the model relies on in early disease, where the referral decision is hardest.


[FIGURE: figures/04_shap/shap_by_stage_A.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.

[FIGURE: figures/04_shap/shap_by_stage_B.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.


## 19. Robustness and clinical anchoring


(a) Rank of each top feature across the 25 cross-validation fits (median and 5–95% range). (b) Each information source's share per fit. Features are tagged with the Belin ABCD component they measure: A anterior curvature, B posterior surface, C thickness.


[FIGURE: figures/04_shap/robustness_noH.jpg]

**How to read it.** a: rank of each leading feature in each of the 25 CV fits (5 folds × 5 repeats). Circle = median rank, line = 5–95% range, on a log scale with rank 1 on the right. A short line means every fit relies on the feature; a long line means its rank depends on the split. Colour = Belin category, as in the beeswarm. b: each source's share of total importance, one dot per fit, with the median as a bar. Tight clusters mean the overall picture does not depend on how the data were split.

[FIGURE: figures/04_shap/robustness_H.jpg]

**How to read it.** a: rank of each leading feature in each of the 25 CV fits (5 folds × 5 repeats). Circle = median rank, line = 5–95% range, on a log scale with rank 1 on the right. A short line means every fit relies on the feature; a long line means its rank depends on the split. Colour = Belin category, as in the beeswarm. b: each source's share of total importance, one dot per fit, with the median as a bar. Tight clusters mean the overall picture does not depend on how the data were split.


| arm | rank | feature | abcd | source | mean_abs_shap |
|---|---|---|---|---|---|
| noH | 1 | Age (years) | other | age | 0.5528 |
| noH | 2 | IVA (index of vertical asymmetry), fellow | other | fellow_num | 0.1796 |
| noH | 3 | KI (keratoconus index), fellow | other | fellow_num | 0.0653 |
| noH | 4 | Pachymetric progression at 4 mm, fellow | C | fellow_num | 0.0630 |
| noH | 5 | Front elevation (µm), inferior − superior, 2–4 mm, own − fellow | other | fellow_maps | 0.0608 |
| noH | 6 | IHD (index of height decentration), fellow | other | fellow_num | 0.0387 |
| noH | 7 | Worse than fellow: IVA (index of vertical asymmetry) | other | fellow_num | 0.0367 |
| noH | 8 | Front elevation (µm), 1–2 mm nasal, fellow | other | fellow_maps | 0.0354 |
| noH | 9 | Back elevation (µm), nasal − temporal, 2–4 mm, own | B | own_maps | 0.0284 |
| noH | 10 | Corneal volume 3mm, fellow | other | fellow_num | 0.0275 |
| noH | 11 | Pupil-centre pachymetry (µm), fellow | C | fellow_num | 0.0272 |
| noH | 12 | Back elevation (µm), 2–3 mm temporal, own | B | own_maps | 0.0251 |
| noH | 13 | Thickness (µm), thinnest point distance from centre (mm), fellow | C | fellow_maps | 0.0234 |
| noH | 14 | Back elevation (µm), 3–4 mm superior, own | B | own_maps | 0.0233 |
| noH | 15 | Corneal volume 3mm, own − fellow | other | fellow_num | 0.0229 |
| noH | 16 | Pachymetric progression at 6 mm, fellow | C | fellow_num | 0.0219 |
| noH | 17 | Own maps available | other | flags | 0.0208 |
| noH | 18 | Minimum radius front (mm), fellow | A | fellow_num | 0.0195 |
| noH | 19 | Pachymetric progression at 8 mm, fellow | C | fellow_num | 0.0188 |
| noH | 20 | Back elevation (µm), maximum x (mm, nasal +), own − fellow | B | fellow_maps | 0.0182 |
| H | 1 | Age (years) | other | age | 0.5254 |
| H | 2 | Years since fellow-eye CXL | other | H | 0.1930 |
| H | 3 | IVA (index of vertical asymmetry), fellow | other | fellow_num | 0.1592 |
| H | 4 | Fellow eye cross-linked before visit | other | H | 0.0695 |
| H | 5 | Front elevation (µm), inferior − superior, 2–4 mm, own − fellow | other | fellow_maps | 0.0659 |
| H | 6 | Pachymetric progression at 4 mm, fellow | C | fellow_num | 0.0601 |
| H | 7 | KI (keratoconus index), fellow | other | fellow_num | 0.0502 |
| H | 8 | IHD (index of height decentration), fellow | other | fellow_num | 0.0421 |
| H | 9 | Pupil-centre pachymetry (µm), fellow | C | fellow_num | 0.0332 |
| H | 10 | Fellow maps available | other | flags | 0.0316 |
| H | 11 | Thickness (µm), thinnest point distance from centre (mm), fellow | C | fellow_maps | 0.0279 |
| H | 12 | Worse than fellow: IVA (index of vertical asymmetry) | other | fellow_num | 0.0276 |
| H | 13 | Front elevation (µm), 1–2 mm nasal, fellow | other | fellow_maps | 0.0273 |
| H | 14 | Back elevation (µm), maximum x (mm, nasal +), own − fellow | B | fellow_maps | 0.0271 |
| H | 15 | Back elevation (µm), nasal − temporal, 2–4 mm, own | B | own_maps | 0.0266 |
| H | 16 | Back elevation (µm), inferior − superior, 2–4 mm, own | B | own_maps | 0.0251 |
| H | 17 | Own maps available | other | flags | 0.0249 |
| H | 18 | Front elevation (µm), 0–1 mm superior, own − fellow | other | fellow_maps | 0.0222 |
| H | 19 | Thickness (µm), thinnest point distance from centre (mm), own − fellow | C | fellow_maps | 0.0220 |
| H | 20 | Back elevation (µm), 3–4 mm superior, own | B | own_maps | 0.0220 |



## 20. Matched pairs: eyes the single-eye model cannot separate


Pre-declared rule (PROTOCOL.md, E29): each referred first-visit eye with both maps is paired with the nearest not-referred eye on standardised Km F and age, from the same stage A and a different patient. Each eye is used once. The figure plots, for every pair, the score gap (referred minus not-referred) under the single-eye model L1 against the final model, for both arms (each arm against its own L1 rung, same pairs). The table gives the fraction ordered correctly by each, with a sign test on the discordant pairs. Scores are within-fold ranks averaged over the 5 repeats, so a pair can span two folds; one patient may appear in two pairs, so the sign test slightly overstates independence. Scores are within-fold ranks averaged over repeats, so cross-fold comparisons are approximate. Case figures with individual maps are kept locally (`publication_v2/local/`) and are not part of this report.


[FIGURE: figures/04_shap/pairs_gap.jpg]

**How to read it.** Each dot is one matched pair: a referred eye and the closest not-referred eye of another patient (same stage A, similar Km F and age). x = score gap (referred − not referred) under the single-eye model L1; y = the same gap under the final model. Above the horizontal line, the final model ranks the pair correctly. Right of the vertical line, L1 does. The shaded upper-left quadrant holds pairs only the final model gets right; compare its count with "only L1 correct". Hollow dots are pairs the final model gets wrong.


| arm | matched pairs | ordered correctly, single-eye L1 | ordered correctly, final | only final correct | only L1 correct | sign test p (two-sided) |
|---|---|---|---|---|---|---|
| noH | 76 | 48.7% | 76.3% | 25 | 4 | 0.0001 |
| H | 76 | 57.9% | 76.3% | 19 | 5 | 0.0066 |



## 21. Age: does the model see more than age?


Age is the strongest single predictor of referral in this cohort (age-only AUC 0.680 at the first visit): young eyes are referred far more often. A model can therefore look good by ranking young eyes above old ones. This section asks what the model adds among eyes of similar age (E30, pre-declared in PROTOCOL.md). Age groups are the first-visit age quartiles, rounded and fixed in advance: **1: < 22, 2: 22–26, 3: 27–33, 4: ≥ 34 years**. All results use first-visit eyes; every analysis is shown for both arms.


### 21.1 Cohort by age


(a) Age distribution of referred and not-referred eyes. (b) Referral rate per age group (Wilson 95% CI). (c) Referral rate per age group and stage A: age and severity both shape the referral decision. Group 4 (≥ 34) holds only 8 referred eyes, so its AUCs carry no CI.


[FIGURE: figures/03_age/age_cohort.jpg]

**How to read it.** a: age of first-visit eyes, split by referral. b: referral rate in each age group, with a 95% Wilson CI. c: how each age group splits across stage A. Together they show how strongly referral depends on age, which is why age alone already gives a useful AUC.


| group | eyes | referred | rate | lo | hi | age_median | KmF_median | A1 referred/eyes | A2 referred/eyes | A3 referred/eyes | A4 referred/eyes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1: < 22 | 120 | 44 | 0.367 | 0.286 | 0.456 | 19.0 | 45.35 | 33/99 | 9/19 | 2/2 | 0/0 |
| 2: 22–26 | 133 | 44 | 0.331 | 0.257 | 0.415 | 24.0 | 45.60 | 37/106 | 3/21 | 4/6 | 0/0 |
| 3: 27–33 | 132 | 29 | 0.220 | 0.158 | 0.298 | 29.5 | 46.10 | 22/94 | 6/30 | 1/6 | 0/2 |
| 4: ≥ 34 | 138 | 8 | 0.058 | 0.030 | 0.110 | 40.0 | 46.10 | 8/94 | 0/35 | 0/8 | 0/1 |



### 21.2 Discrimination within age groups


First-visit AUC per age group, one panel per method (bars as in §14). Age alone is near chance within a group by design; the single-eye model L1 is too. The final model keeps an AUC of 0.63–0.84 across the groups (both arms). ROC curves per group follow; the per-arm ladder (age, L1, L2, final) by age group is collapsed below.


[FIGURE: figures/03_age/stage_auc_age_group.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a 95% CI whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: it shows a point estimate only, so do not interpret it. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.

[FIGURE: figures/03_age/roc_age.jpg]

**How to read it.** One panel per arm, one curve per age group; the legend gives referred/eyes and the AUC of each group. Each curve plots sensitivity against 1 − specificity as the threshold moves. Up and to the left is better; the diagonal is chance. Curves close together mean the model ranks about equally well in every age group. A group with few referred eyes has a jagged curve and a wide CI.

**Per arm: ladder rungs (age, L1, L2, final) by age group**

[FIGURE: figures/03_age/stage_auc_age_group_ladder_noH.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a 95% CI whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: it shows a point estimate only, so do not interpret it. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.

[FIGURE: figures/03_age/stage_auc_age_group_ladder_H.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a 95% CI whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: it shows a point estimate only, so do not interpret it. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.



### 21.3 Age-adjusted AUC


The age-adjusted AUC counts only referred / not-referred pairs from the same age group (each pair weighted equally) and answers: given two eyes of similar age, how often does the model rank the referred one higher? Age alone scores 0.500 by construction. The gap between crude and adjusted AUC is the part of a model's performance that comes from age. CIs: patient-cluster bootstrap (1000 resamples).


[FIGURE: figures/03_age/age_adjusted.jpg]

**How to read it.** Open circle = crude AUC over all first-visit eyes. Filled dot = age-adjusted AUC: only referred and not-referred eyes of the same age group are compared. The numbers on the right read crude → adjusted. The drop is the part of the discrimination that comes from age. Age alone falls to 0.500 by construction. A filled dot well to the right of 0.5 means the model separates eyes beyond what age explains.


| arm | method | crude AUC [95% CI] | age-adjusted AUC [95% CI] |
|---|---|---|---|
| noH | Age only | 0.680 [0.621–0.734] | 0.500 [0.427–0.564] |
| noH | Single-eye numerics (L1) | 0.673 [0.614–0.729] | 0.515 [0.453–0.576] |
| noH | L1 + own maps (L2b) | 0.684 [0.629–0.736] | 0.556 [0.494–0.615] |
| noH | Both eyes, numerics (L2) | 0.768 [0.722–0.814] | 0.696 [0.639–0.756] |
| noH | Final | 0.786 [0.741–0.830] | 0.721 [0.666–0.778] |
| H | Age only | 0.680 [0.621–0.734] | 0.500 [0.427–0.564] |
| H | Single-eye numerics (L1) | 0.713 [0.660–0.764] | 0.588 [0.524–0.647] |
| H | L1 + own maps (L2b) | 0.717 [0.663–0.767] | 0.609 [0.549–0.667] |
| H | Both eyes, numerics (L2) | 0.787 [0.741–0.832] | 0.722 [0.665–0.777] |
| H | Final | 0.808 [0.764–0.849] | 0.753 [0.702–0.807] |



### 21.4 How the model uses age


(a, b) SHAP of the age column against age: the contribution falls steadily with age and changes sign near 30 years, in both arms. Thinnest pachymetry per age (a block N column) also carries age and is not shown here. The heat map gives each information source's share of |grouped SHAP| per age group: the fellow eye's share is highest in groups 2–3, and age dominates more in the youngest and oldest groups, where referral is most and least common.


[FIGURE: figures/03_age/shap_age.jpg]

**How to read it.** x = age, y = SHAP of the age column, each dot one eye coloured by referral; the line is a rolling median. Above 0, age raises the referral score; below 0 it lowers it. The age where the line crosses 0 is where age stops pushing toward referral.

[FIGURE: figures/04_shap/shap_by_stage_age_group.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.


## 22. Frozen model and scoring new scans


`python -I kcref/model.py freeze` refits both arms on all 944 cohort scans plus all extra exams, using the same recipe and inner CV (seed 2026). The output is `kcref/frozen/final.pkl`, which is not shared because it is fitted on patient data. `model.predict(fz, D, idx)` scores new rows. Ranks cannot be formed within a test fold for a single new scan. Instead, each member's score is mapped to its percentile among the frozen member's scores on the 944 cohort scans, and the three percentiles are averaged. The ordering matches the evaluated blend.


## 23. Reproducibility


| step | kcref/ | output (kcref/data/, not shared) |
|---|---|---|
| cohort and label | prepare_data.py | cohort.parquet |
| same-day exams (fellow lookup) | prepare_raw_all.py | raw_all_exams.parquet |
| extra training exams | prepare_extra.py | extra_exams.parquet |
| treatment dates (H) | prepare_treatment.py | eye_tx.parquet |
| map decoding | decode_all.py, decode_hr.py (decoder: decode_maps.py) | decoded_hr.npy (N × 4 × 145 × 145) |
| block R | radiomics.py | emb_R.npy (N × 96) |
| blocks N, H, R; training rows | features.py | — |
| model, CV, freeze | model.py; evaluate.py | results/experiments.csv, results/oof/, frozen/final.pkl |
| ladder, OOF SHAP (E29) | model.py cv --blocks; explain.py shap | results/oof/E29_*, results/shap/ (not shared) |
| age groups, operating characteristics (E30) | publication_v2/age_ops.py | publication_v2/figures, tables |
| staging; this report; figures | staging.py; publication_v2/build_report.py, plots.py, style.py, diagrams.py | publication_v2/ |

 python -I kcref/model.py cv noH python -I kcref/model.py cv H python -I kcref/model.py freeze python -I publication_v2/build_report.py

The reported numbers are the logged runs `E31_noeng_noH` and `E31_noeng_H` (`model.py cv {arm} --drop noeng`, identical to the default). The comparison `E28_{arm}_blend` is `--drop none`. All runs were repeated on 2026-11-16 from rebuilt data after a loss of the working copy and reproduced the earlier E31 AUCs to 3 decimals. OOF scores and logs are in the repository (`kcref/results/oof/`).


## 24. Notes for writing



- **Model selection.** The final model was selected among 11 pre-declared learner and input configurations (E28), then simplified by the pre-declared E31 ablation (4 more configurations), on the same cross-validated data it is reported on, without a held-out set. Report the number of configurations tried. State that the simplification traded 0.004 AUC for interpretability by a rule fixed before the result.
- **Rank pooling.** Blend scores are within-fold ranks. The pooled AUC across folds is therefore slightly less directly comparable than per-repeat AUCs and paired deltas, which are the fair comparisons.
- **H and the label share a source.** H and the label come from the same treatment sheet. Leakage is prevented by the strict "before the visit date" rule (§8). State this explicitly.
- **Missing maps in training.** Extra exams have no maps: about 54% of the R values in the training rows are imputed and flagged by `own_image = 0`. All scored (cohort) scans have their own map.
- **Stage 4 of approach A** holds only 5 scans, all negative, because of the Km F ≤ 55 inclusion filter. This is by design and is not a model failure.
- **Explainability.** SHAP shows what the model uses, not what causes referral. Credit between own, fellow and own − fellow encodings is not identifiable; use the ladder (§15) for "the fellow eye adds X".



## Appendix A: development record — everything that was tried


The project went through experiments E00–E29 under a protocol declared in `kcref/PROTOCOL.md`. Every run is logged in `kcref/results/experiments.csv`, which holds 178 rows and 154 distinct run names (some rows are accidental re-runs or repeated scripts, kept under the never-delete rule). The lockbox was scored once (2026-11-06) and dropped by user decision on 2026-11-12. The earlier submitted 0.708 result is superseded because XGBoost early stopping used the test fold, CV was split by eye rather than by patient, 53 of 220 positive scans were taken after the eye was already cross-linked, and units were scans but were called eyes.


Unless stated, AUC is the pooled out-of-fold AUC with a patient-cluster bootstrap 95% CI; "first" is the first-visit AUC. "Dev" means the 713-scan development set; "all" means all 944 scans. "Age" is the age-only logistic regression.


| Exp. | Question | What was tried | Key result | Outcome / decision |
|---|---|---|---|---|
| E00 | Can the handoff baselines be reproduced? | Age-only LR, clinical LR/XGBoost, image-only and multimodal baselines under patient-grouped CV. | Age 0.656 [0.584–0.724], first 0.680 (dev). Clinical LR 0.624, clinical XGBoost 0.609, image-only 0.468. | Reference. Age-only is the bar for all later runs. |
| E01 | Does better tabular modelling beat age? | Age spline LR; 13 KC indices + age LR; age-monotone LightGBM. | 0.628; 0.622 [0.552–0.691]; 0.595 [0.525–0.662] (dev). | Dropped. None beats a linear age term. |
| E02 | Does the same-visit fellow eye help? | Fellow-eye indices in LR, with and without a has_fellow flag. | 0.701 [0.632–0.775], first 0.739; no flag 0.704 [0.638–0.773] (dev, 275 scans with fellow). | First positive signal. Borderline; paired ΔAUC vs age CI includes 0. Pursued. |
| E03 | Do prior scans (history) help? | About 40 history features LR; small model (age, yearly ΔKMax, Δpachymetry, Δt) on 324 scans, 27 positives. | 0.495 [0.374–0.614]; small model 0.578 [0.464–0.716]; age on subset 0.604. | Dropped. Earlier ~0.75 on serial exams not reproduced. |
| E04 | Do frozen DINOv2 map features help? | DINOv2-small on four maps, in-fold PCA(10), LR with age. | 0.656 [0.585–0.723]; Δ vs age −0.001 (dev). | Dropped. Nothing beyond age. |
| E05 | Do extra raw-export indices help? | TKC grade, pupil and pachymetry positions, RSagMin, axis sin/cos, LR. | 0.603 [0.535–0.669]; TKC alone 0.516 (dev). | Dropped. Below age. |
| E06 | Do pre-declared combinations pass? | E06a fellow + DINOv2 LR; E06b fellow + age, monotone LightGBM. | E06a 0.712 [0.638–0.779]; E06b 0.723 [0.661–0.785] (dev). E06b Δ lower bound sign flips across bootstrap seeds. | Passes AUC criterion, not the paired criterion reliably. Carried to the lockbox. |
| E07 | What are the all-data baselines? | Age-only and E06b on all 944 scans. Nested-selection run stopped by the user, not logged. | Age 0.661 [0.598–0.723], first 0.680; E06b 0.697, first 0.727 (all). | Reference for all-data runs. Dev-set 0.72 shrinks on all data. |
| E08 | Do images alone carry signal? | DINOv2 on four maps, no age, no numerics, PCA 5 and 20. | 0.563 [0.500–0.623]; 0.559 [0.505–0.614] (all). | Dropped. Weak signal. |
| E09 | Does image + numeric fusion help? | DINOv2 PCA(5) + 55 numerics: concatenation LR, LightGBM, late fusion. | 0.662 [0.607–0.716]; 0.664 [0.602–0.724]; 0.635 [0.577–0.696] vs age 0.661 (all). | Dropped. Images add nothing over numerics and age. |
| LOCKBOX | Does the dev result hold on untouched scans? | One-shot score of E02, E06b, E06a fitted on 713 dev scans; 231 lockbox scans, 42 positive. | E02 0.693 [0.591–0.785]; E06b 0.686 [0.589–0.785]; E06a 0.641; age 0.673. | No candidate reached 0.70 or beat age significantly. Lockbox spent (2026-11-06); dropped 2026-11-12. |
| E10 | Do spatial image features help? | DINOv2 4×4 patch grid, colour grid, numerics; E10c adds fellow-eye image difference. | E10a 0.663; E10b 0.664; E10c 0.697 [0.644–0.746], first 0.710 (all). | Maps alone add nothing; the fellow-eye map difference is the first image signal. E10c kept. |
| E11 | Do prior-exam slopes help (full raw record)? | Theil–Sen slopes of KMax, K2F, K2B, pachymetry; LR and LightGBM; subset of 481 scans, 52 positives. | LR 0.599; LightGBM 0.626 [Δ +0.023, CI −0.071 to +0.107]; age on subset 0.604 [0.517–0.690]. | Dropped. Underpowered, no gain over age. |
| E12 / E13 | Do ensembles of fellow-eye models pass both criteria? | E12b rank-average of E02 + E06b, Platt-calibrated; E13 adds E10c. All 944 scans. | E12b 0.701 [0.642–0.759]; E13 0.719 [0.667–0.768], first 0.743, Δ vs age +0.058 [+0.009, +0.109]. | First run meeting both dev criteria, but post-hoc. Gain only in scans with a same-day fellow (0.785 vs 0.620). |
| E14 | Does a bilateral-only specialist with mirrored map differences win? | Trained on 360 scans with same-day fellow; numerics, + DINOv2 and mirrored diffs, mean of both. | 0.724 [0.644–0.803]; 0.737; 0.747 [0.669–0.824] (bilateral subset). | Dropped. Loses to E13 trained on all scans (0.785 on same scans). |
| E15 | Do mirrored differences help the all-data model? | E15a LR with own DINOv2 + mirrored diffs; rank-averages with E12b and E10c. | E15a 0.685 [0.626–0.740]; E15b 0.705; E15c 0.712 vs E13 0.719 (all). | Dropped. Mirroring does not help; E13 stays. |
| E16 | What is the honest score under fully nested selection? | Inner 4-fold CV picks from pre-declared pools: A single eye, B plus fellow-eye models. | A 0.644 [0.585–0.700]; B 0.695 [0.640–0.750], first 0.723, within-fold 0.707 (all). | Single-eye information does not beat age. Post-hoc E13 is about 0.01–0.02 optimistic. |
| E17 | Is there more single-eye signal in the composites? | Panel OCR and physically decoded map indices (19 new features) with 55 numerics; LR, LightGBM, nested. | E17a 0.612 [0.553–0.673]; E17b 0.630 [0.571–0.691]; E17d 0.644 (all). | Dropped. Single-visit, single-eye information exhausted. |
| E18 | Do more labelled exams help a single-eye model? | 1,487 extra pre-CXL exams (299 positive) added to training; LR, LightGBM, nested. | E18a 0.652 [0.595–0.709]; E18c 0.650; E18e nested 0.635 [0.576–0.692] (all). | Dropped as a single-eye route. At or below age. |
| E19 | Does a self-supervised map encoder help? | Masked autoencoder per outer fold, 64-d embedding with age or numerics, LR. | E19a 0.614 [0.549–0.671]; E19b 0.628 [0.569–0.681]; nested 0.644 (all). | Dropped. Adding it to age is significantly worse. |
| E20 / E21 | Does a clean bilateral single-visit model beat age? | Fellows recovered from raw export, full features, augmentation. E20 uses fellow treatment status; E21 label-free fellows. | E20n nested 0.761 [0.710–0.812], Δ +0.101 [+0.042, +0.160]; E21n 0.725 [0.668–0.778], Δ +0.064 [+0.003, +0.130] (all). | Kept. Project continues on bilateral single visit only; fellow treatment status as of the visit allowed (2026-11-10). |
| E22 | How far does a bilateral programme with new encoders and block H go? | 21 candidates (numerics, LeJEPA, Zernike, DINOv2 encoders; fellow-treatment block H) with nested selection; negative control. | E22n 0.780 [0.727–0.829], first 0.784; noH 0.731 [0.676–0.784]; negative control 0.633. | Kept. Images add little over numerics; negative control shows the gain is the patient's own fellow eye. |
| E23 | Does stacking with first-visit weighting help? | Non-negative stack of the 21 candidates plus fine-tuned encoder L; first-visit scans weighted 2. | H 0.795 [0.745–0.840], first 0.793; noH 0.752 [0.701–0.800], first 0.769 (all). | Small pooled gain (about +0.01 to +0.02); first-visit gain not significant; fine-tuning adds nothing. |
| E24 | Do extra exams in every candidate help? | E23 stack with extra exams in all members. | H 0.794 [0.742–0.841], first 0.796; noH 0.751 [0.696–0.800], first 0.771. | Equal to E23 within ±0.002. E24n_H frozen (2026-11-11), later superseded by E28. |
| E25 | Do handcrafted map measurements (R), probes or multi-encoder blocks help? | bi_R, bi_probe, bi_multi LightGBM standalone, and stack E25n. | noH bi_R_lgbm 0.757, first 0.780; bi_probe_lgbm 0.761; stack E25n_noH 0.751, first 0.772; E25n_H 0.796, first 0.798. | Match E24 on their own, add almost nothing on top. No re-freeze. R block kept as an input. |
| E26 | What do images carry alone? | LR on each image block, no numerics, age or H. | DINOv2 (D) 0.617 [0.557–0.676]; R 0.581; other encoders 0.465–0.572. | Only D clearly above chance; image signal mostly overlaps with numerics. |
| E27 | Do position-aware SSL encoders beat R? | G0 (coordinates, no random crop) and G (plus R-prediction head), LightGBM. | noH 0.755 and 0.754; H 0.797 for both; noH first 0.774 and 0.771. | Dropped. Equal to R. Stacks stopped by the user; no stack result. |
| E28 | Which learner or input variant is best for the final model? | 11 noH variants of bi_R; fixed rank blend of XGBoost, 5-seed LightGBM bag and elastic-net LR. | Blend first visit: noH 0.790 [0.744–0.835] (all 0.768); H 0.813 [0.770–0.854]. Δ vs bi_R_lgbm +0.010 [−0.002, +0.023] (noH). | Blend adopted as the final model in both arms (frozen 2026-11-13). noH primary, H auxiliary. No single learner beat LightGBM. |
| E29 | Where does the gain come from? (ladder, SHAP, matched pairs) | L1 own-eye, L2b + own-eye maps, L2 + fellow eye, final; SHAP; 76 matched pairs. | First visit noH: L1 0.679, L2b 0.689, L2 0.773, final 0.790. L1→L2 +0.094 [+0.047, +0.144]. | Fellow eye carries the gain; own-eye maps add nothing measurable. Matched pairs: noH 76.3% vs L1 52.6%, p = 0.00091. |



### What did not help


- Better single-eye tabular models: engineered indices, spline age and monotone trees reached 0.595–0.628 against age 0.656 (E01).
- Image features of any kind on a single eye: ResNet-18, DINOv2 (E04 0.656), spatial and colour grids (E10a 0.663), decoded map indices (E17 0.612–0.630) and a self-supervised autoencoder (E19 0.614–0.628) were at or below age.
- Prior-scan history: 0.495–0.578 in E03 and 0.589–0.626 in E11, with only 27 and 52 positives, so underpowered rather than proven null.
- More single-eye training data: 1,487 extra exams raised training positives from 167 to at most 466, yet E18 stayed at 0.613–0.652.
- Fancier encoders and learners at the end: fine-tuned encoder L got stack weight about 0.04–0.05 (E23); position-aware SSL encoders matched R (E27); no E28 single learner beat LightGBM.
- Mirrored map differences, tried twice (E14, E15), did not carry over to the all-data model (E15a 0.685 vs E10c 0.697).


### What carried the gain


- The fellow eye at the same visit: E20n nested 0.761 vs age 0.661 (Δ +0.101 [+0.042, +0.160]); single-eye pool stayed at 0.644 (E16a). In E29, L1→L2 is +0.094 [+0.047, +0.144] first visit in noH.
- The signal is the patient's own fellow eye: a random patient's fellow eye gave 0.633 (E22 negative control); fellow-derived numerics are the largest information source in the noH final model, about 37% of the summed mean |SHAP| over sources (E29).
- Fellow-eye treatment history (block H) adds +0.049 [+0.020, +0.076] pooled in E22; the label-free noH arm reached 0.731 (E22n_noH) and remains the primary result.
- Nested selection kept the estimates honest (post-hoc E13 was about 0.01–0.02 optimistic, E16); with the full bilateral feature set, nested and stacked AUC rose to 0.761–0.795 (E20n, E22n, E23n_H). The E28 rank blend added about +0.010 first visit over its LightGBM member (not significant).
- Training on all scans rather than a bilateral-only specialist: E13 scored 0.785 on the bilateral scans against 0.747 for the specialist (E14c).
- Hand-crafted map measurements (R) matched every learned image block (E25 noH 0.757, first 0.780), and on top of the fellow eye add a small, borderline increment (first visit +0.017, CI lower bound +0.001; E29).


## Appendix B: R feature dictionary (96 per eye)


| feature | map | definition |
|---|---|---|
| T_r01_S | thickness (µm) | mean of the map on ring 0–1 mm, quadrant superior |
| T_r01_I | thickness (µm) | mean of the map on ring 0–1 mm, quadrant inferior |
| T_r01_N | thickness (µm) | mean of the map on ring 0–1 mm, quadrant nasal |
| T_r01_T | thickness (µm) | mean of the map on ring 0–1 mm, quadrant temporal |
| T_r12_S | thickness (µm) | mean of the map on ring 1–2 mm, quadrant superior |
| T_r12_I | thickness (µm) | mean of the map on ring 1–2 mm, quadrant inferior |
| T_r12_N | thickness (µm) | mean of the map on ring 1–2 mm, quadrant nasal |
| T_r12_T | thickness (µm) | mean of the map on ring 1–2 mm, quadrant temporal |
| T_r23_S | thickness (µm) | mean of the map on ring 2–3 mm, quadrant superior |
| T_r23_I | thickness (µm) | mean of the map on ring 2–3 mm, quadrant inferior |
| T_r23_N | thickness (µm) | mean of the map on ring 2–3 mm, quadrant nasal |
| T_r23_T | thickness (µm) | mean of the map on ring 2–3 mm, quadrant temporal |
| T_r34_S | thickness (µm) | mean of the map on ring 3–4 mm, quadrant superior |
| T_r34_I | thickness (µm) | mean of the map on ring 3–4 mm, quadrant inferior |
| T_r34_N | thickness (µm) | mean of the map on ring 3–4 mm, quadrant nasal |
| T_r34_T | thickness (µm) | mean of the map on ring 3–4 mm, quadrant temporal |
| K_r01_S | sagittal front curvature (D) | mean of the map on ring 0–1 mm, quadrant superior |
| K_r01_I | sagittal front curvature (D) | mean of the map on ring 0–1 mm, quadrant inferior |
| K_r01_N | sagittal front curvature (D) | mean of the map on ring 0–1 mm, quadrant nasal |
| K_r01_T | sagittal front curvature (D) | mean of the map on ring 0–1 mm, quadrant temporal |
| K_r12_S | sagittal front curvature (D) | mean of the map on ring 1–2 mm, quadrant superior |
| K_r12_I | sagittal front curvature (D) | mean of the map on ring 1–2 mm, quadrant inferior |
| K_r12_N | sagittal front curvature (D) | mean of the map on ring 1–2 mm, quadrant nasal |
| K_r12_T | sagittal front curvature (D) | mean of the map on ring 1–2 mm, quadrant temporal |
| K_r23_S | sagittal front curvature (D) | mean of the map on ring 2–3 mm, quadrant superior |
| K_r23_I | sagittal front curvature (D) | mean of the map on ring 2–3 mm, quadrant inferior |
| K_r23_N | sagittal front curvature (D) | mean of the map on ring 2–3 mm, quadrant nasal |
| K_r23_T | sagittal front curvature (D) | mean of the map on ring 2–3 mm, quadrant temporal |
| K_r34_S | sagittal front curvature (D) | mean of the map on ring 3–4 mm, quadrant superior |
| K_r34_I | sagittal front curvature (D) | mean of the map on ring 3–4 mm, quadrant inferior |
| K_r34_N | sagittal front curvature (D) | mean of the map on ring 3–4 mm, quadrant nasal |
| K_r34_T | sagittal front curvature (D) | mean of the map on ring 3–4 mm, quadrant temporal |
| EF_r01_S | front elevation vs BFS (µm) | mean of the map on ring 0–1 mm, quadrant superior |
| EF_r01_I | front elevation vs BFS (µm) | mean of the map on ring 0–1 mm, quadrant inferior |
| EF_r01_N | front elevation vs BFS (µm) | mean of the map on ring 0–1 mm, quadrant nasal |
| EF_r01_T | front elevation vs BFS (µm) | mean of the map on ring 0–1 mm, quadrant temporal |
| EF_r12_S | front elevation vs BFS (µm) | mean of the map on ring 1–2 mm, quadrant superior |
| EF_r12_I | front elevation vs BFS (µm) | mean of the map on ring 1–2 mm, quadrant inferior |
| EF_r12_N | front elevation vs BFS (µm) | mean of the map on ring 1–2 mm, quadrant nasal |
| EF_r12_T | front elevation vs BFS (µm) | mean of the map on ring 1–2 mm, quadrant temporal |
| EF_r23_S | front elevation vs BFS (µm) | mean of the map on ring 2–3 mm, quadrant superior |
| EF_r23_I | front elevation vs BFS (µm) | mean of the map on ring 2–3 mm, quadrant inferior |
| EF_r23_N | front elevation vs BFS (µm) | mean of the map on ring 2–3 mm, quadrant nasal |
| EF_r23_T | front elevation vs BFS (µm) | mean of the map on ring 2–3 mm, quadrant temporal |
| EF_r34_S | front elevation vs BFS (µm) | mean of the map on ring 3–4 mm, quadrant superior |
| EF_r34_I | front elevation vs BFS (µm) | mean of the map on ring 3–4 mm, quadrant inferior |
| EF_r34_N | front elevation vs BFS (µm) | mean of the map on ring 3–4 mm, quadrant nasal |
| EF_r34_T | front elevation vs BFS (µm) | mean of the map on ring 3–4 mm, quadrant temporal |
| EB_r01_S | back elevation vs BFS (µm) | mean of the map on ring 0–1 mm, quadrant superior |
| EB_r01_I | back elevation vs BFS (µm) | mean of the map on ring 0–1 mm, quadrant inferior |
| EB_r01_N | back elevation vs BFS (µm) | mean of the map on ring 0–1 mm, quadrant nasal |
| EB_r01_T | back elevation vs BFS (µm) | mean of the map on ring 0–1 mm, quadrant temporal |
| EB_r12_S | back elevation vs BFS (µm) | mean of the map on ring 1–2 mm, quadrant superior |
| EB_r12_I | back elevation vs BFS (µm) | mean of the map on ring 1–2 mm, quadrant inferior |
| EB_r12_N | back elevation vs BFS (µm) | mean of the map on ring 1–2 mm, quadrant nasal |
| EB_r12_T | back elevation vs BFS (µm) | mean of the map on ring 1–2 mm, quadrant temporal |
| EB_r23_S | back elevation vs BFS (µm) | mean of the map on ring 2–3 mm, quadrant superior |
| EB_r23_I | back elevation vs BFS (µm) | mean of the map on ring 2–3 mm, quadrant inferior |
| EB_r23_N | back elevation vs BFS (µm) | mean of the map on ring 2–3 mm, quadrant nasal |
| EB_r23_T | back elevation vs BFS (µm) | mean of the map on ring 2–3 mm, quadrant temporal |
| EB_r34_S | back elevation vs BFS (µm) | mean of the map on ring 3–4 mm, quadrant superior |
| EB_r34_I | back elevation vs BFS (µm) | mean of the map on ring 3–4 mm, quadrant inferior |
| EB_r34_N | back elevation vs BFS (µm) | mean of the map on ring 3–4 mm, quadrant nasal |
| EB_r34_T | back elevation vs BFS (µm) | mean of the map on ring 3–4 mm, quadrant temporal |
| T_ext_val | thickness (µm) | thinnest point value |
| T_ext_x | thickness (µm) | thinnest point x (mm, nasal +) |
| T_ext_y | thickness (µm) | thinnest point y (mm, superior +) |
| T_ext_r | thickness (µm) | thinnest point distance from map centre (mm) |
| K_ext_val | sagittal front curvature (D) | maximum value |
| K_ext_x | sagittal front curvature (D) | maximum x (mm, nasal +) |
| K_ext_y | sagittal front curvature (D) | maximum y (mm, superior +) |
| K_ext_r | sagittal front curvature (D) | maximum distance from map centre (mm) |
| EF_ext_val | front elevation vs BFS (µm) | maximum value |
| EF_ext_x | front elevation vs BFS (µm) | maximum x (mm, nasal +) |
| EF_ext_y | front elevation vs BFS (µm) | maximum y (mm, superior +) |
| EF_ext_r | front elevation vs BFS (µm) | maximum distance from map centre (mm) |
| EB_ext_val | back elevation vs BFS (µm) | maximum value |
| EB_ext_x | back elevation vs BFS (µm) | maximum x (mm, nasal +) |
| EB_ext_y | back elevation vs BFS (µm) | maximum y (mm, superior +) |
| EB_ext_r | back elevation vs BFS (µm) | maximum distance from map centre (mm) |
| T_IminusS | thickness (µm) | inferior − superior mean, 2–4 mm annulus |
| T_NminusT | thickness (µm) | nasal − temporal mean, 2–4 mm annulus |
| K_IminusS | sagittal front curvature (D) | inferior − superior mean, 2–4 mm annulus |
| K_NminusT | sagittal front curvature (D) | nasal − temporal mean, 2–4 mm annulus |
| EF_IminusS | front elevation vs BFS (µm) | inferior − superior mean, 2–4 mm annulus |
| EF_NminusT | front elevation vs BFS (µm) | nasal − temporal mean, 2–4 mm annulus |
| EB_IminusS | back elevation vs BFS (µm) | inferior − superior mean, 2–4 mm annulus |
| EB_NminusT | back elevation vs BFS (µm) | nasal − temporal mean, 2–4 mm annulus |
| T_sd3 | thickness (µm) | standard deviation within 3 mm |
| K_sd3 | sagittal front curvature (D) | standard deviation within 3 mm |
| EF_sd3 | front elevation vs BFS (µm) | standard deviation within 3 mm |
| EB_sd3 | back elevation vs BFS (µm) | standard deviation within 3 mm |
| T_prog1 | thickness (µm) | mean thickness on a 1 mm ring (±0.25 mm) around the thinnest point minus the thinnest value |
| T_prog2 | thickness (µm) | mean thickness on a 2 mm ring (±0.25 mm) around the thinnest point minus the thinnest value |
| T_prog3 | thickness (µm) | mean thickness on a 3 mm ring (±0.25 mm) around the thinnest point minus the thinnest value |
| T_ratio31 | thickness (µm) | ratio (3 mm − thinnest) / (1 mm − thinnest) |



## Appendix C: clinical reading atlas — where on the cornea to look


**How to read this appendix.** The figures answer two clinical questions about the final model: where on the cornea its decision is made, and which direction of each corneal measurement raises the referral score. All figures pool first-visit eyes (no individual eye is shown). Importance = mean |SHAP| of the region, summed over the own eye, the fellow eye and the own − fellow difference. Superior is up and nasal is right in every dartboard (left eyes mirrored). **Short version (noH):** look first at front elevation 1–2 mm nasal (mostly fellow eye, higher → referral); front elevation 2–3 mm nasal (mostly fellow eye, higher → referral); back elevation 2–3 mm temporal (mostly own eye, lower → referral). By map, the ten leading sectors are front elevation 56%, back elevation 39%, front curvature 5% of their combined importance.


### C.1 Where to look: the ten leading corneal sectors


[FIGURE: figures/06_reading_atlas/reading_map_noH.jpg]

**How to read it.** The 10 most-used corneal sectors over all four maps, numbered by rank (1 = most used). Colour = mean |SHAP| summed over own eye, fellow eye and own − fellow. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. The list gives, for each sector: the map, ring and quadrant; which side carries most of it (own, fellow or own − fellow); and the direction (higher or lower → referral, with ρ). ρ near ±1 means a consistent direction; ρ near 0 means non-monotone.


| rank | map | location | leading_side | direction | ρ | share own | share fellow | share own − fellow |
|---|---|---|---|---|---|---|---|---|
| 1 | Front elevation | 1–2 mm nasal | fellow eye | higher → referral | 0.75 | 0.05 | 0.93 | 0.02 |
| 2 | Front elevation | 2–3 mm nasal | fellow eye | higher → referral | 0.96 | 0.14 | 0.51 | 0.35 |
| 3 | Back elevation | 2–3 mm temporal | own eye | lower → referral | -0.31 | 0.92 | 0.05 | 0.03 |
| 4 | Back elevation | 3–4 mm superior | own eye | higher → referral | 0.48 | 0.89 | 0.01 | 0.10 |
| 5 | Front elevation | 0–1 mm superior | own − fellow | higher → referral | 0.95 | 0.05 | 0.23 | 0.72 |
| 6 | Back elevation | 2–3 mm nasal | own − fellow | lower → referral | -0.63 | 0.35 | 0.02 | 0.63 |
| 7 | Front elevation | 3–4 mm temporal | own − fellow | lower → referral | -0.74 | 0.08 | 0.03 | 0.89 |
| 8 | Back elevation | 3–4 mm temporal | own eye | higher → referral | 0.39 | 0.78 | 0.01 | 0.21 |
| 9 | Front elevation | 3–4 mm nasal | own eye | non-monotone | 0.20 | 0.43 | 0.13 | 0.43 |
| 10 | Front curvature | 2–3 mm superior | fellow eye | lower → referral | -0.72 | 0.12 | 0.69 | 0.18 |

**H arm: leading sectors**

[FIGURE: figures/06_reading_atlas/reading_map_H.jpg]

**How to read it.** The 10 most-used corneal sectors over all four maps, numbered by rank (1 = most used). Colour = mean |SHAP| summed over own eye, fellow eye and own − fellow. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. The list gives, for each sector: the map, ring and quadrant; which side carries most of it (own, fellow or own − fellow); and the direction (higher or lower → referral, with ρ). ρ near ±1 means a consistent direction; ρ near 0 means non-monotone.



### C.2 The twelve leading corneal measurements, one by one


Each panel plots the measurement (x, in the map unit) against its SHAP value (y; above 0 raises the referral score), for referred (navy) and not-referred (grey) first-visit eyes. The black line is the rolling median; the dashed line marks where it crosses 0, i.e. the value at which this measurement turns from lowering to raising the score. These reading points are descriptive: they are learned on this cohort, interact with the other features and are not validated clinical thresholds.


[FIGURE: figures/06_reading_atlas/r_gallery_noH.jpg]

**How to read it.** The 12 corneal map measurements with the highest mean |SHAP|, one panel each, in rank order. x = the measured value (µm, D or mm) for the side named under the axis: own eye, fellow eye or own − fellow. y = SHAP. Navy dots are referred eyes, grey not referred; the black line is a rolling median. The red dashed line and number mark where the trend crosses 0: there the measurement switches from lowering to raising the score. The locator shows the sector in navy, or "whole map" for a non-sector measurement. The crossing value describes the model; it is not a validated clinical cut-off.


| rank | feature | side | direction | SHAP trend crosses 0 at | median, referred | median, not referred | n_eyes |
|---|---|---|---|---|---|---|---|
| 1 | Front elevation (µm), inferior − superior, 2–4 mm | own − fellow | lower → referral | 1.062 | -0.585 | 0.009 | 362 |
| 2 | Front elevation (µm), 1–2 mm nasal | fellow eye | higher → referral | 2.084 | 2.468 | 0.010 | 362 |
| 3 | Back elevation (µm), nasal − temporal, 2–4 mm | own eye | higher → referral | -4.494 | -0.926 | -1.857 | 523 |
| 4 | Back elevation (µm), 2–3 mm temporal | own eye | lower → referral | -12.858 | 3.286 | 2.738 | 523 |
| 5 | Thickness (µm), thinnest point distance from centre (mm) | fellow eye | lower → referral | 0.937 | 0.893 | 0.963 | 362 |
| 6 | Back elevation (µm), 3–4 mm superior | own eye | higher → referral | -34.692 | -22.239 | -22.370 | 523 |
| 7 | Back elevation (µm), maximum x (mm, nasal +) | own − fellow | higher → referral | -0.208 | 0.000 | 0.000 | 362 |
| 8 | Front elevation (µm), 2–3 mm nasal | fellow eye | higher → referral | -2.072 | -0.887 | -2.009 | 362 |
| 9 | Thickness (µm), thinnest point distance from centre (mm) | own − fellow | non-monotone | -0.197 | -0.010 | -0.034 | 362 |
| 10 | Back elevation (µm), inferior − superior, 2–4 mm | own eye | lower → referral | 2.031 | 1.154 | 2.692 | 523 |
| 11 | Front elevation (µm), 3–4 mm temporal | own − fellow | lower → referral | 1.763 | -0.213 | 0.017 | 362 |
| 12 | Front elevation (µm), 0–1 mm superior | own − fellow | higher → referral | -0.103 | 0.876 | 0.000 | 362 |

**H arm: twelve leading measurements**

[FIGURE: figures/06_reading_atlas/r_gallery_H.jpg]

**How to read it.** The 12 corneal map measurements with the highest mean |SHAP|, one panel each, in rank order. x = the measured value (µm, D or mm) for the side named under the axis: own eye, fellow eye or own − fellow. y = SHAP. Navy dots are referred eyes, grey not referred; the black line is a rolling median. The red dashed line and number mark where the trend crosses 0: there the measurement switches from lowering to raising the score. The locator shows the sector in navy, or "whole map" for a non-sector measurement. The crossing value describes the model; it is not a validated clinical cut-off.



### C.3 Does the place to look change with the patient?


Colour is each sector's share of its group's total sector importance, so groups whose SHAP magnitudes differ (advanced stages carry much more) read on one scale; the group total is printed beside each row.


#### By referral status

[FIGURE: figures/06_reading_atlas/atlas_label_noH.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.


#### By stage A (Km F)

[FIGURE: figures/06_reading_atlas/atlas_stageA_noH.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.


#### By stage B (Rm B)

[FIGURE: figures/06_reading_atlas/atlas_stageB_noH.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.


#### By age group (§21)

[FIGURE: figures/06_reading_atlas/atlas_age_noH.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.


**H arm: atlas by referral status, stage A, stage B and age**

[FIGURE: figures/06_reading_atlas/atlas_label_H.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.

[FIGURE: figures/06_reading_atlas/atlas_stageA_H.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.

[FIGURE: figures/06_reading_atlas/atlas_stageB_H.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.

[FIGURE: figures/06_reading_atlas/atlas_age_H.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.



### C.4 What referred corneas look like: all four maps


Mean map of referred and not-referred first-visit eyes and their difference, with the top 3 own-eye sectors of each map outlined.


[FIGURE: figures/05_cornea/cornea_mean_maps_all.jpg]

**How to read it.** One row per map. The first two columns are the average map of referred and of not-referred eyes, on one shared colour scale. The third column is their difference (referred − not referred): red is higher in referred eyes, blue is lower, white is equal. Outlines are the top 3 own-eye sectors by SHAP importance (noH). Check whether the sectors the model uses lie where the two groups differ. The differences are small (a few µm, or tenths of a dioptre) because they are averages over many eyes.


### C.5 Individual eyes


A gallery of 12 individual eyes (correct referrals, correct non-referrals, false positives and false negatives) with their maps, the sectors that moved their score and their per-family contributions is built by `cases.py` into `publication_v2/local/report_cases.html`. It stays on the local machine (individual maps are not part of the repository; user decision 2026-11-13).


## Appendix D: explanations over all scans (all visits)


The main text explains the model on **first-visit eyes** (one scan per eye, 523 eyes), the pre-declared primary population. This appendix recomputes **every explanation figure over all 944 cohort scans** (all visits; 421 are follow-up scans of eyes already in the first-visit set). It uses the same out-of-fold SHAP values (each scan explained by the fit that did not train on its patient); only the rows averaged change. Eyes with many visits weigh more here, and follow-up scans of the same eye are correlated, so CIs on all scans are patient-cluster bootstrap. Spearman ρ between the per-column importances of the two scopes: noH 0.999, H 0.999. Robustness across fits (§19) and matched pairs (§20) are defined on first-visit eyes only and are not repeated.


### D.1 AUC by visit scope


| arm | scans | n | positive | patients | AUC [95% CI] |
|---|---|---|---|---|---|
| noH | first visit (one per eye) | 523 | 125 | 385 | 0.786 [0.741–0.830] |
| noH | follow-up visits only | 421 | 42 | 179 | 0.733 [0.644–0.826] |
| noH | all scans | 944 | 167 | 385 | 0.763 [0.709–0.813] |
| H | first visit (one per eye) | 523 | 125 | 385 | 0.808 [0.764–0.849] |
| H | follow-up visits only | 421 | 42 | 179 | 0.790 [0.709–0.868] |
| H | all scans | 944 | 167 | 385 | 0.808 [0.760–0.852] |



### D.2 Feature ranks: all scans vs first visit


Union of the top 15 features of each scope, ordered by the all-scans rank.


| arm | feature | rank, all scans | rank, first visit | mean \|SHAP\|, all scans | mean \|SHAP\|, first visit |
|---|---|---|---|---|---|
| noH | Age (years) | 1 | 1 | 0.5393 | 0.5528 |
| noH | IVA (index of vertical asymmetry), fellow | 2 | 2 | 0.1804 | 0.1796 |
| noH | KI (keratoconus index), fellow | 3 | 3 | 0.0671 | 0.0653 |
| noH | Pachymetric progression at 4 mm, fellow | 4 | 4 | 0.0664 | 0.0630 |
| noH | Front elevation (µm), inferior − superior, 2–4 mm, own − fellow | 5 | 5 | 0.0580 | 0.0608 |
| noH | IHD (index of height decentration), fellow | 6 | 6 | 0.0386 | 0.0387 |
| noH | Worse than fellow: IVA (index of vertical asymmetry) | 7 | 7 | 0.0366 | 0.0367 |
| noH | Front elevation (µm), 1–2 mm nasal, fellow | 8 | 8 | 0.0335 | 0.0354 |
| noH | Back elevation (µm), nasal − temporal, 2–4 mm, own | 9 | 9 | 0.0293 | 0.0284 |
| noH | Pupil-centre pachymetry (µm), fellow | 10 | 11 | 0.0287 | 0.0272 |
| noH | Corneal volume 3mm, fellow | 11 | 10 | 0.0272 | 0.0275 |
| noH | Back elevation (µm), 2–3 mm temporal, own | 12 | 12 | 0.0245 | 0.0251 |
| noH | Thickness (µm), thinnest point distance from centre (mm), fellow | 13 | 13 | 0.0236 | 0.0234 |
| noH | Corneal volume 3mm, own − fellow | 14 | 15 | 0.0235 | 0.0229 |
| noH | Back elevation (µm), 3–4 mm superior, own | 15 | 14 | 0.0234 | 0.0233 |
| H | Age (years) | 1 | 1 | 0.5099 | 0.5254 |
| H | Years since fellow-eye CXL | 2 | 2 | 0.2523 | 0.1930 |
| H | IVA (index of vertical asymmetry), fellow | 3 | 3 | 0.1606 | 0.1592 |
| H | Fellow eye cross-linked before visit | 4 | 4 | 0.0853 | 0.0695 |
| H | Front elevation (µm), inferior − superior, 2–4 mm, own − fellow | 5 | 5 | 0.0631 | 0.0659 |
| H | Pachymetric progression at 4 mm, fellow | 6 | 6 | 0.0629 | 0.0601 |
| H | KI (keratoconus index), fellow | 7 | 7 | 0.0518 | 0.0502 |
| H | IHD (index of height decentration), fellow | 8 | 8 | 0.0425 | 0.0421 |
| H | Pupil-centre pachymetry (µm), fellow | 9 | 9 | 0.0349 | 0.0332 |
| H | Fellow maps available | 10 | 10 | 0.0308 | 0.0316 |
| H | Thickness (µm), thinnest point distance from centre (mm), fellow | 11 | 11 | 0.0279 | 0.0279 |
| H | Back elevation (µm), nasal − temporal, 2–4 mm, own | 12 | 15 | 0.0275 | 0.0266 |
| H | Worse than fellow: IVA (index of vertical asymmetry) | 13 | 12 | 0.0275 | 0.0276 |
| H | Front elevation (µm), 1–2 mm nasal, fellow | 14 | 13 | 0.0259 | 0.0273 |
| H | Back elevation (µm), maximum x (mm, nasal +), own − fellow | 15 | 14 | 0.0251 | 0.0271 |



### D.3 Information sources

[FIGURE: figures/07_all_scans/shap_sources_allscans.jpg]

**How to read it.** Bar length = mean |SHAP| of a group of columns. A group's SHAP is summed per eye, made absolute, then averaged. It is how much that group moves the referral score on average, in either direction. Blue is noH, red is H. Panel a groups the columns by information source, panel b by encoded family. A longer bar means the model uses that group more. It shows neither the direction of the effect nor a cause.


### D.4 Top features and dependence (noH)

[FIGURE: figures/07_all_scans/shap_beeswarm_noH_allscans.jpg]

**How to read it.** One row per feature, ranked by mean |SHAP|; the top row is the most used. Each dot is one eye. Its horizontal position is how much this feature pushed that eye's score: right raises referral, left lowers it. Colour is the eye's value of the feature as a percentile (red high, blue low). Red on the right means higher values raise referral; red on the left means higher values lower it. A wide spread means a strong effect. The chip is the Belin ABCD category (A anterior curvature, B posterior surface, C thickness); grey means none. SHAP units are member-standardised: compare sizes within one figure, not as probabilities.

[FIGURE: figures/07_all_scans/shap_dependence_noH_allscans.jpg]

**How to read it.** One panel per leading feature. x = feature value, y = its SHAP (push on the score), each dot one eye coloured by stage A; black line = rolling median. Where the line crosses 0 the feature switches from lowering to raising the score. A steep step is a threshold-like effect; a flat stretch means no further effect. If all stage colours follow the same line, the effect does not depend on stage.


**H arm: top features and dependence, all scans**

[FIGURE: figures/07_all_scans/shap_beeswarm_H_allscans.jpg]

**How to read it.** One row per feature, ranked by mean |SHAP|; the top row is the most used. Each dot is one eye. Its horizontal position is how much this feature pushed that eye's score: right raises referral, left lowers it. Colour is the eye's value of the feature as a percentile (red high, blue low). Red on the right means higher values raise referral; red on the left means higher values lower it. A wide spread means a strong effect. The chip is the Belin ABCD category (A anterior curvature, B posterior surface, C thickness); grey means none. SHAP units are member-standardised: compare sizes within one figure, not as probabilities.

[FIGURE: figures/07_all_scans/shap_dependence_H_allscans.jpg]

**How to read it.** One panel per leading feature. x = feature value, y = its SHAP (push on the score), each dot one eye coloured by stage A; black line = rolling median. Where the line crosses 0 the feature switches from lowering to raising the score. A steep step is a threshold-like effect; a flat stretch means no further effect. If all stage colours follow the same line, the effect does not depend on stage.



### D.5 Where on the cornea

[FIGURE: figures/07_all_scans/cornea_importance_noH_allscans.jpg]

**How to read it.** Each dartboard is one map seen from the front. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. Colour = mean |SHAP| of the sector's value: darker means the model uses that sector more (direction not shown). Rows: own eye, fellow eye, own − fellow difference. A black outline marks the top 3 sectors of each panel. The heat strips below hold the non-sector measurements of each map (thinnest point, location of the maximum, asymmetries); their columns are own, fellow and own − fellow.

[FIGURE: figures/07_all_scans/cornea_signed_noH_allscans.jpg]

**How to read it.** Same layout as the importance dartboards, but colour shows direction: Spearman ρ between the sector's value and its SHAP. Red = a higher value raises the referral score; blue = a higher value lowers it; white = no consistent direction. The outline marks the 3 sectors with the largest |ρ| in each panel. Read it next to the importance figure: a strong colour on a sector the model hardly uses matters little.

[FIGURE: figures/07_all_scans/cornea_mean_maps_all_allscans.jpg]

**How to read it.** One row per map. The first two columns are the average map of referred and of not-referred eyes, on one shared colour scale. The third column is their difference (referred − not referred): red is higher in referred eyes, blue is lower, white is equal. Outlines are the top 3 own-eye sectors by SHAP importance (noH). Check whether the sectors the model uses lie where the two groups differ. The differences are small (a few µm, or tenths of a dioptre) because they are averages over many eyes.


**H arm: corneal importance, all scans**

[FIGURE: figures/07_all_scans/cornea_importance_H_allscans.jpg]

**How to read it.** Each dartboard is one map seen from the front. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. Colour = mean |SHAP| of the sector's value: darker means the model uses that sector more (direction not shown). Rows: own eye, fellow eye, own − fellow difference. A black outline marks the top 3 sectors of each panel. The heat strips below hold the non-sector measurements of each map (thinnest point, location of the maximum, asymmetries); their columns are own, fellow and own − fellow.

[FIGURE: figures/07_all_scans/cornea_signed_H_allscans.jpg]

**How to read it.** Same layout as the importance dartboards, but colour shows direction: Spearman ρ between the sector's value and its SHAP. Red = a higher value raises the referral score; blue = a higher value lowers it; white = no consistent direction. The outline marks the 3 sectors with the largest |ρ| in each panel. Read it next to the importance figure: a strong colour on a sector the model hardly uses matters little.



### D.6 Explanations by stage and age

[FIGURE: figures/07_all_scans/shap_by_stage_A_allscans.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.

[FIGURE: figures/07_all_scans/shap_by_stage_B_allscans.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.

[FIGURE: figures/07_all_scans/shap_by_stage_age_group_allscans.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.

[FIGURE: figures/07_all_scans/shap_age_allscans.jpg]

**How to read it.** x = age, y = SHAP of the age column, each dot one eye coloured by referral; the line is a rolling median. Above 0, age raises the referral score; below 0 it lowers it. The age where the line crosses 0 is where age stops pushing toward referral.


### D.7 Clinical reading atlas, all scans


Short version (noH, all scans): look first at front elevation 1–2 mm nasal (mostly fellow eye); front elevation 2–3 mm nasal (mostly fellow eye); back elevation 2–3 mm temporal (mostly own eye).


[FIGURE: figures/07_all_scans/reading_map_noH_allscans.jpg]

**How to read it.** The 10 most-used corneal sectors over all four maps, numbered by rank (1 = most used). Colour = mean |SHAP| summed over own eye, fellow eye and own − fellow. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. The list gives, for each sector: the map, ring and quadrant; which side carries most of it (own, fellow or own − fellow); and the direction (higher or lower → referral, with ρ). ρ near ±1 means a consistent direction; ρ near 0 means non-monotone.

[FIGURE: figures/07_all_scans/r_gallery_noH_allscans.jpg]

**How to read it.** The 12 corneal map measurements with the highest mean |SHAP|, one panel each, in rank order. x = the measured value (µm, D or mm) for the side named under the axis: own eye, fellow eye or own − fellow. y = SHAP. Navy dots are referred eyes, grey not referred; the black line is a rolling median. The red dashed line and number mark where the trend crosses 0: there the measurement switches from lowering to raising the score. The locator shows the sector in navy, or "whole map" for a non-sector measurement. The crossing value describes the model; it is not a validated clinical cut-off.


[FIGURE: figures/07_all_scans/atlas_label_noH_allscans.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.

[FIGURE: figures/07_all_scans/atlas_stageA_noH_allscans.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.

[FIGURE: figures/07_all_scans/atlas_stageB_noH_allscans.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.

[FIGURE: figures/07_all_scans/atlas_age_noH_allscans.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.


**H arm: reading atlas, all scans**

[FIGURE: figures/07_all_scans/reading_map_H_allscans.jpg]

**How to read it.** The 10 most-used corneal sectors over all four maps, numbered by rank (1 = most used). Colour = mean |SHAP| summed over own eye, fellow eye and own − fellow. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. The list gives, for each sector: the map, ring and quadrant; which side carries most of it (own, fellow or own − fellow); and the direction (higher or lower → referral, with ρ). ρ near ±1 means a consistent direction; ρ near 0 means non-monotone.

[FIGURE: figures/07_all_scans/r_gallery_H_allscans.jpg]

**How to read it.** The 12 corneal map measurements with the highest mean |SHAP|, one panel each, in rank order. x = the measured value (µm, D or mm) for the side named under the axis: own eye, fellow eye or own − fellow. y = SHAP. Navy dots are referred eyes, grey not referred; the black line is a rolling median. The red dashed line and number mark where the trend crosses 0: there the measurement switches from lowering to raising the score. The locator shows the sector in navy, or "whole map" for a non-sector measurement. The crossing value describes the model; it is not a validated clinical cut-off.

[FIGURE: figures/07_all_scans/atlas_label_H_allscans.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.

[FIGURE: figures/07_all_scans/atlas_stageA_H_allscans.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.

[FIGURE: figures/07_all_scans/atlas_stageB_H_allscans.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.

[FIGURE: figures/07_all_scans/atlas_age_H_allscans.jpg]

**How to read it.** Rows are subgroups (referral status, stage or age group); columns are the four maps. Colour = each sector's share (%) of that group's total sector importance. Each row is therefore normalised, so groups compare on one scale even when one group's SHAP is larger overall (the total is printed at the left). Outlines mark the top 3 sectors per panel. Look for outlines that move between rows: that is where the model's attention shifts with stage or age. Groups with fewer than 10 eyes are not drawn.
