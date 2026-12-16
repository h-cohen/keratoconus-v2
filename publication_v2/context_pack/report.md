<!-- Context pack generated from publication_v2/report.html by context_pack.py. Figures are referenced as [FIGURE: figures/<topic>/<name>.jpg]; the JPEGs are in context_pack/figures/<topic>/, and the executive-summary figures are also copied to figures/00_executive_summary/. -->

# Predicting referral for corneal cross-linking from a single Pentacam visit


Methods and results note for the algorithmic part of the paper. Generated 2026-12-16 by `publication_v2/build_report.py` from the logged results. Every number below is recomputed on each build. Aggregate data only.


**Headline.** The model sees one Pentacam visit: both eyes' numeric parameters, both eyes' four maps, and age. It predicts whether a keratoconic eye will be referred for corneal cross-linking (CXL). First-visit AUC: **0.778**.


**Model names used throughout.** **Numeric** = the Pentacam's numeric parameters (keratometry, pachymetry, indices) plus age. **Map features** = 96 measurements per eye computed from the four Pentacam maps (§7). **Age only**; **One eye: numeric + map features** (the scanned eye alone); **Both eyes: numeric**; **Both eyes: numeric + map features (final)** = the model of this paper. A variant that also uses the fellow eye's treatment history is in Appendix E only.


## Executive summary


**In one paragraph.** From a single Pentacam visit (both eyes' numeric parameters and four maps, and age) the model predicts whether a keratoconic eye will be referred for corneal cross-linking. In 962 scans of 535 eyes (395 patients, 177 referred scans), cross-validated by patient, it reaches a first-visit ROC-AUC of **0.778**, against 0.675 for age alone and 0.665 for one eye's numeric and map features. The gain comes from the **fellow eye**. Within an age group the model still separates referred eyes (age-adjusted AUC 0.709). SHAP explanations point to the elevation maps, read through new **map features**: 96 fixed measurements per eye computed from the four maps (§7).


**Key findings** (first visit, 535 eyes, single-visit model)

1. **Discrimination.** AUC 0.778 [0.732–0.821], against 0.675 for age alone (ΔAUC +0.102, P 0.0006) and 0.665 for one eye's numeric + map features (P 0.0002).
2. **The fellow eye carries the gain.** Adding the fellow eye to a one-eye model (numeric + map features): ΔAUC +0.113 [+0.064, +0.164]. Adding map features to both eyes' numeric data: +0.013 [-0.004, +0.029].
3. **Across disease stages.** AUC 0.77 in stage A1 (Km F < 48 D, 393 eyes), 0.83 in A2 and 0.86 in A3: the model works in early disease, where referral is hardest.
4. **More than age.** Comparing only eyes of the same age group, the final model keeps an AUC of 0.709; a one-eye model falls to 0.519.
5. **Matched pairs.** In 79 pairs matched on stage, Km F and age, the final model orders 75.9% correctly, against 54.4% for the one-eye model (sign test P 0.0023).
6. **Where it looks.** Elevation maps dominate: front elevation nasal in the fellow eye and back elevation of the scanned eye (ES.7).
7. **Operating point.** At sensitivity 0.90, specificity 0.510 [0.457–0.561]; the model flags 316/535 first-visit eyes.



### ES.1 Data: from exports to the analysis cohort


Every scan passes the same inclusion filters; extra exams (no maps) are used for training only, never scored.


[FIGURE: figures/01_data_and_model/diagram_filtering.jpg]

**How to read it.** Read each panel from top to bottom. Every step shows how many rows remain and how many a rule removed, with the reason. Panel a is the study cohort: these scans are scored and evaluated. Panel b is the extra exams: they have no label at the visit, so they are used for training only and never scored.


### ES.2 The model


Both eyes of one visit → numeric parameters (171 columns) + 96 map features per eye (288 columns: scanned, fellow, scanned − fellow) → three learners (XGBoost, LightGBM bag, elastic-net logistic regression) tuned inside each training fold → equal-weight rank blend. Evaluation: 5-fold patient-grouped CV × 5 repeats, patient-cluster bootstrap CIs.


[FIGURE: figures/01_data_and_model/diagram_dataflow.jpg]

**How to read it.** Read from left to right. One visit gives both eyes' numerics, the four maps and age. Encoding turns these into column blocks (the sizes are in the boxes). The design matrix is preprocessed inside the training fold only. Three learners are tuned inside that fold, and their test-fold scores are rank-blended into one referral score. No step uses the test patients while fitting.


### ES.3 Final results


| model | AUC, first visit [95% CI] | AUC, all scans [95% CI] | per-repeat AUC, all scans (mean ± SD) |
|---|---|---|---|
| Both eyes: numeric + map features (final) | 0.778 [0.732–0.821] | 0.761 [0.710–0.810] | 0.755 ± 0.003 |
| One eye: numeric + map features | 0.665 [0.614–0.717] | 0.643 [0.587–0.700] | — |
| Both eyes: numeric | 0.764 [0.718–0.811] | 0.754 [0.702–0.806] | — |
| Age only | 0.675 [0.628–0.731] | 0.659 [0.607–0.717] | — |



[FIGURE: figures/02_performance/roc_final.jpg]

**How to read it.** Each curve plots sensitivity (y) against 1 − specificity (x) as the decision threshold sweeps over the score. Up and to the left is better; the diagonal is chance. The AUC in the legend is the probability that a random referred eye scores above a random not-referred eye. The band is the 95% patient-cluster bootstrap CI (solid curves only). The panel titles give the scope: first visit is the primary population.


**P values** (first visit; journal requirement). ΔAUC = final model minus the comparator. Primary P: patient-cluster bootstrap (10,000 resamples), which respects two eyes per patient; DeLong's test is given for reference.


| comparison | AUC or ΔAUC | 95% CI | P, cluster bootstrap | P, DeLong |
|---|---|---|---|---|
| Final minus Age only | +0.102 | +0.048 to +0.156 | 0.0006 | 7.3e-05 |
| Final minus One eye: numeric + map features | +0.113 | +0.066 to +0.161 | 0.0002 | 1.4e-06 |
| Final minus Both eyes: numeric only | +0.013 | -0.002 to +0.029 | 0.1 | 0.087 |



**By visit scope.** First visit is the primary population; follow-up visits are harder and fewer.


| model | scans | n | referred | patients | AUC [95% CI] |
|---|---|---|---|---|---|
| Final model | first visit (one per eye) | 535 | 131 | 395 | 0.778 [0.732–0.821] |
| Final model | follow-up visits only | 427 | 46 | 181 | 0.743 [0.657–0.830] |
| Final model | all scans | 962 | 177 | 395 | 0.761 [0.710–0.810] |



### ES.4 Where the gain comes from: the fellow eye


Same learners and folds, refitted on nested input sets. Adding the fellow eye to a one-eye model: +0.113 [+0.064, +0.164]. Adding map features to both eyes' numeric data: +0.013 [-0.004, +0.029].


[FIGURE: figures/02_performance/ladder.jpg]

**How to read it.** Each row is one model: one eye (numeric + map features), both eyes (numeric only), and the final model (both eyes, numeric + map features). Dot = first-visit AUC, bar = 95% CI; the dotted line is age alone. To compare two rows, use the paired Δ printed on the right, not the overlap of the bars. The Δ is computed on the same eyes, so its CI is much narrower. If the Δ interval excludes 0, the step adds real discrimination.


### ES.5 Performance across disease stages and beyond age


[FIGURE: figures/02_performance/stage_auc_final.jpg]

**How to read it.** Each bar is the final model's AUC computed only among eyes of one stage (or age group); the whisker is ± 1 patient-bootstrap standard error. Under each bar: the stage, its range and referred/eyes. A hatched bar has fewer than 10 referred or 10 not-referred eyes: its AUC is uncertain, read the whisker. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test: bars well above the dotted 0.5 line mean the model ranks eyes correctly even among corneas of similar severity.


[FIGURE: figures/03_age/age_adjusted.jpg]

**How to read it.** Open circle = crude AUC over all first-visit eyes. Filled dot = age-adjusted AUC: only referred and not-referred eyes of the same age group are compared. The numbers on the right read crude → adjusted. The drop is the part of the discrimination that comes from age. Age alone falls to 0.500 by construction. A filled dot well to the right of 0.5 means the model separates eyes beyond what age explains.


### ES.6 What the model uses (SHAP)


The 20 most-used inputs and the direction of their effect (first visit; the same ranking holds over all scans, Appendix D).


[FIGURE: figures/04_shap/shap_beeswarm_noH.jpg]

**How to read it.** One row per feature, ranked by mean |SHAP|; the top row is the most used. Each dot is one eye. Its horizontal position is how much this feature pushed that eye's score: right raises referral, left lowers it. Colour is the eye's value of the feature as a percentile (red high, blue low). Red on the right means higher values raise referral; red on the left means higher values lower it. A wide spread means a strong effect. The chip is the Belin ABCD category (A anterior curvature, B posterior surface, C thickness); grey means none. SHAP units are member-standardised: compare sizes within one figure, not as probabilities.


### ES.7 Where on the cornea to look


The five leading corneal sectors for the referral decision (first visit):

1. **Front elevation**, 1–2 mm nasal (fellow eye): higher → referral
2. **Back elevation**, 2–3 mm temporal (own eye): lower → referral
3. **Front elevation**, 2–3 mm nasal (fellow eye): higher → referral
4. **Front curvature**, 3–4 mm nasal (own eye): higher → referral
5. **Back elevation**, 2–3 mm nasal (own − fellow): lower → referral


[FIGURE: figures/06_reading_atlas/reading_map_noH.jpg]

**How to read it.** The 10 most-used corneal sectors over all four maps, numbered by rank (1 = most used). Colour = mean |SHAP| summed over scanned eye, fellow eye and scanned − fellow. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. The list gives, for each sector: the map, ring and quadrant; which side carries most of it (scanned, fellow or scanned − fellow); and the direction (higher or lower → referral, with ρ). ρ near ±1 means a consistent direction; ρ near 0 means non-monotone.


**A real example.** One referred eye and its not-referred match (same stage, nearly identical Km F and age), the pair the model separates most clearly, with the sectors the model uses outlined.


[FIGURE: figures/05_cornea/cornea_examples.jpg]

**How to read it.** One real matched pair: a referred eye (left two columns) and a not-referred eye of another patient with the same stage and nearly the same Km F and age (right two columns). For each, the scanned eye and its fellow eye; rows are the four maps, on one colour scale per row. Outlined sectors are where the model looks (top 3 per map and side, over all eyes). Compare the outlined regions across columns: the not-referred pair shows the symmetric bow-tie of regular astigmatism in both eyes, while the referred patient's fellow eye shows the asymmetric, decentred elevation and steepening the model keys on. One example illustrates; the statistics are in §15–§20.


**The twelve leading map features.** Map features are new to this analysis: computed from the decoded maps, not exported by the scanner. How they are computed and why is in §7; the full list in Appendix B.


[FIGURE: figures/06_reading_atlas/r_gallery_noH.jpg]

**How to read it.** The 12 corneal map measurements with the highest mean |SHAP|, one panel each, in rank order. x = the measured value (µm, D or mm) for the side named under the axis: own eye, fellow eye or own − fellow. y = SHAP. Navy dots are referred eyes, grey not referred; the black line is a rolling median. The red dashed line and number mark where the trend crosses 0: there the measurement switches from lowering to raising the score. The locator shows the sector in navy, or "whole map" for a non-sector measurement. The crossing value describes the model; it is not a validated clinical cut-off.


### ES.8 Operating point


At sensitivity 0.90 (thresholds set on the same out-of-fold scores, so descriptive), for first-visit eyes and for every scan of the cohort (all visits; a threshold set over all scans):


| scope | model | sensitivity | specificity [95% CI] | PPV | NPV | flagged |
|---|---|---|---|---|---|---|
| first visit (535 eyes) | Both eyes: numeric + map features (final) | 0.901 | 0.510 [0.457–0.561] | 0.373 | 0.941 | 316/535 |
| first visit (535 eyes) | One eye: numeric + map features | 0.901 | 0.391 [0.340–0.445] | 0.324 | 0.924 | 364/535 |
| first visit (535 eyes) | Age only | 0.901 | 0.401 [0.345–0.459] | 0.328 | 0.926 | 360/535 |
| all scans (962, all visits) | Both eyes: numeric + map features (final) | 0.904 | 0.414 [0.361–0.471] | 0.258 | 0.950 | 620/962 |
| all scans (962, all visits) | One eye: numeric + map features | 0.904 | 0.378 [0.322–0.437] | 0.247 | 0.946 | 648/962 |
| all scans (962, all visits) | Age only | 0.904 | 0.396 [0.336–0.460] | 0.252 | 0.948 | 634/962 |



[FIGURE: figures/02_performance/operating.jpg]

**How to read it.** a: precision–recall, smoothed (at each recall, the best precision reachable at that or a higher recall). For each sensitivity (x), y is the share of flagged eyes that were truly referred. The dotted line is the prevalence, which random flagging would achieve; AP is the area under the curve. b, c: the final score of not-referred (light) and referred (dark) eyes, one panel per model. The dashed line is the threshold that catches 90% of referred eyes. Eyes right of it are flagged, so light area right of the line is false positives. Scores are within-fold ranks, so the threshold is a rank, not a probability. It is set on the same scores, so it is descriptive, not validated.


[FIGURE: figures/07_all_scans/operating_allscans.jpg]



**Caveats.** One centre, retrospective; the label is the clinic's referral decision, not progression. The model was selected and evaluated on cross-validation of the same cohort (no external or held-out set). SHAP describes what the model uses, not causes. A variant with the fellow eye's treatment history is in Appendix E.


### Contents

Executive summary (above)


1. Task, label and cohort
2. Models compared
3. Pipeline overview
4. Fellow eye at the same visit
5. Numeric inputs
6. Map decoding
7. Map features: what, how and why
8. Treatment history (Appendix E)
9. Training rows and weighting
10. In-fold preprocessing
11. Learners and the blend
12. Evaluation protocol and statistics
13. Results
14. Stage and age strata
15. Where the gain comes from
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
2. Appendix B: map feature dictionary
3. Appendix C: clinical reading atlas
4. Appendix D: explanations over all scans
5. Appendix E: variant with the fellow eye's treatment history
6. Appendix F: AUC by stage for every model


## 1. Task, label and cohort


**Task.** Given one Pentacam examination of a keratoconic eye, estimate the probability that the eye will be referred for corneal cross-linking. The prediction is per scan. The clinical claim is for the **first visit**, i.e. the earliest scan of each eye in the cohort.


**Label.** `y = 1` if the eye was cross-linked at any time according to the clinic's treatment sheet. Positive scans are those taken before the CXL date. Scans taken after an eye's CXL are excluded from the cohort. Positive scans fall 0–6 months before CXL (97), 6–12 months (43), 12–24 months (24) and more than 24 months (13).


**Cohort.** 962 scans, 535 eyes, 395 patients, 177 positive scans. First visit: 535 eyes, 131 positive. Age 28.9 ± 9.5 years (range 15–69). Inclusion: keratoconus, complete numeric parameters and a four-map composite image. The first study also required front mean keratometry `Km F ≤ 55 D`; that filter had no recorded reason and removed mostly cross-linked eyes, so it was dropped (E32, 2026-12-15). The earlier cohort with the filter (944 scans, 523 eyes) is reported as a sensitivity result (table below). Scan dates are parsed from the image file, because the export's own date field has day/month swaps. Patients are keyed by a pseudonymous hash. No identifying fields are used.


### Sensitivity: earlier cohort with the Km F ≤ 55 filter


First-visit AUC [95% patient-cluster bootstrap CI], same model, folds and evaluation.


| model | earlier cohort, Km F ≤ 55 (944 scans) | current cohort, no Km F filter (962 scans) |
|---|---|---|
| Both eyes: numeric + map features (final) | 0.786 [0.741–0.830] | 0.778 [0.732–0.821] |
| One eye: numeric + map features | 0.684 [0.629–0.736] | 0.665 [0.614–0.717] |
| Both eyes: numeric | 0.768 [0.722–0.814] | 0.764 [0.718–0.811] |
| Final model with the 11 derived indices (E28) | 0.790 [0.744–0.835] | 0.780 [0.736–0.823] |



### Table 1: first-visit eyes


Mean (SD) and median (IQR); P from a logistic GEE clustered by patient (exchangeable correlation), per standardised variable. Sex is not in the analysis data and must come from the clinical record.


| variable | not referred, mean (SD) | not referred, median (IQR) | referred, mean (SD) | referred, median (IQR) | total, mean (SD) | total, median (IQR) | GEE P (patient-clustered) |
|---|---|---|---|---|---|---|---|
| Age, years | 30.8 (10.7) | 28.5 (23.0–37.0) | 24.6 (6.0) | 24.0 (20.0–27.5) | 29.3 (10.1) | 27.0 (22.0–34.0) | 4.65e-09 |
| Km F, D | 46.6 (3.6) | 45.8 (44.2–48.4) | 46.5 (3.8) | 45.8 (44.1–47.8) | 46.6 (3.6) | 45.8 (44.1–48.2) | 0.478 |
| Kmax, D | 52.1 (6.4) | 51.1 (46.9–56.3) | 52.7 (6.8) | 51.6 (46.7–56.5) | 52.3 (6.5) | 51.2 (46.8–56.3) | 0.579 |
| Thinnest pachymetry, µm | 478.7 (44.6) | 479.5 (448.0–510.2) | 474.3 (40.9) | 478.0 (447.0–499.0) | 477.6 (43.7) | 479.0 (448.0–508.0) | 0.983 |
| Rm B, mm | 5.9 (0.6) | 6.0 (5.5–6.3) | 5.9 (0.6) | 6.0 (5.6–6.3) | 5.9 (0.6) | 6.0 (5.5–6.3) | 0.312 |
| Right eyes, n (%) | 240 (59%) | — | 80 (61%) | — | 320 (60%) | — | 0.814 (χ², eyes) |



Patients and eyes (first visit):


| patients | with two eyes | with ≥1 referred eye | with both eyes referred |
|---|---|---|---|
| 395 | 140 | 110 | 21 |



Cohort age range 15–69 y; first-visit eyes < 18 y: 23; cohort scans with thinnest pachymetry < 370 µm: 0; extra training exams with thinnest pachymetry < 370 µm: 178 of 1741.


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
| Study cohort | 962 | 535 | 395 | 177 | 55 | scan on/after the eye’s CXL date (already treated) |



**(b) Extra training exams** (unit: exams; eyes not tracked in the raw export)


| step | exams | eyes | patients | CXL-labelled | removed | reason for removal |
|---|---|---|---|---|---|---|
| Raw Pentacam export | 11760 | <NA> | <NA> | <NA> | <NA> | — |
| Patients of the CXL clinic | 4683 | <NA> | <NA> | <NA> | 7077 | patient not followed in the CXL clinic: label not comparable |
| Complete numerics | 4643 | <NA> | <NA> | <NA> | 40 | same rules as the cohort |
| Before CXL / keratoplasty | 2703 | <NA> | <NA> | <NA> | 1940 | exam on/after CXL or keratoplasty, or CXL undated |
| Extra training exams | 1741 | <NA> | 554 | 343 | 962 | exam is one of the 962 cohort scans |



## 2. Models compared


All models use the same cohort, folds, learners, tuning and training rows; only the inputs differ.


| model | inputs | columns | role |
|---|---|---|---|
| Age only | age (logistic regression) | 1 | reference: age is the strongest single predictor |
| One eye: numeric + map features | scanned eye: age + 54 numeric parameters + 96 map features | 152 | what a single-eye analysis can do |
| Both eyes: numeric | both eyes' numeric parameters, their differences, worse-eye flags | 171 | what numbers alone give |
| **Both eyes: numeric + map features (final)** | all of the above for both eyes | 461 | **the model of this paper** |



The comparisons answer two questions: what the fellow eye adds (one eye → final) and what map features add (both eyes numeric → final), §15.


## 3. Pipeline overview




**1 · Visit**Scanned eye: 54 numeric parameters, age and a four-map composite. Fellow eye: same-day exam.


**2 · Decode maps**Colour → physical units (µm, D) on a 145×145 grid. Left eyes are mirrored.


**3 · Features**Numeric (171), map features (96 × scanned / fellow / difference = 288), 2 map flags.


**4 · In-fold prep**Standardise map features, clip at the 0.5/99.5% quantiles, median imputation.


**5 · Three learners**XGBoost, LightGBM (5-seed bag), elastic-net LR; each tuned by inner patient CV.


**6 · Blend**Equal-weight mean of the members' percentile ranks.



The input has 461 columns (171 numeric + 288 map features + 2 flags).


### Data flow with tensor sizes


[FIGURE: figures/01_data_and_model/diagram_dataflow.jpg]

**How to read it.** Read from left to right. One visit gives both eyes' numerics, the four maps and age. Encoding turns these into column blocks (the sizes are in the boxes). The design matrix is preprocessed inside the training fold only. Three learners are tuned inside that fold, and their test-fold scores are rank-blended into one referral score. No step uses the test patients while fitting.


## 4. Fellow eye at the same visit


For each scan, the fellow is the other eye's examination on the **same calendar day**. It is found in the full raw Pentacam export of the clinic, about 11,760 exams. When several exams exist, the one with status "OK" is preferred, then the one with the fewest missing values. The fellow is chosen **without reading any label, CXL or keratoplasty field**. A fellow that was already treated contributes its measured values like any other.


- Fellow numeric parameters: available for 959 of 962 scans.
- Fellow maps: a same-day four-map composite of the other eye exists for 573 of 962 scans. Where it is missing, the fellow map features are missing (§10).


## 5. Numeric inputs (171 columns)


Per eye, the scanner's 54 numeric parameters plus age. Earlier versions (up to E28) also used 11 engineered indices, each a pure function of one scan (listed below). **E31 removed them** (pre-declared ablation, §13.3): they re-express parameters already present, split SHAP credit with their inputs, and one (Pachy Min / age) mixed age into a corneal feature. Removing them cost 0.004 first-visit AUC, inside the pre-declared tolerance of 0.010, so the simpler set was adopted.
 kmax_minus_km = KMax − Km F pachy_min_over_apex = Pachy Min / Pachy Apex pachy_min_over_pupil = Pachy Min / Pachy Pupil pachy_min_per_age = Pachy Min / age prog_mean, prog_max = mean / max of the D*mm pachymetric progression indices pachy_drop_4mm = D0mm Pachy − D4mm Pachy ecc_front_back = Num. Ecc. F − Num. Ecc. B asph_ratio = Asph. Q F / Asph. Q B elev_ratio = Rf F / Rf B cvol_ratio = C.Vol D 3mm / C.Vol D 10mm

| part | columns | content |
|---|---|---|
| scanned eye | 55 | age and 54 numeric parameters |
| fellow eye | 54 | the same 54 parameters for the fellow eye |
| difference | 54 | scanned − fellow |
| worse-eye flags | 7 | 1 if the scanned eye is worse than its fellow: steeper KMax, steeper K2, higher ISV, KI, IHD or IVA; thinner Pachy Min |
| has fellow | 1 | whether a same-day fellow exam exists |



In the LightGBM member, age is constrained to be **monotone decreasing**: younger patients are referred more often.


## 6. Map decoding: colour maps to physical values


Each examination exports a "4 Maps Selectable" composite with four colour-coded maps on absolute scales: corneal thickness, sagittal front curvature, front elevation and back elevation (both relative to the best-fit sphere). Each map carries its own 31-step colour bar. The decoder samples the bar of every image, then assigns each map pixel the value of the nearest palette colour. Pixels far from every palette colour (text, symbols, axis marks) become missing.


| map | scale |
|---|---|
| thickness | 300 + 20k µm, k = 0…30 |
| sagittal front curvature | labelled steps 60, 50, 48 … 17.5 D, with midpoints between them |
| front / back elevation | −75 + 5k µm vs BFS |



Values are 2×2-pixel block medians on a 145 × 145 grid, about 0.069 mm per cell (28.9 px per mm), centred on the corneal vertex. **Left eyes are mirrored**, so +x is nasal and +y is superior for both eyes. Decoding reads no labels.


## 7. Map features: what they are, how they are computed and why (96 per eye → 288 columns)


**Why.** The Pentacam export gives about 55 summary numbers per eye (keratometry, thinnest pachymetry and its position, the topographic indices ISV, IVA, KI, CKI, IHA, IHD, the pachymetric progression profile). Each summarises the whole cornea. Keratoconus is a regional disease: the cone is usually inferior or inferotemporal, posterior elevation and focal thinning change before the summary indices do, and asymmetry between the two eyes is an early sign. The four colour maps hold this regional information, but they are exported only as images. The **map features** turn each map into a fixed set of physically meaningful numbers (µm, dioptres, mm) on a standard grid, so that the model can use where a change is, and the explanations can point back to a place on the cornea. We chose fixed, hand-defined measurements rather than a learned image embedding (a neural network) on purpose: every feature has a name, a unit and a location, the same formula is applied to every eye, nothing is fitted to the label, and the SHAP explanations in §16–§17 and Appendix C can be read as "front elevation, 1–2 mm nasal, fellow eye" instead of an anonymous embedding dimension. These features are new to this analysis: they are not part of the scanner export and were not used in the earlier single-eye paper.


**How, step by step.**


1. **Decode the image to physical values (§6).** Each "4 Maps Selectable" composite holds thickness, sagittal front curvature, front elevation and back elevation (both elevations relative to the best-fit sphere), each with its own 31-step colour bar. Every pixel gets the value of the nearest colour in that image's own bar; text and symbols become missing. The result is a 145 × 145 grid per map (0.069 mm per cell), centred on the corneal vertex.
2. **Put both eyes in one orientation.** Left eyes are mirrored, so for every eye +x is nasal and +y superior. This makes "nasal" and "inferior" mean the same thing in right and left eyes.
3. **Measure, per map, within the central 8 mm (radius ≤ 4 mm):**

- **Sector means (64):** the mean of the map in each of 16 sectors, 4 rings (0–1, 1–2, 2–3, 3–4 mm radius) × 4 quadrants (superior 45°–135°, inferior −135° to −45°, nasal |θ| ≤ 45°, temporal |θ| > 135°), for each of the 4 maps. These say where the cornea is thin, steep or elevated.
- **Extremum (16):** value, x, y and distance from the centre of the thinnest point (thickness) or the maximum (curvature, front and back elevation). These locate the cone.
- **Asymmetry (8):** inferior − superior and nasal − temporal mean on the 2–4 mm annulus, per map. Inferior steepening and elevation are classic keratoconus signs.
- **Spread (4):** the standard deviation of each map within 3 mm: how irregular the central cornea is.
- **Thickness rise (4):** mean thickness on rings of radius 1, 2 and 3 mm (± 0.25 mm) around the thinnest point, minus the thinnest value, and the 3 mm / 1 mm ratio: how sharply the cornea thins toward the cone.

4. **Quality rule.** A region is missing when more than 30% of its cells could not be decoded.
5. **Both eyes.** The same 96 measurements are computed for the fellow eye's same-day maps. The model receives three copies: scanned eye, fellow eye, and scanned − fellow (inter-eye asymmetry), 288 columns, standardised inside each training fold. Two flags record whether each eye's map exists.


The full list of 96 measurements is Appendix B. The figure shows the geometry on the cohort's mean maps.


[FIGURE: figures/08_other/map_features_schematic.jpg]

**How to read it.** How the 96 map features of one eye are measured, drawn on the cohort's mean maps. a: each map is cut into 16 sectors (4 rings of 1 mm × 4 quadrants) and the mean of each sector is one feature. b: the location and value of the map's extreme point, and the inferior − superior and nasal − temporal difference on the 2–4 mm ring. c: how much thicker the cornea is 1, 2 and 3 mm away from its thinnest point. d: how irregular the central 3 mm is (standard deviation). The same is done for all four maps, for both eyes.


**Does the decoding recover real values?** Some map features have a direct counterpart among the scanner's own numbers for the same scan. Agreement (cohort scans):


| map feature | scanner value | scans | Pearson r | median difference (map − scanner) | median \|difference\| |
|---|---|---|---|---|---|
| Thinnest thickness (µm) | Pachy Min | 962 | 0.991 | +0.00 | 5.00 |
| Central thickness, mean of 0–1 mm sectors (µm) | Pachy Apex | 962 | 0.998 | +5.00 | 5.00 |
| Thinnest point distance from centre (mm) | Pachy Min position | 962 | 0.337 | +0.12 | 0.20 |
| Maximum front curvature within 4 mm (D) | KMax | 962 | 0.958 | -0.10 | 0.50 |



Thinnest-point values and positions are read from a colour scale with 20 µm steps and a 0.07 mm grid, so small offsets are expected; the near-identical ranking (Pearson r) is what matters for a model.


**What they add.** Adding map features to both eyes' numeric data raises the first-visit AUC by +0.013 [-0.004, +0.029] (paired, §15). Map features carry 23% of the model's total SHAP attribution, and 6 of the 20 most-used features are map features (§16). Their main role is explanatory: they tell the clinician where on which cornea the model sees risk (§17 and Appendix C).


## 8. Fellow-eye treatment history


The clinic's treatment sheet records when the fellow eye was cross-linked or grafted. This is clinical history, not a scanner measurement, so it is **not** an input of the final model. A variant that adds it is reported in Appendix E.


## 9. Training rows and weighting


- **Cohort rows** of the training fold.
- **Extra labelled exams**, used for training only and never scored. These are 1,741 additional single-visit exams (343 positive, 554 patients) from the raw export. They follow the cohort rules: complete numeric parameters, CXL eyes only before their CXL date, nothing on or after keratoplasty. Each extra exam has its own same-day fellow. Extras from cohort patients (991 rows) are used **only when that patient is in the training fold**. Extras have no map images, so their map features are missing and the scanned-eye map flag is 0.
- **First-visit weight.** Cohort first-visit scans get sample weight 2 in the final fit of every member. All other rows get weight 1.


## 10. In-fold preprocessing


Everything below is fitted on the training rows of the fold and then applied to the test rows:


1. Map-feature standardisation (§7).
2. Each column is clipped to the training rows' 0.5% and 99.5% quantiles.
3. Missing values are filled with the training-row median of the clipped column. Any column with no observed value is filled with 0.


## 11. Learners and the blend


All hyper-parameters are chosen by **4-fold patient-grouped stratified inner CV inside the training fold**, by mean inner AUC. The chosen setting is then refitted on all training rows with the sample weights of §9.


| member | fixed settings | tuned grid |
|---|---|---|
| XGBoost | η 0.03, subsample 0.8, colsample 0.5, min_child_weight 5, λ 1, scale_pos_weight = neg/pos, hist | max_depth {2, 3} × trees {200, 500} |
| LightGBM (5-seed bag) | η 0.03, max_depth 2, min_child_samples 20, subsample 0.8, colsample 0.7, scale_pos_weight, age monotone decreasing; the tuned setting is refitted with 5 seeds and averaged | trees {100, 300} × leaves {2, 4} |
| Elastic-net logistic | standardised inputs, saga solver, class_weight balanced | C {0.01, 0.03, 0.1, 0.3} × l1_ratio {0.2, 0.5, 0.8} |



**Blend.** Within each test fold, each member's predicted probabilities are converted to ranks divided by the number of test scans. The final score is the **unweighted mean** of the three. No weights are fitted.


## 12. Evaluation protocol and statistics


- **Outer CV:** 5-fold `StratifiedGroupKFold` grouped by patient, so both eyes and all visits of a patient stay in the same fold. Repeated 5 times with seeds 2026–2030.
- **Pooled score:** each scan's out-of-fold score is averaged over the 5 repeats.
- **First-visit AUC** (primary): the same scores restricted to the earliest cohort scan of each eye (535 eyes).
- **95% CI:** patient-cluster bootstrap, 1,000 resamples of patients.
- **Paired comparisons:** the same patient bootstrap applied to the AUC difference of two models scored on the same eyes.
- **P values:** model comparisons by a two-sided patient-cluster bootstrap test (10,000 resamples; primary, since one patient can contribute two eyes) and by DeLong's test for correlated AUCs (reference, assumes independent eyes). Table 1 by logistic GEE clustered by patient. Matched pairs by a two-sided sign test.
- No test-fold information reaches training: preprocessing, tuning, map-feature scaling and the extra exams all respect the fold.


## 13. Results


### 13.1 Headline


| model | AUC, first visit [95% CI] | AUC, all scans [95% CI] | per-repeat AUC, all scans (mean ± SD) |
|---|---|---|---|
| Both eyes: numeric + map features (final) | 0.778 [0.732–0.821] | 0.761 [0.710–0.810] | 0.755 ± 0.003 |
| One eye: numeric + map features | 0.665 [0.614–0.717] | 0.643 [0.587–0.700] | — |
| Both eyes: numeric | 0.764 [0.718–0.811] | 0.754 [0.702–0.806] | — |
| Age only | 0.675 [0.628–0.731] | 0.659 [0.607–0.717] | — |



[FIGURE: figures/02_performance/roc_final.jpg]

**How to read it.** Each curve plots sensitivity (y) against 1 − specificity (x) as the decision threshold sweeps over the score. Up and to the left is better; the diagonal is chance. The AUC in the legend is the probability that a random referred eye scores above a random not-referred eye. The band is the 95% patient-cluster bootstrap CI (solid curves only). The panel titles give the scope: first visit is the primary population.


### 13.2 P values


| comparison | AUC or ΔAUC | 95% CI | P, cluster bootstrap | P, DeLong | P, Mann–Whitney (AUC = 0.5) |
|---|---|---|---|---|---|
| Final model (both eyes, numeric + map features): AUC vs 0.5 | 0.778 |  |  |  | 1.2e-21 |
| Age only: AUC vs 0.5 | 0.675 |  |  |  | 1.5e-09 |
| One eye: numeric + map features: AUC vs 0.5 | 0.665 |  |  |  | 1.5e-08 |
| Both eyes: numeric only: AUC vs 0.5 | 0.764 |  |  |  | 9.4e-20 |
| Final minus Age only | +0.102 | +0.048 to +0.156 | 0.0006 | 7.3e-05 |  |
| Final minus One eye: numeric + map features | +0.113 | +0.066 to +0.161 | 0.0002 | 1.4e-06 |  |
| Final minus Both eyes: numeric only | +0.013 | -0.002 to +0.029 | 0.1 | 0.087 |  |



Sensitivity analysis for two eyes per patient: One random eye per patient (1000 draws): AUC median 0.779, 2.5–97.5 percentile 0.761–0.797.


### 13.3 Paired comparisons (patient-cluster bootstrap)


The last row is the E31 ablation: the final model minus the same model with the 11 derived indices (E28, §5). The decision rule was fixed before the result (PROTOCOL.md, E31): adopt the simpler set if the first-visit AUC is at most 0.010 lower.


| model | minus | ΔAUC first visit [95% CI] | ΔAUC all scans [95% CI] | P(Δ > 0), first visit |
|---|---|---|---|---|
| Final model | Age only | +0.102 [+0.042, +0.153] | +0.101 [+0.038, +0.163] | 1.000 |
| Final model | One eye: numeric + map features | +0.113 [+0.064, +0.164] | +0.118 [+0.064, +0.174] | 1.000 |
| Final model | Both eyes: numeric | +0.013 [-0.004, +0.029] | +0.007 [-0.012, +0.024] | 0.943 |
| Final model | Same model with 11 derived indices (E28) | -0.003 [-0.008, +0.003] | -0.002 [-0.008, +0.004] | 0.177 |



### 13.4 Blend members alone


Members of the E28 blend (all columns, including the derived indices); member runs were not repeated on the E31 set.


| model | member | AUC first visit | AUC all scans |
|---|---|---|---|
| Final model | XGBoost | 0.775 [0.724–0.823] | 0.752 [0.695–0.801] |
| Final model | LightGBM (5-seed bag) | 0.781 [0.732–0.825] | 0.757 [0.702–0.807] |
| Final model | Elastic-net logistic | 0.777 [0.729–0.821] | 0.749 [0.692–0.801] |



### 13.5 AUC by visit scope


| model | scans | n | referred | patients | AUC [95% CI] |
|---|---|---|---|---|---|
| Final model | first visit (one per eye) | 535 | 131 | 395 | 0.778 [0.732–0.821] |
| Final model | follow-up visits only | 427 | 46 | 181 | 0.743 [0.657–0.830] |
| Final model | all scans | 962 | 177 | 395 | 0.761 [0.710–0.810] |



### 13.6 Operating characteristics


First visit (E30, pre-declared). (a) Precision–recall curves, smoothed by interpolated precision (the best precision at this or a higher recall); the dotted line is the prevalence (a random model). Average precision (AP) is computed on the raw curve, with 95% patient-cluster bootstrap CI. (b) Score distributions of referred and not-referred eyes, with the threshold that keeps sensitivity at 0.90. The second table gives specificity, PPV, NPV and the number of eyes flagged at sensitivity 0.80, 0.90 and 0.95. Thresholds are chosen on the same out-of-fold scores, so these numbers are descriptive and slightly optimistic; a deployed threshold must be set on new data. Calibration is not reported: blend scores are within-fold ranks, not probabilities.


[FIGURE: figures/02_performance/operating.jpg]

**How to read it.** a: precision–recall, smoothed (at each recall, the best precision reachable at that or a higher recall). For each sensitivity (x), y is the share of flagged eyes that were truly referred. The dotted line is the prevalence, which random flagging would achieve; AP is the area under the curve. b, c: the final score of not-referred (light) and referred (dark) eyes, one panel per model. The dashed line is the threshold that catches 90% of referred eyes. Eyes right of it are flagged, so light area right of the line is false positives. Scores are within-fold ranks, so the threshold is a rank, not a probability. It is set on the same scores, so it is descriptive, not validated.


| model | average precision [95% CI] | prevalence |
|---|---|---|
| Both eyes: numeric + map features (final) | 0.472 [0.393–0.569] | 0.245 |
| One eye: numeric + map features | 0.342 [0.281–0.430] | 0.245 |
| Age only | 0.338 [0.278–0.411] | 0.245 |



| method | target sensitivity | sensitivity | specificity [95% CI] | PPV | NPV | eyes flagged |
|---|---|---|---|---|---|---|
| Both eyes: numeric + map features (final) | 0.80 | 0.802 | 0.653 [0.611–0.699] | 0.429 | 0.910 | 245/535 |
| Both eyes: numeric + map features (final) | 0.90 | 0.901 | 0.510 [0.457–0.561] | 0.373 | 0.941 | 316/535 |
| Both eyes: numeric + map features (final) | 0.95 | 0.954 | 0.359 [0.312–0.407] | 0.326 | 0.960 | 384/535 |
| One eye: numeric + map features | 0.80 | 0.802 | 0.478 [0.422–0.534] | 0.332 | 0.881 | 316/535 |
| One eye: numeric + map features | 0.90 | 0.901 | 0.391 [0.340–0.445] | 0.324 | 0.924 | 364/535 |
| One eye: numeric + map features | 0.95 | 0.954 | 0.245 [0.197–0.292] | 0.291 | 0.943 | 430/535 |
| Age only | 0.80 | 0.802 | 0.498 [0.445–0.555] | 0.341 | 0.885 | 308/535 |
| Age only | 0.90 | 0.901 | 0.401 [0.345–0.459] | 0.328 | 0.926 | 360/535 |
| Age only | 0.95 | 0.954 | 0.307 [0.260–0.358] | 0.309 | 0.954 | 405/535 |

#### All scans (962 scans, all visits)

The same analysis over every cohort scan; the threshold is set over all scans, and CIs are patient-cluster bootstrap.

[FIGURE: figures/07_all_scans/operating_allscans.jpg]



| method | target sensitivity | sensitivity | specificity [95% CI] | PPV | NPV | scans flagged |
|---|---|---|---|---|---|---|
| Both eyes: numeric + map features (final) | 0.80 | 0.802 | 0.633 [0.579–0.696] | 0.330 | 0.934 | 430/962 |
| Both eyes: numeric + map features (final) | 0.90 | 0.904 | 0.414 [0.361–0.471] | 0.258 | 0.950 | 620/962 |
| Both eyes: numeric + map features (final) | 0.95 | 0.955 | 0.317 [0.268–0.371] | 0.240 | 0.969 | 705/962 |
| One eye: numeric + map features | 0.80 | 0.802 | 0.459 [0.399–0.519] | 0.250 | 0.911 | 567/962 |
| One eye: numeric + map features | 0.90 | 0.904 | 0.378 [0.322–0.437] | 0.247 | 0.946 | 648/962 |
| One eye: numeric + map features | 0.95 | 0.955 | 0.203 [0.163–0.248] | 0.213 | 0.952 | 795/962 |
| Age only | 0.80 | 0.802 | 0.487 [0.421–0.554] | 0.261 | 0.916 | 545/962 |
| Age only | 0.90 | 0.904 | 0.396 [0.336–0.460] | 0.252 | 0.948 | 634/962 |
| Age only | 0.95 | 0.955 | 0.293 [0.242–0.350] | 0.233 | 0.966 | 724/962 |



## 14. Stage and age strata


First-visit AUC of the final model within each stage. Two staging approaches are reported side by side. **A:** front mean keratometry Km F. Stage 4 (≥ 55 D) is small: the steepest corneas are few in this clinic population. **B:** back mean radius Rm B. Whiskers are ± 1 patient-bootstrap standard error, shown for every stage with at least 2 referred and 2 not-referred eyes; hatched bars have fewer than 10 of either and should be read with caution. Every compared model by stage is in Appendix F.


[FIGURE: figures/02_performance/stage_auc_final.jpg]

**How to read it.** Each bar is the final model's AUC computed only among eyes of one stage (or age group); the whisker is ± 1 patient-bootstrap standard error. Under each bar: the stage, its range and referred/eyes. A hatched bar has fewer than 10 referred or 10 not-referred eyes: its AUC is uncertain, read the whisker. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test: bars well above the dotted 0.5 line mean the model ranks eyes correctly even among corneas of similar severity.

[FIGURE: figures/02_performance/stage_auc_final_age.jpg]

**How to read it.** Each bar is the final model's AUC computed only among eyes of one stage (or age group); the whisker is ± 1 patient-bootstrap standard error. Under each bar: the stage, its range and referred/eyes. A hatched bar has fewer than 10 referred or 10 not-referred eyes: its AUC is uncertain, read the whisker. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test: bars well above the dotted 0.5 line mean the model ranks eyes correctly even among corneas of similar severity.


| stratification | stratum | eyes | referred | AUC Final model [95% CI] | AUC age only |
|---|---|---|---|---|---|
| A (Km F, D) | 1: < 48 | 393 | 100 | 0.766 [0.711–0.817] | 0.638 [0.577–0.699] |
| A (Km F, D) | 2: 48–53 | 105 | 18 | 0.833 [0.744–0.915] | 0.786 [0.672–0.884] |
| A (Km F, D) | 3: 53–55 | 22 | 7 | 0.857 [0.675–1.000] | 0.924 [0.792–1.000] |
| A (Km F, D) | 4: ≥ 55 | 15 | 6 | 0.630 [0.333–0.923] | 0.741 [0.455–1.000] |
| B (Rm B, mm) | 1: ≥ 5.70 | 361 | 91 | 0.772 [0.713–0.824] | 0.639 [0.578–0.696] |
| B (Rm B, mm) | 2: 5.15–5.70 | 102 | 24 | 0.797 [0.675–0.909] | 0.711 [0.583–0.839] |
| B (Rm B, mm) | 3: 4.95–5.15 | 35 | 5 | 0.827 [0.606–1.000] | 0.837 [0.626–1.000] |
| B (Rm B, mm) | 4: < 4.95 | 37 | 11 | 0.727 [0.567–0.880] | 0.809 [0.647–0.940] |
| age group (years) | 1: < 22 | 124 | 46 | 0.632 [0.519–0.734] | 0.408 [0.298–0.514] |
| age group (years) | 2: 22–26 | 134 | 44 | 0.691 [0.598–0.781] | 0.499 [0.388–0.608] |
| age group (years) | 3: 27–33 | 136 | 33 | 0.793 [0.698–0.879] | 0.570 [0.453–0.689] |
| age group (years) | 4: ≥ 34 | 141 | 8 | 0.767 [0.615–0.924] | 0.570 [0.356–0.846] |



## 15. Where the gain comes from


The same blend, training rows, inner tuning and folds, refitted on nested input sets (E29 design, pre-declared; re-run on the E31 set). Only the inputs change. **One eye: numeric + map features** → **final** adds the fellow eye. **Both eyes: numeric** → **final** adds map features. Paired Δ uses the same patient-cluster bootstrap on first-visit eyes. Statements about what each input adds come from these comparisons, not from SHAP.


[FIGURE: figures/02_performance/ladder.jpg]

**How to read it.** Each row is one model: one eye (numeric + map features), both eyes (numeric only), and the final model (both eyes, numeric + map features). Dot = first-visit AUC, bar = 95% CI; the dotted line is age alone. To compare two rows, use the paired Δ printed on the right, not the overlap of the bars. The Δ is computed on the same eyes, so its CI is much narrower. If the Δ interval excludes 0, the step adds real discrimination.


| model | step | ΔAUC [95% CI] | P(Δ > 0) |
|---|---|---|---|
| Final model | adding the fellow eye | +0.113 [+0.064, +0.164] | 1.000 |
| Final model | adding map features | +0.013 [-0.004, +0.029] | 0.943 |



## 16. What the model uses (SHAP)


Out-of-fold SHAP from the 25 cross-validation fits (XGBoost and LightGBM: exact TreeSHAP; elastic-net: exact linear SHAP). Each member's attribution is divided by the SD of its margin and the three are averaged, matching the equal-weight blend; each scan's value is averaged over the 5 repeats. Summaries use first-visit eyes; map-feature attributions only count eyes whose map exists. Scanned, fellow and scanned − fellow columns are linear combinations of each other, so SHAP credit between them depends on the encoding. The first figure therefore groups by information source (scanned vs fellow eye, numeric vs map features).


[FIGURE: figures/04_shap/shap_sources.jpg]

**How to read it.** Bar length = mean |SHAP| of a group of columns. A group's SHAP is summed per eye, made absolute, then averaged. It is how much that group moves the referral score on average, in either direction. Panel a groups the columns by information source, panel b by encoded family. A longer bar means the model uses that group more. It shows neither the direction of the effect nor a cause.


| view | group | arm | mean_abs_shap |
|---|---|---|---|
| Information source | Map availability | noH | 0.0224 |
| Information source | Scanned eye, numeric | noH | 0.0365 |
| Information source | Scanned eye, map features | noH | 0.1152 |
| Information source | Fellow eye, map features | noH | 0.2089 |
| Information source | Fellow eye, numeric | noH | 0.4967 |
| Information source | Age | noH | 0.5573 |
| Encoded feature family | Map availability | noH | 0.0224 |
| Encoded feature family | Scanned eye, numeric | noH | 0.0365 |
| Encoded feature family | Scanned − fellow, numeric | noH | 0.0795 |
| Encoded feature family | Fellow eye, map features | noH | 0.0901 |
| Encoded feature family | Scanned eye, map features | noH | 0.1152 |
| Encoded feature family | Scanned − fellow, map features | noH | 0.1758 |
| Encoded feature family | Fellow eye, numeric | noH | 0.4563 |
| Encoded feature family | Age | noH | 0.5573 |

[FIGURE: figures/04_shap/shap_beeswarm_noH.jpg]

**How to read it.** One row per feature, ranked by mean |SHAP|; the top row is the most used. Each dot is one eye. Its horizontal position is how much this feature pushed that eye's score: right raises referral, left lowers it. Colour is the eye's value of the feature as a percentile (red high, blue low). Red on the right means higher values raise referral; red on the left means higher values lower it. A wide spread means a strong effect. The chip is the Belin ABCD category (A anterior curvature, B posterior surface, C thickness); grey means none. SHAP units are member-standardised: compare sizes within one figure, not as probabilities.

[FIGURE: figures/04_shap/shap_dependence_noH.jpg]

**How to read it.** One panel per leading feature. x = feature value, y = its SHAP (push on the score), each dot one eye coloured by stage A; black line = rolling median. Where the line crosses 0 the feature switches from lowering to raising the score. A steep step is a threshold-like effect; a flat stretch means no further effect. If all stage colours follow the same line, the effect does not depend on stage.


## 17. Where on the cornea


Map features are defined on named regions: 4 rings (0–1 … 3–4 mm) × 4 quadrants per map, plus extremum, asymmetry and spread measures (§7). The dartboards draw mean |SHAP| (first figure) and the Spearman correlation between a region's value and its SHAP (second figure: red means a higher value raises the referral score), for the scanned eye, the fellow eye and their difference. Left eyes are mirrored, so nasal is to the right for both eyes. The third figure shows group-mean maps of referred and not-referred first-visit eyes. The fourth shows one real matched pair, with the regions the model uses outlined.


[FIGURE: figures/05_cornea/cornea_importance_noH.jpg]

**How to read it.** Each dartboard is one map seen from the front. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. Colour = mean |SHAP| of the sector's value: darker means the model uses that sector more (direction not shown). Rows: scanned eye, fellow eye, scanned − fellow difference. A black outline marks the top 3 sectors of each panel. The heat strips below hold the non-sector measurements of each map (thinnest point, location of the maximum, asymmetries); their columns are own, fellow and own − fellow.

[FIGURE: figures/05_cornea/cornea_signed_noH.jpg]

**How to read it.** Same layout as the importance dartboards, but colour shows direction: Spearman ρ between the sector's value and its SHAP. Red = a higher value raises the referral score; blue = a higher value lowers it; white = no consistent direction. The outline marks the 3 sectors with the largest |ρ| in each panel. Read it next to the importance figure: a strong colour on a sector the model hardly uses matters little.

[FIGURE: figures/05_cornea/cornea_mean_maps.jpg]

**How to read it.** One row per map. The first two columns are the average map of referred and of not-referred eyes, on one shared colour scale. The third column is their difference (referred − not referred): red is higher in referred eyes, blue is lower, white is equal. Outlines are the top 3 scanned-eye sectors by SHAP importance. Check whether the sectors the model uses lie where the two groups differ. The differences are small (a few µm, or tenths of a dioptre) because they are averages over many eyes.

[FIGURE: figures/05_cornea/cornea_examples.jpg]

**How to read it.** One real matched pair: a referred eye (left two columns) and a not-referred eye of another patient with the same stage and nearly the same Km F and age (right two columns). For each, the scanned eye and its fellow eye; rows are the four maps, on one colour scale per row. Outlined sectors are where the model looks (top 3 per map and side, over all eyes). Compare the outlined regions across columns: the not-referred pair shows the symmetric bow-tie of regular astigmatism in both eyes, while the referred patient's fellow eye shows the asymmetric, decentred elevation and steepening the model keys on. One example illustrates; the statistics are in §15–§20.


## 18. Explanations by stage


Share of each information source in the total |grouped SHAP|, per stage and age group, first-visit eyes. Read with §14: what the model relies on in early disease, where the referral decision is hardest.


[FIGURE: figures/04_shap/shap_by_stage_A.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.

[FIGURE: figures/04_shap/shap_by_stage_B.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.

[FIGURE: figures/04_shap/shap_by_stage_age_group.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.


## 19. Robustness and clinical anchoring


(a) Rank of each top feature across the 25 cross-validation fits (median and 5–95% range). (b) Each information source's share per fit. Features are tagged with the Belin ABCD component they measure: A anterior curvature, B posterior surface, C thickness.


[FIGURE: figures/04_shap/robustness_noH.jpg]

**How to read it.** a: rank of each leading feature in each of the 25 CV fits (5 folds × 5 repeats). Circle = median rank, line = 5–95% range, on a log scale with rank 1 on the right. A short line means every fit relies on the feature; a long line means its rank depends on the split. Colour = Belin category, as in the beeswarm. b: each source's share of total importance, one dot per fit, with the median as a bar. Tight clusters mean the overall picture does not depend on how the data were split.


| rank | feature | abcd | source | mean_abs_shap |
|---|---|---|---|---|
| 1 | Age (years) | other | age | 0.5573 |
| 2 | IVA (index of vertical asymmetry), fellow | other | fellow_num | 0.1844 |
| 3 | Front elevation (µm), inferior − superior, 2–4 mm, own − fellow | other | fellow_maps | 0.0689 |
| 4 | KI (keratoconus index), fellow | other | fellow_num | 0.0678 |
| 5 | Pachymetric progression at 4 mm, fellow | C | fellow_num | 0.0607 |
| 6 | Front elevation (µm), 1–2 mm nasal, fellow | other | fellow_maps | 0.0311 |
| 7 | IHD (index of height decentration), fellow | other | fellow_num | 0.0291 |
| 8 | R Per front (mm), fellow | A | fellow_num | 0.0282 |
| 9 | Back elevation (µm), nasal − temporal, 2–4 mm, own | B | own_maps | 0.0271 |
| 10 | Worse than fellow: IVA (index of vertical asymmetry) | other | fellow_num | 0.0265 |
| 11 | Pachymetric progression at 6 mm, fellow | C | fellow_num | 0.0263 |
| 12 | Back elevation (µm), 2–3 mm temporal, own | B | own_maps | 0.0234 |
| 13 | Worse than fellow: Thinnest pachymetry (µm) | C | fellow_num | 0.0226 |
| 14 | Own maps available | other | flags | 0.0223 |
| 15 | CKI (central KI), fellow | other | fellow_num | 0.0207 |
| 16 | Minimum radius front (mm), fellow | A | fellow_num | 0.0203 |
| 17 | Thickness (µm), thinnest point distance from centre (mm), fellow | C | fellow_maps | 0.0203 |
| 18 | Pachymetric progression at 2 mm, fellow | C | fellow_num | 0.0195 |
| 19 | Front sagittal curvature (D), 3–4 mm nasal, own | A | own_maps | 0.0193 |
| 20 | Pupil-centre pachymetry (µm), fellow | C | fellow_num | 0.0187 |



## 20. Matched pairs: eyes a one-eye model cannot separate


Pre-declared rule (PROTOCOL.md, E29): each referred first-visit eye with both maps is paired with the nearest not-referred eye on standardised Km F and age, from the same stage A and a different patient. Each eye is used once. The figure plots, for every pair, the score gap (referred minus not referred) under the one-eye model (numeric + map features) against the final model. The table gives the fraction ordered correctly by each, with a sign test on the pairs where exactly one model is right. Scores are within-fold ranks averaged over the 5 repeats, so a pair can span two folds; one patient may appear in two pairs, so the sign test slightly overstates independence.


[FIGURE: figures/04_shap/pairs_gap.jpg]

**How to read it.** Each dot is one matched pair: a referred eye and the closest not-referred eye of another patient (same stage A, similar Km F and age). x = score gap (referred − not referred) under the one-eye model (numeric + map features); y = the same gap under the final model. Above the horizontal line, the final model ranks the pair correctly. Right of the vertical line, the one-eye model does. The shaded upper-left quadrant holds pairs only the final model gets right; compare its count with "only one-eye model correct". Hollow dots are pairs the final model gets wrong.


| model | matched pairs | ordered correctly, one eye (numeric + map features) | ordered correctly, final | only final correct | only one-eye model correct | sign test P (two-sided) |
|---|---|---|---|---|---|---|
| Final model | 79 | 54.4% | 75.9% | 23 | 6 | 0.0023 |



## 21. Age: does the model see more than age?


Age is the strongest single predictor of referral in this cohort (age-only AUC 0.675 at the first visit): young eyes are referred far more often. A model can therefore look good by ranking young eyes above old ones. This section asks what the model adds among eyes of similar age (E30, pre-declared in PROTOCOL.md). Age groups are the first-visit age quartiles, rounded and fixed in advance: **1: < 22, 2: 22–26, 3: 27–33, 4: ≥ 34 years**.


### 21.1 Cohort by age


[FIGURE: figures/03_age/age_cohort.jpg]

**How to read it.** a: age of first-visit eyes, split by referral. b: referral rate in each age group, with a 95% Wilson CI. c: how each age group splits across stage A. Together they show how strongly referral depends on age, which is why age alone already gives a useful AUC.


| group | eyes | referred | rate | lo | hi | age_median | KmF_median | A1 referred/eyes | A2 referred/eyes | A3 referred/eyes | A4 referred/eyes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1: < 22 | 124 | 46 | 0.371 | 0.291 | 0.459 | 19.0 | 45.4 | 33/99 | 9/19 | 2/2 | 2/4 |
| 2: 22–26 | 134 | 44 | 0.328 | 0.255 | 0.412 | 24.0 | 45.6 | 37/106 | 3/21 | 4/6 | 0/1 |
| 3: 27–33 | 136 | 33 | 0.243 | 0.178 | 0.321 | 30.0 | 46.1 | 22/94 | 6/30 | 1/6 | 4/6 |
| 4: ≥ 34 | 141 | 8 | 0.057 | 0.029 | 0.108 | 40.0 | 46.2 | 8/94 | 0/35 | 0/8 | 0/4 |



### 21.2 Discrimination within age groups


[FIGURE: figures/02_performance/stage_auc_final_age.jpg]

**How to read it.** Each bar is the final model's AUC computed only among eyes of one stage (or age group); the whisker is ± 1 patient-bootstrap standard error. Under each bar: the stage, its range and referred/eyes. A hatched bar has fewer than 10 referred or 10 not-referred eyes: its AUC is uncertain, read the whisker. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test: bars well above the dotted 0.5 line mean the model ranks eyes correctly even among corneas of similar severity.

[FIGURE: figures/03_age/roc_age.jpg]

**How to read it.** One panel per arm, one curve per age group; the legend gives referred/eyes and the AUC of each group. Each curve plots sensitivity against 1 − specificity as the threshold moves. Up and to the left is better; the diagonal is chance. Curves close together mean the model ranks about equally well in every age group. A group with few referred eyes has a jagged curve and a wide CI.


### 21.3 Age-adjusted AUC


The age-adjusted AUC counts only referred / not-referred pairs from the same age group (each pair weighted equally) and answers: given two eyes of similar age, how often does the model rank the referred one higher? Age alone scores 0.500 by construction. The gap between crude and adjusted AUC is the part of a model's performance that comes from age.


[FIGURE: figures/03_age/age_adjusted.jpg]

**How to read it.** Open circle = crude AUC over all first-visit eyes. Filled dot = age-adjusted AUC: only referred and not-referred eyes of the same age group are compared. The numbers on the right read crude → adjusted. The drop is the part of the discrimination that comes from age. Age alone falls to 0.500 by construction. A filled dot well to the right of 0.5 means the model separates eyes beyond what age explains.


| method | crude AUC [95% CI] | age-adjusted AUC [95% CI] |
|---|---|---|
| Age only | 0.675 [0.628–0.731] | 0.498 [0.435–0.563] |
| One eye: numeric + map features | 0.665 [0.614–0.717] | 0.519 [0.454–0.580] |
| Both eyes: numeric | 0.764 [0.718–0.811] | 0.690 [0.634–0.748] |
| Both eyes: numeric + map features (final) | 0.778 [0.732–0.821] | 0.709 [0.653–0.763] |



### 21.4 How the model uses age


[FIGURE: figures/03_age/shap_age.jpg]

**How to read it.** x = age, y = SHAP of the age column, each dot one eye coloured by referral; the line is a rolling median. Above 0, age raises the referral score; below 0 it lowers it. The age where the line crosses 0 is where age stops pushing toward referral.


## 22. Frozen model and scoring new scans


`python -I kcref/model.py freeze` refits the model on all 962 cohort scans plus all extra exams, using the same recipe and inner CV (seed 2026). The output is `kcref/frozen/final.pkl`, which is not shared because it is fitted on patient data. Ranks cannot be formed within a test fold for a single new scan. Instead, each member's score is mapped to its percentile among the frozen member's scores on the 962 cohort scans, and the three percentiles are averaged.


## 23. Reproducibility


| step | kcref/ | output (kcref/data/, not shared) |
|---|---|---|
| cohort and label | prepare_data.py | cohort.parquet |
| same-day exams (fellow lookup) | prepare_raw_all.py | raw_all_exams.parquet |
| extra training exams | prepare_extra.py | extra_exams.parquet |
| treatment dates (Appendix E) | prepare_treatment.py | eye_tx.parquet |
| map decoding | decode_all.py, decode_hr.py (decoder: decode_maps.py) | decoded_hr.npy (N × 4 × 145 × 145) |
| map features | radiomics.py | emb_R.npy (N × 96) |
| input blocks; training rows | features.py | — |
| model, CV, freeze | model.py; evaluate.py | results/experiments.csv, results/oof/, frozen/final.pkl |
| nested input sets, OOF SHAP | model.py cv --blocks; explain.py shap | results/oof/E31_ladder_*, results/shap/ (not shared) |
| P values, Table 1 | publication_v2/pvalues.py | publication_v2/tables |
| this report; figures | publication_v2/build_report.py, plots.py, age_ops.py, atlas.py, cases.py, diagrams.py, style.py | publication_v2/ |



Internal run names: final model `E31_noeng_noH`; one eye numeric + map features `E31_ladder_L2b_noH`; both eyes numeric `E31_ladder_L2_noH`; with derived indices `E28_noH_blend`; history variant `E31_noeng_H`. OOF scores and logs are in the repository (`kcref/results/oof/`).


## 24. Notes for writing



- **Model selection.** The final model was selected among 11 pre-declared learner and input configurations (E28), then simplified by the pre-declared E31 ablation (4 more configurations), on the same cross-validated data it is reported on, without a held-out set. Report the number of configurations tried. State that the simplification traded 0.004 AUC for interpretability by a rule fixed before the result.
- **Rank pooling.** Blend scores are within-fold ranks. The pooled AUC across folds is therefore slightly less directly comparable than per-repeat AUCs and paired deltas, which are the fair comparisons.
- **Missing maps in training.** Extra exams have no maps: about 54% of the map-feature values in the training rows are imputed and flagged. All scored (cohort) scans have their own map.
- **Stage 4 of approach A** is small (Km F ≥ 55 D was excluded by the first study and is included since E32); read its AUC with its whisker.
- **Explainability.** SHAP shows what the model uses, not what causes referral. Credit between scanned, fellow and difference encodings is not identifiable; use §15 for "the fellow eye adds X".
- **Map features are new.** They are computed by this project from the decoded map images, not exported by the scanner; describe §7 in the methods.



## Appendix A: development record — everything that was tried


Historical record. It uses the internal names of the time: noH = single visit, H = with treatment history, L1 = one eye numeric, L2 = both eyes numeric, L2b = one eye numeric + map features, R = map features.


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


## Appendix B: map feature dictionary (96 per eye)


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


**How to read this appendix.** The figures answer two clinical questions about the final model: where on the cornea its decision is made, and which direction of each corneal measurement raises the referral score. Importance = mean |SHAP| of a region, summed over the scanned eye, the fellow eye and the scanned − fellow difference. Superior is up and nasal is right in every dartboard (left eyes mirrored). **Short version:** look first at front elevation 1–2 mm nasal (mostly fellow eye, higher → referral); back elevation 2–3 mm temporal (mostly own eye, lower → referral); front elevation 2–3 mm nasal (mostly fellow eye, higher → referral). By map, the ten leading sectors are front elevation 52%, back elevation 37%, front curvature 12% of their combined importance.


### C.1 Where to look: the ten leading corneal sectors


[FIGURE: figures/06_reading_atlas/reading_map_noH.jpg]

**How to read it.** The 10 most-used corneal sectors over all four maps, numbered by rank (1 = most used). Colour = mean |SHAP| summed over scanned eye, fellow eye and scanned − fellow. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. The list gives, for each sector: the map, ring and quadrant; which side carries most of it (scanned, fellow or scanned − fellow); and the direction (higher or lower → referral, with ρ). ρ near ±1 means a consistent direction; ρ near 0 means non-monotone.


| rank | map | location | leading_side | direction | ρ | share scanned | share fellow | share scanned − fellow |
|---|---|---|---|---|---|---|---|---|
| 1 | Front elevation | 1–2 mm nasal | fellow eye | higher → referral | 0.83 | 0.07 | 0.87 | 0.06 |
| 2 | Back elevation | 2–3 mm temporal | own eye | lower → referral | -0.38 | 0.88 | 0.10 | 0.02 |
| 3 | Front elevation | 2–3 mm nasal | fellow eye | higher → referral | 0.92 | 0.10 | 0.62 | 0.29 |
| 4 | Front curvature | 3–4 mm nasal | own eye | higher → referral | 0.92 | 0.76 | 0.11 | 0.13 |
| 5 | Back elevation | 2–3 mm nasal | own − fellow | lower → referral | -0.31 | 0.13 | 0.08 | 0.79 |
| 6 | Front elevation | 2–3 mm temporal | fellow eye | higher → referral | 0.93 | 0.13 | 0.74 | 0.13 |
| 7 | Back elevation | 3–4 mm inferior | fellow eye | lower → referral | -0.93 | 0.25 | 0.71 | 0.04 |
| 8 | Front elevation | 3–4 mm temporal | own − fellow | lower → referral | -0.79 | 0.25 | 0.06 | 0.69 |
| 9 | Front elevation | 1–2 mm superior | fellow eye | lower → referral | -0.94 | 0.06 | 0.77 | 0.17 |
| 10 | Back elevation | 3–4 mm temporal | own eye | higher → referral | 0.56 | 0.59 | 0.03 | 0.38 |



### C.2 The twelve leading map features, one by one


Each panel plots a map feature (x, in the map unit) against its SHAP value (y; above 0 raises the referral score). The dashed line marks where the rolling median crosses 0. These reading points are descriptive: learned on this cohort, interacting with the other features, and not validated clinical thresholds.


[FIGURE: figures/06_reading_atlas/r_gallery_noH.jpg]

**How to read it.** The 12 corneal map measurements with the highest mean |SHAP|, one panel each, in rank order. x = the measured value (µm, D or mm) for the side named under the axis: own eye, fellow eye or own − fellow. y = SHAP. Navy dots are referred eyes, grey not referred; the black line is a rolling median. The red dashed line and number mark where the trend crosses 0: there the measurement switches from lowering to raising the score. The locator shows the sector in navy, or "whole map" for a non-sector measurement. The crossing value describes the model; it is not a validated clinical cut-off.


| rank | feature | side | direction | SHAP trend crosses 0 at | median, referred | median, not referred | n_eyes |
|---|---|---|---|---|---|---|---|
| 1 | Front elevation (µm), inferior − superior, 2–4 mm | own − fellow | lower → referral | 1.369 | -0.645 | 0.080 | 367 |
| 2 | Front elevation (µm), 1–2 mm nasal | fellow eye | higher → referral | 2.063 | 2.462 | 0.026 | 367 |
| 3 | Back elevation (µm), nasal − temporal, 2–4 mm | own eye | higher → referral | -4.749 | -1.029 | -1.875 | 535 |
| 4 | Back elevation (µm), 2–3 mm temporal | own eye | lower → referral | 9.654 | 2.870 | 2.662 | 535 |
| 5 | Thickness (µm), thinnest point distance from centre (mm) | fellow eye | lower → referral | 0.961 | 0.886 | 0.963 | 367 |
| 6 | Front sagittal curvature (D), 3–4 mm nasal | own eye | higher → referral | 42.741 | 42.992 | 42.883 | 535 |
| 7 | Back elevation (µm), 2–3 mm nasal | own − fellow | lower → referral | 10.552 | 0.120 | 0.790 | 367 |
| 8 | Front elevation (µm), 2–3 mm nasal | fellow eye | higher → referral | -0.836 | -1.068 | -2.027 | 367 |
| 9 | Front elevation (µm), maximum y (mm, superior +) | own eye | lower → referral | 1.176 | 0.623 | 0.969 | 535 |
| 10 | Front elevation (µm), 2–3 mm temporal | fellow eye | higher → referral | 0.524 | 1.220 | 0.769 | 367 |
| 11 | Thickness (µm), thinnest point distance from centre (mm) | own − fellow | non-monotone | -0.282 | -0.013 | -0.035 | 367 |
| 12 | Back elevation (µm), maximum x (mm, nasal +) | own − fellow | higher → referral | -0.208 | 0.000 | 0.000 | 367 |



### C.3 Does the place to look change with the patient?


Colour is each sector's share of its group's total sector importance; the group total is printed beside each row.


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


### C.4 What referred corneas look like on average


[FIGURE: figures/05_cornea/cornea_mean_maps_all.jpg]

**How to read it.** One row per map. The first two columns are the average map of referred and of not-referred eyes, on one shared colour scale. The third column is their difference (referred − not referred): red is higher in referred eyes, blue is lower, white is equal. Outlines are the top 3 scanned-eye sectors by SHAP importance. Check whether the sectors the model uses lie where the two groups differ. The differences are small (a few µm, or tenths of a dioptre) because they are averages over many eyes.


## Appendix D: explanations over all scans (all visits)


The main text explains the model on **first-visit eyes** (one scan per eye, 535 eyes), the pre-declared primary population. This appendix recomputes the explanation figures over **all 962 cohort scans** (427 are follow-up scans of eyes already in the first-visit set), with the same out-of-fold SHAP values; only the rows averaged change. Spearman ρ between the per-column importances of the two scopes: 0.999. Robustness across fits (§19) and matched pairs (§20) are defined on first-visit eyes only.


### D.1 Feature ranks: all scans vs first visit


Union of the top 15 features of each scope, ordered by the all-scans rank.


| feature | rank, all scans | rank, first visit | mean \|SHAP\|, all scans | mean \|SHAP\|, first visit |
|---|---|---|---|---|
| Age (years) | 1 | 1 | 0.5437 | 0.5573 |
| IVA (index of vertical asymmetry), fellow | 2 | 2 | 0.1844 | 0.1844 |
| KI (keratoconus index), fellow | 3 | 4 | 0.0692 | 0.0678 |
| Front elevation (µm), inferior − superior, 2–4 mm, own − fellow | 4 | 3 | 0.0660 | 0.0689 |
| Pachymetric progression at 4 mm, fellow | 5 | 5 | 0.0641 | 0.0607 |
| Front elevation (µm), 1–2 mm nasal, fellow | 6 | 6 | 0.0301 | 0.0311 |
| R Per front (mm), fellow | 7 | 8 | 0.0301 | 0.0282 |
| IHD (index of height decentration), fellow | 8 | 7 | 0.0293 | 0.0291 |
| Back elevation (µm), nasal − temporal, 2–4 mm, own | 9 | 9 | 0.0274 | 0.0271 |
| Pachymetric progression at 6 mm, fellow | 10 | 11 | 0.0269 | 0.0263 |
| Worse than fellow: IVA (index of vertical asymmetry) | 11 | 10 | 0.0264 | 0.0265 |
| Back elevation (µm), 2–3 mm temporal, own | 12 | 12 | 0.0241 | 0.0234 |
| Own maps available | 13 | 14 | 0.0224 | 0.0223 |
| Worse than fellow: Thinnest pachymetry (µm) | 14 | 13 | 0.0222 | 0.0226 |
| Minimum radius front (mm), fellow | 15 | 16 | 0.0213 | 0.0203 |
| CKI (central KI), fellow | 16 | 15 | 0.0213 | 0.0207 |



### D.2 Top features and dependence

[FIGURE: figures/07_all_scans/shap_beeswarm_noH_allscans.jpg]

**How to read it.** One row per feature, ranked by mean |SHAP|; the top row is the most used. Each dot is one eye. Its horizontal position is how much this feature pushed that eye's score: right raises referral, left lowers it. Colour is the eye's value of the feature as a percentile (red high, blue low). Red on the right means higher values raise referral; red on the left means higher values lower it. A wide spread means a strong effect. The chip is the Belin ABCD category (A anterior curvature, B posterior surface, C thickness); grey means none. SHAP units are member-standardised: compare sizes within one figure, not as probabilities.

[FIGURE: figures/07_all_scans/shap_dependence_noH_allscans.jpg]

**How to read it.** One panel per leading feature. x = feature value, y = its SHAP (push on the score), each dot one eye coloured by stage A; black line = rolling median. Where the line crosses 0 the feature switches from lowering to raising the score. A steep step is a threshold-like effect; a flat stretch means no further effect. If all stage colours follow the same line, the effect does not depend on stage.


### D.3 Where on the cornea

[FIGURE: figures/07_all_scans/cornea_importance_noH_allscans.jpg]

**How to read it.** Each dartboard is one map seen from the front. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. Colour = mean |SHAP| of the sector's value: darker means the model uses that sector more (direction not shown). Rows: scanned eye, fellow eye, scanned − fellow difference. A black outline marks the top 3 sectors of each panel. The heat strips below hold the non-sector measurements of each map (thinnest point, location of the maximum, asymmetries); their columns are own, fellow and own − fellow.

[FIGURE: figures/07_all_scans/cornea_signed_noH_allscans.jpg]

**How to read it.** Same layout as the importance dartboards, but colour shows direction: Spearman ρ between the sector's value and its SHAP. Red = a higher value raises the referral score; blue = a higher value lowers it; white = no consistent direction. The outline marks the 3 sectors with the largest |ρ| in each panel. Read it next to the importance figure: a strong colour on a sector the model hardly uses matters little.


### D.4 Explanations by stage and age

[FIGURE: figures/07_all_scans/shap_by_stage_A_allscans.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.

[FIGURE: figures/07_all_scans/shap_by_stage_B_allscans.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.

[FIGURE: figures/07_all_scans/shap_by_stage_age_group_allscans.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.

[FIGURE: figures/07_all_scans/shap_age_allscans.jpg]

**How to read it.** x = age, y = SHAP of the age column, each dot one eye coloured by referral; the line is a rolling median. Above 0, age raises the referral score; below 0 it lowers it. The age where the line crosses 0 is where age stops pushing toward referral.


### D.5 Clinical reading atlas

[FIGURE: figures/07_all_scans/reading_map_noH_allscans.jpg]

**How to read it.** The 10 most-used corneal sectors over all four maps, numbered by rank (1 = most used). Colour = mean |SHAP| summed over scanned eye, fellow eye and scanned − fellow. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. The list gives, for each sector: the map, ring and quadrant; which side carries most of it (scanned, fellow or scanned − fellow); and the direction (higher or lower → referral, with ρ). ρ near ±1 means a consistent direction; ρ near 0 means non-monotone.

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


## Appendix E: variant with the fellow eye's treatment history


**What this appendix is.** The main report uses only what the Pentacam measures at one visit (both eyes and age). A second variant adds 5 columns from the clinic's treatment sheet: whether the fellow eye was cross-linked or grafted **strictly before** the visit date, and how long ago. This is clinical history, not a scanner measurement, so it is reported here, apart from the main results, side by side with the single-visit model. Same cohort, folds, learners and evaluation. First-visit AUC 0.799 [0.755–0.838] vs 0.778 [0.732–0.821] for the single-visit model (paired Δ +0.021 [+0.005, +0.036]). The history block carries a mean |SHAP| of 0.23; a treated fellow eye lowers the referral score (a second eye is not referred by default because the first was treated). Leakage is prevented by the strict "before the visit date" rule; the label and the history come from the same sheet, which must be stated in any use of this variant.


### E.1 Inputs


| column | definition |
|---|---|
| fellow_cxl_before_visit | 1 if the other eye had CXL before the visit date |
| years_since_fellow_cxl | time since that CXL, in years |
| fellow_kp_before_visit | 1 if the other eye had keratoplasty before the visit date |
| fellow_cxl_unknown | the CXL cell is filled but has no parsable date; never treated as past |
| fellow_tx_missing | the patient is not in the sheet; the other columns are then missing |



In the cohort, 247 of 962 scans have a fellow eye cross-linked before the visit.


[FIGURE: figures/01_data_and_model/diagram_dataflow_withH_withH.jpg]

**How to read it.** Read from left to right. One visit gives both eyes' numerics, the four maps and age. Encoding turns these into column blocks (the sizes are in the boxes). The design matrix is preprocessed inside the training fold only. Three learners are tuned inside that fold, and their test-fold scores are rank-blended into one referral score. No step uses the test patients while fitting.


### E.2 Discrimination


| model | AUC, first visit [95% CI] | AUC, all scans [95% CI] | per-repeat AUC, all scans (mean ± SD) |
|---|---|---|---|
| Both eyes: numeric + map features (final) | 0.778 [0.732–0.821] | 0.761 [0.710–0.810] | 0.755 ± 0.003 |
| Final + fellow-eye treatment history | 0.799 [0.755–0.838] | 0.803 [0.754–0.848] | 0.796 ± 0.004 |
| Age only | 0.675 [0.628–0.731] | 0.659 [0.607–0.717] | — |

[FIGURE: figures/02_performance/roc_final_withH.jpg]

**How to read it.** Each curve plots sensitivity (y) against 1 − specificity (x) as the decision threshold sweeps over the score. Up and to the left is better; the diagonal is chance. The AUC in the legend is the probability that a random referred eye scores above a random not-referred eye. The band is the 95% patient-cluster bootstrap CI (solid curves only). The panel titles give the scope: first visit is the primary population.


| model | minus | ΔAUC first visit [95% CI] | ΔAUC all scans [95% CI] | P(Δ > 0), first visit |
|---|---|---|---|---|
| Final model | Age only | +0.102 [+0.042, +0.153] | +0.101 [+0.038, +0.163] | 1.000 |
| Final model | One eye: numeric + map features | +0.113 [+0.064, +0.164] | +0.118 [+0.064, +0.174] | 1.000 |
| Final model | Both eyes: numeric | +0.013 [-0.004, +0.029] | +0.007 [-0.012, +0.024] | 0.943 |
| Final model | Same model with 11 derived indices (E28) | -0.003 [-0.008, +0.003] | -0.002 [-0.008, +0.004] | 0.177 |
| Final + treatment history | Both eyes: numeric + map features (final) | +0.021 [+0.005, +0.036] | +0.042 [+0.019, +0.065] | 0.997 |
| Final + treatment history | Age only | +0.123 [+0.066, +0.173] | +0.143 [+0.080, +0.205] | 1.000 |
| Final + treatment history | One eye: numeric + map features | +0.091 [+0.050, +0.133] | +0.077 [+0.035, +0.121] | 1.000 |
| Final + treatment history | Both eyes: numeric | +0.014 [-0.007, +0.035] | +0.010 [-0.011, +0.030] | 0.906 |
| Final + treatment history | Same model with 11 derived indices (E28) | -0.005 [-0.011, -0.000] | -0.003 [-0.008, +0.001] | 0.012 |



Blend members (E28 set, all columns):


| model | member | AUC first visit | AUC all scans |
|---|---|---|---|
| Final model | XGBoost | 0.775 [0.724–0.823] | 0.752 [0.695–0.801] |
| Final model | LightGBM (5-seed bag) | 0.781 [0.732–0.825] | 0.757 [0.702–0.807] |
| Final model | Elastic-net logistic | 0.777 [0.729–0.821] | 0.749 [0.692–0.801] |
| Final + treatment history | XGBoost | 0.794 [0.747–0.837] | 0.794 [0.744–0.841] |
| Final + treatment history | LightGBM (5-seed bag) | 0.803 [0.756–0.846] | 0.804 [0.756–0.848] |
| Final + treatment history | Elastic-net logistic | 0.799 [0.756–0.839] | 0.794 [0.742–0.840] |



| model | scans | n | referred | patients | AUC [95% CI] |
|---|---|---|---|---|---|
| Final model | first visit (one per eye) | 535 | 131 | 395 | 0.778 [0.732–0.821] |
| Final model | follow-up visits only | 427 | 46 | 181 | 0.743 [0.657–0.830] |
| Final model | all scans | 962 | 177 | 395 | 0.761 [0.710–0.810] |
| Final + treatment history | first visit (one per eye) | 535 | 131 | 395 | 0.799 [0.755–0.838] |
| Final + treatment history | follow-up visits only | 427 | 46 | 181 | 0.796 [0.724–0.876] |
| Final + treatment history | all scans | 962 | 177 | 395 | 0.803 [0.754–0.848] |



### E.3 By stage and age

[FIGURE: figures/02_performance/stage_auc_final_A_withH.jpg]

**How to read it.** Each bar is the final model's AUC computed only among eyes of one stage (or age group); the whisker is ± 1 patient-bootstrap standard error. Under each bar: the stage, its range and referred/eyes. A hatched bar has fewer than 10 referred or 10 not-referred eyes: its AUC is uncertain, read the whisker. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test: bars well above the dotted 0.5 line mean the model ranks eyes correctly even among corneas of similar severity.

[FIGURE: figures/02_performance/stage_auc_final_B_withH.jpg]

**How to read it.** Each bar is the final model's AUC computed only among eyes of one stage (or age group); the whisker is ± 1 patient-bootstrap standard error. Under each bar: the stage, its range and referred/eyes. A hatched bar has fewer than 10 referred or 10 not-referred eyes: its AUC is uncertain, read the whisker. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test: bars well above the dotted 0.5 line mean the model ranks eyes correctly even among corneas of similar severity.

[FIGURE: figures/02_performance/stage_auc_final_age_group_withH.jpg]

**How to read it.** Each bar is the final model's AUC computed only among eyes of one stage (or age group); the whisker is ± 1 patient-bootstrap standard error. Under each bar: the stage, its range and referred/eyes. A hatched bar has fewer than 10 referred or 10 not-referred eyes: its AUC is uncertain, read the whisker. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test: bars well above the dotted 0.5 line mean the model ranks eyes correctly even among corneas of similar severity.


### E.4 Where the gain comes from

[FIGURE: figures/02_performance/ladder_withH.jpg]

**How to read it.** Each row is one model: one eye (numeric + map features), both eyes (numeric only), and the final model (both eyes, numeric + map features). Dot = first-visit AUC, bar = 95% CI; the dotted line is age alone. To compare two rows, use the paired Δ printed on the right, not the overlap of the bars. The Δ is computed on the same eyes, so its CI is much narrower. If the Δ interval excludes 0, the step adds real discrimination.


| model | step | ΔAUC [95% CI] | P(Δ > 0) |
|---|---|---|---|
| Final model | adding the fellow eye | +0.113 [+0.064, +0.164] | 1.000 |
| Final model | adding map features | +0.013 [-0.004, +0.029] | 0.943 |
| Final + treatment history | adding the fellow eye | +0.091 [+0.050, +0.133] | 1.000 |
| Final + treatment history | adding map features | +0.014 [-0.007, +0.035] | 0.906 |



### E.5 More than age?

[FIGURE: figures/03_age/age_adjusted_withH.jpg]

**How to read it.** Open circle = crude AUC over all first-visit eyes. Filled dot = age-adjusted AUC: only referred and not-referred eyes of the same age group are compared. The numbers on the right read crude → adjusted. The drop is the part of the discrimination that comes from age. Age alone falls to 0.500 by construction. A filled dot well to the right of 0.5 means the model separates eyes beyond what age explains.


| model | method | crude AUC [95% CI] | age-adjusted AUC [95% CI] |
|---|---|---|---|
| Final model | Age only | 0.675 [0.628–0.731] | 0.498 [0.435–0.563] |
| Final model | One eye: numeric + map features | 0.665 [0.614–0.717] | 0.519 [0.454–0.580] |
| Final model | Both eyes: numeric | 0.764 [0.718–0.811] | 0.690 [0.634–0.748] |
| Final model | Both eyes: numeric + map features (final) | 0.778 [0.732–0.821] | 0.709 [0.653–0.763] |
| Final + treatment history | Age only | 0.675 [0.628–0.731] | 0.498 [0.435–0.563] |
| Final + treatment history | One eye: numeric + map features | 0.707 [0.657–0.758] | 0.591 [0.532–0.656] |
| Final + treatment history | Both eyes: numeric | 0.785 [0.741–0.828] | 0.719 [0.664–0.773] |
| Final + treatment history | Both eyes: numeric + map features (final) | 0.799 [0.755–0.838] | 0.738 [0.685–0.786] |



### E.6 Operating characteristics

[FIGURE: figures/02_performance/operating_withH.jpg]

**How to read it.** a: precision–recall, smoothed (at each recall, the best precision reachable at that or a higher recall). For each sensitivity (x), y is the share of flagged eyes that were truly referred. The dotted line is the prevalence, which random flagging would achieve; AP is the area under the curve. b, c: the final score of not-referred (light) and referred (dark) eyes, one panel per model. The dashed line is the threshold that catches 90% of referred eyes. Eyes right of it are flagged, so light area right of the line is false positives. Scores are within-fold ranks, so the threshold is a rank, not a probability. It is set on the same scores, so it is descriptive, not validated.


| model | average precision [95% CI] | prevalence |
|---|---|---|
| Both eyes: numeric + map features (final) | 0.472 [0.393–0.569] | 0.245 |
| Final + fellow-eye treatment history | 0.530 [0.444–0.625] | 0.245 |
| Age only | 0.338 [0.278–0.411] | 0.245 |



| scope | model | sensitivity | specificity [95% CI] | PPV | NPV | flagged |
|---|---|---|---|---|---|---|
| first visit (535 eyes) | Both eyes: numeric + map features (final) | 0.901 | 0.510 [0.457–0.561] | 0.373 | 0.941 | 316/535 |
| first visit (535 eyes) | Final + fellow-eye treatment history | 0.901 | 0.569 [0.519–0.615] | 0.404 | 0.947 | 292/535 |
| first visit (535 eyes) | Age only | 0.901 | 0.401 [0.345–0.459] | 0.328 | 0.926 | 360/535 |
| all scans (962, all visits) | Both eyes: numeric + map features (final) | 0.904 | 0.414 [0.361–0.471] | 0.258 | 0.950 | 620/962 |
| all scans (962, all visits) | Final + fellow-eye treatment history | 0.904 | 0.456 [0.402–0.516] | 0.273 | 0.955 | 587/962 |
| all scans (962, all visits) | Age only | 0.904 | 0.396 [0.336–0.460] | 0.252 | 0.948 | 634/962 |



### E.7 What the model uses

[FIGURE: figures/04_shap/shap_sources_withH.jpg]

**How to read it.** Bar length = mean |SHAP| of a group of columns. A group's SHAP is summed per eye, made absolute, then averaged. It is how much that group moves the referral score on average, in either direction. Panel a groups the columns by information source, panel b by encoded family. A longer bar means the model uses that group more. It shows neither the direction of the effect nor a cause.

[FIGURE: figures/04_shap/shap_beeswarm_H_withH.jpg]

**How to read it.** One row per feature, ranked by mean |SHAP|; the top row is the most used. Each dot is one eye. Its horizontal position is how much this feature pushed that eye's score: right raises referral, left lowers it. Colour is the eye's value of the feature as a percentile (red high, blue low). Red on the right means higher values raise referral; red on the left means higher values lower it. A wide spread means a strong effect. The chip is the Belin ABCD category (A anterior curvature, B posterior surface, C thickness); grey means none. SHAP units are member-standardised: compare sizes within one figure, not as probabilities.

[FIGURE: figures/04_shap/shap_dependence_H_withH.jpg]

**How to read it.** One panel per leading feature. x = feature value, y = its SHAP (push on the score), each dot one eye coloured by stage A; black line = rolling median. Where the line crosses 0 the feature switches from lowering to raising the score. A steep step is a threshold-like effect; a flat stretch means no further effect. If all stage colours follow the same line, the effect does not depend on stage.


[FIGURE: figures/04_shap/robustness_H_withH.jpg]

**How to read it.** a: rank of each leading feature in each of the 25 CV fits (5 folds × 5 repeats). Circle = median rank, line = 5–95% range, on a log scale with rank 1 on the right. A short line means every fit relies on the feature; a long line means its rank depends on the split. Colour = Belin category, as in the beeswarm. b: each source's share of total importance, one dot per fit, with the median as a bar. Tight clusters mean the overall picture does not depend on how the data were split.

[FIGURE: figures/04_shap/shap_by_stage_A_withH.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.

[FIGURE: figures/04_shap/shap_by_stage_B_withH.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.

[FIGURE: figures/04_shap/shap_by_stage_age_group_withH.jpg]

**How to read it.** Rows are information sources and columns are stages (or age groups). Each cell is that source's share of the total |SHAP| among eyes of that column, so a column sums to 100%. Read down a column to see what the model leans on at that stage. Read along a row to see a source gain or lose weight as the disease advances. "—" marks a group with fewer than 10 eyes.

[FIGURE: figures/03_age/shap_age_withH.jpg]

**How to read it.** x = age, y = SHAP of the age column, each dot one eye coloured by referral; the line is a rolling median. Above 0, age raises the referral score; below 0 it lowers it. The age where the line crosses 0 is where age stops pushing toward referral.


### E.8 Where on the cornea

[FIGURE: figures/05_cornea/cornea_importance_H_withH.jpg]

**How to read it.** Each dartboard is one map seen from the front. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. Colour = mean |SHAP| of the sector's value: darker means the model uses that sector more (direction not shown). Rows: scanned eye, fellow eye, scanned − fellow difference. A black outline marks the top 3 sectors of each panel. The heat strips below hold the non-sector measurements of each map (thinnest point, location of the maximum, asymmetries); their columns are own, fellow and own − fellow.

[FIGURE: figures/05_cornea/cornea_signed_H_withH.jpg]

**How to read it.** Same layout as the importance dartboards, but colour shows direction: Spearman ρ between the sector's value and its SHAP. Red = a higher value raises the referral score; blue = a higher value lowers it; white = no consistent direction. The outline marks the 3 sectors with the largest |ρ| in each panel. Read it next to the importance figure: a strong colour on a sector the model hardly uses matters little.

[FIGURE: figures/06_reading_atlas/reading_map_H_withH.jpg]

**How to read it.** The 10 most-used corneal sectors over all four maps, numbered by rank (1 = most used). Colour = mean |SHAP| summed over scanned eye, fellow eye and scanned − fellow. Orientation: superior up, nasal right; left eyes are mirrored so both eyes share one orientation. Rings are 0–1, 1–2, 2–3 and 3–4 mm from the map centre; with four quadrants that gives 16 sectors per map. The list gives, for each sector: the map, ring and quadrant; which side carries most of it (scanned, fellow or scanned − fellow); and the direction (higher or lower → referral, with ρ). ρ near ±1 means a consistent direction; ρ near 0 means non-monotone.

[FIGURE: figures/06_reading_atlas/r_gallery_H_withH.jpg]

**How to read it.** The 12 corneal map measurements with the highest mean |SHAP|, one panel each, in rank order. x = the measured value (µm, D or mm) for the side named under the axis: own eye, fellow eye or own − fellow. y = SHAP. Navy dots are referred eyes, grey not referred; the black line is a rolling median. The red dashed line and number mark where the trend crosses 0: there the measurement switches from lowering to raising the score. The locator shows the sector in navy, or "whole map" for a non-sector measurement. The crossing value describes the model; it is not a validated clinical cut-off.


### E.9 Matched pairs

[FIGURE: figures/04_shap/pairs_gap_withH.jpg]

**How to read it.** Each dot is one matched pair: a referred eye and the closest not-referred eye of another patient (same stage A, similar Km F and age). x = score gap (referred − not referred) under the one-eye model (numeric + map features); y = the same gap under the final model. Above the horizontal line, the final model ranks the pair correctly. Right of the vertical line, the one-eye model does. The shaded upper-left quadrant holds pairs only the final model gets right; compare its count with "only one-eye model correct". Hollow dots are pairs the final model gets wrong.


| model | matched pairs | ordered correctly, one eye (numeric + map features) | ordered correctly, final | only final correct | only one-eye model correct | sign test P (two-sided) |
|---|---|---|---|---|---|---|
| Final model | 79 | 54.4% | 75.9% | 23 | 6 | 0.0023 |
| Final + treatment history | 79 | 55.7% | 73.4% | 22 | 8 | 0.016 |



## Appendix F: AUC by stage for every model


First-visit AUC per stage, one panel per model. Whiskers ± 1 patient-bootstrap SE; hatched: fewer than 10 referred or not-referred eyes.


### Stage A (Km F)

[FIGURE: figures/02_performance/stage_auc_A.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a ± 1 bootstrap-SE whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: read it with caution. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.

### Stage B (Rm B)

[FIGURE: figures/02_performance/stage_auc_B.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a ± 1 bootstrap-SE whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: read it with caution. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.

### Age group

[FIGURE: figures/03_age/stage_auc_age_group.jpg]

**How to read it.** One panel per model. Each bar is the AUC computed only among eyes of that stage (or age group), with a ± 1 bootstrap-SE whisker. Under each bar: the range, the stage and referred/eyes. A hatched bar has fewer than 10 referred or fewer than 10 not-referred eyes: read it with caution. n/a means the group has no referred eye. A within-stage AUC cannot use "advanced stage → referral", so it is the harder test. Compare one stage across the panels.
