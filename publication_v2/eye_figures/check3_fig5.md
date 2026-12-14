# Check of Figure 5 (E31_noeng_noH), first-visit eyes with the map. Aggregates only.

Units: raw values in map units (elevation um; thickness position mm). "asym" = examined (own) minus fellow, in raw units (kcref/explain.py:raw_values, `np.hstack([o, f, o - f])`; kcref/features.py:block_R same order). SHAP file `shap` = mean over the 5 CV repeats of the out-of-fold blend SHAP; per-fit signed SHAP is NOT stored.

## Top-12 order (recomputed)

1. R_asym84 | asym | Front elevation (µm), inferior − superior, 2–4 mm | mean|SHAP| 0.0608
2. R_fel38 | fel | Front elevation (µm), 1–2 mm nasal | mean|SHAP| 0.0354
3. R_own87 | own | Back elevation (µm), nasal − temporal, 2–4 mm | mean|SHAP| 0.0284
4. R_own59 | own | Back elevation (µm), 2–3 mm temporal | mean|SHAP| 0.0251
5. R_fel67 | fel | Thickness (µm), thinnest point distance from centre (mm) | mean|SHAP| 0.0234
6. R_own60 | own | Back elevation (µm), 3–4 mm superior | mean|SHAP| 0.0233
7. R_asym77 | asym | Back elevation (µm), maximum x (mm, nasal +) | mean|SHAP| 0.0182
8. R_fel42 | fel | Front elevation (µm), 2–3 mm nasal | mean|SHAP| 0.0181
9. R_asym67 | asym | Thickness (µm), thinnest point distance from centre (mm) | mean|SHAP| 0.0174
10. R_own86 | own | Back elevation (µm), inferior − superior, 2–4 mm | mean|SHAP| 0.0166
11. R_asym47 | asym | Front elevation (µm), 3–4 mm temporal | mean|SHAP| 0.0165
12. R_asym32 | asym | Front elevation (µm), 0–1 mm superior | mean|SHAP| 0.0163

Age mean|SHAP| 0.5528; top-12 R features range 0.0163-0.0608. Top 8 columns overall: age 0.553; fel_IVA: 0.180; fel_KI: 0.065; fel_D4mm Prog 0.063; R_asym84 0.061; fel_IHD: 0.039; worse_IVA: 0.037; R_fel38 0.035


## Panel 1: R_asym84 = Front elevation (µm), inferior − superior, 2–4 mm (asym)

n first-visit eyes with map 362 (76 referred, 0.210); x range p1-p99 -14.5 to 14.4; median -0.155; trend crossing 1.06
- x >= 1.06: n 114, referred fraction 0.132, median SHAP -0.1758, mean SHAP -0.1508
- x < 1.06: n 248, referred fraction 0.246, median SHAP +0.0185, mean SHAP +0.0184
- median diff (first x>=crossing minus below) -0.1943, patient-cluster bootstrap 95% CI [-0.2037, -0.1686] (2000 resamples); sign-consistent in 100.0% of resamples
- direction stability: Spearman(value, SHAP) first visit -0.83; all 563 scans -0.81; all-scan median SHAP diff same split -0.1782 (n 174 vs 389); random patient halves (500): same sign as full-data diff in 100.0%
- importance across the 25 fits (mean|SHAP|, first visit): min 0.0183, median 0.0414, max 0.0901 (unsigned; signed per-fit SHAP not stored)
- Spearman with other top-12 features (first-visit eyes, pairwise complete): 2:+0.02; 3:+0.00; 4:-0.10; 5:+0.01; 6:-0.09; 7:+0.01; 8:+0.11; 9:-0.00; 10:+0.15; 11:-0.10; 12:-0.22
- Spearman with astigmatism (raw value): Astig F (D): +0.11; Astig B (D): +0.07; asym_Astig F (D): +0.24; asym_Astig B (D): +0.16
- Spearman of SHAP of this feature with raw astigmatism: Astig F (D): -0.05; Astig B (D): -0.02; asym_Astig F (D): -0.19; asym_Astig B (D): -0.13

## Panel 3: R_own87 = Back elevation (µm), nasal − temporal, 2–4 mm (own)

n first-visit eyes with map 523 (125 referred, 0.239); x range p1-p99 -19.2 to 11.1; median -1.52; trend crossing -4.49
- x >= -4.49: n 357, referred fraction 0.280, median SHAP +0.0111, mean SHAP +0.0118
- x < -4.49: n 166, referred fraction 0.151, median SHAP -0.0651, mean SHAP -0.0638
- median diff (first x>=crossing minus below) +0.0762, patient-cluster bootstrap 95% CI [+0.0659, +0.0827] (2000 resamples); sign-consistent in 100.0% of resamples
- direction stability: Spearman(value, SHAP) first visit +0.81; all 944 scans +0.83; all-scan median SHAP diff same split +0.0757 (n 622 vs 322); random patient halves (500): same sign as full-data diff in 100.0%
- importance across the 25 fits (mean|SHAP|, first visit): min 0.0051, median 0.0236, max 0.1091 (unsigned; signed per-fit SHAP not stored)
- Spearman with other top-12 features (first-visit eyes, pairwise complete): 1:+0.00; 2:+0.24; 4:-0.47; 5:-0.12; 6:+0.23; 7:+0.12; 8:+0.13; 9:-0.11; 10:-0.16; 11:+0.03; 12:-0.04
- Spearman with astigmatism (raw value): Astig F (D): -0.06; Astig B (D): -0.06; asym_Astig F (D): +0.04; asym_Astig B (D): +0.05
- Spearman of SHAP of this feature with raw astigmatism: Astig F (D): -0.08; Astig B (D): -0.05; asym_Astig F (D): -0.03; asym_Astig B (D): -0.00

## Panel 6: R_own60 = Back elevation (µm), 3–4 mm superior (own)

n first-visit eyes with map 523 (125 referred, 0.239); x range p1-p99 -60.2 to 0.0443; median -22.3; trend crossing -34.7
- x >= -34.7: n 422, referred fraction 0.268, median SHAP +0.0069, mean SHAP +0.0075
- x < -34.7: n 101, referred fraction 0.119, median SHAP -0.0896, mean SHAP -0.0894
- median diff (first x>=crossing minus below) +0.0965, patient-cluster bootstrap 95% CI [+0.0885, +0.1070] (2000 resamples); sign-consistent in 100.0% of resamples
- direction stability: Spearman(value, SHAP) first visit +0.48; all 944 scans +0.47; all-scan median SHAP diff same split +0.0925 (n 755 vs 189); random patient halves (500): same sign as full-data diff in 100.0%
- importance across the 25 fits (mean|SHAP|, first visit): min 0.0024, median 0.0165, max 0.0566 (unsigned; signed per-fit SHAP not stored)
- Spearman with other top-12 features (first-visit eyes, pairwise complete): 1:-0.09; 2:-0.21; 3:+0.23; 4:-0.33; 5:+0.07; 7:+0.02; 8:-0.18; 9:+0.05; 10:-0.15; 11:-0.16; 12:-0.00
- Spearman with astigmatism (raw value): Astig F (D): -0.51; Astig B (D): -0.56; asym_Astig F (D): -0.21; asym_Astig B (D): -0.25
- Spearman of SHAP of this feature with raw astigmatism: Astig F (D): -0.27; Astig B (D): -0.29; asym_Astig F (D): -0.14; asym_Astig B (D): -0.17

## Panel 9: R_asym67 = Thickness (µm), thinnest point distance from centre (mm) (asym)

n first-visit eyes with map 362 (76 referred, 0.210); x range p1-p99 -1.41 to 0.817; median -0.0261; trend crossing -0.197
(also: below -0.2: n 103, above +0.25: n 62)
  below -0.2: n 103, referred 0.136, median SHAP -0.0297
  above +0.25: n 62, referred 0.113, median SHAP -0.0273
- inside [-0.2,+0.25]: n 197, referred fraction 0.279, median SHAP +0.0047, mean SHAP +0.0043
- outside: n 165, referred fraction 0.127, median SHAP -0.0274, mean SHAP -0.0322
- median diff (first inside-outside) +0.0321, patient-cluster bootstrap 95% CI [+0.0280, +0.0374] (2000 resamples); sign-consistent in 100.0% of resamples
- direction stability: Spearman(value, SHAP) first visit +0.25; all 563 scans +0.19; all-scan median SHAP diff same split +0.0321 (n 284 vs 279); random patient halves (500): same sign as full-data diff in 100.0%
- importance across the 25 fits (mean|SHAP|, first visit): min 0.0030, median 0.0135, max 0.0411 (unsigned; signed per-fit SHAP not stored)
- Spearman with other top-12 features (first-visit eyes, pairwise complete): 1:-0.00; 2:+0.10; 3:-0.11; 4:+0.13; 5:-0.58; 6:+0.05; 7:-0.02; 8:+0.04; 10:-0.05; 11:-0.02; 12:+0.06
- Spearman with astigmatism (raw value): Astig F (D): -0.00; Astig B (D): -0.01; asym_Astig F (D): -0.04; asym_Astig B (D): +0.01
- Spearman of SHAP of this feature with raw astigmatism: Astig F (D): +0.10; Astig B (D): +0.05; asym_Astig F (D): +0.01; asym_Astig B (D): +0.01

## Panel 11: R_asym47 = Front elevation (µm), 3–4 mm temporal (asym)

n first-visit eyes with map 362 (76 referred, 0.210); x range p1-p99 -18.2 to 25.2; median -0.154; trend crossing 1.76
- x >= 1.76: n 138, referred fraction 0.145, median SHAP -0.0341, mean SHAP -0.0363
- x < 1.76: n 224, referred fraction 0.250, median SHAP +0.0038, mean SHAP +0.0042
- median diff (first x>=crossing minus below) -0.0379, patient-cluster bootstrap 95% CI [-0.0431, -0.0331] (2000 resamples); sign-consistent in 100.0% of resamples
- direction stability: Spearman(value, SHAP) first visit -0.74; all 563 scans -0.74; all-scan median SHAP diff same split -0.0374 (n 217 vs 346); random patient halves (500): same sign as full-data diff in 100.0%
- importance across the 25 fits (mean|SHAP|, first visit): min 0.0000, median 0.0090, max 0.0424 (unsigned; signed per-fit SHAP not stored)
- Spearman with other top-12 features (first-visit eyes, pairwise complete): 1:-0.10; 2:-0.10; 3:+0.03; 4:+0.23; 5:-0.03; 6:-0.16; 7:+0.10; 8:-0.29; 9:-0.02; 10:-0.07; 12:-0.44
- Spearman with astigmatism (raw value): Astig F (D): +0.08; Astig B (D): +0.09; asym_Astig F (D): +0.09; asym_Astig B (D): +0.16
- Spearman of SHAP of this feature with raw astigmatism: Astig F (D): -0.11; Astig B (D): -0.12; asym_Astig F (D): -0.11; asym_Astig B (D): -0.14

## Panel 12: R_asym32 = Front elevation (µm), 0–1 mm superior (asym)

n first-visit eyes with map 362 (76 referred, 0.210); x range p1-p99 -28.9 to 15.9; median 0.0637; trend crossing -0.103
- x >= -0.103: n 204, referred fraction 0.225, median SHAP +0.0068, mean SHAP +0.0096
- x < -0.103: n 158, referred fraction 0.190, median SHAP -0.0196, mean SHAP -0.0250
- median diff (first x>=crossing minus below) +0.0264, patient-cluster bootstrap 95% CI [+0.0244, +0.0297] (2000 resamples); sign-consistent in 100.0% of resamples
- direction stability: Spearman(value, SHAP) first visit +0.95; all 563 scans +0.95; all-scan median SHAP diff same split +0.0258 (n 311 vs 252); random patient halves (500): same sign as full-data diff in 100.0%
- importance across the 25 fits (mean|SHAP|, first visit): min 0.0001, median 0.0092, max 0.0472 (unsigned; signed per-fit SHAP not stored)
- Spearman with other top-12 features (first-visit eyes, pairwise complete): 1:-0.22; 2:-0.01; 3:-0.04; 4:-0.12; 5:-0.04; 6:-0.00; 7:-0.07; 8:+0.19; 9:+0.06; 10:+0.08; 11:-0.44
- Spearman with astigmatism (raw value): Astig F (D): -0.01; Astig B (D): -0.03; asym_Astig F (D): +0.11; asym_Astig B (D): +0.04
- Spearman of SHAP of this feature with raw astigmatism: Astig F (D): -0.06; Astig B (D): -0.08; asym_Astig F (D): +0.08; asym_Astig B (D): +0.01

## Astigmatism by label, first-visit eyes (median, IQR)

- Astig F (D): y=0: n 398, median 2.30, IQR 1.20-3.70
- Astig F (D): y=1: n 125, median 2.20, IQR 1.30-3.80
- Astig B (D): y=0: n 398, median 0.50, IQR 0.30-0.80
- Astig B (D): y=1: n 125, median 0.50, IQR 0.40-0.90

## Reading-map sector rank 9 (and 1-10) side shares (fig_reading_map logic)

1. ('EF', 1, 2, 'N'): own 0.0536, fel 0.9300, asym 0.0164; lead column R_fel38 (fel, imp 0.0354); col imps fel 0.0354, own 0.0020, asym 0.0006
2. ('EF', 2, 3, 'N'): own 0.1397, fel 0.5090, asym 0.3513; lead column R_fel42 (fel, imp 0.0181); col imps fel 0.0181, asym 0.0125, own 0.0050
3. ('EB', 2, 3, 'T'): own 0.9183, fel 0.0549, asym 0.0268; lead column R_own59 (own, imp 0.0251); col imps own 0.0251, fel 0.0015, asym 0.0007
4. ('EB', 3, 4, 'S'): own 0.8906, fel 0.0099, asym 0.0996; lead column R_own60 (own, imp 0.0233); col imps own 0.0233, asym 0.0026, fel 0.0003
5. ('EF', 0, 1, 'S'): own 0.0511, fel 0.2274, asym 0.7215; lead column R_asym32 (asym, imp 0.0163); col imps asym 0.0163, fel 0.0051, own 0.0012
6. ('EB', 2, 3, 'N'): own 0.3460, fel 0.0239, asym 0.6301; lead column R_asym58 (asym, imp 0.0136); col imps asym 0.0136, own 0.0075, fel 0.0005
7. ('EF', 3, 4, 'T'): own 0.0800, fel 0.0255, asym 0.8945; lead column R_asym47 (asym, imp 0.0165); col imps asym 0.0165, own 0.0015, fel 0.0005
8. ('EB', 3, 4, 'T'): own 0.7758, fel 0.0124, asym 0.2118; lead column R_own63 (own, imp 0.0115); col imps own 0.0115, asym 0.0031, fel 0.0002
9. ('EF', 3, 4, 'N'): own 0.4342, fel 0.1337, asym 0.4321; lead column R_own46 (own, imp 0.0054); col imps own 0.0054, asym 0.0053, fel 0.0017
10. ('K', 2, 3, 'S'): own 0.1248, fel 0.6906, asym 0.1846; lead column R_fel24 (fel, imp 0.0081); col imps fel 0.0081, asym 0.0022, own 0.0015
