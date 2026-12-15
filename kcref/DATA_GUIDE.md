# Data guide for an analysis agent

What the data files are, where they live, and how to join them, for running descriptive statistics.
This file holds no data. The data files themselves are gitignored and exist only on this machine.

## Privacy rules (binding)

- Work on this machine only. Never upload, paste or send any row-level data to an external service. That includes
  a Claude project, a web tool or an API. Only aggregate numbers (counts, means, AUCs, test results) may leave.
- Use only the **pseudonymised** files in `kcref/data/` below. Key everything by `pid` (patient) and `eid` (eye).
- **Do not open** the source files that carry identities. These are `data/221204_v2/*.xlsx`, `data/**/*.csv`,
  `data/image_scans/` (filenames contain names), and `kcref/data/private_keys.csv` (maps `pid` to real ids).
- Outputs must never contain names, national ids, dates of birth or original filenames. Exact dates (`scan_date`,
  `date`, `cxl_date`, `kp_date`) are row-level: use them only for intervals, and never print them in outputs.

Root: `/mnt5/home/hadar/kv2`. Python: `.venv-gpu/bin/python` (pandas, numpy, scipy, sklearn).

## Files (all in `kcref/data/`)

| File | Shape | One row = | Use |
|---|---|---|---|
| `cohort.parquet` | 962 × 64 | one scan in the study cohort | **Main table.** Label, age, eye, staging inputs and 55 Pentacam numerics |
| `extra_exams.parquet` | 1741 × 61 | an extra exam of a cohort-or-other patient, no label at visit | Training-only exams. Not evaluated |
| `raw_all_exams.parquet` | 11704 × 60 | every exam in the raw export (2624 patients) | Population before inclusion filters |
| `eye_tx.parquet` | 1516 × 6 | one patient-eye | CXL / keratoplasty dates (defines the label) |
| `cohort_report.txt` | text | — | Inclusion funnel counts |
| `decoded_all_meta.parquet`, `decoded_hr_meta.parquet` | 2260 rows | one decoded four-map composite | Row index for the map arrays; `cohort_row` links to `cohort.parquet` (−1 if not in cohort; 962 rows match) |
| `decoded_all.npy` | 2260 × 4 × 58 × 58 | map composite, low resolution | Maps: thickness, front curvature, front elevation, back elevation |
| `decoded_hr.npy` | 2260 × 4 × 145 × 145 | the same maps, high resolution | Same order |
| `emb_R.npy` | 2260 × 96 | per composite (same row order as the meta files) | 96 map measurements (block R): 16 sectors + extras per map |

Not for analysis: `private_keys.csv` (identity key; do not open).

## `cohort.parquet` columns

- **Keys:** `pid` (patient), `eid` (eye), `eye` (`right`/`left`).
- **Label:** `y` = 1 if the eye was ever cross-linked. Scans on or after the CXL date are already excluded.
- **Visit:** `first_visit` (True for the eye's first scan; 535 rows), `visit_idx`, `scan_date`.
- **Do not use as model inputs:** `months_to_cxl`, `visit_idx`, `legacy_row` and `scan_date`. They are fine to use for describing the cohort.
- **Age:** `age` (years at the scan).
- **Numerics (Pentacam):**
  - front surface: `Rf F (mm):` … `Asph. Q F:`, with `Km F (D):` among them;
  - back surface: `Rf B (mm):` … `Asph. Q B:`, with `Rm B (mm):` among them;
  - pachymetry: `Pachy Apex:`, `Pachy Pupil:`, `Pachy Min:` and its position;
  - corneal volume: `C.Vol D 3/5/7/10mm:`;
  - indices: `ISV:`, `IVA:`, `KI:`, `CKI:`, `IHA:`, `IHD:`, `RSagMin:`;
  - pachymetric profile: `D0–D10mm Pachy`, `D2–D10mm Prog`;
  - `KMax Sagittal Front (D)`.
- Fellow-eye values are not stored as columns. Get them by joining the other eye of the same `pid` on the same visit.

## Fixed definitions (use these, do not re-derive)

- **Cohort** (E32, no Km F filter): 962 scans, 535 eyes, 395 patients, 177 positive scans. First visit: 535 eyes, 131 positive.
- **Staging** (`kcref/staging.py`):
  - **A** = `Km F (D):` < 48, 48–53, 53–55, ≥ 55;
  - **B** = `Rm B (mm):` ≥ 5.70, 5.15–5.70, 4.95–5.15, < 4.95;
  - report both.
- **Age groups:** `publication_v2/age_ops.py:age_group`.
- **Primary population:** first-visit eyes (one row per eye). For all-scan statistics, use patient-clustered CIs, because scans of one patient are correlated.
- **Model scores** (out-of-fold, not raw data): `kcref/results/oof/E31_noeng_{noH,H}.npy`.
  - Shape is (5 repeats, 944), with rows aligned to `cohort.parquet`.
  - Take the mean over axis 0.

## Minimal start

```python
import pandas as pd
c = pd.read_parquet('kcref/data/cohort.parquet')
fv = c[c.first_visit]
print(len(c), c.eid.nunique(), c.pid.nunique(), int(c.y.sum()))          # 962 535 395 177
print(fv.groupby('y')[['age', 'Km F (D):', 'Pachy Min:']].describe().T)
```
