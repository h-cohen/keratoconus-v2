"""P values and Table 1 for the manuscript (journal requirement), first-visit eyes, single-visit (noH) model.

Reviewed version of the paper agent's pending_analyses_for_Hadar.py. Changes:
- The age reference uses the report's cross-validated age-only logistic model (same 5 x 5 folds, AUC 0.680), not
  the raw -age ranking.
- Model comparisons give two P values: a patient-cluster bootstrap (10,000 resamples; accounts for two eyes per
  patient, primary) and DeLong's test (standard, treats eyes as independent).
- Comparisons cover every claim in the paper: final vs age only, vs one eye (numeric + map features), and vs both
  eyes numeric only.
Aggregates only. Writes tables/table1.csv, tables/pvalues.csv, tables/clustering.csv.
Usage: python -I publication_v2/pvalues.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).parent
ROOT = OUT.parent
sys.path[:0] = [str(ROOT / 'kcref'), str(OUT)]
from common import DATA, RES  # noqa: E402

N_BOOT = 10000
TABLE1 = [('Age, years', 'age'), ('Km F, D', 'Km F (D):'), ('Kmax, D', 'KMax Sagittal Front (D)'),
          ('Thinnest pachymetry, µm', 'Pachy Min:'), ('Rm B, mm', 'Rm B (mm):')]


def oof(name):
    return np.load(RES / 'oof' / f'{name}.npy').mean(0)


def delong(y, a, b):
    """DeLong test for two correlated AUCs on the same cases: (z, two-sided P)."""
    pos, neg = y == 1, y == 0

    def comps(s):
        x, z = s[pos], s[neg]
        psi = (x[:, None] > z[None, :]) + 0.5 * (x[:, None] == z[None, :])
        return psi.mean(1), psi.mean(0), psi.mean()
    va, wa, A = comps(a)
    vb, wb, B = comps(b)
    sx = np.cov(np.vstack([va, vb]))
    sy = np.cov(np.vstack([wa, wb]))
    S = sx / pos.sum() + sy / neg.sum()
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (A - B) / np.sqrt(var)
    return z, 2 * stats.norm.sf(abs(z))


def boot_p(y, a, b, g, seed=2026):
    """Patient-cluster bootstrap of AUC(a) - AUC(b): (delta, 95% CI, two-sided P)."""
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(g == u) for u in np.unique(g)]
    d = []
    for _ in range(N_BOOT):
        i = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d)
    p = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))
    return roc_auc_score(y, a) - roc_auc_score(y, b), np.percentile(d, [2.5, 97.5]), p


def gee_p(d, col):
    import statsmodels.api as sm
    d = d[[col, 'y', 'pid']].dropna()
    x = sm.add_constant(((d[col] - d[col].mean()) / d[col].std()).rename(col))
    m = sm.GEE(d.y.astype(float), x, groups=d.pid, family=sm.families.Binomial(),
               cov_struct=sm.cov_struct.Exchangeable()).fit()
    return m.pvalues[col]


def main(age_score=None):
    c = pd.read_parquet(DATA / 'cohort.parquet').reset_index(drop=True)
    if age_score is None:
        import build_report as B
        age_score = B.age_only(c)
    sc = {'Final model (both eyes, numeric + map features)': oof('E31_noeng_noH'),
          'Age only': age_score,
          'One eye: numeric + map features': oof('E31_ladder_L2b_noH'),
          'Both eyes: numeric only': oof('E31_ladder_L2_noH')}
    fv = c.first_visit.astype(bool).values
    f = c[fv].copy()
    y, g = f.y.values, f.pid.values
    assert len(f) == 535 and int(y.sum()) == 131  # E32 cohort (no Km F filter)

    # Table 1
    rows = []
    for name, col in TABLE1:
        r = {'variable': name}
        for lab, s in (('not referred', f[f.y == 0][col]), ('referred', f[f.y == 1][col]), ('total', f[col])):
            r[f'{lab}, mean (SD)'] = f'{s.mean():.1f} ({s.std():.1f})'
            r[f'{lab}, median (IQR)'] = f'{s.median():.1f} ({s.quantile(.25):.1f}–{s.quantile(.75):.1f})'
        r['GEE P (patient-clustered)'] = f'{gee_p(f, col):.3g}'
        rows.append(r)
    eye = pd.crosstab(f.eye, f.y)
    rows.append({'variable': 'Right eyes, n (%)',
                 'not referred, mean (SD)': f"{eye.loc['right', 0]} ({eye.loc['right', 0] / eye[0].sum():.0%})",
                 'referred, mean (SD)': f"{eye.loc['right', 1]} ({eye.loc['right', 1] / eye[1].sum():.0%})",
                 'total, mean (SD)': f"{eye.loc['right'].sum()} ({eye.loc['right'].sum() / len(f):.0%})",
                 'GEE P (patient-clustered)': f"{stats.chi2_contingency(eye)[1]:.3g} (χ², eyes)"})
    t1 = pd.DataFrame(rows)

    # clustering
    per = f.groupby('pid').agg(eyes=('y', 'size'), ref=('y', 'sum'))
    clus = pd.DataFrame([{'patients': len(per), 'with two eyes': int((per.eyes == 2).sum()),
                          'with ≥1 referred eye': int((per.ref >= 1).sum()),
                          'with both eyes referred': int((per.ref == 2).sum())}])

    # model AUCs and comparisons
    fin = sc['Final model (both eyes, numeric + map features)'][fv]
    rows = []
    for lab, s in sc.items():
        s = s[fv]
        a = roc_auc_score(y, s)
        rows.append({'comparison': f'{lab}: AUC vs 0.5', 'AUC or ΔAUC': f'{a:.3f}', '95% CI': '',
                     'P, cluster bootstrap': '', 'P, DeLong': '',
                     'P, Mann–Whitney (AUC = 0.5)': f'{stats.mannwhitneyu(s[y == 1], s[y == 0]).pvalue:.2g}'})
    for lab, s in list(sc.items())[1:]:
        d, ci, p = boot_p(y, fin, s[fv], g)
        rows.append({'comparison': f'Final minus {lab}', 'AUC or ΔAUC': f'{d:+.3f}',
                     '95% CI': f'{ci[0]:+.3f} to {ci[1]:+.3f}', 'P, cluster bootstrap': f'{p:.2g}',
                     'P, DeLong': f'{delong(y, fin, s[fv])[1]:.2g}', 'P, Mann–Whitney (AUC = 0.5)': ''})
    pv = pd.DataFrame(rows)

    # sensitivity: one random eye per patient
    rng, auc = np.random.default_rng(2026), []
    ff = f.assign(score=fin)
    for _ in range(1000):
        s = ff.iloc[rng.permutation(len(ff))].drop_duplicates('pid')
        auc.append(roc_auc_score(s.y, s.score))
    sens = (f'One random eye per patient (1000 draws): AUC median {np.median(auc):.3f}, '
            f'2.5–97.5 percentile {np.percentile(auc, 2.5):.3f}–{np.percentile(auc, 97.5):.3f}')

    e = pd.read_parquet(DATA / 'extra_exams.parquet')
    elig = (f'Cohort age range {c.age.min():.0f}–{c.age.max():.0f} y; first-visit eyes < 18 y: {int((f.age < 18).sum())}; '
            f'cohort scans with thinnest pachymetry < 370 µm: {int((c["Pachy Min:"] < 370).sum())}; extra training '
            f'exams with thinnest pachymetry < 370 µm: {int((e["Pachy Min:"] < 370).sum())} of {len(e)}')
    (OUT / 'tables').mkdir(exist_ok=True)
    t1.to_csv(OUT / 'tables' / 'table1.csv', index=False)
    pv.to_csv(OUT / 'tables' / 'pvalues.csv', index=False)
    clus.to_csv(OUT / 'tables' / 'clustering.csv', index=False)
    (OUT / 'tables' / 'pvalue_notes.txt').write_text(sens + '\n' + elig + '\n', encoding='utf-8')
    return dict(table1=t1, pvalues=pv, clustering=clus, sensitivity=sens, eligibility=elig)


if __name__ == '__main__':
    r = main()
    pd.set_option('display.width', 250, 'display.max_columns', 20)
    for k in ('table1', 'clustering', 'pvalues'):
        print(f'\n{k.upper()}\n', r[k].to_string(index=False))
    print('\n' + r['sensitivity'] + '\n' + r['eligibility'])
