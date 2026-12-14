"""Check of Figure 5 panels 1,3,6,9,11,12 (final single-visit model, first-visit eyes with the map). Aggregates only.
Usage: .venv-gpu/bin/python -I publication_v2/check_fig5.py   -> publication_v2/eye_figures/check3_fig5.md"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'kcref'))
import atlas as A  # noqa: E402
import plots as PL  # noqa: E402

E = PL.E
sh, info = PL.load_shap('noH'), PL.cohort_info()
fv, pid, y = info['first'], info['pid'], info['y']
cols = sh['cols']
imp = PL.col_importance(sh, fv)
top = [j for j in np.argsort(imp)[::-1] if cols[j].startswith('R_')][:12]
CH = {1: 3.0, 3: 3.0, 6: 3.0, 9: None, 11: 3.0, 12: 3.0}
rng = np.random.default_rng(2026)
out = []
w = out.append


def valid(j, rows):
    return rows & sh['mask'][:, j] & np.isfinite(sh['raw'][:, j])


def cluster_boot_diff(z, side, p, B=2000):
    """Patient-cluster bootstrap of median(z|side) - median(z|~side)."""
    up = np.unique(p)
    idx = {u: np.flatnonzero(p == u) for u in up}
    d = []
    for _ in range(B):
        s = np.concatenate([idx[u] for u in rng.choice(up, len(up))])
        a, b = z[s][side[s]], z[s][~side[s]]
        if len(a) and len(b):
            d.append(np.median(a) - np.median(b))
    d = np.array(d)
    return np.percentile(d, [2.5, 97.5]), (np.sign(d) == np.sign(np.median(d))).mean()


w('# Check of Figure 5 (E31_noeng_noH), first-visit eyes with the map. Aggregates only.\n')
w('Units: raw values in map units (elevation um; thickness position mm). "asym" = examined (own) minus fellow, in raw units '
  '(kcref/explain.py:raw_values, `np.hstack([o, f, o - f])`; kcref/features.py:block_R same order). '
  'SHAP file `shap` = mean over the 5 CV repeats of the out-of-fold blend SHAP; per-fit signed SHAP is NOT stored.\n')
w('## Top-12 order (recomputed)\n')
for n, j in enumerate(top, 1):
    _, s, rn = E._split(cols[j])
    w(f'{n}. {cols[j]} | {s} | {E._r_label(rn)} | mean|SHAP| {imp[j]:.4f}')
w('')
tj = {n: top[n - 1] for n in CH}
astig = {k: cols.index(k) for k in ['Astig F (D):', 'Astig B (D):', 'asym_Astig F (D):', 'asym_Astig B (D):']}
ageimp = imp[cols.index('age')]
w(f'Age mean|SHAP| {ageimp:.4f}; top-12 R features range {imp[top[-1]]:.4f}-{imp[top[0]]:.4f}. Top 8 columns overall: ' +
  '; '.join(f'{cols[j]} {imp[j]:.3f}' for j in np.argsort(imp)[::-1][:8]) + '\n')

for n, j in tj.items():
    c = cols[j]
    _, s, rn = E._split(c)
    r = valid(j, fv)
    x, z, p, yy = sh['raw'][r, j].astype(float), sh['shap'][r, j], pid[r], y[r]
    ra = valid(j, np.ones(len(fv), bool))
    xa, za, pa = sh['raw'][ra, j].astype(float), sh['shap'][ra, j], pid[ra]
    tx, ty = PL._trend(x, z)
    x0 = A.crossing(tx, ty)
    w(f'\n## Panel {n}: {c} = {E._r_label(rn)} ({s})\n')
    w(f'n first-visit eyes with map {r.sum()} ({yy.sum()} referred, {yy.mean():.3f}); x range p1-p99 '
      f'{np.percentile(x, 1):.3g} to {np.percentile(x, 99):.3g}; median {np.median(x):.3g}; trend crossing {x0:.3g}')
    if n == 9:
        side_sets = [('inside [-0.2,+0.25]', (x >= -0.2) & (x <= 0.25)), ('outside', ~((x >= -0.2) & (x <= 0.25)))]
        sidea = (xa >= -0.2) & (xa <= 0.25)
        side = side_sets[0][1]
        w(f'(also: below -0.2: n {(x < -0.2).sum()}, above +0.25: n {(x > 0.25).sum()})')
        for nm, m in (('below -0.2', x < -0.2), ('above +0.25', x > 0.25)):
            w(f'  {nm}: n {m.sum()}, referred {yy[m].mean():.3f}, median SHAP {np.median(z[m]):+.4f}')
    else:
        side = x >= x0
        side_sets = [(f'x >= {x0:.3g}', side), (f'x < {x0:.3g}', ~side)]
        sidea = xa >= x0
    for nm, m in side_sets:
        w(f'- {nm}: n {m.sum()}, referred fraction {yy[m].mean():.3f}, median SHAP {np.median(z[m]):+.4f}, '
          f'mean SHAP {z[m].mean():+.4f}')
    ci, stab = cluster_boot_diff(z, side, p)
    w(f'- median diff (first {"inside-outside" if n == 9 else "x>=crossing minus below"}) '
      f'{np.median(z[side]) - np.median(z[~side]):+.4f}, patient-cluster bootstrap 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}] '
      f'(2000 resamples); sign-consistent in {stab:.1%} of resamples')
    # stability
    rho = spearmanr(x, z)[0]
    rho_a = spearmanr(xa, za)[0]
    da = np.median(za[sidea]) - np.median(za[~sidea])
    hs = []
    up = np.unique(p)
    for _ in range(500):
        sel = np.isin(p, rng.choice(up, len(up) // 2, replace=False))
        if side[sel].any() and (~side[sel]).any():
            hs.append(np.median(z[sel][side[sel]]) - np.median(z[sel][~side[sel]]))
    hs = np.array(hs)
    w(f'- direction stability: Spearman(value, SHAP) first visit {rho:+.2f}; all {ra.sum()} scans {rho_a:+.2f}; '
      f'all-scan median SHAP diff same split {da:+.4f} (n {sidea.sum()} vs {(~sidea).sum()}); random patient halves (500): '
      f'same sign as full-data diff in {(np.sign(hs) == np.sign(np.median(z[side]) - np.median(z[~side]))).mean():.1%}')
    fi = np.load(PL.RES / 'shap' / 'noH_oof.npz')['fit_imp'][:, j]
    w(f'- importance across the 25 fits (mean|SHAP|, first visit): min {fi.min():.4f}, median {np.median(fi):.4f}, max {fi.max():.4f} '
      '(unsigned; signed per-fit SHAP not stored)')
    # correlations
    w('- Spearman with other top-12 features (first-visit eyes, pairwise complete): ' + '; '.join(
        f'{m}:{spearmanr(sh["raw"][fv, j], sh["raw"][fv, k], nan_policy="omit")[0]:+.2f}'
        for m, k in zip(range(1, 13), top) if k != j))
    w('- Spearman with astigmatism (raw value): ' + '; '.join(
        f'{nm} {spearmanr(sh["raw"][r, j], sh["raw"][r, k], nan_policy="omit")[0]:+.2f}' for nm, k in astig.items()
        if np.isfinite(sh['raw'][r, k]).any()))
    w('- Spearman of SHAP of this feature with raw astigmatism: ' + '; '.join(
        f'{nm} {spearmanr(z, sh["raw"][r, k], nan_policy="omit")[0]:+.2f}' for nm, k in astig.items()
        if np.isfinite(sh['raw'][r, k]).any()))

w('\n## Astigmatism by label, first-visit eyes (median, IQR)\n')
for nm in ['Astig F (D):', 'Astig B (D):']:
    k = astig[nm]
    for yv in (0, 1):
        v = sh['raw'][fv & (y == yv), k].astype(float)
        v = v[np.isfinite(v)]
        w(f'- {nm} y={yv}: n {len(v)}, median {np.median(v):.2f}, IQR {np.percentile(v, 25):.2f}-{np.percentile(v, 75):.2f}')

w('\n## Reading-map sector rank 9 (and 1-10) side shares (fig_reading_map logic)\n')
vals, tab = A.sector_importance(sh, fv)
for k, sec in enumerate(sorted(vals, key=vals.get, reverse=True)[:10], 1):
    d = tab[tab.sector == sec].sort_values('imp', ascending=False)
    tot = d.imp.sum()
    sh_ = {s: d[d.side == s].imp.sum() / tot for s in A.SIDE_LAB}
    big = d.iloc[0]
    w(f'{k}. {sec}: ' + ', '.join(f'{s} {v:.4f}' for s, v in sh_.items()) + f'; lead column {big.col} ({big.side}, imp {big.imp:.4f})'
      f'; col imps ' + ', '.join(f'{r.side} {r.imp:.4f}' for r in d.itertuples()))
Path(HERE / 'eye_figures' / 'check3_fig5.md').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
