"""Build publication_v2/report.html: the methods and results note for the final model.

Every number is recomputed from the logged artefacts (kcref/results/experiments.csv and kcref/results/oof/*.npy),
so re-running this script after new work updates the report. Aggregate statistics only: no names, ids, dates of
birth or original filenames. Writes report.html (self-contained, figures embedded), tables/*.csv, figures/*.png,
and the context pack (context_pack.py).

Structure (user decision 2026-12-06): the main report and every figure meant for the paper show the single-visit
model only (internal name noH). The variant that adds the fellow eye's treatment history (internal name H) has its
own appendix (E). Models are named in plain words (style.LAB); no rung codes.
Usage: python -I publication_v2/build_report.py
"""
import base64
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent
sys.path[:0] = [str(ROOT / 'kcref'), str(OUT)]
import plots as PL  # noqa: E402
import diagrams as DG  # noqa: E402
import age_ops as AO  # noqa: E402
import atlas as AT  # noqa: E402
import howto as HT  # noqa: E402
import cases as CS  # noqa: E402
import pvalues as PV  # noqa: E402
from common import DATA, RES  # noqa: E402
from evaluate import cluster_boot_auc, paired_delta  # noqa: E402
from radiomics import names as r_names  # noqa: E402
from staging import stage_A, stage_B  # noqa: E402

S = PL.S
LAB, SHORT = S.LAB, S.SHORT
ARMS = ('noH', 'H')
FINAL = {a: f'E31_noeng_{a}' for a in ARMS}  # E31 adoption: no derived indices
MEMBERS = {'xgb': 'XGBoost', 'lgbm_bag': 'LightGBM (5-seed bag)', 'lr_en': 'Elastic-net logistic'}


def oof(name):
    p = np.load(RES / 'oof' / f'{name}.npy')
    return p.mean(0) if p.ndim > 1 else p


def ci(y, p, g):
    if len(np.unique(y)) < 2 or y.sum() < 3:
        return np.nan, np.nan, np.nan
    lo, hi = cluster_boot_auc(y, p, g)
    return roc_auc_score(y, p), lo, hi


def fmt(a, lo, hi):
    return '—' if np.isnan(a) else f'{a:.3f} [{lo:.3f}–{hi:.3f}]'


def fd(d):
    """Paired delta (d, (lo, hi), p) as text."""
    return f'{d[0]:+.3f} [{d[1][0]:+.3f}, {d[1][1]:+.3f}]'


def age_only(coh):
    """Age-only logistic reference on the same 962 scans and the same 5 x 5 folds (seeds 2026-2030)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    y, g, x = coh.y.values, coh.pid.values, coh[['age']].values
    o = np.zeros((5, len(coh)))
    for r in range(5):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=2026 + r).split(x, y, g):
            o[r, te] = LogisticRegression().fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    return o.mean(0)


def img(path, howto=True):
    """Embed a saved PNG (figures/) in the self-contained report, followed by its 'how to read it' note
    (howto.py); already-built HTML passes through."""
    if isinstance(path, str) and path.lstrip().startswith('<'):
        return path
    path = Path(path)
    return (f'<img alt="{path.stem}" src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}">'
            + (HT.box(path.stem) if howto else ''))


def table(df, cls=''):
    return df.to_html(index=False, escape=True, border=0, classes=cls, na_rep='—')


def save_tab(df, name):
    df.to_csv(S.tab(name), index=False)
    return df


class Ctx:
    """Everything the sections share: cohort, label, groups, scores of every model, staging and SHAP."""
    def __init__(self):
        self.coh = pd.read_parquet(DATA / 'cohort.parquet')
        c = self.coh
        self.y, self.g, self.fv = c.y.values, c.pid.values, c.first_visit.values.astype(bool)
        self.log = pd.read_csv(RES / 'experiments.csv').drop_duplicates('name', keep='last').set_index('name')
        self.pa = age_only(c)
        self.P = {a: oof(FINAL[a]) for a in ARMS}
        self.rung = {(r, a): oof(f'E31_ladder_{r}_{a}') for r in ('L1', 'L2b', 'L2') for a in ARMS}
        self.stage = {'A': stage_A(c), 'B': stage_B(c), 'age_group': AO.age_group(c.age.values)}
        self.info = PL.cohort_info()
        self.info['age_group'] = AO.age_group(self.info['age'])
        self.shs = {a: PL.load_shap(a) for a in ARMS}

    def models(self, a='noH'):
        """The models compared in the paper, plain names -> pooled OOF scores (for arm a)."""
        return {LAB['age']: self.pa, LAB['L2b']: self.rung[('L2b', a)], LAB['L2']: self.rung[('L2', a)],
                LAB[a]: self.P[a]}

    def curves(self, arms=('noH',)):
        """ROC money plot: age only, one eye (numeric + map features), final model(s)."""
        c = {LAB[a]: (self.P[a], S.C[a], '-') for a in arms}
        if arms == ('noH',):
            c[LAB['L2b']] = (self.rung[('L2b', 'noH')], S.C['L2b'], (0, (4, 2)))
        c[LAB['age']] = (self.pa, S.C['age'], (0, (1, 1.5)))
        return c


# ------------------------------------------------------------------------------------------------ results
def results(X, arms):
    """Headline AUC table, ROC, paired comparisons, members, AUC by visit scope (for `arms`)."""
    y, g, fv = X.y, X.g, X.fv
    out = {}
    rows = []
    sc = {}
    for a in arms:
        sc[LAB[a]] = X.P[a]
    if arms == ('noH',):
        sc[LAB['L2b']] = X.rung[('L2b', 'noH')]
        sc[LAB['L2']] = X.rung[('L2', 'noH')]
    sc[LAB['age']] = X.pa
    for lab, p in sc.items():
        rows.append({'model': lab, 'AUC, first visit [95% CI]': fmt(*ci(y[fv], p[fv], g[fv])),
                     'AUC, all scans [95% CI]': fmt(*ci(y, p, g))})
    for a in arms:
        r = X.log.loc[FINAL[a]]
        rows[[i for i, q in enumerate(rows) if q['model'] == LAB[a]][0]]['per-repeat AUC, all scans (mean ± SD)'] = \
            f'{r.auc_rep_mean:.3f} ± {r.auc_rep_sd:.3f}'
    out['head'] = save_tab(pd.DataFrame(rows), 'headline.csv')
    out['roc'] = PL.fig_roc(y, g, fv, X.curves(arms))
    rows = []
    for a in arms:
        comp = [(LAB['age'], X.pa), (LAB['L2b'], X.rung[('L2b', a)]), (LAB['L2'], X.rung[('L2', a)]),
                ('Same model with 11 derived indices (E28)', oof(f'E28_{a}_blend'))]
        if a == 'H':
            comp.insert(0, (LAB['noH'], X.P['noH']))
        for lab, q in comp:
            d1 = paired_delta(y[fv], X.P[a][fv], q[fv], g[fv])
            d0 = paired_delta(y, X.P[a], q, g)
            rows.append({'model': SHORT[a], 'minus': lab, 'ΔAUC first visit [95% CI]': fd(d1),
                         'ΔAUC all scans [95% CI]': fd(d0), 'P(Δ > 0), first visit': f'{d1[2]:.3f}'})
    out['deltas'] = save_tab(pd.DataFrame(rows), 'paired_deltas.csv')
    rows = []
    for a in arms:
        for k, lab in MEMBERS.items():
            r = X.log.loc[f'E28_{a}_{k}']
            rows.append({'model': SHORT[a], 'member': lab, 'AUC first visit': fmt(r.auc_first, r.auc_first_lo, r.auc_first_hi),
                         'AUC all scans': fmt(r.auc, r.auc_lo, r.auc_hi)})
    out['members'] = save_tab(pd.DataFrame(rows), 'members.csv')
    rows = []
    for a in arms:
        for lab, m in (('first visit (one per eye)', fv), ('follow-up visits only', ~fv), ('all scans', np.ones(len(y), bool))):
            rows.append({'model': SHORT[a], 'scans': lab, 'n': int(m.sum()), 'referred': int(y[m].sum()),
                         'patients': len(set(g[m])), 'AUC [95% CI]': fmt(*ci(y[m], X.P[a][m], g[m]))})
    out['scope'] = save_tab(pd.DataFrame(rows), 'auc_by_scope.csv')
    return out


def strata_table(X, arms):
    y, g, fv = X.y, X.g, X.fv
    lab = {'A': ('A (Km F, D)', PL.STAGE_LAB['A']), 'B': ('B (Rm B, mm)', PL.STAGE_LAB['B']),
           'age_group': ('age group (years)', AO.AGE_LAB)}
    rows = []
    for k, (sname, names) in lab.items():
        for j, l in names.items():
            m = (X.stage[k] == j) & fv
            row = {'stratification': sname, 'stratum': f'{j}: {l}', 'eyes': int(m.sum()), 'referred': int(y[m].sum())}
            for a in arms:
                row[f'AUC {SHORT[a]} [95% CI]'] = fmt(*ci(y[m], X.P[a][m], g[m]))
            row['AUC age only'] = fmt(*ci(y[m], X.pa[m], g[m]))
            rows.append(row)
    return save_tab(pd.DataFrame(rows), 'strata.csv')


def stage_figs(X, arms):
    """Final model(s) by stage A, B and age group (SE whiskers); returns the figures and the per-stage tables."""
    y, g, fv = X.y, X.g, X.fv
    dfs = {}
    for k in ('A', 'B', 'age_group'):
        sc = {LAB[a]: X.P[a][fv] for a in arms}
        dfs[k] = save_tab(PL.stage_auc(y[fv], sc, X.stage[k][fv], g[fv]), f'stage_auc_final_{k}.csv')
    if arms == ('noH',):
        main = PL.fig_stage_auc_final({k: dfs[k] for k in ('A', 'B')})
        age = PL.fig_stage_auc_final({'age_group': dfs['age_group']}, 'stage_auc_final_age')
        return main, age, dfs
    figs = [PL.fig_stage_auc(dfs[k], k, f'stage_auc_final_{k}') for k in ('A', 'B', 'age_group')]
    return figs, None, dfs


def stage_all_models(X):
    """Appendix F: AUC per stage for every compared model (single visit)."""
    y, g, fv = X.y, X.g, X.fv
    html = ''
    for k, title in (('A', 'Stage A (Km F)'), ('B', 'Stage B (Rm B)'), ('age_group', 'Age group')):
        sc = {lab: p[fv] for lab, p in X.models('noH').items()}
        df = save_tab(PL.stage_auc(y[fv], sc, X.stage[k][fv], g[fv]), f'stage_auc_{k}.csv')
        html += f'<h3>{title}</h3>' + img(PL.fig_stage_auc(df, k))
    return html


def ladder(X, arms):
    y, g, fv = X.y, X.g, X.fv
    lad, dl = [], []
    for a in arms:
        o = {'L2b': X.rung[('L2b', a)], 'L2': X.rung[('L2', a)], 'final': X.P[a]}
        for r, p in o.items():
            lad.append(dict(arm=a, rung=r, **dict(zip(('auc', 'lo', 'hi'), ci(y[fv], p[fv], g[fv])))))
        for s0, s1 in (('L2b', 'final'), ('L2', 'final')):
            d = paired_delta(y[fv], o[s1][fv], o[s0][fv], g[fv])
            dl.append(dict(arm=a, step=f'{s0}→{s1}', d=d[0], lo=d[1][0], hi=d[1][1], p_gt0=d[2]))
    lad, dl = pd.DataFrame(lad), pd.DataFrame(dl)
    fig = PL.fig_ladder(lad, dl, roc_auc_score(y[fv], X.pa[fv]))
    t = dl.assign(model=dl.arm.map(SHORT), step=dl.step.map(PL.STEP_LABEL),
                  **{'ΔAUC [95% CI]': [f'{r.d:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]' for r in dl.itertuples()]})
    return fig, t[['model', 'step', 'ΔAUC [95% CI]', 'p_gt0']].rename(columns={'p_gt0': 'P(Δ > 0)'}), dl


def age_parts(X, arms):
    y, g, fv = X.y, X.g, X.fv
    grp = X.stage['age_group']
    scores = {}
    for a in arms:
        for r in ('age', 'L2b', 'L2', 'final'):
            scores[(a, LAB[r])] = X.pa if r == 'age' else X.P[a] if r == 'final' else X.rung[(r, a)]
    adj = AO.age_adjusted_table(y, g, fv, grp, scores)
    t = adj.assign(model=adj.arm.map(SHORT), **{
        'crude AUC [95% CI]': [fmt(r.auc, r.lo, r.hi) for r in adj.itertuples()],
        'age-adjusted AUC [95% CI]': [fmt(r.auc_within, r.lo_within, r.hi_within) for r in adj.itertuples()]})
    cols = (['model'] if len(arms) > 1 else []) + ['method', 'crude AUC [95% CI]', 'age-adjusted AUC [95% CI]']
    return AO.fig_age_adjusted(adj), t[cols], adj


def operating(X, arms):
    y, g, fv = X.y, X.g, X.fv
    sc = {LAB[a]: X.P[a] for a in arms}
    if arms == ('noH',):
        sc[LAB['L2b']] = X.rung[('L2b', 'noH')]
    sc[LAB['age']] = X.pa
    curves = X.curves(arms)
    thr = {a: X.P[a] for a in arms}
    ops = AO.operating_table(y, g, fv, sc)
    fig = AO.fig_operating(y, g, fv, curves, thr)
    pr = pd.read_csv(S.tab('precision_recall.csv'))
    pr = pd.DataFrame({'model': pr.method, 'average precision [95% CI]': [fmt(r.ap, r.lo, r.hi) for r in pr.itertuples()],
                       'prevalence': pr.prevalence.round(3)})
    allm = np.ones(len(y), bool)
    with S.all_scans():
        ops_all = AO.operating_table(y, g, allm, sc)
        fig_all = AO.fig_operating(y, g, allm, curves, thr)
    return dict(fig=fig, fig_all=fig_all, pr=pr, ops=ops, ops_all=ops_all)


def ops90(o, n_first, n_all):
    """Operating points at sensitivity 0.90, both scopes, one table."""
    rows = []
    for t, lab in ((o['ops'], f'first visit ({n_first} eyes)'), (o['ops_all'], f'all scans ({n_all}, all visits)')):
        t = t[t['target sensitivity'] == '0.90'].drop(columns='target sensitivity')
        rows.append(t.rename(columns=lambda c: 'flagged' if c.endswith(' flagged') else c).assign(scope=lab))
    return pd.concat(rows)[['scope', 'method', 'sensitivity', 'specificity [95% CI]', 'PPV', 'NPV', 'flagged']].rename(
        columns={'method': 'model'})


# ------------------------------------------------------------------------------------------------ map features
def r_dictionary():
    desc = {'r': 'mean of the map on ring {a}–{b} mm, quadrant {q}', 'ext_val': 'extremum value',
            'ext_x': 'extremum x (mm, nasal +)', 'ext_y': 'extremum y (mm, superior +)',
            'ext_r': 'extremum distance from map centre (mm)', 'IminusS': 'inferior − superior mean, 2–4 mm annulus',
            'NminusT': 'nasal − temporal mean, 2–4 mm annulus', 'sd3': 'standard deviation within 3 mm'}
    mp = {'T': 'thickness (µm)', 'K': 'sagittal front curvature (D)', 'EF': 'front elevation vs BFS (µm)',
          'EB': 'back elevation vs BFS (µm)'}
    rows = []
    for n in r_names():
        m, rest = n.split('_', 1)
        if n.startswith('T_prog') or n == 'T_ratio31':
            d = ('ratio (3 mm − thinnest) / (1 mm − thinnest)' if n == 'T_ratio31' else
                 f'mean thickness on a {n[-1]} mm ring (±0.25 mm) around the thinnest point minus the thinnest value')
            rows.append({'feature': n, 'map': mp['T'], 'definition': d})
            continue
        if rest.startswith('r') and rest[1:3].isdigit():
            a, b, q = rest[1], rest[2], rest.split('_')[1]
            d = desc['r'].format(a=a, b=b, q={'S': 'superior', 'I': 'inferior', 'N': 'nasal', 'T': 'temporal'}[q])
        else:
            d = desc[rest]
            if rest.startswith('ext'):
                d = d.replace('extremum', 'thinnest point' if m == 'T' else 'maximum')
        rows.append({'feature': n, 'map': mp[m], 'definition': d})
    return save_tab(pd.DataFrame(rows), 'r_features.csv')


def decoding_check(X):
    """Agreement between map features computed from the decoded image and the scanner's own numbers for the same
    scan (cohort scans with the map): evidence that the decoding recovers physical values."""
    emb = np.load(DATA / 'emb_R.npy')
    meta = pd.read_parquet(DATA / 'decoded_hr_meta.parquet')
    names = r_names()
    j = {n: names.index(n) for n in names}
    row = {int(c): i for i, c in enumerate(meta.cohort_row.values) if c >= 0}
    idx = np.array(sorted(row))
    E = emb[[row[i] for i in idx]]
    c = X.coh.iloc[idx]
    pairs = [('Thinnest thickness (µm)', E[:, j['T_ext_val']], c['Pachy Min:'].values, 'Pachy Min'),
             ('Central thickness, mean of 0–1 mm sectors (µm)', E[:, [j[f'T_r01_{q}'] for q in 'SINT']].mean(1),
              c['Pachy Apex:'].values, 'Pachy Apex'),
             ('Thinnest point distance from centre (mm)', E[:, j['T_ext_r']],
              np.hypot(c['Pachy Min Pos X:'].values, c['Pachy Min Pos Y:'].values), 'Pachy Min position'),
             ('Maximum front curvature within 4 mm (D)', E[:, j['K_ext_val']], c['KMax Sagittal Front (D)'].values,
              'KMax')]
    rows = []
    for lab, a, b, ref in pairs:
        ok = np.isfinite(a) & np.isfinite(b)
        rows.append({'map feature': lab, 'scanner value': ref, 'scans': int(ok.sum()),
                     'Pearson r': f'{np.corrcoef(a[ok], b[ok])[0, 1]:.3f}',
                     'median difference (map − scanner)': f'{np.median(a[ok] - b[ok]):+.2f}',
                     'median |difference|': f'{np.median(np.abs(a[ok] - b[ok])):.2f}'})
    return save_tab(pd.DataFrame(rows), 'decoding_check.csv')


def map_features_section(X, lad_dl):
    """§7: what the map features are, how they are computed, why they are used, and what they add."""
    sh = X.shs['noH']
    fv = X.fv
    srcs = PL.group_importance(sh, fv)
    tot = sum(v for v in srcs.values() if np.isfinite(v))
    share = (srcs.get('own_maps', 0) + srcs.get('fellow_maps', 0)) / tot
    top = pd.read_csv(S.tab('shap_top_noH.csv'))
    n_map = int(top.column.str.startswith('R_').sum())
    d = lad_dl.set_index(['arm', 'step'])
    dm = d.loc[('noH', 'L2→final')]
    chk = decoding_check(X)
    return f"""<p><b>Why.</b> The Pentacam export gives about 55 <i>summary</i> numbers per eye (keratometry, thinnest
pachymetry and its position, the topographic indices ISV, IVA, KI, CKI, IHA, IHD, the pachymetric progression profile).
Each summarises the whole cornea. Keratoconus is a <i>regional</i> disease: the cone is usually inferior or
inferotemporal, posterior elevation and focal thinning change before the summary indices do, and asymmetry between the
two eyes is an early sign. The four colour maps hold this regional information, but they are exported only as images.
The <b>map features</b> turn each map into a fixed set of physically meaningful numbers (µm, dioptres, mm) on a standard
grid, so that the model can use <i>where</i> a change is, and the explanations can point back to a place on the cornea.
We chose fixed, hand-defined measurements rather than a learned image embedding (a neural network) on purpose: every
feature has a name, a unit and a location, the same formula is applied to every eye, nothing is fitted to the label,
and the SHAP explanations in §16–§17 and Appendix C can be read as "front elevation, 1–2 mm nasal, fellow eye" instead
of an anonymous embedding dimension. These features are new to this analysis: they are not part of the scanner
export and were not used in the earlier single-eye paper.</p>
<p><b>How, step by step.</b></p>
<ol>
<li><b>Decode the image to physical values (§6).</b> Each "4 Maps Selectable" composite holds thickness, sagittal
front curvature, front elevation and back elevation (both elevations relative to the best-fit sphere), each with its
own 31-step colour bar. Every pixel gets the value of the nearest colour in that image's own bar; text and symbols
become missing. The result is a 145 × 145 grid per map (0.069 mm per cell), centred on the corneal vertex.</li>
<li><b>Put both eyes in one orientation.</b> Left eyes are mirrored, so for every eye +x is nasal and +y superior.
This makes "nasal" and "inferior" mean the same thing in right and left eyes.</li>
<li><b>Measure, per map, within the central 8 mm (radius ≤ 4 mm):</b>
<ul>
<li><b>Sector means (64):</b> the mean of the map in each of 16 sectors, 4 rings (0–1, 1–2, 2–3, 3–4 mm radius) ×
4 quadrants (superior 45°–135°, inferior −135° to −45°, nasal |θ| ≤ 45°, temporal |θ| &gt; 135°), for each of the 4
maps. These say <i>where</i> the cornea is thin, steep or elevated.</li>
<li><b>Extremum (16):</b> value, x, y and distance from the centre of the thinnest point (thickness) or the maximum
(curvature, front and back elevation). These locate the cone.</li>
<li><b>Asymmetry (8):</b> inferior − superior and nasal − temporal mean on the 2–4 mm annulus, per map. Inferior
steepening and elevation are classic keratoconus signs.</li>
<li><b>Spread (4):</b> the standard deviation of each map within 3 mm: how irregular the central cornea is.</li>
<li><b>Thickness rise (4):</b> mean thickness on rings of radius 1, 2 and 3 mm (± 0.25 mm) around the thinnest
point, minus the thinnest value, and the 3 mm / 1 mm ratio: how sharply the cornea thins toward the cone.</li>
</ul></li>
<li><b>Quality rule.</b> A region is missing when more than 30% of its cells could not be decoded.</li>
<li><b>Both eyes.</b> The same 96 measurements are computed for the fellow eye's same-day maps. The model receives
three copies: scanned eye, fellow eye, and scanned − fellow (inter-eye asymmetry), 288 columns, standardised inside each
training fold. Two flags record whether each eye's map exists.</li>
</ol>
<p>The full list of 96 measurements is Appendix B. The figure shows the geometry on the cohort's mean maps.</p>
{img(PL.fig_r_schematic(X.info))}
<p><b>Does the decoding recover real values?</b> Some map features have a direct counterpart among the scanner's own
numbers for the same scan. Agreement (cohort scans):</p>
{table(chk)}
<p>Thinnest-point values and positions are read from a colour scale with 20 µm steps and a 0.07 mm grid, so small
offsets are expected; the near-identical ranking (Pearson r) is what matters for a model.</p>
<p><b>What they add.</b> Adding map features to both eyes' numeric data raises the first-visit AUC by
{dm.d:+.3f} [{dm.lo:+.3f}, {dm.hi:+.3f}] (paired, §15). Map features carry {share:.0%} of the model's total SHAP
attribution, and {n_map} of the 20 most-used features are map features (§16). Their main role is explanatory: they tell
the clinician <i>where</i> on which cornea the model sees risk (§17 and Appendix C).</p>"""


# ------------------------------------------------------------------------------------------------ explanations
def shap_sections(X, arms=('noH',)):
    info, shs = X.info, {a: X.shs[a] for a in arms}
    out = {}
    out['sources'] = PL.fig_sources(shs, info)
    out['bee'] = {a: PL.fig_beeswarm(X.shs[a], info, a) for a in arms}
    out['dep'] = {a: PL.fig_dependence(X.shs[a], info, a) for a in arms}
    out['cornea'] = {a: (PL.fig_cornea(X.shs[a], info, a), PL.fig_cornea(X.shs[a], info, a, True)) for a in arms}
    out['stage_shap'] = [PL.fig_stage_shap(shs, info, k) for k in ('A', 'B', 'age_group')]
    out['robust'] = {a: PL.fig_robustness(X.shs[a], info, a) for a in arms}
    out['pairs'] = PL.fig_pairs(shs, info)
    out['pair_tab'] = PL.pair_table(shs, info)
    out['age_shap'] = AO.fig_age_shap(shs, info)
    return out


def atlas_html(X, arm='noH'):
    """Appendix C: clinical reading atlas (aggregate figures)."""
    info, sh = X.info, X.shs[arm]
    figs = dict(read=AT.fig_reading_map(sh, info, arm), gal=AT.fig_r_gallery(sh, info, arm),
                **{by: AT.fig_atlas(sh, info, arm, by) for by in ('label', 'stageA', 'stageB', 'age')})
    rm = pd.read_csv(S.tab(f'reading_map_{arm}.csv'))
    rg = pd.read_csv(S.tab(f'reading_guide_{arm}.csv'))
    tab_read = rm[['rank', 'map', 'location', 'leading_side', 'direction', 'rho_leading', 'share_own', 'share_fel',
                   'share_asym']].rename(columns={'share_own': 'share scanned', 'share_fel': 'share fellow',
                                                  'share_asym': 'share scanned − fellow', 'rho_leading': 'ρ'})
    tab_guide = rg[['rank', 'feature', 'side', 'direction', 'trend_zero_crossing', 'median_referred',
                    'median_not_referred', 'n_eyes']].rename(columns={
                        'trend_zero_crossing': 'SHAP trend crosses 0 at', 'median_referred': 'median, referred',
                        'median_not_referred': 'median, not referred'})
    top3 = '; '.join(f'{r.map.lower()} {r.location} (mostly {r.leading_side}, {r.direction})' for r in rm.head(3).itertuples())
    by_map = rm.groupby('map').importance.sum().sort_values(ascending=False)
    return figs, rm, f"""<div class="box"><b>How to read this appendix.</b> The figures answer two clinical questions about
the final model: <i>where on the cornea</i> its decision is made, and <i>which direction</i> of each corneal
measurement raises the referral score. Importance = mean |SHAP| of a region, summed over the scanned eye, the fellow
eye and the scanned − fellow difference. Superior is up and nasal is right in every dartboard (left eyes mirrored).
<b>Short version:</b> look first at {top3}. By map, the ten leading sectors are
{", ".join(f"{m.lower()} {100 * v / by_map.sum():.0f}%" for m, v in by_map.items())} of their combined importance.</div>
<h3>C.1 Where to look: the ten leading corneal sectors</h3>
{img(figs['read'])}{table(tab_read.round(2), 'small')}
<h3>C.2 The twelve leading map features, one by one</h3>
<p>Each panel plots a map feature (x, in the map unit) against its SHAP value (y; above 0 raises the referral score).
The dashed line marks where the rolling median crosses 0. These reading points are descriptive: learned on this
cohort, interacting with the other features, and not validated clinical thresholds.</p>
{img(figs['gal'])}{table(tab_guide.round(3), 'small')}
<h3>C.3 Does the place to look change with the patient?</h3>
<p>Colour is each sector's share of its group's total sector importance; the group total is printed beside each row.</p>
<h4>By referral status</h4>{img(figs['label'])}
<h4>By stage A (Km F)</h4>{img(figs['stageA'])}
<h4>By stage B (Rm B)</h4>{img(figs['stageB'])}
<h4>By age group (§21)</h4>{img(figs['age'])}
<h3>C.4 What referred corneas look like on average</h3>
{img(PL.fig_mean_maps(info, PL.r_table(sh, info), maps=('T', 'K', 'EF', 'EB'), name='cornea_mean_maps_all'))}"""


def allscans_html(X):
    """Appendix D: every explanation figure over all 962 scans (all visits), single-visit model."""
    y, fv = X.y, X.fv
    sh = X.shs['noH']
    i1, i2 = PL.col_importance(sh, fv), PL.col_importance(sh, np.ones(len(y), bool))
    rho = pd.Series(i1).corr(pd.Series(i2), method='spearman')
    r1, r2 = (-i1).argsort().argsort() + 1, (-i2).argsort().argsort() + 1
    cmp = pd.DataFrame([{'feature': PL.E.label(sh['cols'][j]), 'rank, all scans': int(r2[j]), 'rank, first visit': int(r1[j]),
                         'mean |SHAP|, all scans': i2[j], 'mean |SHAP|, first visit': i1[j]}
                        for j in sorted(set(np.argsort(-i1)[:15]) | set(np.argsort(-i2)[:15]), key=lambda j: r2[j])])
    save_tab(cmp, 'shap_scope_compare.csv')
    ia = PL.all_scans(X.info)
    with S.all_scans():
        bee, dep = PL.fig_beeswarm(sh, ia, 'noH'), PL.fig_dependence(sh, ia, 'noH')
        cor = (PL.fig_cornea(sh, ia, 'noH'), PL.fig_cornea(sh, ia, 'noH', True))
        stg = [PL.fig_stage_shap({'noH': sh}, ia, k) for k in ('A', 'B', 'age_group')]
        age = AO.fig_age_shap({'noH': sh}, ia)
        read, gal = AT.fig_reading_map(sh, ia, 'noH'), AT.fig_r_gallery(sh, ia, 'noH')
        atl = [AT.fig_atlas(sh, ia, 'noH', by) for by in ('label', 'stageA', 'stageB', 'age')]
    return f"""<div class="box">The main text explains the model on <b>first-visit eyes</b> (one scan per eye,
{int(fv.sum())} eyes), the pre-declared primary population. This appendix recomputes the explanation figures over
<b>all {len(y)} cohort scans</b> ({int((~fv).sum())} are follow-up scans of eyes already in the first-visit set), with
the same out-of-fold SHAP values; only the rows averaged change. Spearman ρ between the per-column importances of the
two scopes: {rho:.3f}. Robustness across fits (§19) and matched pairs (§20) are defined on first-visit eyes only.</div>
<h3>D.1 Feature ranks: all scans vs first visit</h3>
<p>Union of the top 15 features of each scope, ordered by the all-scans rank.</p>{table(cmp.round(4), 'small')}
<h3>D.2 Top features and dependence</h3>{img(bee)}{img(dep)}
<h3>D.3 Where on the cornea</h3>{img(cor[0])}{img(cor[1])}
<h3>D.4 Explanations by stage and age</h3>{''.join(img(q) for q in stg)}{img(age)}
<h3>D.5 Clinical reading atlas</h3>{img(read)}{img(gal)}{''.join(img(q) for q in atl)}"""


# ------------------------------------------------------------------------------------------------ appendix E
def history_html(X):
    """Appendix E: the variant with the fellow eye's treatment history, side by side with the single-visit model."""
    y, fv = X.y, X.fv
    with S.history():
        r = results(X, ARMS)
        sf, _, _ = stage_figs(X, ARMS)
        lfig, ltab, _ = ladder(X, ARMS)
        afig, atab, _ = age_parts(X, ARMS)
        o = operating(X, ARMS)
        sx = shap_sections(X, ARMS)
        flow = DG.fig_dataflow(history=True)
        figs, _, _ = atlas_html(X, 'H')
    sv = pd.read_csv(S.tab('shap_sources.csv').with_name('shap_sources_withH.csv'))
    hv = sv[(sv.arm == 'H') & (sv.group == S.SRC_LABEL['H'])].mean_abs_shap
    d = r['deltas']
    dh = d[(d.model == SHORT['H']) & (d.minus == LAB['noH'])].iloc[0]
    return f"""<div class="box"><b>What this appendix is.</b> The main report uses only what the Pentacam measures at one
visit (both eyes and age). A second variant adds 5 columns from the clinic's treatment sheet: whether the
<i>fellow</i> eye was cross-linked or grafted <b>strictly before</b> the visit date, and how long ago. This is clinical
history, not a scanner measurement, so it is reported here, apart from the main results, side by side with the
single-visit model. Same cohort, folds, learners and evaluation. First-visit AUC
{fmt(*ci(y[fv], X.P['H'][fv], X.g[fv]))} vs {fmt(*ci(y[fv], X.P['noH'][fv], X.g[fv]))} for the single-visit model
(paired Δ {dh['ΔAUC first visit [95% CI]']}).
The history block carries a mean |SHAP| of {float(hv.iloc[0]) if len(hv) else float('nan'):.2f}; a treated fellow
eye <i>lowers</i> the referral score (a second eye is not referred by default because the first was treated).
Leakage is prevented by the strict "before the visit date" rule; the label and the history come from the same sheet,
which must be stated in any use of this variant.</div>
<h3>E.1 Inputs</h3>
<table><tr><th>column</th><th>definition</th></tr>
<tr><td>fellow_cxl_before_visit</td><td>1 if the other eye had CXL before the visit date</td></tr>
<tr><td>years_since_fellow_cxl</td><td>time since that CXL, in years</td></tr>
<tr><td>fellow_kp_before_visit</td><td>1 if the other eye had keratoplasty before the visit date</td></tr>
<tr><td>fellow_cxl_unknown</td><td>the CXL cell is filled but has no parsable date; never treated as past</td></tr>
<tr><td>fellow_tx_missing</td><td>the patient is not in the sheet; the other columns are then missing</td></tr></table>
<p>In the cohort, 247 of 962 scans have a fellow eye cross-linked before the visit.</p>
{img(flow)}
<h3>E.2 Discrimination</h3>{table(r['head'], 'hl')}{img(r['roc'])}{table(r['deltas'])}
<p>Blend members (E28 set, all columns):</p>{table(r['members'])}{table(r['scope'])}
<h3>E.3 By stage and age</h3>{''.join(img(q) for q in sf)}
<h3>E.4 Where the gain comes from</h3>{img(lfig)}{table(ltab)}
<h3>E.5 More than age?</h3>{img(afig)}{table(atab)}
<h3>E.6 Operating characteristics</h3>{img(o['fig'])}{table(o['pr'])}{table(ops90(o, int(fv.sum()), len(y)))}
<h3>E.7 What the model uses</h3>{img(sx['sources'])}{img(sx['bee']['H'])}{img(sx['dep']['H'])}
{img(sx['robust']['H'])}{''.join(img(q) for q in sx['stage_shap'])}{img(sx['age_shap'])}
<h3>E.8 Where on the cornea</h3>{img(sx['cornea']['H'][0])}{img(sx['cornea']['H'][1])}{img(figs['read'])}{img(figs['gal'])}
<h3>E.9 Matched pairs</h3>{img(sx['pairs'])}{table(sx['pair_tab'])}"""


def e32_sensitivity():
    """E32 (2026-12-15): first-visit AUC of the key models on the earlier cohort (Km F <= 55 filter; logged runs with
    n == 944) beside the current cohort (last logged run). Read from experiments.csv only."""
    log = pd.read_csv(RES / 'experiments.csv')
    lab = {'E31_noeng_noH': S.LAB['final'], 'E31_ladder_L2b_noH': S.LAB['L2b'], 'E31_ladder_L2_noH': S.LAB['L2'],
           'E28_noH_blend': 'Final model with the 11 derived indices (E28)'}
    rows = []
    for nm, lb in lab.items():
        d = log[log.name == nm]
        old, new = d[d.n == 944].iloc[-1], d.iloc[-1]
        f = lambda r: f'{r.auc_first:.3f} [{r.auc_first_lo:.3f}–{r.auc_first_hi:.3f}]'
        rows.append({'model': lb, 'earlier cohort, Km F ≤ 55 (944 scans)': f(old),
                     f'current cohort, no Km F filter ({int(new.n)} scans)': f(new)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ executive summary
def exec_summary(X, R, lad_dl, adj, ops_t, pv, st):
    y, g, fv, coh = X.y, X.g, X.fv, X.coh
    fin = roc_auc_score(y[fv], X.P['noH'][fv])
    A = adj.set_index(['arm', 'method'])
    d = lad_dl.set_index(['arm', 'step'])
    dd = lambda s: f"{d.loc[('noH', s)].d:+.3f} [{d.loc[('noH', s)].lo:+.3f}, {d.loc[('noH', s)].hi:+.3f}]"
    rm = pd.read_csv(S.tab('reading_map_noH.csv'))
    look = ''.join(f'<li><b>{r.map}</b>, {r.location} ({r.leading_side}): {r.direction}</li>' for r in rm.head(5).itertuples())
    p = pv.set_index('comparison')
    pa = p.loc[f'Final minus {LAB["age"]}']
    p1 = p.loc[f'Final minus {LAB["L2b"]}']
    o90 = ops_t.iloc[0]
    sA = st['A'].set_index('stage')
    ps = R['pair_tab'].iloc[0]
    key = f"""<div class="box"><b>Key findings</b> (first visit, {int(fv.sum())} eyes, single-visit model)<ol>
<li><b>Discrimination.</b> AUC {fmt(*ci(y[fv], X.P['noH'][fv], g[fv]))}, against
{roc_auc_score(y[fv], X.pa[fv]):.3f} for age alone (ΔAUC {pa['AUC or ΔAUC']}, P {pa['P, cluster bootstrap']}) and
{roc_auc_score(y[fv], X.rung[('L2b', 'noH')][fv]):.3f} for one eye's numeric + map features (P {p1['P, cluster bootstrap']}).</li>
<li><b>The fellow eye carries the gain.</b> Adding the fellow eye to a one-eye model (numeric + map features):
ΔAUC {dd('L2b→final')}. Adding map features to both eyes' numeric data: {dd('L2→final')}.</li>
<li><b>Across disease stages.</b> AUC {sA.loc[1].auc:.2f} in stage A1 (Km F &lt; 48 D, {int(sA.loc[1].n)} eyes),
{sA.loc[2].auc:.2f} in A2 and {sA.loc[3].auc:.2f} in A3: the model works in early disease, where referral is hardest.</li>
<li><b>More than age.</b> Comparing only eyes of the same age group, the final model keeps an AUC of
{A.loc[('noH', LAB['final'])].auc_within:.3f}; a one-eye model falls to {A.loc[('noH', LAB['L2b'])].auc_within:.3f}.</li>
<li><b>Matched pairs.</b> In {int(ps['matched pairs'])} pairs matched on stage, Km F and age, the final model orders
{ps['ordered correctly, final']} correctly, against {ps['ordered correctly, one eye (numeric + map features)']} for the
one-eye model (sign test P {ps['sign test P (two-sided)']}).</li>
<li><b>Where it looks.</b> Elevation maps dominate: front elevation nasal in the fellow eye and back elevation of the
scanned eye (ES.7).</li>
<li><b>Operating point.</b> At sensitivity {o90.sensitivity:.2f}, specificity {o90['specificity [95% CI]']}; the model
flags {o90.flagged} first-visit eyes.</li></ol></div>"""
    hd = R['head']
    return key, f"""<div class="box"><b>In one paragraph.</b> From a single Pentacam visit (both eyes' numeric
parameters and four maps, and age) the model predicts whether a keratoconic eye will be referred for corneal
cross-linking. In {len(y)} scans of {coh.eid.nunique()} eyes ({coh.pid.nunique()} patients, {int(y.sum())} referred
scans), cross-validated by patient, it reaches a first-visit ROC-AUC of <b>{fin:.3f}</b>, against
{roc_auc_score(y[fv], X.pa[fv]):.3f} for age alone and {roc_auc_score(y[fv], X.rung[('L2b', 'noH')][fv]):.3f} for one
eye's numeric and map features. The gain comes from the <b>fellow eye</b>. Within an age group the model still
separates referred eyes (age-adjusted AUC {A.loc[('noH', LAB['final'])].auc_within:.3f}). SHAP explanations point to the
elevation maps, read through new <b>map features</b>: 96 fixed measurements per eye computed from the four maps (§7).</div>
{key}
<h3>ES.1 Data: from exports to the analysis cohort</h3>
<p>Every scan passes the same inclusion filters; extra exams (no maps) are used for training only, never scored.</p>
{img(OUT / 'figures' / 'diagram_filtering.png')}
<h3>ES.2 The model</h3>
<p>Both eyes of one visit → numeric parameters (171 columns) + 96 map features per eye (288 columns: scanned, fellow,
scanned − fellow) → three learners (XGBoost, LightGBM bag, elastic-net logistic regression) tuned inside each training
fold → equal-weight rank blend. Evaluation: 5-fold patient-grouped CV × 5 repeats, patient-cluster bootstrap CIs.</p>
{img(OUT / 'figures' / 'diagram_dataflow.png')}
<h3>ES.3 Final results</h3>
{table(hd, 'hl')}
{img(R['roc'])}
<p><b>P values</b> (first visit; journal requirement). ΔAUC = final model minus the comparator. Primary P: patient-cluster
bootstrap (10,000 resamples), which respects two eyes per patient; DeLong's test is given for reference.</p>
{table(pv[pv.comparison.str.startswith('Final minus')].drop(columns='P, Mann–Whitney (AUC = 0.5)'))}
<p><b>By visit scope.</b> First visit is the primary population; follow-up visits are harder and fewer.</p>
{table(R['scope'])}
<h3>ES.4 Where the gain comes from: the fellow eye</h3>
<p>Same learners and folds, refitted on nested input sets. Adding the fellow eye to a one-eye model: {dd('L2b→final')}.
Adding map features to both eyes' numeric data: {dd('L2→final')}.</p>
{img(R['ladder'])}
<h3>ES.5 Performance across disease stages and beyond age</h3>
{img(R['stage_main'])}
{img(R['age_adj'])}
<h3>ES.6 What the model uses (SHAP)</h3>
<p>The 20 most-used inputs and the direction of their effect (first visit; the same ranking holds over all scans,
Appendix D).</p>
{img(R['bee'])}
<h3>ES.7 Where on the cornea to look</h3>
<p>The five leading corneal sectors for the referral decision (first visit):</p><ol>{look}</ol>
{img(R['read'])}
<p><b>A real example.</b> One referred eye and its not-referred match (same stage, nearly identical Km F and age),
the pair the model separates most clearly, with the sectors the model uses outlined.</p>
{img(R['examples'])}
<p><b>The twelve leading map features.</b> Map features are new to this analysis: computed from the decoded maps,
not exported by the scanner. How they are computed and why is in §7; the full list in Appendix B.</p>
{img(R['gal'])}
<h3>ES.8 Operating point</h3>
<p>At sensitivity 0.90 (thresholds set on the same out-of-fold scores, so descriptive), for first-visit eyes and for
every scan of the cohort (all visits; a threshold set over all scans):</p>
{table(ops_t)}
{img(R['op'])}
{img(R['op_all'], False)}
<div class="box warn"><b>Caveats.</b> One centre, retrospective; the label is the clinic's referral decision, not
progression. The model was selected and evaluated on cross-validation of the same cohort (no external or held-out set).
SHAP describes what the model uses, not causes. A variant with the fellow eye's treatment history is in Appendix E.</div>"""


# ------------------------------------------------------------------------------------------------ main
def main():
    X = Ctx()
    y, g, fv, coh = X.y, X.g, X.fv, X.coh
    (OUT / 'tables').mkdir(exist_ok=True)
    R = results(X, ('noH',))
    st_main, st_age, st = stage_figs(X, ('noH',))
    strata = strata_table(X, ('noH',))
    lfig, ltab, lad_dl = ladder(X, ('noH',))
    afig, atab, adj = age_parts(X, ('noH',))
    o = operating(X, ('noH',))
    ops_t = ops90(o, int(fv.sum()), len(y))
    sx = shap_sections(X)
    pv_all = PV.main(age_score=X.pa)
    pv = pv_all['pvalues']
    figs, rm, atlas = atlas_html(X)
    examples = CS.fig_examples()
    grp = X.stage['age_group']
    R.update(ladder=lfig, stage_main=st_main, age_adj=afig, bee=sx['bee']['noH'], read=figs['read'],
             examples=examples, gal=figs['gal'], op=o['fig'], op_all=o['fig_all'], pair_tab=sx['pair_tab'])
    _, exs = exec_summary(X, R, lad_dl, adj, ops_t, pv, st)
    mapsec = map_features_section(X, lad_dl)
    hist = history_html(X)
    allsc = allscans_html(X)
    appF = stage_all_models(X)
    devrec = OUT / 'dev_record.html'
    sv = pd.read_csv(S.tab('shap_sources.csv'))
    body = TEMPLATE.format(
        exec=exs, date=dt.date.today().isoformat(), n=len(y), pos=int(y.sum()), n_pat=coh.pid.nunique(),
        n_eye=coh.eid.nunique(), n_first=int(fv.sum()), pos_first=int(y[fv].sum()),
        age_mean=f'{coh.age.mean():.1f}', age_sd=f'{coh.age.std():.1f}', age_min=int(coh.age.min()),
        age_max=int(coh.age.max()), noH_first=f'{X.log.loc[FINAL["noH"]].auc_first:.3f}',
        filter_img=img(DG.fig_filtering()), filter_cohort=table(DG.funnel_tables()['cohort']),
        filter_extra=table(DG.funnel_tables()['extra']), flow_img=img(DG.fig_dataflow()),
        mapfeatures=mapsec, e32sens=table(e32_sensitivity()),
        head=table(R['head'], 'hl'), roc=img(R['roc']),
        pvalues=table(pv), table1=table(pv_all['table1'], 'small'), clustering=table(pv_all['clustering']),
        sens=pv_all['sensitivity'], elig=pv_all['eligibility'],
        deltas=table(R['deltas']), members=table(R['members']), scope=table(R['scope']),
        operating=(img(o['fig']) + table(o['pr']) + table(o['ops']) +
                   f'<h4>All scans ({len(y)} scans, all visits)</h4><p>The same analysis over every cohort scan; the '
                   'threshold is set over all scans, and CIs are patient-cluster bootstrap.</p>' +
                   img(o['fig_all'], False) + table(o['ops_all'])),
        strata_img=img(st_main) + img(st_age), strata=table(strata, 'small'),
        ladder=img(lfig) + table(ltab),
        shap=img(sx['sources']) + table(sv.round(4), 'small') + img(sx['bee']['noH']) + img(sx['dep']['noH']),
        cornea=(img(sx['cornea']['noH'][0]) + img(sx['cornea']['noH'][1]) +
                img(PL.fig_mean_maps(X.info, PL.r_table(X.shs['noH'], X.info))) + img(examples)),
        stage_shap=''.join(img(q) for q in sx['stage_shap']),
        robust=img(sx['robust']['noH']) + table(pd.read_csv(S.tab('shap_top_noH.csv'))[
            ['rank', 'feature', 'abcd', 'source', 'mean_abs_shap']].round(4), 'small'),
        pairs=img(sx['pairs']) + table(sx['pair_tab']),
        age_first=f'{roc_auc_score(y[fv], X.pa[fv]):.3f}',
        age_cohort=img(AO.fig_age_cohort(X.info)) + table(AO.age_cohort_table(X.info).round(3), 'small'),
        age_auc=img(st_age) + img(AO.fig_age_roc(y, g, fv, {'noH': X.P['noH']}, grp)),
        age_adj=img(afig) + table(atab), age_shap=img(sx['age_shap']),
        devrec=devrec.read_text(encoding='utf-8') if devrec.exists() else '',
        rdict=table(r_dictionary(), 'small'), atlas=atlas, allscans=allsc, history=hist, stage_all=appF)
    (OUT / 'report.html').write_text(body, encoding='utf-8')
    print('wrote', OUT / 'report.html')
    import context_pack
    context_pack.main()


TEMPLATE = open(Path(__file__).parent / 'report_template.html', encoding='utf-8').read() if (
    Path(__file__).parent / 'report_template.html').exists() else ''

if __name__ == '__main__':
    sys.exit(main())
