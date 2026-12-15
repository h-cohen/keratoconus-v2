"""Publication figures for the final model (E29). Every function draws from stored artefacts (OOF scores, SHAP files)
and writes the numbers behind the figure to tables/. Aggregates only; individual-eye figures live in cases.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Patch, Wedge
from sklearn.metrics import roc_auc_score, roc_curve

import style as S

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kcref'))
from evaluate import cluster_boot_auc  # noqa: E402
import radiomics  # noqa: E402

S.apply()
TAB = S.OUT / 'tables'
STAGE_LAB = {'A': {1: '< 48', 2: '48–53', 3: '53–55', 4: '≥ 55'},
             'B': {1: '≥ 5.70', 2: '5.15–5.70', 3: '4.95–5.15', 4: '< 4.95'}}
STAGE_TITLE = {'A': 'Stage A (Km F, D)', 'B': 'Stage B (Rm B, mm)'}


def auc_ci(y, p, g):
    """(AUC, lo, hi) with patient-cluster bootstrap; NaNs when a class is missing."""
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    lo, hi = cluster_boot_auc(y, p, g)
    return roc_auc_score(y, p), lo, hi


def boot_se(y, p, g, n=1000, seed=0):
    """Patient-cluster bootstrap standard error of the AUC (resamples missing a class are skipped)."""
    rng = np.random.default_rng(seed)
    pids = np.unique(g)
    rows = {u: np.flatnonzero(g == u) for u in pids}
    out = []
    for _ in range(n):
        i = np.concatenate([rows[u] for u in rng.choice(pids, len(pids))])
        if 0 < y[i].sum() < len(i):
            out.append(roc_auc_score(y[i], p[i]))
    return float(np.std(out, ddof=1)) if len(out) > 20 else np.nan


def stage_auc(y, scores, stage, groups, min_class=10):
    """AUC per stage and method. lo/hi: 95% CI (only with >= min_class referred and not referred; `small` otherwise);
    se: bootstrap standard error, reported for every stage that has at least 2 referred and 2 not-referred eyes."""
    rows = []
    for name, p in scores.items():
        for k in (1, 2, 3, 4):
            m = stage == k
            pos, n = int(y[m].sum()), int(m.sum())
            small = pos < min_class or n - pos < min_class
            a = auc_ci(y[m], p[m], groups[m]) if n else (np.nan,) * 3
            se = boot_se(y[m], p[m], groups[m]) if pos >= 2 and n - pos >= 2 else np.nan
            rows.append(dict(method=name, stage=k, n=n, pos=pos, auc=a[0], lo=np.nan if small else a[1],
                             hi=np.nan if small else a[2], se=se, small=small))
    return pd.DataFrame(rows)


METHOD_COL = {S.LAB['age']: S.C['age'], S.LAB['L2b']: S.C['L2b'], S.LAB['L2']: S.C['L2'], S.LAB['noH']: S.C['noH'],
              S.LAB['H']: S.C['H'], S.LAB['L1']: S.C['L1']}


def framed(ax, grid='both'):
    """Full thin frame + light grid (the AUC figures' look)."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.7)
        sp.set_color('#4A4A4A')
    ax.grid(axis=grid, color=S.C['grid'], lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(direction='in', top=False, right=False)


def shades(hex_, n=4):
    """n steps of one hue from light to the full colour (ordinal stages)."""
    from matplotlib.colors import to_rgb
    c = np.array(to_rgb(hex_))
    return [tuple(1 - (1 - c) * t) for t in np.linspace(0.38, 1.0, n)]


def fig_stage_auc(df, staging, name=None, suptitle=None):
    """One panel per method; bars = first-visit AUC per stage, CI whiskers, AUC printed above; hatched = too few eyes
    for a CI (< 10 referred or < 10 not referred)."""
    methods = [m for m in METHOD_COL if m in set(df.method)] + [m for m in df.method.unique() if m not in METHOD_COL]
    if len(methods) > 2:
        fig, axes = plt.subplots(2, 2, figsize=(S.W2, 5.0), sharey=True)
    else:
        fig, axes = plt.subplots(1, len(methods), figsize=(S.W2 * (0.5 if len(methods) == 1 else 1), 2.6),
                                 sharey=True, squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(methods):]:
        ax.axis('off')
    for ax, m, letter in zip(axes, methods, 'abcd'):
        S.panel_letter(ax, letter, x=-0.12, y=1.03)
        d = df[df.method == m].set_index('stage')
        base = METHOD_COL.get(m, S.C['mute'])
        cols = shades(base)
        framed(ax, 'y')
        ax.axhline(0.5, color='#9A9A9A', lw=0.8, ls=(0, (1, 2)), zorder=1)
        if d.auc.isna().all():
            ax.text(2.5, 0.65, 'pending', ha='center', color=S.C['mute'], fontsize=7)
        for k in (1, 2, 3, 4):
            r = d.loc[k]
            if np.isnan(r.auc):
                ax.text(k, 0.03, 'n/a', ha='center', va='bottom', fontsize=6, color=S.C['mute'])
                continue
            ax.bar(k, r.auc, width=0.62, color='white' if r.small else cols[k - 1], edgecolor='#333333',
                   hatch='////' if r.small else None, lw=0.7, zorder=2)
            if r.small:
                ax.bar(k, r.auc, width=0.62, color='none', edgecolor=cols[k - 1], hatch='////', lw=0, zorder=2)
            if np.isfinite(r.se):
                ax.errorbar(k, r.auc, yerr=r.se, fmt='none', ecolor='#333333', lw=0.7, capsize=2.2, zorder=3)
            top = min(r.auc + (r.se if np.isfinite(r.se) else 0), 1.0)
            ax.text(k, top + 0.018, f'AUC = {r.auc:.2f}', ha='center', va='bottom', fontsize=6.3, fontweight='bold',
                    color=S.C['ink'])
        word = 'Group' if staging == 'age_group' else 'Stage'
        ax.set_xticks([1, 2, 3, 4], [f'{STAGE_LAB[staging][k]}\n({word} {k})\n{int(d.loc[k].pos)}/{int(d.loc[k].n)}'
                                     for k in (1, 2, 3, 4)], fontsize=6.3)
        ax.set(ylim=(0, 1.1), xlim=(0.4, 4.6))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_title(m, loc='center', color=base, fontsize=8)
    for ax in (axes[::2] if len(methods) > 2 else axes[:1]):
        ax.set_ylabel('ROC-AUC, first visit (± 1 SE)')
    for ax in axes[:len(methods)]:
        ax.text(1.008, 0.5, 'Random', ha='left', va='center', fontsize=5.6, color='#8A8A8A',
                transform=ax.get_yaxis_transform(), clip_on=False)
    fig.text(0.5, -0.015, f'{STAGE_TITLE[staging]}  ·  under each bar: range, '
             f'{"group" if staging == "age_group" else "stage"}, referred / eyes  ·  '
             'whisker: ± 1 patient-bootstrap SE  ·  hatched: < 10 referred or < 10 not referred (interpret with caution)',
             ha='center', fontsize=6.2, color=S.C['mute'])
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha='left', fontsize=8.5, fontweight='bold', color=S.C['ink'])
    fig.tight_layout(w_pad=1.5, h_pad=1.8)
    return S.save(fig, name or f'stage_auc_{staging}')


STAGE_PLAIN = {'A': 'By front keratometry stage (Km F)', 'B': 'By back-surface curvature stage (Rm B)',
               'age_group': 'By age group'}


def fig_stage_auc_final(dfs, name='stage_auc_final'):
    """Final model only: AUC per stage with ± 1 bootstrap SE, one panel per staging. dfs: {staging: stage_auc df}."""
    fig, axes = plt.subplots(1, len(dfs), figsize=(S.W2, 2.55), sharey=True, squeeze=False)
    col = S.C['noH']
    cols = shades(col)
    for ax, (staging, df), letter in zip(axes[0], dfs.items(), 'abc'):
        d = df.set_index('stage')
        framed(ax, 'y')
        ax.axhline(0.5, color='#9A9A9A', lw=0.8, ls=(0, (1, 2)), zorder=1)
        for k in (1, 2, 3, 4):
            r = d.loc[k]
            if np.isnan(r.auc):
                ax.text(k, 0.03, 'n/a\n(no referred\neyes)' if r.pos == 0 else 'n/a', ha='center', va='bottom',
                        fontsize=5.6, color=S.C['mute'])
                continue
            ax.bar(k, r.auc, width=0.62, color='white' if r.small else cols[k - 1], edgecolor='#333333',
                   hatch='////' if r.small else None, lw=0.7, zorder=2)
            if r.small:
                ax.bar(k, r.auc, width=0.62, color='none', edgecolor=cols[k - 1], hatch='////', lw=0, zorder=2)
            if np.isfinite(r.se):
                ax.errorbar(k, r.auc, yerr=r.se, fmt='none', ecolor='#333333', lw=0.8, capsize=2.4, zorder=3)
            ax.text(k, min(r.auc + (r.se if np.isfinite(r.se) else 0), 1.0) + 0.02, f'{r.auc:.2f}', ha='center',
                    va='bottom', fontsize=6.5, fontweight='bold')
        word = 'Group' if staging == 'age_group' else 'Stage'
        ax.set_xticks([1, 2, 3, 4], [f'{word} {k}\n{STAGE_LAB[staging][k]}\n{int(d.loc[k].pos)}/{int(d.loc[k].n)}'
                                     for k in (1, 2, 3, 4)], fontsize=6.2)
        ax.set(ylim=(0, 1.1), xlim=(0.4, 4.6))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_title(STAGE_PLAIN[staging] + (' (D)' if staging == 'A' else ' (mm)' if staging == 'B' else ' (years)'),
                     loc='center', fontsize=7.6)
        S.panel_letter(ax, letter, x=-0.14, y=1.03)
    axes[0][0].set_ylabel('ROC-AUC, final model (± 1 SE)')
    fig.text(0.5, -0.03, f'{S.W["scope"].capitalize()}; under each bar: stage, range, referred / eyes. Whisker: ± 1 '
             'patient-bootstrap SE. Hatched: < 10 referred or < 10 not referred (few eyes, interpret with caution).',
             ha='center', fontsize=6.1, color=S.C['mute'])
    fig.tight_layout(w_pad=1.5)
    return S.save(fig, name)


FPR = np.linspace(0, 1, 201)


def roc_band(y, p, g, n=1000, seed=0):
    """Mean ROC (TPR on a fixed FPR grid) with a 95% patient-cluster bootstrap band."""
    rng = np.random.default_rng(seed)
    pids = np.unique(g)
    rows = {u: np.flatnonzero(g == u) for u in pids}
    out = []
    for _ in range(n):
        i = np.concatenate([rows[u] for u in rng.choice(pids, len(pids))])
        if len(np.unique(y[i])) < 2:
            continue
        f, t, _ = roc_curve(y[i], p[i])
        out.append(np.interp(FPR, f, t))
    out = np.array(out)
    f, t, _ = roc_curve(y, p)
    tp = np.interp(FPR, f, t)
    tp[0] = 0
    return tp, np.percentile(out, 2.5, 0), np.percentile(out, 97.5, 0)


def fig_roc(y, g, fv, curves, name='roc_final', suptitle=None):
    """ROC, all scans and first visit, with 95% patient-cluster bootstrap bands for the shaded curves.
    curves: {label: (score, colour, linestyle)}; solid curves get a band, dashed / dotted references do not."""
    fig, axes = plt.subplots(1, 2, figsize=(S.W2, 3.45))
    rows = []
    for ax, (title, m), letter in zip(axes, [(f'All scans ({len(y)})', np.ones(len(y), bool)),
                                             (f'First visit ({int(fv.sum())} eyes)', fv)], 'ab'):
        framed(ax)
        ax.plot([0, 1], [0, 1], color='#9A9A9A', lw=0.8, ls=(0, (1, 2)), zorder=1)
        for lab, (p, col, ls) in curves.items():
            a, lo, hi = auc_ci(y[m], p[m], g[m])
            if ls == '-':
                tp, blo, bhi = roc_band(y[m], p[m], g[m])
                ax.fill_between(FPR, blo, bhi, color=col, alpha=0.14, lw=0, zorder=2)
                ax.plot(FPR, tp, color=col, lw=1.9, zorder=4, solid_capstyle='round',
                        label=f'{lab}   AUC = {a:.3f} [{lo:.3f}–{hi:.3f}]')
            else:
                f, t, _ = roc_curve(y[m], p[m])
                ax.plot(f, t, color=col, ls=ls, lw=1.1, zorder=3, label=f'{lab}   AUC = {a:.3f} [{lo:.3f}–{hi:.3f}]')
            rows.append(dict(scope=title, method=lab, auc=a, lo=lo, hi=hi))
        ax.set(xlim=(0, 1), ylim=(0, 1.005), xlabel='False positive rate (1 − specificity)',
               ylabel='True positive rate (sensitivity)', aspect='equal')
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_title(title, loc='center')
        lg = ax.legend(loc='lower right', fontsize=5.7, handlelength=2.2, frameon=True, fancybox=False,
                       edgecolor='#CCCCCC', framealpha=0.95, borderpad=0.6)
        lg.get_frame().set_linewidth(0.5)
        S.panel_letter(ax, letter, x=-0.2, y=1.02)
    fig.text(0.5, -0.01, 'Shaded: 95% patient-cluster bootstrap band (1000 resamples); AUC with 95% CI.', ha='center',
             fontsize=6.2, color=S.C['mute'])
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha='left', fontsize=8.5, fontweight='bold', color=S.C['ink'])
    fig.tight_layout(w_pad=2.5)
    pd.DataFrame(rows).to_csv(S.tab(('roc.csv' if name == 'roc_final' else f'{name}.csv')), index=False)
    return S.save(fig, name)


def legend_sources(ax, keys, **kw):
    ax.legend(handles=[Patch(color=S.SRC[k], label=S.SRC_LABEL[k]) for k in keys], **kw)


# ---------------------------------------------------------------- cornea geometry (radiomics.py conventions)
QUAD_DEG = {'N': (-45, 45), 'S': (45, 135), 'T': (135, 225), 'I': (225, 315)}  # +x nasal, +y superior
MAP_EXTENT = (radiomics.X.min(), radiomics.X.max(), radiomics.Y.min(), radiomics.Y.max())  # imshow, origin='upper'


def dartboard(ax, values, vmax, cmap=S.SEQ, vmin=0.0, edge='white'):
    """16 ring x quadrant sectors (rings 0-1 ... 3-4 mm) coloured by values[(r0, r1, quad)]; missing = light grey.
    Returns the patches (gid 'r{r0}{r1}_{q}')."""
    cm, nm = plt.get_cmap(cmap), Normalize(vmin, vmax)
    out = []
    for r0 in range(4):
        for q, (t0, t1) in QUAD_DEG.items():
            v = values.get((r0, r0 + 1, q))
            w = Wedge((0, 0), r0 + 1, t0, t1, width=1, facecolor='#EEEEEE' if v is None else cm(nm(v)),
                      edgecolor=edge, lw=0.8, gid=f'r{r0}{r0 + 1}_{q}')
            ax.add_patch(w)
            out.append(w)
    ax.set(xlim=(-4.4, 4.4), ylim=(-4.4, 4.4), aspect='equal')
    ax.axis('off')
    return out


def map_centroid_mm(a):
    """Value-weighted centroid (x, y) in mm of a 145 x 145 map, in radiomics.grid coordinates."""
    w = np.nan_to_num(np.asarray(a, float))
    return float((w * radiomics.X).sum() / w.sum()), float((w * radiomics.Y).sum() / w.sum())


# ---------------------------------------------------------------- SHAP summaries
import explain as E  # noqa: E402
from common import DATA, RES  # noqa: E402
from staging import stage_A, stage_B  # noqa: E402

FAMILY_LABEL = {'own_num': 'Scanned eye, numeric', 'fel_num': 'Fellow eye, numeric',
                'asym_num': 'Scanned − fellow, numeric', 'R_own': 'Scanned eye, map features',
                'R_fel': 'Fellow eye, map features', 'R_asym': 'Scanned − fellow, map features',
                'age': 'Age', 'flags': 'Map availability', 'H': 'Fellow-eye treatment history'}
SRC_ORDER = ['own_num', 'own_maps', 'fellow_num', 'fellow_maps', 'age', 'flags', 'H']


def cohort_info():
    coh = pd.read_parquet(DATA / 'cohort.parquet')
    return dict(y=coh.y.values, first=coh.first_visit.values.astype(bool), pid=coh.pid.values,
                A=stage_A(coh), B=stage_B(coh), km=coh['Km F (D):'].values, age=coh.age.values)


def all_scans(info):
    """Cohort info with every scan selected as the explanation rows (key 'first' is the row mask the SHAP figures use)."""
    return dict(info, first=np.ones(len(info['y']), bool))


def load_shap(arm):
    z = np.load(RES / 'shap' / f'{arm}_oof.npz', allow_pickle=False)
    return prepare({k: z[k] for k in z.files})


def prepare(sh):
    """Adds cols (list), mask (R availability) and the masked SHAP Zm (unavailable map attributions set to 0)."""
    sh = dict(sh)
    sh['cols'] = [str(c) for c in sh['cols']]
    j = [sh['cols'].index('has_fellow_image'), sh['cols'].index('own_image')]
    sh['mask'] = E.r_mask(sh['cols'], np.nan_to_num(sh['raw'][:, j]))
    sh['Zm'] = np.where(sh['mask'], sh['shap'], 0.0)
    return sh


def col_importance(sh, rows):
    """Mean |SHAP| per column over `rows`, counting only rows where the column's map exists."""
    m = sh['mask'] & rows[:, None]
    return np.abs(sh['Zm'][rows]).sum(0) / np.maximum(m.sum(0), 1)


def group_importance(sh, rows, key=E.source):
    """Mean |sum of SHAP within group| over `rows` with at least one available column of the group."""
    keys = np.array([key(c) for c in sh['cols']])
    out = {}
    for k in dict.fromkeys(keys):
        j = keys == k
        r = rows & sh['mask'][:, j].any(1)
        out[k] = float(np.abs(sh['Zm'][r][:, j].sum(1)).mean()) if r.any() else np.nan
    return out


def fig_sources(shs, info):
    """E2a: (a) information sources, (b) the 9 encoded families; mean |grouped SHAP|, first visit, noH vs H."""
    fv = info['first']
    fig, axes = plt.subplots(1, 2, figsize=(S.W2, 2.7), gridspec_kw=dict(width_ratios=[1, 1.1]))
    rows = []
    for ax, key, order, lab, letter, title in (
            (axes[0], E.source, SRC_ORDER, S.SRC_LABEL, 'a', 'Information source'),
            (axes[1], E.family, list(FAMILY_LABEL), FAMILY_LABEL, 'b', 'Encoded feature family')):
        imp = {a: group_importance(sh, fv, key) for a, sh in shs.items()}
        order = [k for k in order if any(k in v for v in imp.values())]
        arms = list(shs)
        order = sorted(order, key=lambda k: imp[arms[0]].get(k, imp[arms[-1]].get(k, 0)))
        yy = np.arange(len(order))
        offs = {1: (0,), 2: (0.19, -0.19)}[len(arms)]
        for a, off in zip(arms, offs):
            v = [imp[a].get(k, np.nan) for k in order]
            ax.barh(yy + off, v, height=0.36 if len(arms) == 2 else 0.6, color=S.C[a], label=S.SHORT[a], zorder=2)
            for k, x in zip(order, v):
                rows.append(dict(view=title, group=lab[k], arm=a, mean_abs_shap=x))
        ax.set_yticks(yy, [lab[k] for k in order])
        framed(ax, 'x')
        ax.set_xlabel(f'Mean |SHAP| (member-standardised), {S.W["scope"]}')
        ax.set_title(title)
        ax.tick_params(axis='y', length=0)
        S.panel_letter(ax, letter, x=-0.5 if letter == 'a' else -0.45)
    if len(shs) > 1:
        axes[0].legend(loc='lower right', handlelength=1)
    fig.tight_layout(w_pad=3)
    pd.DataFrame(rows).to_csv(S.tab('shap_sources.csv'), index=False)
    return S.save(fig, 'shap_sources')


def _swarm_y(x, width=0.36, nb=40):
    """Vertical offsets that spread points by local density (simple beeswarm)."""
    if len(x) < 2:
        return np.zeros(len(x))
    b = np.digitize(x, np.linspace(x.min(), x.max(), nb))
    off = np.zeros(len(x))
    for k in np.unique(b):
        i = np.flatnonzero(b == k)
        n = len(i)
        off[i] = (np.arange(n) - (n - 1) / 2) / max(n, 1) * min(1, n / 12) * 2 * width
    return off


def fig_beeswarm(sh, info, arm, top=20):
    """E2b: top features, one dot per first-visit eye; colour = feature value percentile; chip = Belin ABCD."""
    fv = info['first']
    imp = col_importance(sh, fv)
    idx = np.argsort(imp)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(S.W2 * 0.78, 4.6))
    cm = plt.get_cmap(S.DIV)
    rows = []
    for yi, j in enumerate(idx):
        r = fv & sh['mask'][:, j]
        x, v = sh['shap'][r, j], sh['raw'][r, j]
        ok = np.isfinite(v)
        pct = np.full(len(v), 0.5)
        pct[ok] = (pd.Series(v[ok]).rank(pct=True)).values
        o = np.argsort(np.abs(x))
        ax.scatter(x[o], yi + _swarm_y(x)[o], c=cm(pct[o]), s=3.2, lw=0, alpha=0.9, rasterized=True, zorder=2)
        rows.append(dict(rank=top - yi, feature=E.label(sh['cols'][j]), column=sh['cols'][j],
                         abcd=E.abcd(sh['cols'][j]), source=E.source(sh['cols'][j]), mean_abs_shap=imp[j]))
    ax.axvline(0, color=S.C['mute'], lw=0.6, zorder=1)
    ax.set_yticks(range(len(idx)), [E.label(sh['cols'][j]) for j in idx], fontsize=6.4)
    for yi, j in enumerate(idx):
        t = E.abcd(sh['cols'][j])
        ax.annotate(t if t != 'other' else '·', xy=(0, yi), xycoords=('axes fraction', 'data'), xytext=(-3, 0),
                    textcoords='offset points', ha='right', va='center', fontsize=5.5, fontweight='bold',
                    color='white', bbox=dict(boxstyle='round,pad=0.25', fc=S.ABCD[t], ec='none'))
    ax.tick_params(axis='y', length=0, pad=16)
    ax.set_ylim(-0.7, len(idx) - 0.3)
    ax.set_xlabel('SHAP value (member-standardised)  ←  lower referral score   ·   higher referral score  →')
    ax.set_title(f'Top {top} features, {S.SHORT[arm].lower()}, {S.W["scope"]} ({int(fv.sum())} {S.W["n"]})')
    sm = plt.cm.ScalarMappable(cmap=cm, norm=Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01, ticks=[0, 1])
    cb.ax.set_yticklabels(['low', 'high'])
    cb.set_label('Feature value (percentile)', fontsize=6.5)
    cb.outline.set_visible(False)
    ax.legend(handles=[Patch(color=S.ABCD[k], label=lab) for k, lab in
                       (('A', 'A: anterior curvature'), ('B', 'B: posterior surface'), ('C', 'C: thickness'))],
              loc='upper left', bbox_to_anchor=(1.02, 0.25), fontsize=6, title='Belin ABCD', title_fontsize=6)
    fig.tight_layout()
    pd.DataFrame(rows[::-1]).to_csv(S.tab(f'shap_top_{arm}.csv'), index=False)
    return S.save(fig, f'shap_beeswarm_{arm}')


def _trend(x, y, k=41):
    o = np.argsort(x)
    return x[o], pd.Series(y[o]).rolling(k, center=True, min_periods=k // 3).median().values


def fig_dependence(sh, info, arm, top=4):
    """E2c: SHAP vs feature value for the top features, coloured by stage A, with a rolling-median trend."""
    fv = info['first']
    imp = col_importance(sh, fv)
    idx = np.argsort(imp)[::-1][:top]
    fig, axes = plt.subplots(1, top, figsize=(S.W2, 2.15))
    cm = plt.get_cmap(S.SEQ)
    for ax, j, letter in zip(axes, idx, 'abcdefgh'):
        r = fv & sh['mask'][:, j] & np.isfinite(sh['raw'][:, j])
        x, z, st = sh['raw'][r, j].astype(float), sh['shap'][r, j], info['A'][r]
        ax.axhline(0, color=S.C['chance'], lw=0.6)
        ax.scatter(x, z, c=cm(0.3 + 0.7 * (np.nan_to_num(st, nan=1) - 1) / 3), s=4, lw=0, alpha=0.8, rasterized=True)
        tx, ty = _trend(x, z)
        ax.plot(tx, ty, color=S.C['ink'], lw=1.2)
        ax.set_xlabel(E.label(sh['cols'][j]), fontsize=6.3, wrap=True)
        S.panel_letter(ax, letter, x=-0.25)
    axes[0].set_ylabel('SHAP value')
    fig.legend(handles=[Patch(color=cm(0.3 + 0.7 * k / 3), label=f'A{k + 1}: {STAGE_LAB["A"][k + 1]}') for k in range(4)],
               loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.07), fontsize=6.3, title='Stage A (Km F, D)',
               title_fontsize=6.3)
    fig.tight_layout(w_pad=1.2)
    return S.save(fig, f'shap_dependence_{arm}')


SIDES = (('own', 'Scanned eye'), ('fel', 'Fellow eye'), ('asym', 'Scanned − fellow'))
MAP_ORDER = (('T', 'Thickness'), ('K', 'Front curvature'), ('EF', 'Front elevation'), ('EB', 'Back elevation'))


def r_table(sh, info, signed=False):
    """Per R feature x side: mean |SHAP| (or Spearman rho of SHAP vs value) over first-visit eyes with the map."""
    fv = info['first']
    imp = col_importance(sh, fv)
    rows = []
    for j, c in enumerate(sh['cols']):
        if not c.startswith('R_'):
            continue
        side = E._split(c)[1]
        r = fv & sh['mask'][:, j] & np.isfinite(sh['raw'][:, j])
        rho = pd.Series(sh['raw'][r, j]).rank().corr(pd.Series(sh['shap'][r, j]).rank()) if r.sum() > 10 else np.nan
        rows.append(dict(col=c, side=side, rname=E.r_name(c), label=E.label(c), mean_abs_shap=imp[j], rho=rho,
                         n=int(r.sum())))
    return pd.DataFrame(rows)


def fig_cornea(sh, info, arm, signed=False):
    """E3: where on the cornea. Rows own / fellow / own − fellow; columns the four maps. Dartboard = 16 sectors
    (0-4 mm, S/N/I/T; +x nasal for both eyes); below, the non-sector measurements of each map as a heat strip."""
    tab = r_table(sh, info)
    val = 'rho' if signed else 'mean_abs_shap'
    # 98th percentile, not the max: one dominant cell would wash out every other sector (colorbar marks the clip).
    vmax = np.nanpercentile(np.abs(tab[val]) if signed else tab[val], 98)
    vmin, cmap = (-vmax, S.DIV) if signed else (0.0, S.SEQ)
    fig = plt.figure(figsize=(S.W2, 6.6))
    gs = fig.add_gridspec(4, 5, height_ratios=[1, 1, 1, 1.15], width_ratios=[0.32, 1, 1, 1, 1], hspace=0.12,
                          wspace=0.05)
    for i, (side, slab) in enumerate(SIDES):
        ax = fig.add_subplot(gs[i, 0])
        ax.axis('off')
        ax.text(0.95, 0.5, slab, ha='right', va='center', fontsize=8, fontweight='bold', rotation=90)
        for k, (mp, mlab) in enumerate(MAP_ORDER):
            ax = fig.add_subplot(gs[i, k + 1])
            d = tab[(tab.side == side) & tab.rname.str.match(rf'{mp}_r\d\d_')]
            vals = {E.sector(r)[1:]: v for r, v in zip(d.rname, d[val])}
            dartboard(ax, vals, vmax=vmax, vmin=vmin, cmap=cmap)
            for (r0, r1, q), v in vals.items():
                top3 = d[val].abs().nlargest(3).values if signed else d[val].nlargest(3).values
                if abs(v) >= top3.min() and r1 >= 1:
                    t0, t1 = QUAD_DEG[q]
                    ax.add_patch(Wedge((0, 0), r1, t0, t1, width=1, fc='none', ec=S.C['ink'], lw=1.3))
            if i == 0:
                ax.set_title(mlab, loc='center', fontsize=8)
            if i == 0 and k == 0:
                for s_, (x, y) in {'S': (0, 4.35), 'I': (0, -4.35), 'N': (4.35, 0), 'T': (-4.35, 0)}.items():
                    ax.text(x, y, s_, ha='center', va='center', fontsize=6, color=S.C['mute'])
    # non-sector measurements
    for k, (mp, mlab) in enumerate(MAP_ORDER):
        ax = fig.add_subplot(gs[3, k + 1])
        d = tab[tab.rname.str.startswith(mp + '_') & ~tab.rname.str.match(rf'{mp}_r\d\d_')]
        names = list(dict.fromkeys(d.rname))
        M_ = np.array([[d[(d.rname == n) & (d.side == s)][val].values[0] for s, _ in SIDES] for n in names])
        ax.imshow(M_, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
        ax.set_yticks(range(len(names)), [E._r_label(n).split(', ', 1)[1] for n in names], fontsize=5.2)
        ax.set_xticks(range(3), ['own', 'fel', 'o−f'], fontsize=5.5)
        ax.tick_params(length=0)
        ax.yaxis.tick_right() if k == 3 else None
        if k not in (0, 3):
            ax.set_yticklabels([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    cax = fig.add_axes([0.93, 0.5, 0.012, 0.3])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin, vmax)), cax=cax, extend='max')
    cb.set_label('Spearman ρ (value, SHAP)' if signed else 'Mean |SHAP|', fontsize=6.3)
    cb.outline.set_visible(False)
    fig.text(0.5, 0.005, 'Sectors: rings 0–1, 1–2, 2–3, 3–4 mm × quadrants; +x nasal (left eyes mirrored), +y superior. '
             f'Black outline: top 3 sectors of the panel. {S.W["unit"].capitalize()} with the map.',
             ha='center', fontsize=6, color=S.C['mute'])
    name = f'cornea_{"signed" if signed else "importance"}_{arm}'
    tab.to_csv(S.tab(f'{name}.csv'), index=False)
    return S.save(fig, name)


def mean_maps(info):
    """Mean decoded map (4 x 145 x 145) of referred and not-referred first-visit eyes; group means only."""
    hr = np.load(DATA / 'decoded_hr.npy', mmap_mode='r')
    meta = pd.read_parquet(DATA / 'decoded_hr_meta.parquet')
    row = {int(c): i for i, c in enumerate(meta.cohort_row.values) if c >= 0}
    out = {}
    for lab, yv in (('referred', 1), ('not referred', 0)):
        idx = [row[i] for i in np.flatnonzero(info['first'] & (info['y'] == yv)) if i in row]
        acc = np.zeros((4, 145, 145))
        cnt = np.zeros((4, 145, 145))
        for i in idx:
            a = np.asarray(hr[i], np.float64)
            ok = np.isfinite(a)
            acc[ok] += a[ok]
            cnt += ok
        out[lab] = (np.where(cnt > len(idx) * 0.5, acc / np.maximum(cnt, 1), np.nan), len(idx))
    return out


def fig_mean_maps(info, tab, maps=('T', 'EB'), name='cornea_mean_maps'):
    """E3c: mean map of referred vs not-referred first-visit eyes and their difference, with the top-3 own-eye
    sectors of each map outlined (from the noH importance table)."""
    mm = mean_maps(info)
    from scipy.ndimage import gaussian_filter

    def smooth(a, sd=1.5):
        """NaN-aware Gaussian smoothing (sd in cells, 1 cell = 0.069 mm) to remove colour-decoding contour steps."""
        ok = np.isfinite(a)
        num, den = gaussian_filter(np.where(ok, a, 0), sd), gaussian_filter(ok.astype(float), sd)
        return np.where(ok, num / np.maximum(den, 1e-9), np.nan)
    fig, axes = plt.subplots(len(maps), 3, figsize=(S.W2 * 0.8, 2.45 * len(maps)))
    R = radiomics.R
    for i, mp in enumerate(maps):
        j = [m for m, _ in MAP_ORDER].index(mp)
        a, b = smooth(mm['referred'][0][j]), smooth(mm['not referred'][0][j])
        a, b = np.where(R <= 4, a, np.nan), np.where(R <= 4, b, np.nan)
        lo, hi = np.nanpercentile(np.r_[a.ravel(), b.ravel()], [2, 98])
        dl = np.nanpercentile(np.abs(a - b), 98)
        d = tab[(tab.side == 'own') & tab.rname.str.match(rf'{mp}_r\d\d_')].nlargest(3, 'mean_abs_shap')
        for k, (img_, cmap, vmin, vmax, title) in enumerate((
                (a, S.MAP_CMAP[mp], lo, hi, f'Referred (n = {mm["referred"][1]})'),
                (b, S.MAP_CMAP[mp], lo, hi, f'Not referred (n = {mm["not referred"][1]})'),
                (a - b, S.DIV, -dl, dl, 'Difference'))):
            ax = axes[i, k]
            im = ax.imshow(img_, cmap=cmap, vmin=vmin, vmax=vmax, extent=MAP_EXTENT, origin='upper')
            for rn in d.rname:
                _, r0, r1, q = E.sector(rn)
                t0, t1 = QUAD_DEG[q]
                ax.add_patch(Wedge((0, 0), r1, t0, t1, width=r1 - r0, fc='none', ec='black', lw=1.1))
            ax.set(xlim=(-4.3, 4.3), ylim=(-4.3, 4.3))
            ax.axis('off')
            if i == 0:
                ax.set_title(title, loc='center', fontsize=7.5)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cb.ax.tick_params(labelsize=5.5)
            cb.outline.set_visible(False)
        axes[i, 0].text(-5.2, 0, dict(MAP_ORDER)[mp] + (' (µm)' if mp != 'K' else ' (D)'), rotation=90, ha='center',
                        va='center', fontsize=7.5, fontweight='bold')
    fig.text(0.5, 0.0, f'{S.W["unit"].capitalize()}, central 8 mm, +x nasal; group means, smoothed (Gaussian, 0.1 mm); outlined: top 3 scanned-eye sectors by mean |SHAP| (final model).',
             ha='center', fontsize=6, color=S.C['mute'])
    fig.tight_layout()
    return S.save(fig, name)


def fig_stage_shap(shs, info, staging):
    """E5: share of each information source in total |grouped SHAP| per stage (first visit), noH and H."""
    st = info[staging]
    fig, axes = plt.subplots(1, len(shs), figsize=(S.W2 * (0.62 if len(shs) == 1 else 1), 2.4), sharey=True,
                             squeeze=False)
    axes = axes[0]
    rows = []
    for ax, (a, sh), letter in zip(axes, shs.items(), 'ab'):
        srcs = [s for s in SRC_ORDER if any(E.source(c) == s for c in sh['cols'])]
        M_ = np.full((len(srcs), 4), np.nan)
        ns = []
        for k in (1, 2, 3, 4):
            r = info['first'] & (st == k)
            ns.append(int(r.sum()))
            if r.sum() >= 10:
                g = group_importance(sh, r)
                tot = sum(g[s] for s in srcs if np.isfinite(g.get(s, np.nan)))
                M_[:, k - 1] = [g.get(s, np.nan) / tot for s in srcs]
            for i, s in enumerate(srcs):
                rows.append(dict(arm=a, stage=k, n=ns[-1], source=S.SRC_LABEL[s], share=M_[i, k - 1]))
        ax.imshow(np.ma.masked_invalid(M_), cmap=S.SEQ, vmin=0, vmax=0.5, aspect='auto')
        for i in range(len(srcs)):
            for k in range(4):
                v = M_[i, k]
                ax.text(k, i, '—' if np.isnan(v) else f'{v:.0%}', ha='center', va='center', fontsize=6.3,
                        color=S.C['ink'] if (np.isnan(v) or v < 0.3) else 'white')
        ax.set_facecolor('#DDDDDD')
        ax.set_xticks(range(4), [f'{k}: {STAGE_LAB[staging][k]}\nn = {n}' for k, n in zip((1, 2, 3, 4), ns)],
                      fontsize=6.2)
        ax.set_yticks(range(len(srcs)), [S.SRC_LABEL[s] for s in srcs])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(S.SHORT[a], color=S.C[a])
        if len(shs) > 1:
            S.panel_letter(ax, letter, x=-0.55 if letter == 'a' else -0.08)
    fig.text(0.5, -0.06, f'{STAGE_TITLE[staging]}; cell = share of total |grouped SHAP| ({S.W["scope"]}); '
             f'— = fewer than 10 {S.W["n"]}', ha='center', fontsize=6.3, color=S.C['mute'])
    fig.tight_layout(w_pad=1)
    pd.DataFrame(rows).to_csv(S.tab(f'shap_by_stage_{staging}.csv'), index=False)
    return S.save(fig, f'shap_by_stage_{staging}')


def fig_robustness(sh, info, arm, top=20):
    """E6: (a) rank of each top feature across the 25 CV fits (median, 5-95%); (b) source share per fit."""
    fi = sh['fit_imp']
    ranks = (-fi).argsort(1).argsort(1) + 1
    imp = col_importance(sh, info['first'])
    idx = np.argsort(imp)[::-1][:top][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(S.W2, 3.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    rows = []
    for yi, j in enumerate(idx):
        r = ranks[:, j]
        q = np.percentile(r, [5, 50, 95])
        col = S.ABCD[E.abcd(sh['cols'][j])]
        ax.plot([q[0], q[2]], [yi, yi], color=col, lw=1.6, solid_capstyle='round')
        ax.plot(q[1], yi, 'o', ms=4, mfc='white', mec=col, mew=1.2)
        rows.append(dict(feature=E.label(sh['cols'][j]), abcd=E.abcd(sh['cols'][j]), median_rank=q[1], p5=q[0],
                         p95=q[2]))
    ax.set_yticks(range(len(idx)), [E.label(sh['cols'][j]) for j in idx], fontsize=6)
    ax.set_xscale('log')
    tk = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500) if t <= max(ranks[:, idx].max(), 2)]
    ax.set_xticks(tk, [str(t) for t in tk])
    ax.minorticks_off()
    ax.set_xlabel('Rank across 25 CV fits (median, 5–95%; 1 = most important)')
    framed(ax, 'x')
    ax.tick_params(axis='y', length=0)
    ax.invert_xaxis()
    S.panel_letter(ax, 'a', x=-0.95)
    ax = axes[1]
    keys = np.array([E.source(c) for c in sh['cols']])
    srcs = [s for s in SRC_ORDER if (keys == s).any()]
    share = np.array([[fi[f, keys == s].sum() for s in srcs] for f in range(len(fi))])
    share /= share.sum(1, keepdims=True)
    rng = np.random.default_rng(0)
    for i, s in enumerate(srcs):
        ax.scatter(share[:, i], i + rng.uniform(-0.18, 0.18, len(share)), s=7, color=S.SRC[s], lw=0, alpha=0.85)
        ax.plot([np.median(share[:, i])] * 2, [i - 0.3, i + 0.3], color=S.C['ink'], lw=1.2)
    ax.set_yticks(range(len(srcs)), [S.SRC_LABEL[s] for s in srcs])
    framed(ax, 'x')
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.set_xlabel('Share of total mean |SHAP| per fit (per-column sum)')
    ax.grid(axis='x', zorder=0)
    ax.tick_params(axis='y', length=0)
    S.panel_letter(ax, 'b', x=-0.6)
    fig.suptitle(S.SHORT[arm], x=0.01, ha='left', fontsize=8.5, fontweight='bold', color=S.C[arm])
    fig.tight_layout(w_pad=2)
    pd.DataFrame(rows[::-1]).to_csv(S.tab(f'robustness_{arm}.csv'), index=False)
    return S.save(fig, f'robustness_{arm}')


# ---------------------------------------------------------------- S1 matched pairs (statistics only)
def pairs(sh, info, arm='noH'):
    """Matched pairs on first-visit eyes with both maps (explain.match_pairs). Returns (pairs on the sub-frame,
    sub -> cohort row index, final OOF, comparator OOF = one eye: numeric + map features)."""
    j = [sh['cols'].index('has_fellow_image'), sh['cols'].index('own_image')]
    both = (np.nan_to_num(sh['raw'][:, j]) > 0).all(1)
    sub = np.flatnonzero(info['first'] & both & np.isfinite(info['A']))
    df = pd.DataFrame(dict(pid=info['pid'][sub], y=info['y'][sub], km=info['km'][sub], age=info['age'][sub],
                           stage=info['A'][sub]))
    pr = E.match_pairs(df)
    one = np.load(RES / 'oof' / f'E31_ladder_L2b_{arm}.npy').mean(0)
    return pr, sub, sh['oof'], one


def pair_table(shs, info):
    """S1 statistics per arm (same matched pairs; final vs the one-eye model with numeric + map features)."""
    rows = []
    for arm in shs:
        pr, sub, s_fin, s_l1 = pairs(shs[arm], info, arm)
        st = E.pair_stats(pr.assign(pos_idx=sub[pr.pos_idx], neg_idx=sub[pr.neg_idx]), s_fin, s_l1)
        rows.append({'model': S.SHORT[arm], 'matched pairs': st['n_pairs'],
                     'ordered correctly, one eye (numeric + map features)': f'{st["frac_L1"]:.1%}',
                     'ordered correctly, final': f'{st["frac_final"]:.1%}', 'only final correct': st['final_only'],
                     'only one-eye model correct': st['L1_only'], 'sign test P (two-sided)': f'{st["p_sign"]:.2g}'})
    t = pd.DataFrame(rows)
    t.to_csv(S.tab('pairs_stats.csv'), index=False)
    return t


def fig_pairs(shs, info):
    """S1: per matched pair, score gap (referred minus not referred) under the one-eye model (numeric + map features,
    x) and the final model (y). Upper half = final orders the pair correctly; right half = the one-eye model does."""
    fig, axes = plt.subplots(1, len(shs), figsize=(S.W2 * (0.55 if len(shs) == 1 else 1), 3.3), sharex=True,
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, arm, letter in zip(axes, shs, 'ab'):
        pr, sub, s_fin, s_l1 = pairs(shs[arm], info, arm)
        p, q = sub[pr.pos_idx.values], sub[pr.neg_idx.values]
        gx, gy = s_l1[p] - s_l1[q], s_fin[p] - s_fin[q]
        framed(ax)
        ax.axhline(0, color='#9A9A9A', lw=0.8)
        ax.axvline(0, color='#9A9A9A', lw=0.8)
        ax.add_patch(plt.Rectangle((-1, 0), 1, 1, color=S.C[arm], alpha=0.08, lw=0, zorder=0))
        good = gy > 0
        ax.scatter(gx[good], gy[good], s=16, color=S.C[arm], edgecolor='white', lw=0.5, zorder=3,
                   label=f'final correct ({good.sum()})')
        ax.scatter(gx[~good], gy[~good], s=16, facecolor='white', edgecolor=S.C['mute'], lw=0.8, zorder=3,
                   label=f'final wrong ({(~good).sum()})')
        n_fo, n_lo = int(((gy > 0) & (gx <= 0)).sum()), int(((gy <= 0) & (gx > 0)).sum())
        ax.text(-0.95, 0.93, f'only final correct: {n_fo}', fontsize=6.3, color=S.C[arm], fontweight='bold', va='top')
        ax.text(0.95, -0.93, f'only one-eye model correct: {n_lo}', fontsize=6.3, color=S.C['mute'], ha='right',
                va='bottom')
        ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect='equal', xlabel='Score gap, one eye: numeric + map features')
        if letter == 'a':
            ax.set_ylabel('Score gap, final model')
        ax.set_title(S.SHORT[arm], loc='center', color=S.C[arm])
        ax.legend(loc='lower left', fontsize=5.8, handletextpad=0.3)
        if len(shs) > 1:
            S.panel_letter(ax, letter, x=-0.16, y=1.02)
    fig.text(0.5, -0.02, f'{len(pr)} pairs: each referred first-visit eye with the nearest not-referred eye (same stage A, '
             'Km F and age, other patient). Gap = referred − not-referred score; > 0 = pair ordered correctly.',
             ha='center', fontsize=6, color=S.C['mute'])
    fig.tight_layout(w_pad=2)
    return S.save(fig, 'pairs_gap')


# ---------------------------------------------------------------- E1 ladder
RUNG_LABEL = {'L2b': S.LAB['L2b'], 'L2': S.LAB['L2'], 'final': S.LAB['final']}
STEP_LABEL = {'L2b→final': 'adding the fellow eye', 'L2→final': 'adding map features'}


def fig_ladder(lad, dl, age_auc):
    """E1: first-visit AUC [95% CI] per model (one eye numeric + map features; both eyes numeric; final), per arm in
    `lad`; paired deltas annotated; age only as a reference line. lad: arm, rung, auc, lo, hi. dl: arm, step, d, lo, hi."""
    rungs = [r for r in RUNG_LABEL if r in set(lad.rung)]
    fig, ax = plt.subplots(figsize=(S.W2, 2.9))
    framed(ax, 'x')
    ax.axvline(age_auc, color=S.C['age'], lw=0.9, ls=(0, (1, 2)))
    ax.text(age_auc, 1.01, f'age only {age_auc:.3f}', color=S.C['age'], fontsize=6, va='bottom', ha='center',
            transform=ax.get_xaxis_transform())
    arms = list(dict.fromkeys(lad.arm))
    for arm, off in zip(arms, (-0.13, 0.13) if len(arms) == 2 else (0,)):
        d = lad[lad.arm == arm].set_index('rung')
        for yi, r in enumerate(rungs):
            if r not in d.index:
                continue
            q = d.loc[r]
            ax.plot([q.lo, q.hi], [yi + off] * 2, color=S.C[arm], lw=1.6, solid_capstyle='round', zorder=3)
            ax.plot(q.auc, yi + off, 'o', ms=5.5, mfc=S.C[arm], mec='white', mew=0.8, zorder=4,
                    label=S.SHORT[arm] if yi == 0 else None)
            ax.text(q.hi + 0.004, yi + off, f'{q.auc:.3f}', va='center', fontsize=6, color=S.C[arm])
    ax.set_yticks(range(len(rungs)), [RUNG_LABEL[r] for r in rungs])
    ax.invert_yaxis()
    ax.set_xlabel('First-visit AUC (95% patient-cluster bootstrap CI)')
    if len(arms) > 1:
        ax.legend(loc='upper right')
    txt = '\n'.join((f'{S.SHORT[a]}, ' if len(arms) > 1 else '') + f'{STEP_LABEL.get(s, s)}:\n'
                    f'  Δ {x.d:+.3f} [{x.lo:+.3f}, {x.hi:+.3f}]'
                    for a in arms for s, x in dl[dl.arm == a].set_index('step').iterrows())
    ax.text(1.02, 0.5, 'Paired Δ AUC, first visit\n' + txt, transform=ax.transAxes, fontsize=6, va='center',
            color=S.C['ink'])
    fig.tight_layout()
    lad.to_csv(S.tab('ladder.csv'), index=False)
    dl.to_csv(S.tab('ladder_deltas.csv'), index=False)
    return S.save(fig, 'ladder')


# ---------------------------------------------------------------- map features: how they are computed
def fig_r_schematic(info):
    """How the 96 map features of one eye are computed, drawn on the cohort mean maps of first-visit eyes (no
    individual eye): (a) 16 ring x quadrant sectors; (b) extremum and the 2-4 mm annulus halves (inferior - superior,
    nasal - temporal); (c) thickness rise on rings 1, 2, 3 mm around the thinnest point; (d) spread within 3 mm."""
    mm = mean_maps(info)
    n1, n0 = mm['referred'][1], mm['not referred'][1]
    avg = (mm['referred'][0] * n1 + mm['not referred'][0] * n0) / (n1 + n0)
    R = radiomics.R
    fig, axes = plt.subplots(1, 4, figsize=(S.W2, 2.55))

    def show(ax, j, mp, title, letter):
        a = np.where(R <= 4, avg[j], np.nan)
        lo, hi = np.nanpercentile(a, [2, 98])
        if mp in ('EF', 'EB'):
            lo, hi = -max(abs(lo), abs(hi)), max(abs(lo), abs(hi))
        ax.imshow(a, cmap=S.MAP_CMAP[mp], vmin=lo, vmax=hi, extent=MAP_EXTENT, origin='upper', alpha=0.55)
        ax.set(xlim=(-4.6, 4.6), ylim=(-4.6, 4.6), aspect='equal')
        ax.axis('off')
        ax.set_title(title, loc='center', fontsize=7)
        S.panel_letter(ax, letter, x=-0.02, y=1.0)
        return a
    ax = axes[0]
    show(ax, 2, 'EF', 'Sector means\n4 rings × 4 quadrants × 4 maps', 'a')
    for r0 in range(4):
        for q, (t0, t1) in QUAD_DEG.items():
            ax.add_patch(Wedge((0, 0), r0 + 1, t0, t1, width=1, fc='none', ec=S.C['ink'], lw=0.6))
    for t, (x, y) in {'S': (0, 4.35), 'I': (0, -4.35), 'N': (4.4, 0), 'T': (-4.4, 0)}.items():
        ax.text(x, y, t, ha='center', va='center', fontsize=6.5, fontweight='bold')
    for r in (1, 2, 3, 4):
        ax.text(r - 0.5, -0.25, f'{r}', fontsize=5, ha='center', va='top', color=S.C['ink'])
    ax = axes[1]
    a = show(ax, 2, 'EF', 'Extremum, asymmetry\n(2–4 mm annulus)', 'b')
    for q, col in (('S', S.C['noH']), ('I', S.C['H'])):
        t0, t1 = QUAD_DEG[q]
        ax.add_patch(Wedge((0, 0), 4, t0, t1, width=2, fc=col, alpha=0.28, ec=col, lw=0.8))
    for q in ('N', 'T'):
        t0, t1 = QUAD_DEG[q]
        ax.add_patch(Wedge((0, 0), 4, t0, t1, width=2, fc='none', ec=S.C['ink'], lw=0.8, ls=(0, (2, 1.5))))
    k = np.nanargmax(a)
    ax.plot(radiomics.X.flat[k], radiomics.Y.flat[k], marker='*', ms=9, color='black', mec='white', mew=0.6)
    ax.annotate('max: value, x, y,\ndistance', (radiomics.X.flat[k], radiomics.Y.flat[k]), xytext=(1.0, 3.3),
                fontsize=5.4, arrowprops=dict(arrowstyle='-', lw=0.5))
    ax.text(0, -3.0, 'I − S, N − T', ha='center', fontsize=5.8, fontweight='bold')
    ax = axes[2]
    a = show(ax, 0, 'T', 'Thickness rise around\nthe thinnest point', 'c')
    k = np.nanargmin(a)
    cx, cy = radiomics.X.flat[k], radiomics.Y.flat[k]
    for r in (1, 2, 3):
        ax.add_patch(plt.Circle((cx, cy), r, fc='none', ec=S.C['ink'], lw=0.8, ls=(0, (2, 1.5))))
        ax.text(cx + r * 0.72, cy + r * 0.72, f'{r} mm', fontsize=5.2)
    ax.plot(cx, cy, marker='o', ms=5, color='black', mec='white')
    ax.text(cx, cy - 0.5, 'thinnest', fontsize=5.4, ha='center', va='top')
    ax = axes[3]
    show(ax, 1, 'K', 'Spread: SD within 3 mm', 'd')
    ax.add_patch(plt.Circle((0, 0), 3, fc='none', ec=S.C['ink'], lw=0.9))
    ax.add_patch(plt.Circle((0, 0), 4, fc='none', ec=S.C['mute'], lw=0.5, ls=(0, (1, 2))))
    fig.text(0.5, 0.0, 'Drawn on the mean maps of first-visit eyes (a, b front elevation; c thickness; d front curvature). '
             'Nasal right, superior up; left eyes mirrored. Every feature is computed per map and per eye.',
             ha='center', fontsize=6, color=S.C['mute'])
    fig.tight_layout(w_pad=0.4)
    return S.save(fig, 'map_features_schematic')
