"""Journal (Eye) figure files: one file per figure, PNG 600 dpi + vector PDF, in publication_v2/eye_figures/.

Reuses the data loading (build_report.Ctx) and helpers of plots.py / age_ops.py / atlas.py; draws with journal
settings: Arial (Liberation Sans / Arimo when Arial is not installed), text >= 7 pt, lines >= 1 pt, no titles,
fixed physical width (180 mm; 90 mm for the single square panels). No number or model is changed: scores come from
the same OOF files as the report. Aggregates only; no identifiers are written.
Usage: python -I publication_v2/eye_figures.py [name ...]   (default: all)
"""
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'kcref')]

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Patch, Wedge  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve  # noqa: E402

import plots as PL  # noqa: E402
import age_ops as AO  # noqa: E402
import atlas as AT  # noqa: E402
import style as S  # noqa: E402

E = PL.E
OUT = HERE / 'eye_figures'
MM = 1 / 25.4
W180, W90 = 180 * MM, 90 * MM
MIN_PT, MIN_LW = 7.0, 1.0

# model names in the legends (internal run -> journal label)
NAME = {'final': 'Both eyes', 'single': 'Single eye', 'age': 'Age only'}

# fig3b (v5_1, user 2026-12-16): seven sources, the eye split into examined / fellow / difference, each into numeric
# and map features; the 'maps available' flags are not shown. Key -> (group, kind).
SOURCE7 = {'own_num': ('Examined eye', 'Numeric'), 'R_own': ('Examined eye', 'Maps'),
           'fel_num': ('Fellow eye', 'Numeric'), 'R_fel': ('Fellow eye', 'Maps'),
           'asym_num': ('Difference', 'Numeric'), 'R_asym': ('Difference', 'Maps'), 'age': ('Age', '')}
GROUPS = ['Age', 'Examined eye', 'Fellow eye', 'Difference']


def is_flag(col):
    return E._split(col)[0] == 'flag'


def source7(col):
    """fig3b source key of a column ('flags' for the maps-available flags, which are dropped)."""
    f = E.family(col)
    return f if f in SOURCE7 else 'flags'


# ------------------------------------------------------------------------------------------------ style
def font_used():
    from matplotlib import font_manager as fm
    return fm.FontProperties(family=plt.rcParams['font.sans-serif']).get_name(), fm.findfont(
        fm.FontProperties(family=plt.rcParams['font.sans-serif']))


def setup():
    """Journal rcParams (applied after plots.py has applied the report style)."""
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Arimo', 'DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'legend.fontsize': 7, 'figure.titlesize': 7,
        'axes.linewidth': 1.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.major.size': 3,
        'ytick.major.size': 3, 'grid.linewidth': 1.0, 'lines.linewidth': 1.5, 'patch.linewidth': 1.0,
        'hatch.linewidth': 1.0, 'axes.edgecolor': '#444444', 'savefig.dpi': 600, 'pdf.fonttype': 42,
        'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})


def frame(ax, grid='both'):
    """Full frame + light grid, all at >= 1 pt."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(1.0)
        sp.set_color('#444444')
    ax.grid(axis=grid, color=S.C['grid'], lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(direction='in', top=False, right=False, labelsize=7)


def audit(fig, name):
    """Flag text < 7 pt and lines / outlines < 1 pt (printed, so a violation is visible in the run log)."""
    bad = []
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < MIN_PT - 1e-6:
            bad.append(f'text {t.get_text()[:20]!r} {t.get_fontsize():.1f} pt')
    for o in fig.findobj(matplotlib.lines.Line2D):
        if o.get_visible() and len(o.get_xdata()) and 0 < o.get_linewidth() < MIN_LW - 1e-6 and o.get_linestyle() != 'None':
            bad.append(f'line lw {o.get_linewidth():.2f}')
    for o in fig.findobj(matplotlib.patches.Patch):
        if o.get_visible() and o.get_edgecolor()[3] > 0 and 0 < o.get_linewidth() < MIN_LW - 1e-6:
            bad.append(f'patch lw {o.get_linewidth():.2f}')
    for o in fig.findobj(matplotlib.collections.LineCollection):
        if o.get_visible() and o.get_linewidth().size and (o.get_linewidth() < MIN_LW - 1e-6).any():
            bad.append(f'linecollection lw {o.get_linewidth()}')
    print(f'  {name}: {"OK" if not bad else "VIOLATIONS " + str(sorted(set(bad))[:6])}')
    return bad


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    audit(fig, name)
    fig.savefig(OUT / f'{name}.png', dpi=600, facecolor='white')
    fig.savefig(OUT / f'{name}.pdf', metadata={'CreationDate': None})
    w, h = fig.get_size_inches() * 25.4
    print(f'  {name}: {w:.0f} x {h:.0f} mm')
    plt.close(fig)


def letter(ax, s, x=-0.12, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


# ------------------------------------------------------------------------------------------------ labels
def eye_label(col):
    """Row label for the SHAP figures: Examined eye / Fellow eye / Difference wording, no 'scanned' or 'own'."""
    kind, side, b = E._split(col)
    suffix = {'own': ', examined eye', 'fel': ', fellow eye', 'asym': ', difference'}.get(side, '')
    if kind == 'age':
        return 'Age (years)'
    if kind == 'flag':
        return {'has_fellow_image': 'Fellow-eye maps available', 'own_image': 'Examined-eye maps available'}[b]
    if kind == 'worse':
        return f'{E._num_label(b).split(" (")[0]} worse in examined eye than in fellow eye'
    if kind == 'R':
        rn = b
        if rn == 'T_ext_r':
            return 'Thinnest point, distance from centre (mm)' + suffix
        lab = E._r_label(rn).replace('maximum x (mm, nasal +)', 'peak nasal position (mm)')
        return lab + suffix
    lab = E._num_label(b)
    lab = lab.replace('Corneal volume ', 'Corneal volume ').replace('mm,', 'mm,')
    lab = lab.replace('Corneal volume 3mm', 'Corneal volume 3 mm').replace('Corneal volume 5mm', 'Corneal volume 5 mm')
    lab = lab.replace('Corneal volume 7mm', 'Corneal volume 7 mm').replace('Corneal volume 10mm', 'Corneal volume 10 mm')
    lab = lab.replace('Minimum radius front (mm)', 'Minimum front radius (mm)').replace(
        'Minimum radius back (mm)', 'Minimum back radius (mm)')
    return lab + suffix


SIDE_NAME = {'own': 'Examined eye', 'fel': 'Fellow eye', 'asym': 'Difference'}


def source_importance(sh, rows):
    """Mean |grouped SHAP| per eye for the seven fig3b sources: dict key -> value (flags dropped)."""
    g = PL.group_importance(sh, rows, source7)
    return {k: v for k, v in g.items() if k in SOURCE7}


def order_sources(d):
    return sorted(d.items(), key=lambda kv: -kv[1])


# ------------------------------------------------------------------------------------------------ figures
def roc_panel(X, mask, name, w=W90):
    y, g = X.y[mask], X.g[mask]
    curves = {NAME['final']: (X.P['noH'], S.C['noH'], '-'), NAME['single']: (X.rung[('L2b', 'noH')], S.C['L2b'], (0, (4, 2)))}
    # v5_1 (user 2026-12-16): Age only removed from Fig 1b, S3 and S5
    fig, ax = plt.subplots(figsize=(w, w * 0.98), layout='constrained')
    frame(ax)
    ax.plot([0, 1], [0, 1], color='#9A9A9A', lw=1.0, ls=(0, (1, 2)), zorder=1)
    out = {}
    for lab, (p, col, ls) in curves.items():
        a, lo, hi = PL.auc_ci(y, p[mask], g)
        out[lab] = (a, lo, hi)
        txt = f'{lab}   AUC {a:.3f} [{lo:.3f}–{hi:.3f}]'
        if ls == '-':
            tp, blo, bhi = PL.roc_band(y, p[mask], g)
            ax.fill_between(PL.FPR, blo, bhi, color=col, alpha=0.14, lw=0, zorder=2)
            ax.plot(PL.FPR, tp, color=col, lw=2.0, zorder=4, solid_capstyle='round', label=txt)
        else:
            f, t, _ = roc_curve(y, p[mask])
            ax.plot(f, t, color=col, ls=ls, lw=1.5, zorder=3, label=txt)
    ax.set(xlim=(0, 1), ylim=(0, 1.005), xlabel='False positive rate (1 − specificity)',
           ylabel='True positive rate (sensitivity)', aspect='equal')
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    lg = ax.legend(loc='lower right', handlelength=2.2, frameon=True, fancybox=False, edgecolor='#CCCCCC',
                   framealpha=0.95, borderpad=0.5, labelspacing=0.35)
    lg.get_frame().set_linewidth(1.0)
    save(fig, name)
    return out


def fig1b_roc(X):
    return roc_panel(X, X.fv, 'fig1b_roc')


def figS3_roc_allscans(X):
    return roc_panel(X, np.ones(len(X.y), bool), 'figS3_roc_allscans')


def figS5_operating(X):
    y, g, fv = X.y, X.g, X.fv
    yf = y[fv]
    curves = {NAME['final']: (X.P['noH'], S.C['noH'], '-'), NAME['single']: (X.rung[('L2b', 'noH')], S.C['L2b'], (0, (4, 2)))}
    # v5_1 (user 2026-12-16): Age only removed from Fig 1b, S3 and S5
    fig = plt.figure(figsize=(W180, 72 * MM), layout='constrained')
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1])
    ax = fig.add_subplot(gs[0])
    frame(ax)
    prev = yf.mean()
    ax.axhline(prev, color='#9A9A9A', lw=1.0, ls=(0, (1, 2)))
    ax.text(0.98, prev - 0.025, f'prevalence {prev:.2f}', fontsize=7, color=S.C['mute'], ha='right', va='top')
    for lab, (p, col, ls) in curves.items():
        pr, rc, _ = precision_recall_curve(yf, p[fv])
        rc, pr = AO.pr_smooth(pr, rc)
        ap = average_precision_score(yf, p[fv])
        ax.plot(rc, pr, color=col, ls=ls, lw=2.0 if ls == '-' else 1.5, label=f'{lab}   AP {ap:.2f}')
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='Recall (sensitivity)', ylabel='Precision (PPV)')
    lg = ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='#CCCCCC', framealpha=0.95)
    lg.get_frame().set_linewidth(1.0)
    letter(ax, 'a', x=-0.2)
    ax = fig.add_subplot(gs[1])
    p = X.P['noH'][fv]
    bins = np.linspace(p.min(), p.max(), 26)
    ax.hist(p[yf == 0], bins=bins, histtype='stepfilled', color=AO.NOREF_COL, alpha=0.75, density=True, zorder=2)
    ax.hist(p[yf == 0], bins=bins, histtype='step', color='#7D8794', lw=1.0, density=True, label='Not referred', zorder=4)
    ax.hist(p[yf == 1], bins=bins, histtype='stepfilled', color=AO.REF_COL, alpha=0.22, density=True, zorder=3)
    ax.hist(p[yf == 1], bins=bins, histtype='step', color=AO.REF_COL, lw=1.0, density=True, label='Referred', zorder=4)
    t = AO.operating_point(yf, p, 0.90)['threshold']
    ax.axvline(t, color=S.C['noH'], lw=1.5, ls=(0, (4, 2)), zorder=5)
    ax.text(t, 1.0, ' sensitivity 0.90', transform=ax.get_xaxis_transform(), fontsize=7, color=S.C['noH'],
            va='bottom', ha='center')
    ax.set(xlabel='Final model: score (rank)', ylabel='Density')
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.legend(loc='upper left', handlelength=1.2)
    letter(ax, 'b', x=-0.1)
    save(fig, 'figS5_operating')


def fig2_stage_auc(X):
    y, g, fv = X.y, X.g, X.fv
    fig, axes = plt.subplots(1, 2, figsize=(W180, 62 * MM), sharey=True, layout='constrained')
    cols = PL.shades(S.C['noH'])
    for ax, k, lab, ltr in zip(axes, ('A', 'B'), ('Km F stage (D)', 'Rm B stage (mm)'), 'ab'):
        d = PL.stage_auc(y[fv], {'m': X.P['noH'][fv]}, X.stage[k][fv], g[fv]).set_index('stage')
        frame(ax, 'y')
        ax.axhline(0.5, color='#9A9A9A', lw=1.0, ls=(0, (1, 2)), zorder=1)
        for s in (1, 2, 3, 4):
            r = d.loc[s]
            if np.isnan(r.auc):
                ax.text(s, 0.03, 'n/a\n(no referred\neyes)' if r.pos == 0 else 'n/a', ha='center', va='bottom',
                        fontsize=7, color=S.C['mute'])
                continue
            ax.bar(s, r.auc, width=0.62, color='white' if r.small else cols[s - 1], edgecolor='#333333',
                   hatch='////' if r.small else None, lw=1.0, zorder=2)
            if r.small:
                ax.bar(s, r.auc, width=0.62, color='none', edgecolor=cols[s - 1], hatch='////', lw=0, zorder=2)
            if np.isfinite(r.se):
                ax.errorbar(s, r.auc, yerr=r.se, fmt='none', ecolor='#333333', elinewidth=1.0, capthick=1.0,
                            capsize=3, zorder=3)
            ax.text(s, min(r.auc + (r.se if np.isfinite(r.se) else 0), 1.0) + 0.02, f'{r.auc:.2f}', ha='center',
                    va='bottom', fontsize=7, fontweight='bold')
        ax.set_xticks([1, 2, 3, 4], [f'Stage {s}\n{PL.STAGE_LAB[k][s]}' for s in (1, 2, 3, 4)])
        ax.set(ylim=(0, 1.1), xlim=(0.4, 4.6), xlabel=lab)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.tick_params(labelleft=True)
        letter(ax, ltr, x=-0.13)
    for ax in axes:  # v5_1: y-axis title on both panels
        ax.set_ylabel('ROC-AUC')
    save(fig, 'fig2_stage_auc')


def _swarm(sh, fv, top=20):
    imp = PL.col_importance(sh, fv).astype(float).copy()
    imp[[is_flag(c) for c in sh['cols']]] = -np.inf  # v5_1: 'maps available' flags not shown in any SHAP figure
    return imp, np.argsort(imp)[::-1][:top][::-1]


def fig3a_shap_beeswarm(X):
    sh, fv = X.shs['noH'], X.fv
    imp, idx = _swarm(sh, fv)
    fig, ax = plt.subplots(figsize=(W180, 128 * MM), layout='constrained')
    cm = plt.get_cmap(S.DIV)
    for yi, j in enumerate(idx):
        r = fv & sh['mask'][:, j]
        x, v = sh['shap'][r, j], sh['raw'][r, j]
        ok = np.isfinite(v)
        pct = np.full(len(v), 0.5)
        pct[ok] = pd.Series(v[ok]).rank(pct=True).values
        o = np.argsort(np.abs(x))
        ax.scatter(x[o], yi + PL._swarm_y(x)[o], c=cm(pct[o]), s=3.2, lw=0, alpha=0.9, rasterized=True, zorder=2)
    ax.axvline(0, color=S.C['mute'], lw=1.0, zorder=1)
    ax.set_yticks(range(len(idx)), [eye_label(sh['cols'][j]) for j in idx], fontsize=7)
    for yi, j in enumerate(idx):
        t = E.abcd(sh['cols'][j])
        ax.annotate(t if t != 'other' else '·', xy=(0, yi), xycoords=('axes fraction', 'data'), xytext=(-3, 0),
                    textcoords='offset points', ha='right', va='center', fontsize=7, fontweight='bold',
                    color='white', bbox=dict(boxstyle='round,pad=0.2', fc=S.ABCD[t], ec='none'))
    ax.tick_params(axis='y', length=0, pad=15)
    ax.set_ylim(-0.7, len(idx) - 0.3)
    ax.set_xlabel('SHAP value (member-standardised)\n←  lower referral score   ·   higher referral score  →')
    cax = ax.inset_axes([0.88, 0.45, 0.025, 0.28])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm, norm=Normalize(0, 1)), cax=cax, ticks=[0, 1])
    cb.ax.set_yticklabels(['low', 'high'])
    cb.set_label('Feature value (percentile)', fontsize=7)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=0)
    cb.dividers.set_linewidth(1.0)
    ax.legend(handles=[Patch(color=S.ABCD[k], label=lab) for k, lab in
                       (('A', 'A: anterior curvature'), ('B', 'B: posterior surface'), ('C', 'C: thickness'))],
              loc='lower right', title='Belin ABCD', title_fontsize=7, fontsize=7, handlelength=1.2)
    save(fig, 'fig3a_shap_beeswarm')
    return [eye_label(sh['cols'][j]) for j in idx[::-1]]


def fig3b_shap_sources(X):
    """Grouped bars: age, then examined eye / fellow eye / difference, each with a numeric and a maps bar."""
    sh, fv = X.shs['noH'], X.fv
    d = source_importance(sh, fv)
    col = {'Numeric': S.C['noH'], 'Maps': PL.shades(S.C['noH'])[1], '': '#8C8C8C'}
    fig, ax = plt.subplots(figsize=(W180, 62 * MM), layout='constrained')
    frame(ax, 'x')
    y, ticks, labs, rows = 0.0, [], [], []
    for gname in GROUPS[::-1]:
        keys = [k for k, (g, _) in SOURCE7.items() if g == gname]
        keys.sort(key=lambda k: SOURCE7[k][1] != 'Maps')  # numeric on top
        ys = []
        for k in keys:
            v, kind = d[k], SOURCE7[k][1]
            ax.barh(y, v, height=0.78, color=col[kind], edgecolor='white', lw=1.0, zorder=2)
            ax.text(v + 0.006, y, f'{v:.3f}', va='center', fontsize=7)
            if kind:
                ax.text(-0.006, y, kind, va='center', ha='right', fontsize=7, color=S.C['mute'])
            rows.append((f'{gname}, {kind.lower()}' if kind else gname, v))
            ys.append(y)
            y += 1
        ticks.append(np.mean(ys))
        labs.append(gname)
        y += 0.6
    ax.set_yticks(ticks, labs, fontweight='bold')
    ax.tick_params(axis='y', length=0, pad=48)
    ax.set_xlim(0, max(d.values()) * 1.15)
    ax.set_ylim(-0.7, y - 0.9)
    ax.set_xlabel('Mean |SHAP| per eye (how much the source moves the referral score)')
    save(fig, 'fig3b_shap_sources')
    return rows[::-1]


def _mini_board(ax, sec, side):
    PL.dartboard(ax, {(r, r + 1, q): 0.0 for r in range(4) for q in 'SINT'}, vmax=1,
                 cmap=matplotlib.colors.ListedColormap(['#E9ECF3']), edge='white')
    for w in ax.patches:
        w.set_linewidth(1.0)
    if sec:
        _, r0, r1, q = sec
        t0, t1 = PL.QUAD_DEG[q]
        ax.add_patch(Wedge((0, 0), r1, t0, t1, width=r1 - r0, fc=S.C['noH'], ec='white', lw=1.0))
    else:
        ax.add_patch(Wedge((0, 0), 4, 0, 360, width=4, fc='none', ec=S.C['noH'], lw=1.2))
        ax.text(0, 0, 'whole\nmap', ha='center', va='center', fontsize=7, color=S.C['noH'], linespacing=0.95)


def fig5_map_measurements(X, top=12):
    sh, fv = X.shs['noH'], X.fv
    info = X.info
    imp = PL.col_importance(sh, fv)
    rj = [j for j in np.argsort(imp)[::-1] if sh['cols'][j].startswith('R_')][:top]
    nc = 4
    nr = int(np.ceil(len(rj) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(W180, 62 * MM * nr + 8 * MM), layout='constrained')
    for n, (ax, j) in enumerate(zip(axes.flat, rj)):
        _, side, rn = E._split(sh['cols'][j])
        r = fv & sh['mask'][:, j] & np.isfinite(sh['raw'][:, j])
        x, z, y = sh['raw'][r, j].astype(float), sh['shap'][r, j], info['y'][r]
        lo, hi = np.percentile(x, [1, 99])
        ax.axhline(0, color=S.C['chance'], lw=1.0)
        ax.scatter(x[y == 0], z[y == 0], s=4, lw=0, color=AO.NOREF_COL, alpha=0.8, rasterized=True)
        ax.scatter(x[y == 1], z[y == 1], s=5, lw=0, color=S.C['noH'], alpha=0.85, rasterized=True)
        tx, ty = PL._trend(x, z)
        ax.plot(tx, ty, color=S.C['ink'], lw=1.3)
        x0 = AT.crossing(tx, ty)
        if np.isfinite(x0) and lo <= x0 <= hi:
            ax.axvline(x0, color=S.C['H'], lw=1.2, ls=(0, (3, 2)))
            ax.text(x0, 1.0, f' {x0:.3g}', color=S.C['H'], fontsize=7, va='top', ha='left',
                    transform=ax.get_xaxis_transform())
        ax.set_xlim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(f'{n + 1}. ' + textwrap.fill(E._r_label(rn), 25), loc='left', fontsize=7, fontweight='bold', pad=3)
        ax.set_xlabel(SIDE_NAME[side], labelpad=1)
        if n % nc == 0:
            ax.set_ylabel('SHAP value')
        left = np.corrcoef(x, z)[0, 1] >= 0
        ins = ax.inset_axes([0.0, 0.62, 0.32, 0.36] if left else [0.68, 0.62, 0.32, 0.36])
        _mini_board(ins, E.sector(rn), side)
    for ax in list(axes.flat)[len(rj):]:
        ax.axis('off')
    fig.legend(handles=[Patch(color=S.C['noH'], label='Referred'), Patch(color=AO.NOREF_COL, label='Not referred'),
                        plt.Line2D([], [], color=S.C['ink'], lw=1.3, label='Rolling median'),
                        plt.Line2D([], [], color=S.C['H'], lw=1.2, ls=(0, (3, 2)), label='Trend crosses 0')],
               loc='outside upper center', ncol=4, fontsize=7)
    save(fig, 'fig5_map_measurements')


def figS1a_sectors(X=None):
    fig, ax = plt.subplots(figsize=(W90, W90 * 0.92))
    fig.subplots_adjust(0, 0, 1, 1)
    shade = ['#8F9DD2', '#ABB7DE', '#C8D0E9', '#E8ECF6']
    for r0 in range(4):
        for q, (t0, t1) in PL.QUAD_DEG.items():
            ax.add_patch(Wedge((0, 0), r0 + 1, t0, t1, width=1, fc=shade[r0], ec='white', lw=1.5))
    for r in (2, 4):
        ax.add_patch(plt.Circle((0, 0), r, fc='none', ec=S.C['H'], lw=2.0, ls=(0, (3, 2)), zorder=5))
    for r0 in range(4):
        ax.text(r0 + 0.5, -0.05, f'{r0}–{r0 + 1}', ha='center', va='center', fontsize=7, color='#1B2C66', zorder=6)
    for t, (x, y, ha, va) in {'Superior': (0, 4.25, 'center', 'bottom'), 'Inferior': (0, -4.25, 'center', 'top'),
                              'Nasal': (4.25, 0, 'left', 'center'), 'Temporal': (-4.25, 0, 'right', 'center')}.items():
        ax.text(x, y, t, ha=ha, va=va, fontsize=7)
    ax.set(xlim=(-6.0, 6.0), ylim=(-5.4, 5.4), aspect='equal')
    ax.axis('off')
    save(fig, 'figS1a_sectors')


ALL = {f.__name__: f for f in (fig1b_roc, figS3_roc_allscans, figS5_operating, fig2_stage_auc, fig3a_shap_beeswarm,
                               fig3b_shap_sources, fig5_map_measurements, figS1a_sectors)}


def main(names):
    import build_report as BR
    setup()
    print('font:', font_used())
    X = BR.Ctx()
    setup()
    for n in names or ALL:
        print(n)
        r = ALL[n](X)
        if n == 'fig1b_roc':
            print('  AUC [95% CI]:', {k: tuple(round(float(v), 3) for v in t) for k, t in r.items()})
        if n == 'fig3b_shap_sources':
            for lab, v in r:
                print(f'  {lab}: {v:.4f}')
        if n == 'fig3a_shap_beeswarm':
            print('  rows:', *r, sep='\n    ')


if __name__ == '__main__':
    main(sys.argv[1:])
