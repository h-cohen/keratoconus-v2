"""Eye supplementary figures added in v5_1 (user 2026-12-16):
- figS_top20_sectors: Figure 4b layout with the 20 most-used corneal sectors (first visit, single-visit model).
- figS_confusion_firstvisit / figS_confusion_allscans: confusion matrices of the final model at the thresholds that
  reach sensitivity 0.90, 0.80 and 0.70. Thresholds are set on the same out-of-fold scores (descriptive).
Usage: python -I publication_v2/eye_supp.py [name ...]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'kcref')]
import eye_figures as EF  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

SIDE = {'own': 'Examined eye', 'fel': 'Fellow eye', 'asym': 'Difference'}
SENS = (0.90, 0.80, 0.70)


def top_sectors(sh, rows, top):
    """The `top` sectors (all maps) by mean |SHAP| summed over sides: list of dicts with rank, sec, value, lead
    side, direction word and rho of the lead column."""
    import atlas as AT
    vals, tab = AT.sector_importance(sh, rows)
    out = []
    for k, sec in enumerate(sorted(vals, key=vals.get, reverse=True)[:top], 1):
        d = tab[tab.sector == sec].sort_values('imp', ascending=False)
        lead = d.iloc[0]
        rho = AT.direction(sh, rows, sh['cols'].index(lead.col))
        out.append(dict(rank=k, sec=sec, value=vals[sec], side=SIDE[lead.side], rho=rho,
                        trend={'higher → referral': 'higher', 'lower → referral': 'lower'}.get(
                            AT.dirword(rho), 'no clear trend')))
    return out, vals


def figS_top20_sectors(X, top=20, table=True, name='figS_top20_sectors'):
    import atlas as AT
    import plots as PL
    import style as S
    sh, fv = X.shs['noH'], X.fv
    rows, vals = top_sectors(sh, fv, top)
    vmax = np.nanpercentile(list(vals.values()), 98)
    mapname = {'T': 'Thickness', 'K': 'Front curvature', 'EF': 'Front elevation', 'EB': 'Back elevation'}
    quad = {'S': 'superior', 'I': 'inferior', 'N': 'nasal', 'T': 'temporal'}
    fig = plt.figure(figsize=(EF.W180, (150 if table else 52) * EF.MM))
    gs = fig.add_gridspec(2 if table else 1, 5, width_ratios=[1, 1, 1, 1, 0.07],
                          height_ratios=[1, 1.1] if table else [1], left=0.02, right=0.93,
                          top=0.97 if table else 0.9, bottom=0.01 if table else 0.04, wspace=0.08, hspace=0.12)
    for k, (mp, _) in enumerate(PL.MAP_ORDER):
        ax = fig.add_subplot(gs[0, k])
        PL.dartboard(ax, {s[1:]: v for s, v in vals.items() if s[0] == mp}, vmax=vmax)
        ax.set_title(mapname[mp], fontsize=7)
        if k == 0:
            AT.orient(ax, size=7)
        for r in rows:
            if r['sec'][0] != mp:
                continue
            _, r0, r1, q = r['sec']
            AT.outline(ax, r['sec'], lw=1.2)
            t = np.deg2rad(np.mean(PL.QUAD_DEG[q]))
            rr = (r0 + r1) / 2 if r0 else 0.5
            ax.text(rr * np.cos(t), rr * np.sin(t), str(r['rank']), ha='center', va='center', fontsize=7,
                    fontweight='bold', color='white' if r['value'] > 0.55 * vmax else S.C['ink'], zorder=6)
    cax = fig.add_subplot(gs[0, 4])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=S.SEQ, norm=Normalize(0, vmax)), cax=cax, extend='max')
    cb.set_label('Mean |SHAP|, all sides', fontsize=7)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_linewidth(1.0)
    if not table:
        return _finish(fig, name, rows)
    ax = fig.add_subplot(gs[1, :])
    ax.axis('off')
    head = ['No.', 'Map', 'Location', 'Leading eye', 'Score rises if']
    xs = [0.0, 0.025, 0.13, 0.25, 0.36]
    half = (len(rows) + 1) // 2
    for blk in range(2):
        x0 = blk * 0.5
        for x, h in zip(xs, head):
            ax.text(x0 + x, 1.0, h, fontsize=7, fontweight='bold', va='top',
                    transform=ax.transAxes)
        for i, r in enumerate(rows[blk * half:(blk + 1) * half]):
            _, r0, r1, q = r['sec']
            y = 0.93 - i * 0.092
            cells = [str(r['rank']), mapname[r['sec'][0]], f'{quad[q]} {r0}–{r1} mm', r['side'], r['trend']]
            for x, c in zip(xs, cells):
                ax.text(x0 + x, y, c, fontsize=7, va='top', transform=ax.transAxes)
    return _finish(fig, name, rows)


def _finish(fig, name, rows):
    for a in fig.axes:  # journal minimum line width 1 pt (dartboard edges default thinner)
        for art in list(a.patches) + list(a.collections):
            lw = np.atleast_1d(art.get_linewidth())
            if len(lw) and lw.min() < 1.0:
                art.set_linewidth(np.maximum(lw, 1.0) if len(lw) > 1 else max(float(lw[0]), 1.0))
    EF.save(fig, name)
    return rows


def fig4b_dartboards(X):
    """Figure 4b dartboards: the ten most-used sectors (same ranking as tables/reading_map_noH.csv)."""
    return figS_top20_sectors(X, top=10, table=False, name='fig4b_dartboards')


def per100(y, p, target):
    """Of 100 eyes with the cohort's prevalence: caught, missed, false alarms, correctly cleared at the threshold
    reaching `target` sensitivity (largest-remainder rounding, sums to 100)."""
    import age_ops as AO
    t = AO.operating_point(y, p, target)['threshold']
    f = p >= t
    raw = 100 * np.array([(f & (y == 1)).sum(), (~f & (y == 1)).sum(), (f & (y == 0)).sum(),
                          (~f & (y == 0)).sum()]) / len(y)
    n = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - n))[:100 - n.sum()]:
        n[i] += 1
    return dict(zip(('caught', 'missed', 'false', 'cleared'), n.tolist()))


PER100_COL = {'caught': '#2E4C9E', 'missed': '#C8553D', 'false': '#F2B8A8', 'cleared': '#C9D1E6'}
PER100_LAB = {'caught': 'Referred, flagged (caught)', 'missed': 'Referred, not flagged (missed)',
              'false': 'Not referred, flagged (false alarm)', 'cleared': 'Not referred, not flagged'}


def figS5_per100(X):
    """100 first-visit eyes as dots, at the thresholds reaching sensitivity 0.90, 0.80 and 0.70."""
    from matplotlib.lines import Line2D
    y, p = X.y[X.fv], X.P['noH'][X.fv]
    fig, axes = plt.subplots(1, 3, figsize=(EF.W180, 82 * EF.MM), layout='constrained')
    out = []
    for k, (ax, t) in enumerate(zip(axes, SENS)):
        n = per100(y, p, t)
        out.append(dict(target=t, **n))
        cols = [PER100_COL[c] for c in ('caught', 'missed', 'false', 'cleared') for _ in range(n[c])]
        for i, c in enumerate(cols):  # referred eyes fill the top rows
            ax.scatter(i % 10, 9 - i // 10, s=46, color=c, edgecolor='white', lw=1.0)
        ax.set(xlim=(-0.7, 9.7), ylim=(-0.7, 9.7), aspect='equal')
        ax.axis('off')
        ax.set_title(f'Catch {round(100 * t)} of every 100 referred eyes\n'
                     f'{n["caught"]} caught · {n["missed"]} missed · {n["false"]} false alarms', fontsize=7)
        EF.letter(ax, 'abc'[k], x=-0.1, y=0.97)
    fig.legend(handles=[Line2D([], [], ls='', marker='o', ms=7, mfc=PER100_COL[c], mec='white', label=PER100_LAB[c])
                        for c in PER100_COL], loc='outside lower center', ncol=2, frameon=False, fontsize=7)
    EF.save(fig, 'figS5_per100')
    return out


def _cm_panel(ax, y, p, target, unit):
    import age_ops as AO
    op = AO.operating_point(y, p, target)
    f = p >= op['threshold']
    tp, fn = int((f & (y == 1)).sum()), int((~f & (y == 1)).sum())
    fp, tn = int((f & (y == 0)).sum()), int((~f & (y == 0)).sum())
    m = np.array([[tp, fn], [fp, tn]])
    share = m / m.sum(1, keepdims=True)
    good = np.array([[1, 0], [0, 1]], bool)
    for i in range(2):
        for j in range(2):
            fc = '#2E4C9E' if good[i, j] else '#C8553D'
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, fc=fc, alpha=0.15 + 0.6 * share[i, j], ec='white', lw=2))
            ax.text(j + 0.5, 1 - i + 0.58, f'{m[i, j]}', ha='center', va='center', fontsize=9, fontweight='bold')
            ax.text(j + 0.5, 1 - i + 0.3, f'{100 * share[i, j]:.0f}% of row', ha='center', va='center', fontsize=7)
    ax.set(xlim=(0, 2), ylim=(0, 2), aspect='equal')
    ax.set_xticks([0.5, 1.5], ['Flagged', 'Not flagged'])
    ax.set_yticks([1.5, 0.5], [f'Referred\n({tp + fn} {unit})', f'Not referred\n({fp + tn} {unit})'])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(f'Sensitivity {op["sens"]:.2f} · specificity {op["spec"]:.2f}\n'
                  f'PPV {op["ppv"]:.2f} · NPV {op["npv"]:.2f}', fontsize=7)
    ax.xaxis.set_label_position('bottom')
    ax.xaxis.tick_top()
    return dict(target=target, tp=tp, fn=fn, fp=fp, tn=tn, **{k: round(op[k], 3) for k in ('sens', 'spec', 'ppv', 'npv')})


def _confusion(X, mask, unit, name):
    y, p = X.y[mask], X.P['noH'][mask]
    fig, axes = plt.subplots(1, 3, figsize=(EF.W180, 70 * EF.MM), layout='constrained')
    out = []
    for k, (ax, t) in enumerate(zip(axes, SENS)):
        out.append(_cm_panel(ax, y, p, t, unit))
        if k:
            ax.set_yticklabels([])
        EF.letter(ax, 'abc'[k], x=-0.05 if k else -0.55, y=1.12)
    EF.save(fig, name)
    return out


def figS_confusion_firstvisit(X):
    return _confusion(X, X.fv, 'eyes', 'figS_confusion_firstvisit')


def figS_confusion_allscans(X):
    return _confusion(X, np.ones(len(X.y), bool), 'scans', 'figS_confusion_allscans')


ALL = {f.__name__: f for f in (figS_top20_sectors, fig4b_dartboards, figS5_per100, figS_confusion_firstvisit,
                               figS_confusion_allscans)}

if __name__ == '__main__':
    import build_report as BR
    EF.setup()
    X = BR.Ctx()
    EF.setup()
    for n in sys.argv[1:] or ALL:
        r = ALL[n](X)
        print(n)
        for row in r:
            print('  ', {k: v for k, v in row.items() if k != 'sec'})
