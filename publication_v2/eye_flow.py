"""Figure 1a (Eye): study flow, drawn from the data (E32 cohort, no Km F filter). Counts are read from the built
tables at run time (cohort_report.txt funnel, cohort.parquet, extra_exams.parquet); nothing is typed by hand.
Usage: python -I publication_v2/eye_flow.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'kcref')]
import eye_figures as EF  # noqa: E402
from common import DATA  # noqa: E402


def counts():
    rep = (DATA / 'cohort_report.txt').read_text()
    raw = int(re.search(r'raw rows: (\d+)', rep).group(1))
    elig = int(re.search(r'eligible \([^)]*\): (\d+) scans', rep).group(1))
    post = int(re.search(r'excluded (\d+) CXL-labelled scans taken on/after', rep).group(1))
    kp = int(re.search(r'excluded (\d+) scans on/after keratoplasty', rep).group(1))
    c = pd.read_parquet(DATA / 'cohort.parquet')
    e = pd.read_parquet(DATA / 'extra_exams.parquet')
    fv = c[c.first_visit.astype(bool)]
    assert elig - post - kp == len(c)
    return dict(raw=raw, img_excl=raw - elig, elig=elig, post=post + kp, n=len(c), eyes=c.eid.nunique(),
                pat=c.pid.nunique(), pos=int(c.y.sum()), fv=len(fv), fv_pos=int(fv.y.sum()), extra=len(e),
                extra_pat=e.pid.nunique(), extra_pos=int(e.y.sum()))


def fmt(n):
    return f'{n:,}'


def fig1a_flow():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    EF.setup()
    k = counts()
    fig = plt.figure(figsize=(EF.W90, 112 * EF.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 90), ylim=(0, 112))
    ax.axis('off')
    blue, red, grey = ('#E8ECF7', '#2E4C9E'), ('#FBE9E7', '#C8553D'), ('#FFFFFF', '#777777')

    def box(x, y, w, h, title, body='', col=blue, bold_body=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc=col[0], ec=col[1],
                                    lw=1.0))
        if body:
            ax.text(x + w / 2, y + h * 0.66, title, ha='center', va='center', fontsize=7)
            ax.text(x + w / 2, y + h * 0.3, body, ha='center', va='center', fontsize=7,
                    fontweight='bold' if bold_body else 'normal')
        else:
            ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=7, linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', lw=1.0, color='#555555',
                                                             shrinkA=0, shrinkB=0, mutation_scale=7))

    def line(xs, ys):
        ax.plot(xs, ys, color='#555555', lw=1.0, solid_capstyle='butt')

    # main chain
    box(2, 98, 46, 12, 'Pentacam image export, 2017–2022', f'n = {fmt(k["raw"])} scans')
    box(2, 74, 46, 12, 'Eligible: four maps, complete numerics', f'n = {fmt(k["elig"])} scans')
    box(2, 50, 46, 12, 'Study cohort',
        f'{fmt(k["n"])} scans · {k["eyes"]} eyes · {k["pat"]} patients')
    line([25, 25], [98, 86]); arrow(25, 87, 25, 86)
    line([25, 25], [74, 62]); arrow(25, 63, 25, 62)
    # exclusions
    box(52, 87, 36, 9, f'Excluded: incomplete four-map\nimage (n = {k["img_excl"]})', col=red)
    box(52, 63, 36, 9, f'Excluded: scan on or after\ncross-linking (n = {k["post"]})', col=red)
    line([25, 52], [91.5, 91.5]); arrow(50, 91.5, 52, 91.5)
    line([25, 52], [67.5, 67.5]); arrow(50, 67.5, 52, 67.5)
    # two analysis sets
    line([25, 25], [50, 45]); line([22, 68], [45, 45])
    arrow(22, 45, 22, 41); arrow(68, 45, 68, 41)
    box(1, 29, 42, 12, 'Primary: first visit', f'{k["fv"]} eyes')
    box(47, 29, 42, 12, 'Secondary: all visits', f'{fmt(k["n"])} scans')
    nf = k['fv'] - k['fv_pos']
    nn = k['n'] - k['pos']
    for x0, a, b, unit in ((1, k['fv_pos'], nf, 'eyes'), (47, k['pos'], nn, 'scans')):
        w = 42
        line([x0 + w / 2, x0 + w / 2], [29, 26]); line([x0 + w * 0.25, x0 + w * 0.75], [26, 26])
        arrow(x0 + w * 0.25, 26, x0 + w * 0.25, 23); arrow(x0 + w * 0.75, 26, x0 + w * 0.75, 23)
        bw = w / 2 - 1
        box(x0, 13, bw, 10, 'Referred', f'{a} {unit}')
        box(x0 + w / 2 + 1, 13, bw, 10, 'Not referred', f'{b} {unit}')
    box(1, 1, 88, 10, f'Training only, never scored: {fmt(k["extra"])} further examinations without map images '
        f'\n({k["extra_pat"]} patients; {k["extra_pos"]} referred). Cross-validation is grouped by patient:\n'
        'no patient is in both the training and the test part of a fold.', col=grey)
    EF.save(fig, 'fig1a_flow')
    return k


if __name__ == '__main__':
    print(fig1a_flow())
