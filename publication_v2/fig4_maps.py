"""Figure 4a (Eye): original Pentacam maps of the Figure 4 matched pair with the ten numbered reading-map sectors.

Input: the approved crops in publication_v2/local/ (fig4_crops.py; user approved 2026-12-14). Left eyes are mirrored
so nasal is right in every column, as in the sector definitions. Contours: the ten sectors of panel b, drawn on the
examined map (side examined), the fellow map (side fellow) or both (difference; sector 9 is a tie between examined
and difference, user decision 2026-12-14: both). Colour bars are redrawn from each composite's own 31 palette colours
with the decoder's step values; no text is copied from the images.
Usage: python -I publication_v2/fig4_maps.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'kcref')]
import eye_figures as EF  # noqa: E402
from decode_maps import HALF, MAPS, VALUES, palette  # noqa: E402

PX_MM = 28.9
QUAD_DEG = {'N': (-45, 45), 'S': (45, 135), 'T': (135, 225), 'I': (225, 315)}  # +x nasal, +y superior
TIE = 0.01  # two sides whose shares differ by less than this are both shown (sector 9 in E31: user decision 2026-12-14)


def load_sectors():
    """The ten reading-map sectors (tables/reading_map_noH.csv, written by atlas.fig_reading_map) as
    (no., map index, quadrant, r0, r1, side); side 'diff' is drawn on both eyes. A difference-led sector, or an
    examined-led sector tied with the difference, goes on both maps."""
    import pandas as pd
    t = pd.read_csv(HERE / 'tables' / 'reading_map_noH.csv')
    mi = {'Thickness': 0, 'Front curvature': 1, 'Front elevation': 2, 'Back elevation': 3}
    qd = {'superior': 'S', 'inferior': 'I', 'nasal': 'N', 'temporal': 'T'}
    out = []
    for r in t.itertuples():
        ring, quad = r.location.split(' mm ')
        r0, r1 = (int(x) for x in ring.split('–'))
        sh = {'own': r.share_own, 'fel': r.share_fel, 'asym': r.share_asym}
        lead = max(sh, key=sh.get)
        side = {'own': 'own', 'fel': 'fel', 'asym': 'diff'}[lead]
        if lead != 'fel' and abs(sh['own'] - sh['asym']) < TIE:
            side = 'diff'
        out.append((int(r.rank), mi[r.map], qd[quad], r0, r1, side))
    return out


MAP_NAME = ['Thickness (µm)', 'Front curvature (D)', 'Front elevation (µm)', 'Back elevation (µm)']
COLS = [('Referred patient', 'Examined eye', 'own'), ('Referred patient', 'Fellow eye', 'fel'),
        ('Not-referred patient', 'Examined eye', 'own'), ('Not-referred patient', 'Fellow eye', 'fel')]


def sectors_for(j, side):
    """Sectors drawn on map j of an examined ('own') or fellow ('fel') eye."""
    return [s for s in load_sectors() if s[1] == j and s[5] in (side, 'diff')]


def main():
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Wedge
    import matplotlib.patheffects as pe
    EF.setup()
    crops = np.load(HERE / 'local' / 'fig4_crops.npy')
    bars = np.load(HERE / 'local' / 'fig4_bars.npy')
    left = np.load(HERE / 'local' / 'fig4_left.npy')
    r = HALF / PX_MM
    fig = plt.figure(figsize=(180 * EF.MM, 178 * EF.MM))
    gs = fig.add_gridspec(4, 6, width_ratios=[1, 1, 0.08, 1, 1, 0.16], left=0.07, right=0.93, top=0.9, bottom=0.02,
                          wspace=0.06, hspace=0.08)
    pos = [0, 1, 3, 4]
    for j in range(4):
        for c, (pat, eye, side) in enumerate(COLS):
            ax = fig.add_subplot(gs[j, pos[c]])
            img = crops[c, j][:, ::-1] if left[c] else crops[c, j]
            ax.imshow(img, extent=(-r, r, -r, r), interpolation='lanczos')
            for no, _, q, r0, r1, _ in sectors_for(j, side):
                t0, t1 = QUAD_DEG[q]
                for ec, lw in (('black', 2.2), ('white', 1.0)):
                    ax.add_patch(Wedge((0, 0), r1, t0, t1, width=r1 - r0, fc='none', ec=ec, lw=lw))
                a, rm = np.deg2rad((t0 + t1) / 2), (r0 + r1) / 2 if r0 else 0.55
                ax.text(rm * np.cos(a), rm * np.sin(a), str(no), ha='center', va='center', fontsize=7,
                        fontweight='bold', color='white', path_effects=[pe.withStroke(linewidth=2, foreground='black')])
            ax.set(xlim=(-r, r), ylim=(-r, r))
            ax.axis('off')
            if j == 0:
                ax.set_title(f'{eye}\n({"left" if left[c] else "right"}, nasal →)', fontsize=7, pad=3)
            if c == 0:
                ax.text(-r - 0.5, 0, MAP_NAME[j], rotation=90, ha='right', va='center', fontsize=7, fontweight='bold')
        # colour bar from the composite's own palette (same in all four images)
        pal = palette(bars[0, j].astype(float), 6, 0, bars.shape[2])
        vals = VALUES[MAPS[j]]
        if len(pal) != 31:
            raise ValueError(f'palette of map {j} has {len(pal)} steps')
        cax = fig.add_subplot(gs[j, 5])
        cax.imshow(np.arange(31)[:, None], cmap=ListedColormap(pal / 255), aspect='auto',
                   extent=(0, 1, 31, 0), interpolation='nearest')
        tk = np.arange(0, 31, 5) if j != 1 else np.array([0, 4, 8, 12, 16, 20, 24, 30])
        cax.set_yticks(tk + 0.5, [f'{vals[t]:g}' for t in tk])
        cax.yaxis.tick_right()
        cax.set_xticks([])
        for s in cax.spines.values():
            s.set_visible(False)
        cax.set_box_aspect(4)
    for c0, pat in ((0, 'Referred patient'), (3, 'Not-referred patient')):
        b0, b1 = gs[0, c0].get_position(fig), gs[0, c0 + 1].get_position(fig)
        fig.text((b0.x0 + b1.x1) / 2, 0.965, pat, ha='center', fontsize=7, fontweight='bold')
    EF.save(fig, 'fig4a_original_maps')


if __name__ == '__main__':
    main()
