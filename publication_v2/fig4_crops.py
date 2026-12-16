"""Figure 4a (Eye): crops of the ORIGINAL Pentacam four-map composites of the Figure 4 matched pair.

User authorisation 2026-12-14: the four composites (referred eye, its fellow, not-referred match, its fellow) may be
read from data/image_scans for this figure only. They are resolved through the decoder's own file order
(decode_hr.files(), row-aligned with decoded_hr_meta) and checked against the stored decoded maps; no path or
filename is ever printed, logged or saved. Only the map discs (+-HALF px around each map centre, masked to the
disc) and the colour-bar strips are kept; the header and all text fields are never copied.
Output ONLY to publication_v2/local/ (gitignored) until the user approves the crops.
Usage: python -I publication_v2/fig4_crops.py
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT), str(OUT.parent / 'kcref')]
import decode_hr as DH  # noqa: E402
from decode_maps import BAR, CENTRE, HALF, MAPS, decode  # noqa: E402

LOCAL = OUT / 'local'
PX_MM = 28.9


def pair_rows():
    """decoded_hr rows of (referred, referred fellow, match, match fellow) and whether each is a left eye."""
    import cases as CS  # noqa: F401  (same selection as the report figure)
    import plots as PL
    import features as F
    import model as M
    info = PL.cohort_info()
    sh = PL.load_shap('noH')
    pr, sub, s_fin, _ = PL.pairs(sh, info, 'noH')
    p, q = sub[pr.pos_idx.values], sub[pr.neg_idx.values]
    # v5_1 (user 2026-12-16): the earlier pair (largest gap) had a too-advanced fellow eye; choose a subtler case.
    # Rule: both eyes in stage A1, both fellow eyes Km F < 48 D, pair ranked correctly, gap nearest the median
    # gap of such pairs.
    jf = list(sh['cols']).index('fel_Km F (D):')
    gap = s_fin[p] - s_fin[q]
    ok = (info['A'][p] == 1) & (info['A'][q] == 1) & (sh['raw'][p, jf] < 48) & (sh['raw'][q, jf] < 48) & (gap > 0)
    cand = np.flatnonzero(ok)
    k = int(cand[np.argmin(np.abs(gap[cand] - np.median(gap[cand])))])
    print(f'pair {k}: {len(cand)} candidates, gap {gap[k]:.2f} (median {np.median(gap[cand]):.2f})')
    D = F.build(M.cohort())
    return [int(D['own'][p[k]]), int(D['felc'][p[k]]), int(D['own'][q[k]]), int(D['felc'][q[k]])]


def crops(row):
    """Map-disc crops (RGB, outside the disc white) and colour-bar strips of one composite."""
    import pandas as pd
    meta = pd.read_parquet(DH.DATA / 'decoded_hr_meta.parquet')
    hr = np.load(DH.DATA / 'decoded_hr.npy', mmap_mode='r')
    f = DH.files()[row]
    im = np.asarray(Image.open(f).convert('RGB'))
    left = meta.eye.iloc[row] == 'left'
    # identity check: re-decode the thickness map and compare with the stored row
    d, _ = decode(im.astype(np.float32), MAPS[0])
    v = DH.blocks(d)
    v = v[:, ::-1] if left else v
    st = np.asarray(hr[row, 0], float)
    ok = np.isfinite(v) & np.isfinite(st)
    assert ok.mean() > 0.3 and np.nanmax(np.abs(v[ok] - st[ok])) < 1e-3, 'composite does not match decoded row'
    yy, xx = np.mgrid[-HALF:HALF, -HALF:HALF]
    disc = np.hypot(xx, yy) <= HALF - 2
    out = {}
    for m in MAPS:
        cx, cy = CENTRE[m]
        c = im[cy - HALF:cy + HALF, cx - HALF:cx + HALF].copy()
        c[~disc] = 255
        x, y0, y1 = BAR[m]
        out[m] = (c, im[y0:y1, x - 6:x + 7].copy())
    return out, left


def main():
    LOCAL.mkdir(exist_ok=True)
    rows = pair_rows()
    labs = ['Referred, examined', 'Referred, fellow', 'Not referred, examined', 'Not referred, fellow']
    res = {}
    for r, lab in zip(rows, labs):
        res[lab] = crops(r)
        print(lab, '| left eye' if res[lab][1] else '| right eye')
    np.save(LOCAL / 'fig4_crops.npy', np.array([[res[l][0][m][0] for m in MAPS] for l in labs]))
    np.save(LOCAL / 'fig4_bars.npy', np.array([[np.resize(res[l][0][m][1], (355, 13, 3)) for m in MAPS] for l in labs]))
    np.save(LOCAL / 'fig4_left.npy', np.array([res[l][1] for l in labs]))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 8, figsize=(16, 8.5), gridspec_kw=dict(width_ratios=[1, .12] * 4))
    for i, l in enumerate(labs):
        for j, m in enumerate(MAPS):
            c, b = res[l][0][m]
            ax[j, 2 * i].imshow(c)
            ax[j, 2 * i + 1].imshow(b, aspect='auto')
            if j == 0:
                ax[j, 2 * i].set_title(f'{l} ({"left" if res[l][1] else "right"} eye, not mirrored)', fontsize=8)
    for a in ax.flat:
        a.set_xticks([]), a.set_yticks([])
    fig.tight_layout()
    fig.savefig(LOCAL / 'fig4_crops_review.png', dpi=110)
    print('saved review sheet in publication_v2/local/')


if __name__ == '__main__':
    main()
