"""Every report figure carries a 'how to read it' note; img() embeds it under the picture."""
from pathlib import Path

import howto

FIG = Path(__file__).parent / 'figures'


def test_every_report_figure_has_a_note():
    missing = [p.stem for p in FIG.glob('*.png') if howto.note(p.stem) is None]
    assert not missing, missing


def test_all_scans_copy_uses_same_note():
    assert howto.note('shap_beeswarm_noH_allscans') == howto.note('shap_beeswarm_noH')


def test_img_appends_note_and_can_skip_it():
    import build_report as B
    p = next(FIG.glob('ladder.png'))
    assert 'How to read it' in B.img(p)
    assert 'How to read it' not in B.img(p, howto=False)


def test_history_copy_uses_same_note():
    assert howto.note('roc_final_withH') == howto.note('roc_final')


def test_pr_smooth_is_monotone_and_on_grid():
    import numpy as np
    import age_ops as AO
    rc = np.array([1.0, 0.8, 0.8, 0.5, 0.2, 0.0])
    pr = np.array([0.2, 0.3, 0.5, 0.4, 0.9, 1.0])
    g, p = AO.pr_smooth(pr, rc)
    assert len(g) == 101 and np.all(np.diff(p) <= 1e-12) and p[0] == 1.0


def test_stage_auc_reports_se_for_small_stages():
    import numpy as np
    import plots as PL
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(4), np.zeros(20)].astype(int)
    p = rng.random(24) + y * 0.5
    d = PL.stage_auc(y, {'m': p}, np.ones(24, int), np.arange(24))
    r = d[d.stage == 1].iloc[0]
    assert r.small and np.isfinite(r.se) and np.isnan(r.lo)
