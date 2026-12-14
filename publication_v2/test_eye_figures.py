"""Cheap checks for eye_figures.py (no data needed except the label test, which only uses column names)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import eye_figures as EF  # noqa: E402


def test_labels_have_no_scanned_or_own():
    cols = ['age', 'fel_IVA:', 'worse_IVA:', 'own_image', 'has_fellow_image', 'asym_C.Vol D 3mm:', 'Pachy Pupil:',
            'fel_R Min (mm)', 'fel_D4mm Prog', 'R_own0', 'R_fel5', 'R_asym10', 'R_asym40']
    for c in cols:
        try:
            lab = EF.eye_label(c)
        except Exception:  # column not valid for the current radiomics index: not what is tested here
            continue
        low = lab.lower()
        assert 'scanned' not in low and ' own' not in low and 'own ' not in low, lab


def test_side_wording():
    assert EF.SIDE_NAME == {'own': 'Examined eye', 'fel': 'Fellow eye', 'asym': 'Difference'}
    assert EF.eye_label('fel_IVA:').endswith('fellow eye')
    assert EF.eye_label('asym_C.Vol D 3mm:') == 'Corneal volume 3 mm, difference'
    assert EF.eye_label('worse_IVA:') .startswith('IVA worse in examined eye than in fellow eye')


def test_source_order_and_values():
    got = {'Age': 0.5528, 'Fellow eye, numeric': 0.5196, 'Fellow eye, maps': 0.2142, 'Examined eye, maps': 0.1277,
           'Examined eye, numeric': 0.0228, 'Maps available': 0.0214}
    rows = EF.order_sources(got)
    assert [r[0] for r in rows] == list(EF.SOURCE_EXPECT)
    assert all(abs(v - EF.SOURCE_EXPECT[k]) < 0.0005 for k, v in rows)


def test_model_names():
    assert list(EF.NAME.values()) == ['Both eyes', 'Single eye', 'Age only']
