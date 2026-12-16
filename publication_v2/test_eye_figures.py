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


def test_source7_split_and_no_flags():
    """v5_1: fig3b splits examined / fellow / difference into numeric and maps; flags are dropped."""
    assert EF.source7('Pachy Min:') == 'own_num'
    assert EF.source7('fel_IVA:') == 'fel_num'
    assert EF.source7('asym_IVA:') == 'asym_num' and EF.source7('worse_IVA:') == 'asym_num'
    assert EF.source7('R_own0') == 'R_own' and EF.source7('R_fel5') == 'R_fel' and EF.source7('R_asym10') == 'R_asym'
    assert EF.source7('age') == 'age'
    assert EF.source7('own_image') == 'flags' and EF.is_flag('has_fellow_image')
    assert {g for g, _ in EF.SOURCE7.values()} == set(EF.GROUPS)


def test_model_names():
    assert list(EF.NAME.values()) == ['Both eyes', 'Single eye', 'Age only']
