"""Builds KC_single_visit_EYE_figures_v5.pptx from v4: plot images replaced by the eye_figures.py / fig4_maps.py
exports (each fitted and centred in the v4 picture box) and the Figure 4 legend updated. Layout, text and other
slides unchanged. Usage: python -I publication_v2/eye_pptx.py"""
from pathlib import Path

from PIL import Image
from pptx import Presentation

D = Path(__file__).resolve().parent / 'eye_figures'
# (slide number, picture shape name, new image)
SWAP = [(1, 'Picture 26', 'fig1b_roc'), (2, 'Picture 2', 'fig2_stage_auc'), (3, 'Picture 3', 'fig3a_shap_beeswarm'),
        (4, 'Picture 3', 'fig4a_original_maps'), (5, 'Picture 2', 'fig5_map_measurements'),
        (6, 'Picture 3', 'figS1a_sectors'), (8, 'Picture 2', 'figS3_roc_allscans'), (10, 'Picture 2', 'figS5_operating')]
FIG4_NOTE = (
    'Figure 4. Where on the cornea the model looks. (a) One matched pair: a referred eye and a not-referred eye of '
    'another patient with the same stage, similar Km F and the same age, shown with their fellow eyes (the pair the '
    'final model separates most clearly, chosen to illustrate). Original Pentacam colour maps, central 10 mm; left eyes '
    'are mirrored so that nasal is to the right in every column. Outlines and numbers mark the ten sectors of (b): '
    'examined-eye sectors on the examined eye, fellow-eye sectors on the fellow eye, and difference sectors on both '
    '(sector 9, whose importance is shared equally by the examined eye and the difference, is drawn on both). '
    '(b) Reading guide: the ten corneal sectors with the largest mean absolute SHAP value, numbered by rank. '
    '"Difference" means examined eye minus fellow eye. Trends for sectors 3, 4 and 8 are weak (Spearman |ρ| below '
    '0.5). Superior is up and nasal is right.')


def main():
    p = Presentation(D / 'KC_single_visit_EYE_figures_v4.pptx')
    for n, shape, img in SWAP:
        s = p.slides[n - 1]
        old = next(sh for sh in s.shapes if sh.name == shape and sh.shape_type == 13)
        L, T, W, H = old.left, old.top, old.width, old.height
        w, h = Image.open(D / f'{img}.png').size
        k = min(W / w, H / h)
        nw, nh = int(w * k), int(h * k)
        pic = s.shapes.add_picture(str(D / f'{img}.png'), L + (W - nw) // 2, T + (H - nh) // 2, nw, nh)
        old._element.addprevious(pic._element)  # keep z-order
        old._element.getparent().remove(old._element)
    tbl = next(sh for sh in p.slides[3].shapes if sh.has_table).table
    runs = tbl.cell(9, 2).text_frame.paragraphs[0].runs
    runs[0].text = 'Examined + difference'
    for r in runs[1:]:
        r.text = ''
    p.slides[3].notes_slide.notes_text_frame.text = FIG4_NOTE
    p.save(D / 'KC_single_visit_EYE_figures_v5.pptx')
    print('saved v5')


if __name__ == '__main__':
    main()
