"""Builds KC_single_visit_EYE_figures_v6.pptx from the user's v5_1 (2026-12-16) on the E32 cohort (962 scans, no Km F
filter): every plot image replaced, Figure 1a flow drawn from the data, Figure 3 a/b stacked, Figure 4 table and
legend from tables/reading_map_noH.csv, Age only removed from legends, and new supplementary slides (S6 confusion
first visit, S7 confusion all scans, S8 top-20 sectors, S9 precision-recall and score distribution).
Usage: python -I publication_v2/eye_pptx_v6.py
"""
import copy
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.util import Emu

HERE = Path(__file__).resolve().parent
D = HERE / 'eye_figures'
SW, SH = 12192000, 7315200


def fit(slide, img, L, T, W, H, before=None):
    """Add image fitted and centred in the box (L, T, W, H); optionally placed in z-order before a shape."""
    w, h = Image.open(D / f'{img}.png').size
    k = min(W / w, H / h)
    nw, nh = int(w * k), int(h * k)
    pic = slide.shapes.add_picture(str(D / f'{img}.png'), L + (W - nw) // 2, T + (H - nh) // 2, nw, nh)
    if before is not None:
        before._element.addprevious(pic._element)
    return pic


def swap(slide, name, img):
    old = next(sh for sh in slide.shapes if sh.name == name and sh.shape_type == 13)
    fit(slide, img, old.left, old.top, old.width, old.height, before=old)
    old._element.getparent().remove(old._element)


def drop(slide, keep):
    for sh in list(slide.shapes):
        if sh.name not in keep:
            sh._element.getparent().remove(sh._element)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def sector_rows():
    t = pd.read_csv(HERE / 'tables' / 'reading_map_noH.csv')
    side = {'own eye': 'Examined', 'fellow eye': 'Fellow', 'own − fellow': 'Difference'}
    trend = {'higher → referral': 'higher', 'lower → referral': 'lower'}
    out = []
    for r in t.itertuples():
        ring, quad = r.location.split(' mm ')
        out.append((str(r.rank), f'{r.map}, {quad}, {ring} mm', side[r.leading_side],
                    trend.get(r.direction, 'no clear trend'), r.rho_leading))
    return out


def set_cell(cell, text):
    runs = cell.text_frame.paragraphs[0].runs
    runs[0].text = text
    for r in runs[1:]:
        r.text = ''


N1 = ('Figure 1. Study flow and discrimination at the first visit. (a) Flow of the examinations from the Pentacam '
      'image export to the study cohort (962 scans, 535 eyes, 395 patients). The primary analysis uses the first '
      'visit of each eye (535 eyes; 131 referred); the secondary analysis uses all visits (962 scans; 177 referred). '
      'A further 1,741 examinations without map images (554 patients) are used for training only and never scored; '
      'cross-validation is grouped by patient, so no patient is in both the training and the test part of a fold. '
      '(b) Receiver operating characteristic curves for prediction of referral for corneal cross-linking at each '
      "eye's first visit (535 eyes; 131 referred). Both eyes (blue solid): numeric parameters and map features of the "
      'examined and fellow eye, with age (final model). Single eye (green dashed): numeric parameters and map features '
      'of the examined eye, with age. Diagonal, chance. Shading, 95% patient-level bootstrap confidence band (1,000 '
      'resamples). Values are area under the curve [95% CI].')
N2 = ('Figure 2. Discrimination of the final model within disease stages at the first visit. Stages are defined by '
      '(a) front mean keratometry (Km F, D) and (b) back mean radius (Rm B, mm), with thresholds adapted from the '
      'Belin A and B stages. y-axis, area under the receiver operating characteristic curve (ROC-AUC). Each bar is '
      'computed only among eyes of that stage; whiskers, ±1 patient-bootstrap standard error; dotted line, chance. '
      'Referred/total eyes, stages 1 to 4: (a) 100/393, 18/105, 7/22, 6/15; (b) 91/361, 24/102, 5/35, 11/37. '
      'Hatched bars: fewer than 10 referred or 10 not-referred eyes, so the estimate is uncertain.')
N3 = ('Figure 3. What the final model uses (first-visit eyes, 535). (a) The 20 features with the largest mean absolute '
      "SHAP value. Each dot is one eye; position to the right raises the referral score; colour shows the eye's value "
      'of the feature (red high, blue low). "Examined eye" is the eye whose referral is being predicted; "difference" '
      'is examined minus fellow eye. Letters give the Belin ABCD component (A anterior curvature, B posterior surface, '
      'C thickness). (b) Mean absolute SHAP value by source of information: age, the examined eye, the fellow eye and '
      'the difference between the eyes, each split into numeric parameters and map features. The two map-availability '
      'indicators are not shown. SHAP shows what the model uses, not the direction of effect in (b) or cause; the '
      'split of credit between eyes is not uniquely defined.')
N4 = ('Figure 4. Where on the cornea the model looks. (a) One early-stage matched pair: a referred eye and a '
      'not-referred eye of another patient with the same stage, similar Km F and age, shown with their fellow eyes. '
      'All four eyes have Km F below 46.5 D; the pair was chosen as the correctly ranked pair with the least vertical '
      'asymmetry (IVA) across the four eyes, to illustrate early disease. Original Pentacam colour maps, central '
      '10 mm; left eyes are mirrored so that nasal is to the right in every column. Outlines and numbers mark the ten '
      'sectors of (b): examined-eye sectors on the examined eye, fellow-eye sectors on the fellow eye, and difference '
      'sectors on both. (b) Reading guide: the ten corneal sectors with the largest mean absolute SHAP value, '
      'numbered by rank. "Difference" means examined eye minus fellow eye. {weak}Superior is up and nasal is right.')
N5_PRE = ('[NOTE (v6): the suggested Results and Discussion text below was written on the earlier 944-scan cohort. '
          'The panels of Figure 5 are now on the 962-scan cohort; the text must be re-checked (check 3) before use.]\n\n')
N6 = ('Supplementary Figure S1. Model pipeline, from one visit to the referral score. Numeric features: 171 variables. '
      'Map features: 96 per eye for the examined eye, the fellow eye and their difference (288 variables), and two '
      'map-availability flags. Preprocessing and tuning were fitted within training folds only; 1,741 further '
      'examinations enter the training folds only.')
N7 = ('Supplementary Figure S3. Receiver operating characteristic curves over all 962 scans (repeated visits '
      'included; 177 referred). Groups, lines and shading as in Figure 1b.')
N8 = ('Supplementary Figure S5. What the final model would do for 100 first-visit eyes. Each dot is one eye; the 100 '
      'dots keep the cohort\'s mix (about 24 referred, 76 not referred). The referral score is turned into a yes/no '
      'flag by a threshold that catches (a) 90%, (b) 80% or (c) 70% of referred eyes. Dark blue, referred and flagged '
      '(caught); red, referred but not flagged (missed); pink, not referred but flagged (false alarm); light blue, not '
      'referred and not flagged. A stricter threshold misses more referred eyes but raises fewer false alarms. '
      'Thresholds were set on the same out-of-fold scores, so the counts describe the model; they are not validated '
      'operating points. Exact counts are in Supplementary Figure S6.')
N_S6 = ('Supplementary Figure S6. Confusion matrices of the final model at the first visit (535 eyes; 131 referred) '
        'at thresholds that reach sensitivity (a) 0.90, (b) 0.80 and (c) 0.70. Rows, true outcome; columns, model '
        'flag. Each cell gives the number of eyes and its share of the row. PPV, positive predictive value; NPV, '
        'negative predictive value. Thresholds were set on the same out-of-fold scores (descriptive).')
N_S7 = ('Supplementary Figure S7. Confusion matrices as in Supplementary Figure S6, over all 962 scans (repeated '
        'visits included; 177 referred).')
N_S8 = ('Supplementary Figure S8. The 20 corneal sectors with the largest mean absolute SHAP value (first-visit eyes), '
        'numbered by rank; sectors 1 to 10 are those of Figure 4b. Colour, mean absolute SHAP value summed over the '
        'examined eye, the fellow eye and their difference. The table gives the map, location, the eye that carries '
        'most of the importance, and the direction that raises the referral score ("no clear trend": Spearman |ρ| '
        'below 0.3). Superior is up and nasal is right; left eyes are mirrored.')
N_S9 = ('Supplementary Figure S9. Operating characteristics at the first visit (535 eyes). (a) Precision–recall '
        'curves (interpolated precision; AP, average precision, from the raw curve); dotted line, prevalence. Both '
        'eyes and single eye as in Figure 1b. (b) Score of not-referred (light) and referred (dark) eyes for the final '
        'model; dashed line, threshold that catches 90% of referred eyes. Scores are within-fold ranks and the '
        'threshold was set on the same scores, so it is descriptive, not validated.')


def new_slide(p, template, title, img, text):
    s = p.slides.add_slide(template.slide_layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    tt = copy.deepcopy(next(sh for sh in template.shapes if sh.name == 'Title 1')._element)
    s.shapes._spTree.append(tt)
    t = next(sh for sh in s.shapes if sh.name == 'Title 1')
    runs = t.text_frame.paragraphs[0].runs
    runs[0].text = title
    for r in runs[1:]:
        r.text = ''
    fit(s, img, 457200, 822960, SW - 914400, SH - 822960 - 228600)
    notes(s, text)
    return s


def main():
    p = Presentation(D / 'KC_single_visit_EYE_figures_v5_1.pptx')
    S = list(p.slides)
    # Figure 1
    s = S[0]
    roc = next(sh for sh in s.shapes if sh.name == 'Picture 27')
    box = (roc.left, roc.top, roc.width, roc.height)
    drop(s, {'Title 1', 'TextBox 2', 'TextBox 3'})
    fit(s, 'fig1a_flow', 457200, 868680, 5852160, SH - 868680 - 182880)
    fit(s, 'fig1b_roc', *box)
    notes(s, N1)
    # Figure 2
    swap(S[1], 'Picture 3', 'fig2_stage_auc')
    notes(S[1], N2)
    # Figure 3: a above b
    s = S[2]
    la = next(sh for sh in s.shapes if sh.name == 'TextBox 2')
    lb = next(sh for sh in s.shapes if sh.name == 'TextBox 4')
    drop(s, {'Title 1', 'TextBox 2', 'TextBox 4'})
    top, avail = 777240, SH - 777240 - 137160
    ha, hb = 128, 62
    w = int(avail * 180 / (ha + hb + 4))
    x = (SW - w) // 2
    a = fit(s, 'fig3a_shap_beeswarm', x, top, w, int(avail * ha / (ha + hb + 4)))
    b = fit(s, 'fig3b_shap_sources', x, top + int(avail * (ha + 4) / (ha + hb + 4)), w, int(avail * hb / (ha + hb + 4)))
    la.left, la.top = x - Emu(320040), a.top
    lb.left, lb.top = x - Emu(320040), b.top
    notes(s, N3)
    # Figure 4
    s = S[3]
    swap(s, 'Picture 7', 'fig4a_original_maps')
    swap(s, 'Picture 5', 'fig4b_dartboards')
    tbl = next(sh for sh in s.shapes if sh.has_table).table
    rows = sector_rows()
    for i, (no, where, eye, tr, _) in enumerate(rows, 1):
        for j, v in enumerate((no, where, eye, tr)):
            set_cell(tbl.cell(i, j), v)
    weak = [r[0] for r in rows if abs(r[4]) < 0.5]
    wtxt = (f'Trends for sectors {", ".join(weak[:-1])} and {weak[-1]} are weak (Spearman |ρ| below 0.5). '
            if len(weak) > 1 else f'The trend for sector {weak[0]} is weak (Spearman |ρ| below 0.5). ' if weak else '')
    notes(s, N4.format(weak=wtxt))
    # Figure 5
    swap(S[4], 'Picture 3', 'fig5_map_measurements')
    notes(S[4], N5_PRE + S[4].notes_slide.notes_text_frame.text)
    # S1 pipeline
    for sh in S[5].shapes:
        if sh.has_text_frame and '1,487' in sh.text_frame.text:
            for para in sh.text_frame.paragraphs:  # number may be split over runs: rewrite the paragraph's runs
                if '1,487' in ''.join(r.text for r in para.runs):
                    txt = ''.join(r.text for r in para.runs).replace('1,487', '1,741')
                    para.runs[0].text = txt
                    for r in para.runs[1:]:
                        r.text = ''
    notes(S[5], N6)
    # S3, S5
    swap(S[6], 'Picture 3', 'figS3_roc_allscans')
    notes(S[6], N7)
    swap(S[7], 'Picture 3', 'figS5_per100')
    notes(S[7], N8)
    # new supplementary slides
    for title, img, txt in (('Supplementary Figure S6', 'figS_confusion_firstvisit', N_S6),
                            ('Supplementary Figure S7', 'figS_confusion_allscans', N_S7),
                            ('Supplementary Figure S8', 'figS_top20_sectors', N_S8),
                            ('Supplementary Figure S9', 'figS5_operating', N_S9)):
        new_slide(p, S[7], title, img, txt)
    p.save(D / 'KC_single_visit_EYE_figures_v6.pptx')
    print('saved v6;', 'weak sectors:', weak)


if __name__ == '__main__':
    main()
