"""Context pack for paper writing (e.g. a Claude project): the report as Markdown text with figure references, the
figures as compressed JPEGs, and a light self-contained HTML. Built from report.html; run after build_report.py.

    context_pack/report.md          all text, tables (Markdown), figure placeholders + 'how to read it' notes
    context_pack/figures/<topic>/<name>.jpg  one JPEG per figure (max 1600 px wide), by topic;
                                    executive-summary figures also copied to figures/00_executive_summary/
    context_pack/report_light.html  the full report with JPEG figures (well under 40 MB)
"""
import base64
import io
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image

OUT = Path(__file__).parent
PACK = OUT / 'context_pack'
MAXW, Q = 1600, 82
# figure-name prefix -> sub-folder (first match wins); *_allscans copies go to 07_all_scans
TOPICS = [('diagram_', '01_data_and_model'), ('roc_age', '03_age'), ('age_', '03_age'), ('shap_age', '03_age'),
          ('stage_auc_age_group', '03_age'), ('roc_', '02_performance'), ('ladder', '02_performance'),
          ('stage_auc', '02_performance'), ('operating', '02_performance'), ('shap_', '04_shap'),
          ('robustness', '04_shap'), ('pairs_gap', '04_shap'), ('cornea_', '05_cornea'),
          ('reading_map', '06_reading_atlas'), ('r_gallery', '06_reading_atlas'), ('atlas_', '06_reading_atlas')]
EXEC = '00_executive_summary'


def topic(name):
    if name.endswith('_allscans'):
        return '07_all_scans'
    return next((t for k, t in TOPICS if name.startswith(k)), '08_other')
IMG_RE = re.compile(r'<img alt="([^"]+)" src="data:image/png;base64,([^"]+)">')


def jpeg(b64):
    im = Image.open(io.BytesIO(base64.b64decode(b64))).convert('RGB')
    if im.width > MAXW:
        im = im.resize((MAXW, round(im.height * MAXW / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=Q, optimize=True)
    return buf.getvalue()


class MD(HTMLParser):
    """Minimal HTML -> Markdown: headings, paragraphs, lists, tables, bold, code, details, figure placeholders."""
    BLOCK = {'p', 'div', 'details', 'summary', 'ol', 'ul', 'br', 'h1', 'h2', 'h3', 'h4', 'table'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip, self.lists, self.row, self.rows, self.cell = [], 0, [], None, None, None

    def w(self, s):
        (self.cell if self.cell is not None else self.out).append(s)

    def handle_starttag(self, tag, a):
        a = dict(a)
        if tag in ('style', 'script', 'head', 'title'):
            self.skip += 1
        elif tag in ('h1', 'h2', 'h3', 'h4'):
            self.w('\n\n' + '#' * int(tag[1]) + ' ')
        elif tag in ('p', 'div', 'details'):
            self.w('\n\n')
        elif tag == 'summary':
            self.w('\n\n**')
        elif tag in ('ol', 'ul'):
            self.lists.append([tag, 0])
            self.w('\n')
        elif tag == 'li':
            L = self.lists[-1] if self.lists else ['ul', 0]
            L[1] += 1
            self.w('\n' + ('%d. ' % L[1] if L[0] == 'ol' else '- '))
        elif tag in ('b', 'strong'):
            self.w('**')
        elif tag == 'code':
            self.w('`')
        elif tag == 'br':
            self.w('\n')
        elif tag == 'img':
            self.w(f'\n\n[FIGURE: figures/{topic(a.get("alt"))}/{a.get("alt")}.jpg]\n\n')
        elif tag == 'table':
            self.rows = []
        elif tag == 'tr':
            self.row = []
        elif tag in ('td', 'th'):
            self.cell = []

    def handle_endtag(self, tag):
        if tag in ('style', 'script', 'head', 'title'):
            self.skip -= 1
        elif tag in ('b', 'strong'):
            self.w('**')
        elif tag == 'summary':
            self.w('**\n')
        elif tag == 'code':
            self.w('`')
        elif tag in ('ol', 'ul') and self.lists:
            self.lists.pop()
            self.w('\n')
        elif tag in ('td', 'th') and self.cell is not None:
            self.row.append(' '.join(''.join(self.cell).split()).replace('|', '\\|'))
            self.cell = None
        elif tag == 'tr' and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        elif tag == 'table' and self.rows:
            n = max(len(r) for r in self.rows)
            rows = [r + [''] * (n - len(r)) for r in self.rows]
            md = ['| ' + ' | '.join(rows[0]) + ' |', '|' + '---|' * n] + ['| ' + ' | '.join(r) + ' |' for r in rows[1:]]
            self.out.append('\n\n' + '\n'.join(md) + '\n\n')
            self.rows = None
        elif tag in ('p', 'div', 'h1', 'h2', 'h3', 'h4', 'details'):
            self.w('\n')

    def handle_data(self, d):
        if not self.skip:
            self.w(d if self.cell is not None else re.sub(r'\s+', ' ', d))


def main():
    src = (OUT / 'report.html').read_text(encoding='utf-8')
    import shutil
    shutil.rmtree(PACK / 'figures', ignore_errors=True)
    i = src.find('<h2 id="exec"')
    ex = set(IMG_RE.findall(src[i:src.find('<h2', i + 5)]))
    ex = {n for n, _ in ex}
    cache = {}

    def light(m):
        name, b64 = m.group(1), m.group(2)
        if name not in cache:
            cache[name] = jpeg(b64)
            for d in (topic(name),) + ((EXEC,) if name in ex else ()):
                (PACK / 'figures' / d).mkdir(parents=True, exist_ok=True)
                (PACK / 'figures' / d / f'{name}.jpg').write_bytes(cache[name])
        return f'<img alt="{name}" src="data:image/jpeg;base64,{base64.b64encode(cache[name]).decode()}">'

    html = IMG_RE.sub(light, src)
    (PACK / 'report_light.html').write_text(html, encoding='utf-8')
    p = MD()
    p.feed(src)
    md = re.sub(r'\n{3,}', '\n\n', ''.join(p.out)).strip() + '\n'
    md = re.sub(r'[ \t]+\n', '\n', md)
    head = ('<!-- Context pack generated from publication_v2/report.html by context_pack.py. Figures are referenced as '
            '[FIGURE: figures/<topic>/<name>.jpg]; the JPEGs are in context_pack/figures/<topic>/, and the executive-summary '
            f'figures are also copied to figures/{EXEC}/. -->\n\n')
    (PACK / 'report.md').write_text(head + md, encoding='utf-8')
    for f in ('report.md', 'report_light.html'):
        print(f, f'{(PACK / f).stat().st_size / 1e6:.1f} MB')
    print('figures', len(cache), f'{sum(map(len, cache.values())) / 1e6:.1f} MB')


if __name__ == '__main__':
    sys.exit(main())
