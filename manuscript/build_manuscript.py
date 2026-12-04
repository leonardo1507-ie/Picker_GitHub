"""Build the capstone manuscript from the recorded study outputs."""
import argparse
from datetime import date, timedelta
from pathlib import Path
import csv
import gzip
import os
import json
import re
from statistics import median

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--study-output', type=Path, default=project / 'outputs')
parser.add_argument('--out', type=Path, default=project / 'outputs')
parser.add_argument('--code-url', default=os.environ.get('PICKER_CODE_URL'), help='Public repository URL for the cover')
args = parser.parse_args()
src, out = args.study_output, args.out
out.mkdir(parents=True, exist_ok=True)

with (src / 'expanded_take_results.csv').open() as file:
    rows = list(csv.DictReader(file))
paths = json.loads((src / 'expanded_take_results.json').read_text())['rows']
dates = sorted({row['as_of'] for row in rows})
cohorts = [[row for row in rows if row['as_of'] == start] for start in dates]
first, middle, last = cohorts


def pct(value):
    return f'{float(value):.1%}'


def signed(value):
    return f'{float(value):+.1%}'


def points(value, show_sign=False):
    return f'{100 * float(value):+.1f}' if show_sign else f'{100 * abs(float(value)):.1f}'


def dollars(value):
    return f'${value:,.2f}'


def display_date(value):
    day = date.fromisoformat(value)
    return f'{day.day} {day:%B %Y}'


def difference(row, metric):
    return float(row[f'expanded_{metric}']) - float(row[f'spotlight_{metric}'])


def summarize(group):
    outcomes = [
        (difference(row, 'return') > 1e-10, difference(row, 'vol') < -1e-10,
         difference(row, 'drawdown') > 1e-10)
        for row in group
    ]
    return dict(
        date=display_date(group[0]['as_of']),
        weeks=int(group[0]['weeks']),
        eligible=f"{int(group[0]['eligible_count']):,}",
        wins=sum(item[0] for item in outcomes),
        vol_wins=sum(item[1] for item in outcomes),
        dd_wins=sum(item[2] for item in outcomes),
        all_wins=sum(map(all, outcomes)),
        gap=points(median(difference(row, 'return') for row in group), True),
        vol_gap=points(median(difference(row, 'vol') for row in group)),
        dd_gap=points(median(difference(row, 'drawdown') for row in group)),
    )


summaries = [summarize(group) for group in cohorts]
first_by_theme = {row['theme']: row for row in first}
space = first_by_theme['Space']
space_last = next(row for row in last if row['theme'] == 'Space')
space_path = next(row for row in paths if row['take_id'] == space['take_id'] and row['as_of'] == space['as_of'])
chips = first_by_theme['Chips & hardware']
cyber = first_by_theme['Cybersecurity']
consumer = first_by_theme['Consumer']
food = first_by_theme['Healthy food']
with gzip.open(project / 'data/expanded_us.json.gz', 'rt') as file:
    additional = len(json.load(file)['securities'])

formatting = {
    f'{prefix}_{key}': value
    for prefix, summary in zip(('first', 'middle', 'last'), summaries)
    for key, value in summary.items()
}
formatting.update(
    n=len(first),
    end_date=display_date(first[0]['end']),
    additional=f'{additional:,}',
    missing=sum(int(row[key]) for row in rows for key in ('expanded_missing', 'spotlight_missing')),
    space_return=signed(space['expanded_return']),
    space_spot_return=signed(space['spotlight_return']),
    space_vol=pct(space['expanded_vol']),
    space_spot_vol=pct(space['spotlight_vol']),
    space_loss=dollars(-1000 * float(space['expanded_drawdown'])),
    space_spot_loss=dollars(-1000 * float(space['spotlight_drawdown'])),
    space_trough=dollars(1000 * (1 + float(space['expanded_drawdown']))),
    space_spot_trough=dollars(1000 * (1 + float(space['spotlight_drawdown']))),
    space_500_loss=dollars(-500 * float(space['expanded_drawdown'])),
    space_last_return=signed(space_last['expanded_return']),
    space_last_spot_return=signed(space_last['spotlight_return']),
    chips_gap=points(difference(chips, 'return'), True),
    chips_dd=pct(chips['expanded_drawdown']),
    chips_spot_dd=pct(chips['spotlight_drawdown']),
    cyber_return=signed(cyber['expanded_return']),
    cyber_spot_return=signed(cyber['spotlight_return']),
    cyber_dd=pct(cyber['expanded_drawdown']),
    cyber_spot_dd=pct(cyber['spotlight_drawdown']),
    consumer_gap=points(difference(consumer, 'return')),
    food_gap=points(difference(food, 'return')),
    food_loss=pct(abs(float(food['expanded_return']))),
)
ms = (Path(__file__).parent / 'manuscript.txt').read_text().format(**formatting)
body = ms[ms.index('# 1.'):ms.index('# Acknowledgment')]
word_count = lambda t: len(re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b",t))
wc = word_count(re.sub(r'^[@#].*$', '', body, flags=re.M))
aw = word_count(ms[ms.index('\n'):ms.index('# 1.')])
assert 2000 <= wc <= 3000 and aw <= 250
print(f'Word counts: body {wc}, abstract {aw}')

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
title = 'Picker and the Risk of Thematic Portfolios'
doc.core_properties.title = title
doc.core_properties.subject = 'AI for Finance capstone'
doc.core_properties.author = 'Leonardo Gandini'
doc.core_properties.last_modified_by = 'Leonardo Gandini'
for style in doc.styles:
    if style.type in (1, 2):
        style.font.name = 'Times New Roman'
        style.font.color.rgb = RGBColor.from_string('000000')
        fonts = style.element.xpath('./w:rPr/w:rFonts')
        for node in fonts:
            for attr in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme'):
                node.attrib.pop(qn(f'w:{attr}'), None)
normal = doc.styles['Normal']
normal.font.size = Pt(12)
normal.paragraph_format.line_spacing = 1.1
normal.paragraph_format.space_after = Pt(6)
for name, size, before in [('Title',19,0), ('Heading 1',15,12), ('Heading 2',12,10)]:
    style = doc.styles[name]
    style.font.size = Pt(size)
    style.paragraph_format.space_before = Pt(before)
    style.paragraph_format.space_after = Pt(6)
    for el in style.element.xpath('./w:pPr/w:pBdr'):
        el.getparent().remove(el)
cap_style = doc.styles['Caption']
cap_style.font.size = Pt(10)
cap_style.font.italic = False
cap_style.paragraph_format.space_after = Pt(5)
cap_style.paragraph_format.keep_with_next = True
foot = sec.footer.paragraphs[0]
foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
field = OxmlElement('w:fldSimple')
field.set(qn('w:instr'), 'PAGE')
foot._p.append(field)
doc.add_paragraph(title, 'Title')
for label in (
    'Leonardo Gandini',
    'AI for Finance Capstone, Type A Free Application',
    'MiF AG-1',
    'Professor Josep Gisbert, December 2026',
    f'Main text word count {wc:,}',
):
    paragraph = doc.add_paragraph(label)
    paragraph.paragraph_format.space_after = Pt(4)
p = doc.add_paragraph('Code repository ')
if args.code_url:
    from docx.opc.constants import RELATIONSHIP_TYPE
    link = OxmlElement('w:hyperlink')
    link.set(qn('r:id'), doc.part.relate_to(args.code_url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    run = OxmlElement('w:r')
    text = OxmlElement('w:t')
    text.text = args.code_url
    run.append(text)
    link.append(run)
    p._p.append(link)
else:
    p.add_run('Public GitHub URL pending')
doc.add_page_break()

ns = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
footnotes = etree.Element(qn('w:footnotes'), nsmap={'w': ns})
for ident, typ in [(-1,'separator'),(0,'continuationSeparator')]:
    note = etree.SubElement(footnotes, qn('w:footnote'), {qn('w:id'): str(ident), qn('w:type'): typ})
    p = etree.SubElement(note, qn('w:p'))
    etree.SubElement(etree.SubElement(p, qn('w:r')), qn('w:' + typ))
refs = {
    'ALLOCATION': 'U.S. Securities and Exchange Commission, “Asset Allocation and Diversification.” https://www.investor.gov/introduction-investing/getting-started/asset-allocation.',
    'FRACTIONS': 'U.S. Securities and Exchange Commission, “Fractional Share Investing.” https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins/fractional-share-investing-buying-slice-instead-whole-share.',
    'NASDAQ': 'Nasdaq Trader, “Symbol Directory Definitions.” https://www.nasdaqtrader.com/Trader.aspx?id=SymbolDirDefs.',
    'YAHOO': 'Yahoo Finance Help, “What is the adjusted close?” https://help.yahoo.com/kb/SLN28256.html.',
}
note_count = 0

def append_note(par, text):
    global note_count
    note_count += 1
    x = OxmlElement('w:footnoteReference')
    x.set(qn('w:id'), str(note_count))
    r = par.add_run()
    r.font.superscript = True
    r._r.append(x)
    f = etree.SubElement(footnotes, qn('w:footnote'), {qn('w:id'): str(note_count)})
    p = etree.SubElement(f, qn('w:p'))
    r = etree.SubElement(p, qn('w:r'))
    rp = etree.SubElement(r, qn('w:rPr'))
    etree.SubElement(rp, qn('w:vertAlign'), {qn('w:val'): 'superscript'})
    etree.SubElement(r, qn('w:footnoteRef'))
    r = etree.SubElement(p, qn('w:r'))
    rp = etree.SubElement(r, qn('w:rPr'))
    etree.SubElement(rp, qn('w:sz'), {qn('w:val'): '20'})
    tx = etree.SubElement(r, qn('w:t'), {'{http://www.w3.org/XML/1998/namespace}space': 'preserve'})
    tx.text = ' ' + text

def table(caption, data, widths, source):
    doc.add_paragraph(caption, 'Caption')
    t = doc.add_table(rows=0, cols=len(widths))
    t.style = 'Table Grid'
    t.autofit = False
    for i, width in enumerate(widths):
        t.columns[i].width = Inches(width)
    for j, items in enumerate(data):
        row = t.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        if j == 0:
            row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for i, cell in enumerate(row.cells):
            cell.width = Inches(widths[i])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = j != len(data)-1
            r = p.add_run(items[i])
            r.font.size, r.bold = Pt(10.5), j == 0
            if j == 0:
                fill = OxmlElement('w:shd')
                fill.set(qn('w:fill'), 'E7EDF3')
                cell._tc.get_or_add_tcPr().append(fill)
    p = doc.add_paragraph(source)
    p.paragraph_format.space_before = Pt(4)
    p.runs[0].font.size = Pt(10)

def cohort_table():
    data = [('Start week', 'Weeks', 'Eligible', 'Higher return', 'Median return gap', 'Lower vol.', 'Shallower drawdown', 'All three')]
    for group, summary in zip(cohorts, summaries):
        total = len(group)
        data.append((group[0]['as_of'], str(summary['weeks']), summary['eligible'],
                     f"{summary['wins']}/{total}", f"{summary['gap']} pp",
                     f"{summary['vol_wins']}/{total}", f"{summary['dd_wins']}/{total}",
                     f"{summary['all_wins']}/{total}"))
    table('Table 1. Picker versus spotlight at three start dates', data,
          [.98, .59, .65, .86, .96, .72, 1.02, .72],
          f"Source. Picker, expanded_take_results.csv. All windows end the week of {formatting['end_date']}.")


def space_risk_table():
    data = [('Measure', 'Picker supply chain', 'Spotlight stocks')]
    for label, field, formatter in (
        ('Cumulative net return', 'return', signed),
        ('Annualized volatility', 'vol', pct),
        ('Maximum drawdown', 'drawdown', pct),
        ('Historical loss from a $1,000 peak', 'drawdown', lambda value: dollars(-1000 * float(value))),
        ('Remaining value at trough', 'drawdown', lambda value: dollars(1000 * (1 + float(value)))),
    ):
        data.append((label, formatter(space[f'expanded_{field}']), formatter(space[f'spotlight_{field}'])))
    table('Table 2. Space data centers risk and return, April replay', data, [3.15, 1.75, 1.60],
          'Source. Picker, expanded_take_results.csv. The loss is measured from each basket’s own peak.')


def take_table():
    data = [('Take', 'Picker return', 'Spotlight return', 'Gap (pp)', 'Picker vol.', 'Spotlight vol.', 'Picker drawdown', 'Spotlight drawdown')]
    for row in sorted(first, key=lambda row: difference(row, 'return'), reverse=True):
        data.append((row['theme'], signed(row['expanded_return']), signed(row['spotlight_return']),
                     points(difference(row, 'return'), True), pct(row['expanded_vol']), pct(row['spotlight_vol']),
                     pct(row['expanded_drawdown']), pct(row['spotlight_drawdown'])))
    table(f"Table A1. Take-level results, {formatting['first_date']} to {formatting['end_date']}", data,
          [1.17, .75, .79, .58, .63, .85, .84, .89],
          'Source. Picker, expanded_take_results.csv. Returns are cumulative in USD after modeled costs.')


def figure(plot, name, caption):
    import matplotlib.pyplot as plt

    path = out / 'figures' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    plot.tight_layout()
    plot.savefig(path, dpi=220, facecolor='white')
    plt.close(plot)
    doc.add_paragraph(caption, 'Caption')
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(6.25))


def draw_gaps():
    import matplotlib.pyplot as plt

    ranked = sorted(first, key=lambda row: difference(row, 'return'))
    gaps = [100 * difference(row, 'return') for row in ranked]
    plot, ax = plt.subplots(figsize=(8, 4.65))
    colors = ['#9A584A' if value < 0 else '#007E73' for value in gaps]
    ax.barh([row['theme'] for row in ranked], gaps, color=colors, height=.65, zorder=2)
    ax.axvline(0, color='#334750', lw=1, zorder=3)
    ax.set_xlim(min(gaps) - 13, max(gaps) + 14)
    ax.set_xlabel('Picker net return minus spotlight net return (percentage points)', fontsize=10)
    ax.grid(axis='x', alpha=.3, zorder=0)
    ax.tick_params(axis='both', length=0, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.bar_label(ax.containers[0], labels=[f'{v:+.1f}' for v in gaps], padding=3, fontsize=9)
    figure(plot, 'fig5_expanded_return_gaps.png',
           'Figure 1. April replay net return differences by theme. Source. Picker weekly backtest.')


def draw_space():
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    start = date.fromisoformat(space['as_of'])
    weeks = [start + timedelta(weeks=i) for i in range(len(space_path['nav']['expanded']))]
    assert weeks[-1] == date.fromisoformat(space['end'])
    plot, ax = plt.subplots(figsize=(8, 3.35))
    for key, label, color in (('expanded', 'Picker', '#007E73'), ('spotlight', 'Spotlight stocks', '#9A584A')):
        peak = 1.0
        drawdowns = []
        for value in space_path['nav'][key]:
            peak = max(peak, value)
            drawdowns.append(value / peak - 1)
        assert abs(min(drawdowns) - float(space[f'{key}_drawdown'])) < 1e-10
        ax.plot(weeks, drawdowns, color=color, label=label, linewidth=1.8)
        trough = min(range(len(drawdowns)), key=drawdowns.__getitem__)
        ax.scatter(weeks[trough], drawdowns[trough], color=color, s=22, zorder=4)
    ax.legend(loc='lower left', frameon=False, bbox_to_anchor=(0, 1), ncol=2)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(weeks[0], weeks[-1])
    ax.set_xticks([weeks[0], *weeks[13:-6:13], weeks[-1]])
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.set_ylabel('Decline from running peak')
    ax.grid(axis='y', alpha=.25)
    for spine in ax.spines.values():
        spine.set_visible(False)
    figure(plot, 'fig6_space_drawdowns.png',
           'Figure 2. Space data centers weekly drawdowns. Dots mark each basket’s worst decline. Source. Picker weekly backtest.')


exhibits = {
    '@COHORTS': cohort_table,
    '@GAPS': draw_gaps,
    '@SPACE': space_risk_table,
    '@SPACE_PATH': draw_space,
    '@TAKES': take_table,
}
for line in ms.splitlines():
    if not line:
        continue
    if line.startswith('# '):
        if line == '# Reproducibility annex':
            doc.add_page_break()
        doc.add_heading(line[2:], level=1)
    elif line.startswith('## '):
        doc.add_heading(line[3:], level=2)
    elif line in exhibits:
        exhibits[line]()
    else:
        citation = re.search(r' \[([A-Z]+)\]$', line)
        p = doc.add_paragraph(line[:citation.start()] if citation else line.replace('`',''))
        if citation:
            append_note(p, refs[citation.group(1)])
part = Part(PackURI('/word/footnotes.xml'),
            'application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml',
            etree.tostring(footnotes, encoding='UTF-8', xml_declaration=True), doc.part.package)
doc.part.relate_to(part, 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes')
doc.save(out / 'Picker_Manuscript.docx')
