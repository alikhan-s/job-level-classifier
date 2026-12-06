"""Build docs/course/slides/Midterm_Slides.pptx (midterm defense deck, 9 slides, 16:9).

Run from anywhere:

    python docs/course/slides/build_slides.py

Needs python-pptx and Pillow (pip install python-pptx). The figures are read from
reports/figures/. Every number on the slides is copied from docs/methodology.md, DATA_CARD.md,
docs/course/project_report.md or the executed notebook; change them here if the notebook changes.

After saving, the script re-opens the file and checks that no shape leaves the slide
and that no text is likely to overflow its box (estimate from font metrics).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from lxml import etree
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "reports" / "figures"
OUT = Path(__file__).resolve().parent / "Midterm_Slides.pptx"

# ---------------------------------------------------------------- style
SW, SH = 13.333, 7.5          # slide size in inches (16:9)
MX = 0.6                      # left / right margin
CW = SW - 2 * MX              # content width
FONT = "Calibri"
ACCENT = RGBColor(0x1F, 0x5F, 0x99)
ACCENT_LIGHT = RGBColor(0xE6, 0xEF, 0xF8)
DARK = RGBColor(0x1B, 0x27, 0x33)
GREY = RGBColor(0x5B, 0x6B, 0x7A)
LINE = RGBColor(0xD0, 0xD8, 0xE0)
PANEL = RGBColor(0xF3, 0xF6, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
N_SLIDES = 9
FOOTER = "Experience level of non-IT job postings  |  Machine Learning Algorithms, midterm"
MAX_PX_PER_INCH = 140         # never show a figure larger than this (no blurry upscaling)
PAD = 0.05                    # inner margin of text boxes, inches


# ---------------------------------------------------------------- helpers
def P(text, size=None, bold=False, color=None, bullet=False, align=None, after=None, italic=False):
    """One paragraph. '**word**' inside the text makes that part bold."""
    return dict(text=text, size=size, bold=bold, color=color, bullet=bullet,
                align=align, after=after, italic=italic)


def _fill_paragraph(p, spec, size, color, align, after):
    if isinstance(spec, str):
        spec = P(spec)
    sz = spec["size"] or size
    col = spec["color"] or color
    p.alignment = spec["align"] or align
    p.line_spacing = 1.0
    p.space_before = Pt(0)
    p.space_after = Pt(after if spec["after"] is None else spec["after"])
    if spec["bullet"]:
        ind = int(Inches(0.24))
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(ind))
        pPr.set("indent", str(-ind))
        bu_clr = etree.SubElement(pPr, qn("a:buClr"))
        srgb = etree.SubElement(bu_clr, qn("a:srgbClr"))
        srgb.set("val", str(ACCENT))
        bu_font = etree.SubElement(pPr, qn("a:buFont"))
        bu_font.set("typeface", "Arial")
        bu = etree.SubElement(pPr, qn("a:buChar"))
        bu.set("char", "•")
    for i, part in enumerate(re.split(r"\*\*", spec["text"])):
        if not part:
            continue
        r = p.add_run()
        r.text = part
        f = r.font
        f.name = FONT
        f.size = Pt(sz)
        f.bold = bool(spec["bold"] or i % 2 == 1)
        f.italic = spec["italic"]
        f.color.rgb = col


def text(slide, x, y, w, h, paras, size=16, color=DARK, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, after=4):
    """Text box at (x, y) inches with a list of paragraphs (str or P(...))."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(PAD)
    if not isinstance(paras, (list, tuple)):
        paras = [paras]
    for i, spec in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        _fill_paragraph(p, spec, size, color, align, after)
    return box


def rect(slide, x, y, w, h, fill=PANEL, line=None, rounded=True, line_w=1.0, dash=False):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = min(0.08, 0.09 / max(min(w, h), 0.1))
    shp.shadow.inherit = False
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_w)
        if dash:
            ln = shp.line._get_or_add_ln()
            d = etree.SubElement(ln, qn("a:prstDash"))
            d.set("val", "dash")
    return shp


def arrow(slide, x, y, direction="right", size=0.3, color=ACCENT):
    kind = {"right": MSO_SHAPE.RIGHT_ARROW, "down": MSO_SHAPE.DOWN_ARROW,
            "up": MSO_SHAPE.UP_ARROW}[direction]
    w, h = (size, size * 0.8) if direction == "right" else (size * 0.8, size)
    shp = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.shadow.inherit = False
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    return shp


def card(slide, x, y, w, h, paras, size=16, fill=PANEL, line=None, accent_bar=False,
         anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT, pad=0.15, vpad=0.08, after=4, dash=False):
    """Filled panel with text inside."""
    rect(slide, x, y, w, h, fill=fill, line=line, dash=dash)
    left = pad
    if accent_bar:
        rect(slide, x, y, 0.08, h, fill=ACCENT, rounded=False)
        left = pad + 0.08
    return text(slide, x + left, y + vpad, w - left - pad, h - 2 * vpad, paras, size=size,
                anchor=anchor, align=align, after=after)


def picture(slide, name, x, y, w, h, align="center"):
    """Place a figure inside the box (x, y, w, h): aspect ratio kept, never upscaled
    beyond MAX_PX_PER_INCH. Returns the rectangle actually used (inches)."""
    path = FIG / name
    with Image.open(path) as im:
        px_w, px_h = im.size
    scale = min(w / px_w, h / px_h, 1.0 / MAX_PX_PER_INCH)
    pw, ph = px_w * scale, px_h * scale
    px = x + (w - pw) / 2 if align == "center" else x
    slide.shapes.add_picture(str(path), Inches(px), Inches(y), Inches(pw), Inches(ph))
    return px, y, pw, ph


def caption(slide, x, y, w, txt, h=0.32, align=PP_ALIGN.CENTER):
    return text(slide, x, y, w, h, [P(txt, size=13, color=GREY, italic=True)], align=align, after=0)


def table(slide, x, y, col_w, row_h, rows, size=14, header_size=13, highlight=None,
          aligns=None, bold_cols=()):
    """Plain table. rows[0] is the header. highlight = index of a row to emphasise."""
    n_r, n_c = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_r, n_c, Inches(x), Inches(y),
                                   Inches(sum(col_w)), Inches(sum(row_h)))
    tbl = shape.table
    tbl_pr = shape._element.graphic.graphicData.tbl.tblPr
    for flag in ("firstRow", "bandRow"):
        tbl_pr.set(flag, "0")
    style = tbl_pr.find(qn("a:tableStyleId"))
    if style is not None:
        style.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # "No Style, No Grid"
    for j, wj in enumerate(col_w):
        tbl.columns[j].width = Inches(wj)
    for i, hi in enumerate(row_h):
        tbl.rows[i].height = Inches(hi)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            head = i == 0
            hl = highlight is not None and i == highlight
            cell.fill.solid()
            cell.fill.fore_color.rgb = ACCENT if head else (ACCENT_LIGHT if hl else WHITE)
            al = (aligns[j] if aligns else PP_ALIGN.LEFT)
            spec = val if isinstance(val, dict) else P(str(val))
            if head:
                spec = dict(spec, bold=True, color=WHITE, size=spec["size"] or header_size)
            elif hl or j in bold_cols:
                spec = dict(spec, bold=True)
            _fill_paragraph(cell.text_frame.paragraphs[0], spec, size, DARK, al, 0)
            _cell_borders(cell, LINE if not head else ACCENT)
    return shape


def _cell_borders(cell, color):
    """Thin line under the cell, no other borders (elements must precede the fill)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    for idx, tag in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
        ln = etree.Element(qn(tag))
        if tag == "a:lnB":
            ln.set("w", str(int(Pt(0.75))))
            fill = etree.SubElement(ln, qn("a:solidFill"))
            clr = etree.SubElement(fill, qn("a:srgbClr"))
            clr.set("val", str(color))
        else:
            ln.set("w", "0")
            etree.SubElement(ln, qn("a:noFill"))
        tc_pr.insert(idx, ln)


def footer(slide, n):
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MX), Inches(7.0), Inches(CW), Emu(9525))
    line.shadow.inherit = False
    line.fill.solid()
    line.fill.fore_color.rgb = LINE
    line.line.fill.background()
    text(slide, MX, 7.04, 9.0, 0.3, [P(FOOTER, size=11, color=GREY)], after=0)
    box = text(slide, SW - MX - 1.5, 7.04, 1.5, 0.3, [P("", size=11)], align=PP_ALIGN.RIGHT, after=0)
    p = box.text_frame.paragraphs[0]._p
    fld = etree.SubElement(p, qn("a:fld"))
    fld.set("id", "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}")
    fld.set("type", "slidenum")
    rpr = etree.SubElement(fld, qn("a:rPr"))
    rpr.set("lang", "en-US")
    rpr.set("sz", "1100")
    _run_props(rpr)
    t = etree.SubElement(fld, qn("a:t"))
    t.text = str(n)
    r = etree.SubElement(p, qn("a:r"))
    rpr2 = etree.SubElement(r, qn("a:rPr"))
    rpr2.set("lang", "en-US")
    rpr2.set("sz", "1100")
    _run_props(rpr2)
    t2 = etree.SubElement(r, qn("a:t"))
    t2.text = f" / {N_SLIDES}"


def _run_props(rpr):
    fill = etree.SubElement(rpr, qn("a:solidFill"))
    clr = etree.SubElement(fill, qn("a:srgbClr"))
    clr.set("val", str(GREY))
    latin = etree.SubElement(rpr, qn("a:latin"))
    latin.set("typeface", FONT)


def new_slide(prs, n, title=None, notes=""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])   # blank layout
    if title:
        rect(slide, MX, 0.5, 0.09, 0.62, fill=ACCENT, rounded=False)
        text(slide, MX + 0.2, 0.4, CW - 0.2, 0.82, [P(title, size=30, bold=True)],
             anchor=MSO_ANCHOR.MIDDLE, after=0)
    footer(slide, n)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


# ---------------------------------------------------------------- slides
def slide_1(prs):
    s = new_slide(prs, 1, notes=(
        "Speaker 1 (about 50 s).\n"
        "- Our project asks one question: can we tell whether a non-IT job posting is entry-level or "
        "experienced from what the posting itself says: title, company, location, tags, date and description?\n"
        "- Why it matters: on the job board we used, 3122 of the 6790 unique postings have no level at all. "
        "A graduate or a career changer who filters for entry-level jobs never sees them.\n"
        "- A job board could use such a model to fill the empty level, or to flag postings whose stated level "
        "contradicts the text.\n"
        "- It is binary classification: y = 1 is entry-level, y = 0 is experienced. The label is the employer's own choice.\n"
        "- We look at non-IT jobs: marketing, finance, sales, engineering, customer service.\n"
        "Transition: first, where the data come from."))
    rect(s, 0, 0, 0.35, SH, fill=ACCENT, rounded=False)
    x, w = 0.95, SW - 0.95 - MX
    text(s, x, 0.5, w, 1.4, [P("Predicting the Experience Level of Non-IT Job Postings", size=38, bold=True)],
         anchor=MSO_ANCHOR.MIDDLE, after=0)
    text(s, x, 1.95, w, 0.45, [P("Alikhan Serik  |  Altynay Ayazbayeva  |  Alizhan Toleukhan", size=20, bold=True, color=ACCENT)], after=0)
    text(s, x, 2.4, w, 0.4, [P("Machine Learning Algorithms  |  Astana IT University  |  Midterm project", size=16, color=GREY)], after=0)
    card(s, x, 3.0, w, 1.4, [
        P("THE QUESTION", size=14, bold=True, color=ACCENT, after=3),
        P("Can the experience level (entry-level vs experienced) of a non-IT vacancy be predicted from its "
          "title, company, location, tags, publication date and description?", size=20),
    ], fill=ACCENT_LIGHT, accent_bar=True)
    gap = 0.25
    cw = (w - 2 * gap) / 3
    y, h = 4.65, 2.1
    card(s, x, y, cw, h, [
        P("Why it matters", size=17, bold=True, color=ACCENT, after=2),
        P("3122 of 6790", size=30, bold=True, after=0),
        P("unique postings have no level string, so a level filter cannot show them", size=16),
    ])
    card(s, x + cw + gap, y, cw, h, [
        P("Who would use the answer", size=17, bold=True, color=ACCENT, after=4),
        P("Graduates and career changers looking for entry-level jobs", size=16, bullet=True),
        P("A job board could fill the gap or flag contradictions", size=16, bullet=True),
    ])
    card(s, x + 2 * (cw + gap), y, cw, h, [
        P("The task", size=17, bold=True, color=ACCENT, after=4),
        P("Binary classification", size=20, bold=True, after=4),
        P("y = 1  entry-level", size=16, after=2),
        P("y = 0  experienced", size=16, after=4),
        P("Label = the employer's own choice", size=16, color=GREY, after=0),
    ])


def slide_2(prs):
    s = new_slide(prs, 2, "Data: one public API, collected with our own code", notes=(
        "Speaker 1 (about 55 s).\n"
        "- One source: the public Arbeitnow Job Board API. It needs no key and no login.\n"
        "- We collected it ourselves on 10 October 2026: 69 requests, 7291 job objects. Every response is saved "
        "byte for byte with a sha256 hash, so anyone can rebuild exactly our dataset without the network.\n"
        "- One row is one job posting.\n"
        "- We built 22 hand-made features in three groups: A metadata, B title, C description. The full description "
        "and title stay in the dataset as text for the Final.\n"
        "- Source check: robots.txt allows the API path, we followed the API terms with 1.5 seconds between requests "
        "and a link back, and the rows are postings published by companies, not data about private people.\n"
        "- The figure: after cleaning we have 1761 postings and only 13.3% are entry-level. This imbalance shapes "
        "the rest of the project."))
    y0 = 1.45
    text(s, MX, y0, 6.85, 3.7, [
        P("**Source:** Arbeitnow Job Board API (public, no key)", bullet=True),
        P("**Collected 2026-10-10** with our own code: 69 requests, 7291 job objects", bullet=True),
        P("**Raw snapshot kept** byte for byte, with a sha256 hash per page", bullet=True),
        P("**One row = one job posting**", bullet=True),
        P("**Source check:** robots.txt allows the API path; API terms followed; "
          "postings are published by companies, no data about private people", bullet=True),
    ], size=17, after=9)
    fx, fy, fw, fh = picture(s, "01_class_balance.png", 7.75, y0, SW - MX - 7.75, 3.25)
    caption(s, 7.6, fy + fh + 0.02, SW - MX - 7.6, "Class balance after cleaning: 13.3% of 1761 postings are entry-level")
    # feature groups
    gap = 0.2
    tw = (CW - 3 * gap) / 4
    ty, th = 5.3, 1.5
    tiles = [
        ("A  Metadata (7)", "remote, city, company, primary tag, tag count, weekday, hour"),
        ("B  Title (7)", "word count and keyword flags: junior, senior, manager ..."),
        ("C  Description (8)", "length, bullets, language, years of experience, cue counts"),
        ("Text field", "description and title kept as text for the Final"),
    ]
    for i, (head, body) in enumerate(tiles):
        last = i == 3
        card(s, MX + i * (tw + gap), ty, tw, th, [
            P(head, size=17, bold=True, color=ACCENT, after=3),
            P(body, size=16),
        ], fill=WHITE if last else PANEL, line=LINE if last else None, dash=last)
    text(s, MX, 4.93, 6.0, 0.36, [P("22 features in three groups + a text field", size=16, bold=True)], after=0)


def slide_3(prs):
    s = new_slide(prs, 3, "Preparation: from 7291 job objects to 1761 rows", notes=(
        "Speaker 1 (about 55 s).\n"
        "- The table is our cleaning funnel. The API returned 7291 job objects. The list was live while we paged, "
        "so 501 are repeats: 6790 unique postings.\n"
        "- The target needs a level, so 3122 postings without a level and 902 student-type postings are excluded: 2766 remain.\n"
        "- The question is about non-IT jobs: 986 IT postings are removed by fixed rules on the title and tags. 1780 remain.\n"
        "- After 15 exact duplicates and 4 rows with disagreeing labels, 1761 final rows.\n"
        "- Leakage, on the right. The label comes from the field job_types, so job_types is never a feature. "
        "Tags that repeat a level word, such as senior or management, are ignored; that affects 130 rows, 7.4%.\n"
        "- All preprocessing sits inside one Pipeline; the 22 features become 78 columns.\n"
        "Hand over to Speaker 2: what the training rows showed us."))
    y0 = 1.45

    def num(v):
        return P(v, size=18, bold=True, color=ACCENT)
    rows = [
        ["Step", "Rows", "Why rows drop"],
        ["Job objects from the API", num("7291"), "Everything the API returned (69 pages)"],
        ["Unique postings", num("6790"), "501 repeats: the list was live while we paged"],
        ["Entry + experienced", num("2766"), "No level string (3122) and student-type postings (902) excluded"],
        ["Non-IT", num("1780"), "986 IT postings removed by fixed title and tag rules"],
        ["Final rows", num("1761"), "15 exact duplicates; 4 rows with disagreeing labels"],
    ]
    table(s, MX, y0, [2.55, 0.95, 4.2], [0.42] + [0.62] * 5, rows, size=14, header_size=14,
          aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT], bold_cols=(0,))
    caption(s, MX, y0 + 3.52 + 0.04, 7.7, "Cleaning funnel: rows left after each step, with the reason",
            align=PP_ALIGN.LEFT)
    px = 8.6
    card(s, px, y0, SW - MX - px, 3.9, [
        P("Leakage rules", size=18, bold=True, color=ACCENT, after=6),
        P("**job_types** is the source of the target: never a feature", bullet=True, after=7),
        P("Level-word tags (junior, senior, management ...) ignored: **130 rows, 7.4%**", bullet=True, after=7),
        P("Non-IT rule reads the title and tags only, never the label", bullet=True, after=7),
        P("Student-type postings kept apart", bullet=True, after=0),
    ], size=16, fill=ACCENT_LIGHT, accent_bar=True)
    card(s, MX, 5.5, CW, 1.3, [
        P("Preprocessing, all inside one Pipeline", size=17, bold=True, color=ACCENT, after=3),
        P("median imputation + missing flag   |   log1p for description length   |   scaling of numeric "
          "features   |   one-hot for categories", size=16, after=2),
        P("22 features become 78 columns", size=16, bold=True, after=0),
    ])


def slide_4(prs):
    s = new_slide(prs, 4, "Exploration: what we saw and what we decided", notes=(
        "Speaker 2 (about 55 s).\n"
        "- We explored the training rows only. The figure shows the share of entry-level postings: left by title "
        "keyword flag, right by the ten most frequent tags. The dashed line is the overall share, 0.134.\n"
        "- Left: 0.729 of the 70 titles with a junior word are entry-level, but only 0.021 of the 535 titles with "
        "a senior word. So we keep the title keyword flags.\n"
        "- Right: tags differ too, customer service 0.354 against team leader 0.025.\n"
        "- Each observation led to a decision. Only 13.3% entry-level: we use macro-F1 and stratified splits. "
        "years_min is missing in 75% of the rows: we keep a flag and fill with the median. Description length has "
        "a long right tail: log1p, then scaling.\n"
        "- These are associations in our sample, not causes."))
    y0 = 1.4
    fx, fy, fw, fh = picture(s, "02_entry_share_by_title_flag_and_tag.png", MX, y0, CW, 3.15)
    caption(s, MX, fy + fh + 0.02, CW,
            "Share of entry-level postings in the training rows: by title keyword flag (left) and by primary tag (right)")
    rows = [
        ["What we saw", "What we decided"],
        ["Only 13.3% of postings are entry-level", "Macro-F1 as the metric; stratified split and folds"],
        ["Title flags separate the classes (junior 0.729, senior 0.021)", "Keep the title keyword flags (group B)"],
        ["years_min is missing in 75.0% of rows", "Flag years_mentioned + median imputation"],
        ["Description length has a long right tail", "log1p, then scaling"],
    ]
    table(s, MX, 5.0, [6.3, CW - 6.3], [0.36] * 5, rows, size=15, header_size=14)


def slide_5(prs):
    s = new_slide(prs, 5, "Modelling workflow: one split, one pipeline, same folds", notes=(
        "Speaker 2 (about 60 s).\n"
        "- Top row: one fixed stratified 80/20 split with seed 42. 1408 training rows, 353 test rows. "
        "The test rows stay locked until the very end and are used once.\n"
        "- Middle: all preparation and the model sit in one Pipeline, so in cross-validation every step is fitted "
        "on the training folds only and nothing leaks from the validation fold.\n"
        "- We use 5-fold stratified cross-validation with the same folds for every model, and one rule stated "
        "before modelling: the highest mean CV macro-F1 wins.\n"
        "- Two dummy baselines that ignore the inputs: one always says experienced, one guesses with the class shares.\n"
        "- Four models, each for a reason. LogisticRegression is the linear reference. The tree needs no scaling and "
        "combines conditions. KNN tests whether similar postings share a level. The SVM looks for the widest margin, "
        "and the rbf kernel can bend the boundary.\n"
        "- Under each card is the hyperparameter value that tuning chose."))
    # row 1
    y1, h1 = 1.4, 0.95
    box = dict(size=16, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER, after=0)
    card(s, MX, y1, 2.5, h1, [P("**1761 postings**"), P("235 entry-level")], **box)
    arrow(s, 3.2, y1 + h1 / 2 - 0.12)
    card(s, 3.6, y1, 2.9, h1, [P("**Fixed stratified split**"), P("80 / 20, seed 42")], **box)
    arrow(s, 6.6, y1 + h1 / 2 - 0.12)
    card(s, 7.0, y1, 2.6, h1, [P("**Train: 1408 rows**"), P("188 entry-level")], fill=ACCENT_LIGHT, **box)
    card(s, 10.0, y1, SW - MX - 10.0, h1, [P("**Test: 353 rows**"), P("locked, used once")],
         fill=WHITE, line=ACCENT, dash=True, **box)
    # row 2
    y2, h2 = 2.7, 1.4
    arrow(s, 8.18, y1 + h1 + 0.02, "down", size=0.26)
    rect(s, MX, y2, 6.0, h2, fill=WHITE, line=ACCENT, line_w=1.5)
    text(s, MX + 0.15, y2 + 0.06, 5.7, 0.4,
         [P("One Pipeline, fitted on the training folds only", size=16, bold=True, color=ACCENT)], after=0)
    steps = ["impute", "log1p", "scale", "one-hot", "model"]
    cwid, cgap = 1.02, 0.125
    for i, st in enumerate(steps):
        card(s, MX + 0.2 + i * (cwid + cgap), y2 + 0.58, cwid, 0.62, [P(st, bold=(st == "model"))],
             size=16, fill=ACCENT if st == "model" else PANEL, anchor=MSO_ANCHOR.MIDDLE,
             align=PP_ALIGN.CENTER, pad=0.03, after=0)
    # make the "model" chip text white
    for r in s.shapes[-1].text_frame.paragraphs[0].runs:
        r.font.color.rgb = WHITE
    arrow(s, 6.65, y2 + h2 / 2 - 0.12)
    card(s, 7.0, y2, 2.6, h2, [P("**5-fold stratified CV**"), P("same folds for all models"), P("metric: macro-F1")],
         fill=ACCENT_LIGHT, **box)
    arrow(s, 9.65, y2 + h2 / 2 - 0.12)
    card(s, 10.0, y2, SW - MX - 10.0, h2, [P("**Choose**"), P("highest mean"), P("CV macro-F1")], **box)
    arrow(s, 11.26, y1 + h1 + 0.02, "up", size=0.26)
    # baselines
    text(s, MX, 4.3, CW, 0.4, [
        P("**Baselines:** dummy most_frequent (always \"experienced\") and dummy stratified (random guess with class shares)",
          size=16)], after=0)
    # models
    y3, h3 = 4.8, 1.95
    gap = 0.2
    mw = (CW - 3 * gap) / 4
    models = [
        ("LogisticRegression", "Linear reference with readable weights", "C = 10"),
        ("DecisionTree", "No scaling needed; combines conditions", "max_depth = 10"),
        ("KNN", "Do similar postings share a level?", "k = 1"),
        ("SVC", "Widest margin; rbf kernel bends the boundary", "rbf kernel, C = 10"),
    ]
    for i, (name, why, hp) in enumerate(models):
        x = MX + i * (mw + gap)
        card(s, x, y3, mw, h3, [
            P(name, size=18, bold=True, color=ACCENT, after=3),
            P(why, size=16),
        ])
        card(s, x + 0.15, y3 + h3 - 0.55, mw - 0.3, 0.42, [P("tuned: **" + hp + "**", size=16)],
             fill=WHITE, line=LINE, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER, pad=0.03, vpad=0.0, after=0)


def slide_6(prs):
    s = new_slide(prs, 6, "Results: every model beats the dummies; the SVM is chosen", notes=(
        "Speaker 2 (about 65 s).\n"
        "- This is our one final table: both dummies and all four tuned models, cross-validation on the left, test on the right.\n"
        "- Why macro-F1: a model that always answers experienced reaches accuracy 0.867 and finds no entry-level posting. "
        "Its macro-F1 is 0.464.\n"
        "- All four models beat both dummies in all 5 folds. In the figure no error bar comes near the dashed dummy line.\n"
        "- The top three are tied: SVM 0.720, tree 0.716, LogisticRegression 0.708, all within one fold SD of 0.062. "
        "Our rule picked the SVM; it is not a proven difference.\n"
        "- The test rows were opened once, after the decision was saved. SVM test macro-F1 is 0.769, with a bootstrap "
        "95% interval from 0.695 to 0.835. The CV estimate lies inside it.\n"
        "- The test scores of the other models were computed afterwards and were not used to choose anything.\n"
        "- The weak spot: recall for entry-level is 0.489 on test. The model misses about half of them.\n"
        "Hand over to Speaker 3."))
    y0 = 1.4
    c = PP_ALIGN.CENTER
    hdr = ["Model", "CV mean macro-F1", "CV fold SD", "Test macro-F1", "Test F1 entry", "Test recall entry", "Test precision entry"]
    rows = [
        hdr,
        ["dummy most_frequent", "0.464", "0.000", "0.464", "0.000", "0.000", "0.000"],
        ["dummy stratified", "0.491", "0.041", "0.449", "0.043", "0.043", "0.043"],
        ["LogisticRegression", "0.708", "0.053", "0.716", "0.494", "0.404", "0.633"],
        ["DecisionTree", "0.716", "0.044", "0.694", "0.456", "0.383", "0.562"],
        ["KNN", "0.673", "0.035", "0.733", "0.533", "0.511", "0.558"],
        ["SVM (chosen)", "0.720", "0.062", "0.769", "0.590", "0.489", "0.742"],
    ]
    tw = [2.1] + [0.84] * 6
    table(s, MX, y0, tw, [0.7] + [0.42] * 6, rows, size=14, header_size=12, highlight=6,
          aligns=[PP_ALIGN.LEFT] + [c] * 6)
    caption(s, MX, y0 + 3.22 + 0.04, sum(tw),
            "CV: 5 folds on the 1408 training rows. Test: 353 rows, opened once after the choice. Positive class: entry-level.",
            h=0.55, align=PP_ALIGN.LEFT)
    fx0 = MX + sum(tw) + 0.2
    fx, fy, fw, fh = picture(s, "06_model_comparison_cv.png", fx0, y0, SW - MX - fx0, 3.2)
    caption(s, fx0, fy + fh + 0.02, SW - MX - fx0, "CV macro-F1 per model, same 5 folds (bars: one fold SD)", h=0.55)
    yb, hb = 5.3, 1.5
    card(s, MX, yb, sum(tw), hb, [
        P("Takeaway", size=17, bold=True, color=ACCENT, after=3),
        P("All four models beat both dummies in **all 5 folds**", bullet=True, after=2),
        P("Top three are tied within one fold SD (**0.062**)", bullet=True, after=2),
        P("SVM on test: **0.769**, bootstrap 95% interval **[0.695, 0.835]**", bullet=True, after=0),
    ], size=16, fill=ACCENT_LIGHT, accent_bar=True)
    card(s, fx0, yb, SW - MX - fx0, hb, [
        P("Why macro-F1?", size=17, bold=True, color=ACCENT, after=3),
        P("Always predicting \"experienced\": accuracy **0.867**, but no entry-level posting found", size=16),
    ])


def slide_7(prs):
    s = new_slide(prs, 7, "What the title and the description add, and three checks", notes=(
        "Speaker 3 (about 50 s).\n"
        "- This slide answers the research question directly. We ran the chosen SVM on three feature sets, same folds.\n"
        "- Metadata alone, group A: macro-F1 0.528, just above the best dummy.\n"
        "- Adding the title: 0.677. That is plus 0.149, and it helps in all 5 folds.\n"
        "- Adding the description: 0.720, plus 0.043, in 4 of 5 folds. So most of the signal is in the title.\n"
        "- Three checks. First, scaling matters: without scaling the SVM collapses to 0.464; it predicts experienced for "
        "every posting, exactly like the dummy.\n"
        "- Second, new employers: when all postings of one company stay in the same fold, macro-F1 is 0.690 instead of 0.720. "
        "Part of the score comes from recognising companies, but most of it remains.\n"
        "- And the seniority-like role tags add little: 0.716 without them."))
    y0 = 1.45
    fx, fy, fw, fh = picture(s, "07_feature_group_ablation.png", MX, y0, 6.4, 3.85)
    caption(s, MX, fy + fh + 0.02, 6.4,
            "CV macro-F1 of the SVM by feature groups: A metadata, B title, C description (bars: one fold SD)", h=0.55)
    rx = 7.35
    rw = SW - MX - rx
    gap = 0.2
    tw = (rw - gap) / 2
    card(s, rx, y0, tw, 1.55, [
        P("+0.149", size=32, bold=True, color=ACCENT, after=0),
        P("from the **title**", size=16, after=0),
        P("better in all 5 folds", size=16, after=0),
    ], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    card(s, rx + tw + gap, y0, tw, 1.55, [
        P("+0.043", size=32, bold=True, color=ACCENT, after=0),
        P("from the **description**", size=16, after=0),
        P("better in 4 of 5 folds", size=16, after=0),
    ], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    card(s, rx, 3.2, rw, 2.65, [
        P("Checks", size=18, bold=True, color=ACCENT, after=5),
        P("**Scaling matters:** the unscaled SVM collapses to **0.464** and predicts \"experienced\" for every posting",
          bullet=True, after=7),
        P("**New employers:** company-grouped CV gives **0.690** instead of 0.720", bullet=True, after=7),
        P("**Without seniority-like role tags:** 0.716 instead of 0.720", bullet=True, after=0),
    ], size=16, fill=ACCENT_LIGHT, accent_bar=True)
    card(s, MX, 6.05, CW, 0.72, [
        P("Metadata only **0.528**  →  + title **0.677**  →  + description **0.720**:  most of the signal is in the title",
          size=18)], anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER, after=0)


def slide_8(prs):
    s = new_slide(prs, 8, "Error analysis: the model misses entry-level postings", notes=(
        "Speaker 3 (about 60 s).\n"
        "- Two confusion matrices of the SVM: left out-of-fold on the 1408 training rows, right the 353 test rows. Same picture in both.\n"
        "- Out of fold the model makes 152 errors, and 109 of them are missed entry-level postings. Only 43 are false "
        "entry-level predictions. It finds 79 of 188 entry-level postings, 42%. On test, 23 of 47.\n"
        "- Where: customer service has an error rate of 0.277 with 14 missed entry-level postings. In engineering all 11 "
        "entry-level postings were missed.\n"
        "- We read the most confident mistakes. All ten are postings the employer labelled entry-level, with titles such as "
        "Projektleiter, which means project manager, or Online Marketing Manager.\n"
        "- So two causes: label noise, and real entry-level jobs with senior-sounding titles. We kept every row; deleting "
        "hard cases would only make the score look better.\n"
        "- We tried one fix, class_weight balanced: recall rose but precision fell, macro-F1 stayed 0.720, so no change."))
    y0 = 1.4
    fh_max = 2.9
    f1 = picture(s, "08_confusion_oof_train.png", MX, y0, 4.1, fh_max)
    f2 = picture(s, "09_confusion_test.png", MX + 4.25, y0, 4.1, fh_max)
    caption(s, MX, y0 + max(f1[3], f2[3]) + 0.02, 8.35,
            "SVM confusion matrices: out-of-fold on the training rows (left), test rows (right)")
    rx = 9.2
    card(s, rx, y0, SW - MX - rx, 3.25, [
        P("109 of 152", size=34, bold=True, color=ACCENT, after=0),
        P("out-of-fold errors are **missed entry-level postings**", size=16, after=8),
        P("Only 43 are false entry-level predictions", size=16, after=8),
        P("Found: 79 of 188 (CV), 23 of 47 (test)", size=16, after=0),
    ], fill=ACCENT_LIGHT, accent_bar=True, anchor=MSO_ANCHOR.MIDDLE)
    yb, hb = 4.85, 1.95
    gap = 0.2
    cw = (CW - 2 * gap) / 3
    card(s, MX, yb, cw, hb, [
        P("Where it misses", size=17, bold=True, color=ACCENT, after=4),
        P("**Customer service:** error rate 0.277", bullet=True, after=4),
        P("**Engineering:** all 11 entry-level postings missed", bullet=True, after=0),
    ], size=16)
    card(s, MX + cw + gap, yb, cw, hb, [
        P("Confident mistakes (real titles)", size=17, bold=True, color=ACCENT, after=4),
        P("\"Projektleiter (m/w/d)\"", bullet=True, after=2),
        P("\"Online Marketing Manager\"", bullet=True, after=4),
        P("Both labelled entry-level by the employer", size=16, after=0),
    ], size=16)
    card(s, MX + 2 * (cw + gap), yb, cw, hb, [
        P("What it means", size=17, bold=True, color=ACCENT, after=4),
        P("Label noise", bullet=True, after=2),
        P("Entry-level jobs with senior-sounding titles", bullet=True, after=4),
        P("We kept every row.", size=16, after=0),
    ], size=16)


def slide_9(prs):
    s = new_slide(prs, 9, "Conclusions, limitations and Endterm plan", notes=(
        "Speaker 3 (about 65 s).\n"
        "- Back to the question: can the experience level be predicted? Partly yes.\n"
        "- The model is far better than guessing: macro-F1 0.720 in cross-validation and 0.769 on test, against 0.491 and "
        "0.464 for the best dummy.\n"
        "- But it finds fewer than half of the entry-level postings: recall 0.420 in CV, 0.489 on test. So it is good enough "
        "to flag candidates for a person to check, not to label postings automatically.\n"
        "- Limitations: one job board and one collection run, mostly the German market. The labels are the employer's choice "
        "and noisy. The models overfit: the SVM has 0.967 on train against 0.720 in CV. And the top three models are tied, "
        "with only 47 entry-level test postings.\n"
        "- Endterm plan: each topic of Weeks 5 to 8 answers one weakness. Ensembles against the overfitting tree. "
        "A wider hyperparameter search and a tuned threshold for the low recall. PCA and clustering for the weak KNN and to see "
        "where errors gather. A neural network for interactions between flags.\n"
        "- We reuse the same split, seed 42, so the results stay comparable. Thank you; we are happy to take questions."))
    y0 = 1.4
    lw = 5.75
    card(s, MX, y0, lw, 2.55, [
        P("Can the level be predicted?  Partly yes.", size=20, bold=True, color=ACCENT, after=5),
        P("Far better than guessing: macro-F1 **0.720** CV, **0.769** test; best dummy 0.491 / 0.464", bullet=True, after=4),
        P("Finds fewer than half of entry-level postings: recall 0.420 CV, 0.489 test", bullet=True, after=4),
        P("Good enough to **flag** candidates, not to label automatically", bullet=True, after=0),
    ], size=16, fill=ACCENT_LIGHT, accent_bar=True)
    text(s, MX, 4.1, lw, 2.5, [
        P("Limitations", size=18, bold=True, color=ACCENT, after=4),
        P("One job board, one collection run, mostly German market", bullet=True, after=3),
        P("Employer-chosen labels are noisy; keyword features miss synonyms", bullet=True, after=3),
        P("Models overfit: SVM train 0.967 vs CV 0.720", bullet=True, after=3),
        P("Top three models tied; only 47 entry-level test postings", bullet=True, after=0),
    ], size=16)
    rx = MX + lw + 0.3
    rw = SW - MX - rx
    text(s, rx, y0 - 0.02, rw, 0.4, [P("Endterm plan (Weeks 5-8)", size=18, bold=True, color=ACCENT)], after=0)
    rows = [
        ["Topic", "Weakness it addresses"],
        ["Ensembles", "Single tree overfits (train 0.909 vs CV 0.716); fold scores vary"],
        ["Hyperparameter tuning + threshold", "Small hand-written grids; entry-level recall 0.420"],
        ["Clustering and PCA", "KNN weak in 78 sparse columns (0.673); where do errors gather?"],
        ["Neural network", "Hand-made flags miss interactions between features"],
    ]
    table(s, rx, y0 + 0.45, [2.25, rw - 2.25], [0.4] + [0.78] * 4, rows, size=14, header_size=14, bold_cols=(0,))
    card(s, rx, 5.55, rw, 0.62, [P("Same split (seed 42) reused, so results stay comparable", size=16, bold=True)],
         anchor=MSO_ANCHOR.MIDDLE, after=0)
    text(s, rx, 6.5, rw, 0.32, [P("Contributions and AI tools: see notebook section 25", size=12, color=GREY, italic=True)],
         align=PP_ALIGN.RIGHT, after=0)


# ---------------------------------------------------------------- build + check
def build():
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    for fn in (slide_1, slide_2, slide_3, slide_4, slide_5, slide_6, slide_7, slide_8, slide_9):
        fn(prs)
    prs.core_properties.title = "Predicting the Experience Level of Non-IT Job Postings"
    prs.core_properties.author = "Alikhan Serik, Altynay Ayazbayeva, Alizhan Toleukhan"
    prs.core_properties.subject = "Machine Learning Algorithms, midterm defense"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    return OUT


_FONTS: dict = {}


def _text_width_pt(s: str, size: float, bold: bool) -> float:
    """Width of a string in points (Calibri metrics if the font file is found)."""
    key = bold
    if key not in _FONTS:
        try:
            _FONTS[key] = ImageFont.truetype("calibrib.ttf" if bold else "calibri.ttf", 100)
        except OSError:
            _FONTS[key] = None
    f = _FONTS[key]
    if f is None:
        return len(s) * size * (0.54 if bold else 0.51)
    return f.getlength(s) * size / 100.0


def _frame_height_pt(tf, width_pt: float) -> float:
    """Estimated height of the wrapped text of a text frame, in points."""
    total = 0.0
    for p in tf.paragraphs:
        runs = [(r.text, r.font.size.pt if r.font.size else 18.0, bool(r.font.bold)) for r in p.runs]
        if not runs:
            continue
        size = max(r[1] for r in runs)
        p_pr = p._p.pPr
        indent = Emu(int(p_pr.get("marL", "0"))).pt if p_pr is not None else 0.0
        avail = width_pt - indent
        words = []      # (word incl. trailing space, size, bold)
        for txt, sz, b in runs:
            for w in re.findall(r"\S+\s*|\s+", txt):
                words.append((w, sz, b))
        lines, cur = 1, 0.0
        for w, sz, b in words:
            ww = _text_width_pt(w.rstrip(), sz, b)
            if ww > avail:
                total += 10_000      # a single word does not fit: it would break mid-word
            full = _text_width_pt(w, sz, b)
            if cur > 0 and cur + ww > avail:
                lines += 1
                cur = full
            else:
                cur += full
        after = p.space_after.pt if p.space_after is not None else 0.0
        total += lines * size * 1.22 + after
    return total


def check(path=OUT) -> list[str]:
    """Re-open the file; report shapes outside the slide and text likely to overflow."""
    prs = Presentation(str(path))
    W, H = prs.slide_width, prs.slide_height
    issues = []
    for n, slide in enumerate(prs.slides, start=1):
        if not slide.has_notes_slide or not slide.notes_slide.notes_text_frame.text.strip():
            issues.append(f"slide {n}: no speaker notes")
        for shp in slide.shapes:
            name = f"slide {n} / {shp.name}"
            if shp.left < 0 or shp.top < 0 or shp.left + shp.width > W + 1 or shp.top + shp.height > H + 1:
                issues.append(f"{name}: outside the slide")
            if shp.has_text_frame and shp.text_frame.text.strip():
                tf = shp.text_frame
                w = Emu(shp.width - tf.margin_left - tf.margin_right).pt
                h = Emu(shp.height - tf.margin_top - tf.margin_bottom).pt
                need = _frame_height_pt(tf, w)
                if need > h + 1:
                    issues.append(f"{name}: text needs {need:.0f} pt, box has {h:.0f} pt: {tf.text[:50]!r}")
                for p in tf.paragraphs:
                    for r in p.runs:
                        if r.font.size and r.font.size.pt < 11:
                            issues.append(f"{name}: font below 11 pt")
            if getattr(shp, "has_table", False) and shp.has_table:
                tbl = shp.table
                grown = 0.0
                for row in tbl.rows:
                    need_row = 0.0
                    for j, cell in enumerate(row.cells):
                        w = Emu(tbl.columns[j].width - cell.margin_left - cell.margin_right).pt
                        need = _frame_height_pt(cell.text_frame, w) + Emu(cell.margin_top + cell.margin_bottom).pt
                        need_row = max(need_row, need)
                    if need_row > Emu(row.height).pt + 1:
                        grown += need_row - Emu(row.height).pt
                        issues.append(f"{name}: a row needs {need_row:.0f} pt, has {Emu(row.height).pt:.0f} pt: "
                                      f"{row.cells[0].text_frame.text[:30]!r}")
                if shp.top + shp.height + Pt(grown) > H:
                    issues.append(f"{name}: table would run off the slide")
            if shp.shape_type == 13:   # picture: aspect ratio and resolution
                with Image.open(FIG / Path(shp.image.filename).name if (FIG / Path(shp.image.filename).name).exists()
                                else __import__("io").BytesIO(shp.image.blob)) as im:
                    px_w, px_h = im.size
                ratio = (shp.width / shp.height) / (px_w / px_h)
                if abs(ratio - 1) > 0.01:
                    issues.append(f"{name}: aspect ratio changed")
                if px_w / Emu(shp.width).inches < MAX_PX_PER_INCH - 1:
                    issues.append(f"{name}: figure upscaled ({px_w / Emu(shp.width).inches:.0f} px per inch)")
    return issues


if __name__ == "__main__":
    out = build()
    print(f"saved {out}")
    problems = check(out)
    if problems:
        print("LAYOUT CHECK: problems found")
        for line in problems:
            print("  -", line)
        sys.exit(1)
    print(f"LAYOUT CHECK: ok ({N_SLIDES} slides, no shape outside the slide, no likely text overflow)")
