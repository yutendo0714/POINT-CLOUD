"""Small drawing kit on top of python-pptx for the lab's Waseda / Katto Lab slide template.

The template (a .pptx with the lab's master and layouts) is opened, its slides are removed, and new slides are added
from its layouts. Footer / date / slide-number placeholders are copied from the layout onto each slide (python-pptx does
not do that). Shapes, text boxes, tables and native charts are drawn in the template's dark-red palette.
"""
from __future__ import annotations

import copy
import math

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import (XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE,
                             XL_TICK_LABEL_POSITION)
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

MAROON = RGBColor(0x80, 0x00, 0x00)
MAROON_D = RGBColor(0x64, 0x00, 0x00)
TINT = RGBColor(0xF7, 0xEC, 0xEC)
INK = RGBColor(0x1F, 0x1F, 0x1F)
GREY_D = RGBColor(0x40, 0x40, 0x40)
GREY = RGBColor(0x80, 0x80, 0x80)
GREY_M = RGBColor(0xA6, 0xA6, 0xA6)
GREY_L = RGBColor(0xD9, 0xD9, 0xD9)
PANEL = RGBColor(0xF3, 0xF3, 0xF3)
BLUE = RGBColor(0x2F, 0x55, 0x97)
BLUE_L = RGBColor(0xDE, 0xE6, 0xF2)
AMBER = RGBColor(0xC5, 0x5A, 0x11)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

TAGS = {"fact": ("事実", "Fact"), "insight": ("考察", "Insight"), "hyp": ("仮説", "Hypothesis"),
        "untested": ("未検証", "Untested"), "run": ("進行中", "Running")}


class Deck:
    def __init__(self, template: str, lang: str, date: str, footer: str):
        self.prs = Presentation(template)
        self.lang, self.date, self.footer = lang, date, footer
        lst = self.prs.slides._sldIdLst
        for sid in list(lst):                       # drop the template deck's own slides (and, on save, their media)
            self.prs.part.drop_rel(sid.rId)
            lst.remove(sid)
        self.layouts = {l.name: l for l in self.prs.slide_layouts}

    # ---------------------------------------------------------------- language
    def t(self, ja: str, en: str) -> str:
        return ja if self.lang == "ja" else en

    # ---------------------------------------------------------------- slides
    def title_slide(self, title: str, lines: list[tuple[str, int, RGBColor, bool]], notes: str):
        s = self.prs.slides.add_slide(self.layouts["タイトル スライド"])
        s.shapes.title.text = title
        sub = [ph for ph in s.placeholders if ph.placeholder_format.type == PP_PLACEHOLDER.SUBTITLE][0]
        tf = sub.text_frame
        for i, (text, size, color, bold) in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            r = p.add_run()
            r.text = text
            r.font.size, r.font.color.rgb, r.font.bold = Pt(size), color, bold
        self.notes(s, notes)
        return s

    def slide(self, title: str, notes: str, layout: str = "タイトルとコンテンツ"):
        s = self.prs.slides.add_slide(self.layouts[layout])
        for ph in list(s.placeholders):             # we draw our own content
            if ph.placeholder_format.type in (PP_PLACEHOLDER.OBJECT, PP_PLACEHOLDER.BODY):
                ph._element.getparent().remove(ph._element)
        if s.shapes.title is not None:
            s.shapes.title.text = title
            for r in s.shapes.title.text_frame.paragraphs[0].runs:
                r.font.size = Pt(26)
                r.font.bold = True
        self._footer(s)
        self.notes(s, notes)
        return s

    def content(self, title: str, notes: str, items=(), box=(0.62, 1.2, 12.1, 5.3), sizes=None, title_size=26):
        """Title-and-content slide whose bullets go into the layout's own content placeholder (template bullets).
        items: str | (str, level); '**bold**' marks bold runs. Without items the placeholder is removed."""
        s = self.prs.slides.add_slide(self.layouts["タイトルとコンテンツ"])
        s.shapes.title.text = title
        for r in s.shapes.title.text_frame.paragraphs[0].runs:
            r.font.size = Pt(title_size)
            r.font.bold = True
        body = [ph for ph in s.placeholders if ph.placeholder_format.type == PP_PLACEHOLDER.OBJECT][0]
        if items:
            x, y, w, h = box
            body.left, body.top, body.width, body.height = Inches(x), Inches(y), Inches(w), Inches(h)
            sizes = sizes or ((24, 20) if self.lang == "en" else (22, 18))
            tf = body.text_frame
            tf.word_wrap = True
            for i, it in enumerate(items):
                txt, lvl = (it, 0) if isinstance(it, str) else it
                para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                para.level = lvl
                for seg, b in parse_bold(txt):
                    r = para.add_run()
                    r.text = seg
                    r.font.size = Pt(sizes[min(lvl, len(sizes) - 1)])
                    if b:
                        r.font.bold = True
        else:
            body._element.getparent().remove(body._element)
        self._footer(s)
        self.notes(s, notes)
        return s

    def blank(self, notes: str):
        s = self.prs.slides.add_slide(self.layouts["白紙"])
        self._footer(s)
        self.notes(s, notes)
        return s

    def _footer(self, s):
        tree = s.shapes._spTree
        next_id = max(int(e.get("id")) for e in tree.iter(qn("p:cNvPr"))) + 1
        for ph in s.slide_layout.placeholders:
            if ph.placeholder_format.type in (PP_PLACEHOLDER.DATE, PP_PLACEHOLDER.FOOTER, PP_PLACEHOLDER.SLIDE_NUMBER):
                el = copy.deepcopy(ph._element)
                el.find(".//" + qn("p:cNvPr")).set("id", str(next_id))
                next_id += 1
                tree.append(el)
        for ph in s.placeholders:
            typ = ph.placeholder_format.type
            if typ == PP_PLACEHOLDER.DATE:
                ph.text_frame.text = self.date
            elif typ == PP_PLACEHOLDER.FOOTER:
                ph.text_frame.text = self.footer

    @staticmethod
    def notes(s, text: str):
        s.notes_slide.notes_text_frame.text = text

    def save(self, path: str):
        for s in self.prs.slides:
            self._finish_language(s)
        self.prs.save(path)

    def _finish_language(self, s):
        """The template's default text language is ja-JP, so PowerPoint draws width-ambiguous characters such as the
        minus sign U+2212 with the East Asian font (full width). Japanese deck: use the ASCII hyphen-minus, as the lab's
        decks do. English deck: mark every run en-US so those characters stay in the Latin font."""
        roots = [s._element]
        if s.has_notes_slide:
            roots.append(s.notes_slide._element)
        charts = [shp.chart._chartSpace for shp in s.shapes if getattr(shp, "has_chart", False) and shp.has_chart]
        if self.lang == "ja":
            for root in roots + charts:
                for el in root.iter(qn("a:t"), qn("c:v"), qn("c:formatCode")):
                    if el.text and "\u2212" in el.text:
                        el.text = el.text.replace("\u2212", "-")
                for el in root.iter(qn("c:numFmt")):
                    el.set("formatCode", el.get("formatCode").replace("\u2212", "-"))
        else:
            for root in roots:
                for r in root.iter(qn("a:r")):
                    rPr = r.find(qn("a:rPr"))
                    if rPr is None:
                        rPr = etree.Element(qn("a:rPr"))
                        r.insert(0, rPr)
                    rPr.set("lang", "en-US")
            for root in charts:
                for el in root.iter(qn("a:defRPr"), qn("a:endParaRPr"), qn("a:rPr")):
                    el.set("lang", "en-US")


# -------------------------------------------------------------------- text
def _apply_run(r, size=None, color=None, bold=None, italic=None):
    if size is not None:
        r.font.size = Pt(size)
    if color is not None:
        r.font.color.rgb = color
    if bold is not None:
        r.font.bold = bold
    if italic is not None:
        r.font.italic = italic


def set_bullet(p, level: int):
    """Template bullets: dark-red Wingdings diamond (level 0) and four-diamond (level 1)."""
    pPr = p._p.get_or_add_pPr()
    marL, ind, ch, pct = (300000, -300000, "u", 80000) if level == 0 else (600000, -260000, "v", 70000)
    pPr.set("marL", str(marL))
    pPr.set("indent", str(ind))
    for tag in ("a:buClr", "a:buSzPct", "a:buFont", "a:buChar", "a:buNone"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    buClr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(buClr, qn("a:srgbClr")).set("val", "640000")
    etree.SubElement(pPr, qn("a:buSzPct")).set("val", str(pct))
    f = etree.SubElement(pPr, qn("a:buFont"))
    f.set("typeface", "Wingdings")
    f.set("pitchFamily", "2")
    f.set("charset", "2")
    etree.SubElement(pPr, qn("a:buChar")).set("char", ch)


def text(s, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         space=4, margin=0.04, name=None):
    """paras: list of str | dict(t=str|[(text, opts)], lvl=None|0|1, size, color, bold, align, space)."""
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, p_spec in enumerate(paras):
        spec = p_spec if isinstance(p_spec, dict) else {"t": p_spec}
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = spec.get("align", align)
        if i > 0:
            p.space_before = Pt(spec.get("space", space))
        runs = spec["t"] if isinstance(spec["t"], list) else [(spec["t"], {})]
        for rt, ro in runs:
            r = p.add_run()
            r.text = rt
            _apply_run(r, ro.get("size", spec.get("size", size)), ro.get("color", spec.get("color", color)),
                       ro.get("bold", spec.get("bold", bold)), ro.get("italic"))
        if spec.get("lvl") is not None:
            set_bullet(p, spec["lvl"])
    return box


def bullets(s, x, y, w, h, items, size=16, color=INK, space=6):
    """items: list of str | (str, level) | dict as in text(); every item gets a template bullet."""
    paras = []
    for it in items:
        if isinstance(it, dict):
            d = dict(it)
            d.setdefault("lvl", 0)
            paras.append(d)
        elif isinstance(it, tuple):
            paras.append({"t": it[0], "lvl": it[1], "size": size - 2 * it[1]})
        else:
            paras.append({"t": it, "lvl": 0})
    return text(s, x, y, w, h, paras, size=size, color=color, space=space)


# -------------------------------------------------------------------- shapes
def box(s, x, y, w, h, txt=None, fill=None, line=None, lw=1.0, shape=MSO_SHAPE.RECTANGLE, size=14, color=INK,
        bold=False, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, radius=0.12, dash=False, margin=0.06, name=None):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        sh.name = name
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(lw)
        if dash:
            sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    sh.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    if txt is not None:
        tf = sh.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = Inches(margin)
        tf.margin_top = tf.margin_bottom = Inches(0.03)
        lines = txt if isinstance(txt, list) else txt.split("\n")
        for i, ln in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            spec = ln if isinstance(ln, dict) else {"t": ln}
            runs = spec["t"] if isinstance(spec["t"], list) else [(spec["t"], {})]
            for rt, ro in runs:
                r = p.add_run()
                r.text = rt
                _apply_run(r, ro.get("size", spec.get("size", size)), ro.get("color", spec.get("color", color)),
                           ro.get("bold", spec.get("bold", bold)), ro.get("italic"))
    return sh


def oval(s, cx, cy, r, fill=GREY_D, line=None, lw=1.0):
    sh = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(lw)
    sh.shadow.inherit = False
    return sh


def line(s, x1, y1, x2, y2, color=GREY, w=1.25, head=False, dash=False, both=False):
    """Straight connector; head=True puts an arrowhead at (x2, y2), both=True at both ends."""
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(w)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    ln = c.line._get_or_add_ln()
    for tag, on in (("a:headEnd", both), ("a:tailEnd", head or both)):   # schema order: headEnd, then tailEnd
        if on:
            e = etree.SubElement(ln, qn(tag))
            e.set("type", "triangle")
            e.set("w", "med")
            e.set("len", "med")
    return c


def polyline(s, pts, color=GREY_L, w=1.0):
    """pts in inches; drawn as an open freeform."""
    scale = 914.4                                   # EMU per milli-inch
    b = s.shapes.build_freeform(pts[0][0] * 1000, pts[0][1] * 1000, scale=scale)
    b.add_line_segments([(px * 1000, py * 1000) for px, py in pts[1:]], close=False)
    sh = b.convert_to_shape()
    sh.fill.background()
    sh.line.color.rgb = color
    sh.line.width = Pt(w)
    sh.shadow.inherit = False
    return sh


def tag(s, deck: Deck, x, y, kind: str, w=None, h=0.27, size=11):
    label = TAGS[kind][0 if deck.lang == "ja" else 1]
    if w is None:
        w = 0.62 if deck.lang == "ja" else max(0.62, 0.105 * len(label) + 0.22)
    style = {"fact": dict(fill=MAROON, line=MAROON, color=WHITE),
             "insight": dict(fill=WHITE, line=MAROON, color=MAROON),
             "hyp": dict(fill=WHITE, line=GREY, color=GREY_D, dash=True),
             "untested": dict(fill=PANEL, line=GREY_M, color=GREY_D),
             "run": dict(fill=WHITE, line=AMBER, color=AMBER)}[kind]
    return box(s, x, y, w, h, label, shape=MSO_SHAPE.ROUNDED_RECTANGLE, size=size, bold=True, lw=1.25,
               radius=0.3, margin=0.02, **style)


def tagged(s, deck: Deck, x, y, w, items, size=15, gap=0.1, line_h=None):
    """Rows of [tag] + text. items: list of (kind, text). Returns the y after the last row."""
    tw = 0.7 if deck.lang == "ja" else 1.12
    for kind, txt in items:
        n_lines = max(1, math.ceil(len(txt) * (size / 72) * (1.0 if deck.lang == "ja" else 0.5) / (w - tw - 0.1)))
        h = line_h or (0.08 + n_lines * size / 72 * 1.25)
        tag(s, deck, x, y + 0.02, kind, w=tw - 0.08)
        text(s, x + tw, y - 0.03, w - tw, h, [txt], size=size)
        y += h + gap
    return y


def table(s, x, y, w, rows, col_w, size=12, header_fill=MAROON, row_h=0.36, first_col_bold=False, zebra=True,
          highlight=(), align_right_cols=(), header_size=None):
    n_r, n_c = len(rows), len(rows[0])
    gf = s.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(row_h * n_r))
    tb = gf.table
    for j, cw in enumerate(col_w):
        tb.columns[j].width = Inches(cw)
    for i in range(n_r):
        tb.rows[i].height = Inches(row_h)
        for j in range(n_c):
            cell = tb.cell(i, j)
            val = rows[i][j]
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.025)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            runs = val if isinstance(val, list) else [(str(val), {})]
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (j in align_right_cols and i > 0) else PP_ALIGN.LEFT
            for rt, ro in runs:
                r = p.add_run()
                r.text = rt
                if i == 0:
                    _apply_run(r, header_size or size, WHITE, True)
                else:
                    _apply_run(r, ro.get("size", size), ro.get("color", INK),
                               ro.get("bold", (first_col_bold and j == 0) or i in highlight))
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = header_fill
            elif i in highlight:
                cell.fill.fore_color.rgb = TINT
            else:
                cell.fill.fore_color.rgb = PANEL if (zebra and i % 2 == 0) else WHITE
    return gf


# -------------------------------------------------------------------- charts
def bar_chart(s, x, y, w, h, cats, vals, colors, fmt='0.00', horizontal=True, vmin=None, vmax=None, size=12,
              label_color=INK, gap=45):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("v", vals)
    ct = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = s.shapes.add_chart(ct, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = False
    ch.font.size = Pt(size)
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.font.size = Pt(size)
    dl.font.color.rgb = label_color
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    ser = plot.series[0]
    ser.invert_if_negative = False
    for i, c in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = c
    for dpt in ser._element.findall(qn("c:dPt")):    # a point without it defaults to invertIfNegative=1: LibreOffice
        if dpt.find(qn("c:invertIfNegative")) is None:  # then draws negative bars as positive, PowerPoint inverts the fill
            inv = etree.Element(qn("c:invertIfNegative"))
            inv.set("val", "0")
            dpt.find(qn("c:idx")).addnext(inv)
    va = ch.value_axis
    va.has_major_gridlines = False
    va.visible = False
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(size)
    ca.tick_labels.font.color.rgb = GREY_D
    ca.format.line.color.rgb = GREY_M
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if horizontal:
        ca.reverse_order = True
    return gf


def line_chart(s, x, y, w, h, cats, series, vmin, vmax, major, fmt='0', size=12, legend=True):
    """series: list of (name, values, RGBColor)."""
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals, _ in series:
        cd.add_series(name, vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_title = False
    ch.font.size = Pt(size)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
    for ser, (_, _, c) in zip(ch.plots[0].series, series):
        ser.smooth = False
        ser.format.line.color.rgb = c
        ser.format.line.width = Pt(2.25)
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.size = 7
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = c
        ser.marker.format.line.color.rgb = WHITE
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = vmin, vmax, major
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = GREY_L
    va.major_gridlines.format.line.width = Pt(0.75)
    va.tick_labels.number_format = fmt
    va.tick_labels.number_format_is_linked = False
    va.tick_labels.font.size = Pt(size)
    va.tick_labels.font.color.rgb = GREY_D
    va.format.line.fill.background()
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(size)
    ca.tick_labels.font.color.rgb = GREY_D
    ca.format.line.color.rgb = GREY_M
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    return gf


# -------------------------------------------------------------------- composite drawings
def lidar_rings(s, x, y, w, h, deck: Deck, mode="window", labels=True):
    """Bird's-eye schematic of LiDAR rings in the box (x, y, w, h); sensor at the bottom centre.
    mode: 'window' (empty 3x3x3 window), 'graph' (edges to same ring and next rings)."""
    cx, sy = x + w / 2, y + h - 0.12
    rmax, n = h - 0.3, 6
    rmin = rmax * 0.42
    g = (rmax / rmin) ** (1 / (n - 1))
    R = [rmin * g ** i for i in range(n)]
    tmax = min(1.0, math.asin(min(1.0, (w / 2 - 0.1) / rmax)))
    dth = 0.21 * (1 - 1 / g)
    f = 2
    for r in R:
        pts = [(cx + r * math.sin(a), sy - r * math.cos(a)) for a in [(-tmax + 2 * tmax * k / 40) for k in range(41)]]
        polyline(s, pts, color=GREY_L, w=0.75)
    P = []
    for ri, r in enumerate(R):
        km = int(tmax / dth)
        for k in range(-km, km + 1):
            P.append((cx + r * math.sin(k * dth), sy - r * math.cos(k * dth), ri, k))
    F = [p for p in P if p[2] == f and p[3] == 0][0]
    sel = []
    if mode == "graph":
        d = sorted([(math.hypot(p[0] - F[0], p[1] - F[1]), p) for p in P if p is not F], key=lambda t: t[0])
        local = [p for _, p in d[:16]]
        scan = [p for _, p in d if p[2] != f and abs(p[2] - f) <= 2 and abs(p[3]) <= 1]
        cand = {id(p): p for p in local + scan}.values()
        sel = sorted(cand, key=lambda p: math.hypot(p[0] - F[0], p[1] - F[1]))[:12]
        for p in sel:
            same = p[2] == f
            line(s, F[0], F[1], p[0], p[1], color=GREY_D if same else MAROON, w=1.0 if same else 1.75)
    sel_ids = {(p[2], p[3]) for p in sel}
    for p in P:
        if p is F:
            continue
        oval(s, p[0], p[1], 0.03 if (p[2], p[3]) in sel_ids else 0.022, fill=GREY_D if (p[2], p[3]) in sel_ids else GREY_M)
    if mode == "window":
        hw = 0.42 * R[f] * dth
        box(s, F[0] - hw, F[1] - hw, 2 * hw, 2 * hw, fill=TINT, line=MAROON, lw=1.5)
    oval(s, F[0], F[1], 0.06, fill=MAROON, line=WHITE, lw=1.5)
    oval(s, cx, sy, 0.07, fill=GREY_D)
    if labels:
        text(s, cx + 0.1, sy - 0.17, 1.2, 0.3, [deck.t("センサ", "Sensor")], size=11, color=GREY_D)
    return F, R, dth, f, (cx, sy)


# -------------------------------------------------------------------- plain research-slide helpers
def parse_bold(text: str):
    """'a **b** c' -> [('a ', False), ('b', True), (' c', False)]"""
    return [(seg, i % 2 == 1) for i, seg in enumerate(text.split("**")) if seg]


def picture(s, path, x, y, w=None, h=None):
    kw = {}
    if w is not None:
        kw["width"] = Inches(w)
    if h is not None:
        kw["height"] = Inches(h)
    return s.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def cite(s, txt, y=6.5, size=10):
    return text(s, 0.62, y, 12.1, 0.3, [txt], size=size, color=GREY)


NO_STYLE = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"          # PowerPoint "No Style, No Grid"


def _borders(cell, top=None, bottom=None):
    """Horizontal rules only (booktabs look); widths in pt, None = no line."""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for e in tcPr.findall(qn(tag)):
            tcPr.remove(e)
    for i, (tag, wpt) in enumerate((("a:lnL", None), ("a:lnR", None), ("a:lnT", top), ("a:lnB", bottom))):
        ln = etree.Element(qn(tag))
        if wpt:
            ln.set("w", str(int(wpt * 12700)))
            fill = etree.SubElement(ln, qn("a:solidFill"))
            etree.SubElement(fill, qn("a:srgbClr")).set("val", "000000")
        else:
            etree.SubElement(ln, qn("a:noFill"))
        tcPr.insert(i, ln)


def booktabs(s, x, y, w, rows, col_w, size=16, row_h=0.42, align=None, bold_rows=(), shade_rows=(),
             shade=RGBColor(0xFC, 0xE4, 0xD6), bold_cells=()):
    """Plain table like the ones pasted from papers: no fills, rules above / below the header and at the end."""
    n_r, n_c = len(rows), len(rows[0])
    gf = s.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(row_h * n_r))
    tbl = gf.table
    tblPr = gf._element.graphic.graphicData.tbl.tblPr
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = NO_STYLE
    tbl.first_row = False
    tbl.horz_banding = False
    align = align or ["l"] * n_c
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i in range(n_r):
        tbl.rows[i].height = Inches(row_h)
        for j in range(n_c):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            para = tf.paragraphs[0]
            para.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align[j]]
            for seg, b in parse_bold(str(rows[i][j])):
                r = para.add_run()
                r.text = seg
                _apply_run(r, size, INK, b or i == 0 or i in bold_rows or (i, j) in bold_cells)
            if i in shade_rows:
                cell.fill.solid()
                cell.fill.fore_color.rgb = shade
            else:
                cell.fill.background()
            _borders(cell, top=1.5 if i == 0 else None,
                     bottom=0.75 if i == 0 else (1.5 if i == n_r - 1 else None))
    return gf
