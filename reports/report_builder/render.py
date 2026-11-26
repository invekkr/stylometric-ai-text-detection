"""Render one block list into both a Word (.docx) file and an HTML file (-> PDF via Chrome)."""
import html, re
from pathlib import Path
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"
BODY_PT = 11.5


# ------------------------------------------------------------------ numbering / references
class Registry:
    def __init__(self, refs):
        self.refs = refs                  # key -> IEEE string
        self.cite_order = []              # keys in order of first citation
        self.labels = {}                  # "fig:key" -> "Figure 4.2"
        self.cap = {}                     # counters per chapter
        self.entries = []                 # (kind, number-label, text) for lists and TOC

    def cite(self, keys):
        nums = []
        for k in keys.split(","):
            k = k.strip()
            assert k in self.refs, f"unknown reference {k}"
            if k not in self.cite_order:
                self.cite_order.append(k)
            nums.append(self.cite_order.index(k) + 1)
        return ", ".join(f"[{n}]" for n in sorted(set(nums)))

    def number(self, blocks):
        ch = 0; counters = {}
        for b in blocks:
            t = b[0]
            if t == "h1" and b[1].startswith("Chapter"):
                ch = int(b[1].split()[1]); counters = {}
            if t in ("fig", "table", "eq"):
                counters[t] = counters.get(t, 0) + 1
                lab = f"{ch}.{counters[t]}"
                kind = {"fig": "Figure", "table": "Table", "eq": "Eq."}[t]
                self.labels[f"{t}:{b[1]}"] = (f"{kind} {lab}" if t != "eq" else f"({lab})", lab)


def resolve(reg, s):
    s = re.sub(r"\{cite:([^}]+)\}", lambda m: reg.cite(m.group(1)), s)
    def ref(m):
        k = m.group(1)
        return reg.labels[k][0]
    return re.sub(r"\{((?:fig|table|eq):[a-z0-9_]+)\}", ref, s)


def inline_html(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    s = re.sub(r"\^\{(.+?)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_\{(.+?)\}", r"<sub>\1</sub>", s)
    return s


def inline_runs(s):
    """-> list of (text, bold, italic, sup, sub)"""
    out = []
    tokens = re.split(r"(\*\*.+?\*\*|(?<![\w*])\*(?!\s).+?(?<!\s)\*(?![\w*])|\^\{.+?\}|_\{.+?\})", s)
    for t in tokens:
        if not t:
            continue
        if t.startswith("**") and t.endswith("**") and len(t) > 4:
            out.append((t[2:-2], True, False, False, False))
        elif t.startswith("*") and t.endswith("*") and len(t) > 2:
            out.append((t[1:-1], False, True, False, False))
        elif t.startswith("^{"):
            out.append((t[2:-1], False, False, True, False))
        elif t.startswith("_{"):
            out.append((t[2:-1], False, False, False, True))
        else:
            out.append((t, False, False, False, False))
    return out


# ------------------------------------------------------------------ HTML
CSS = """
@page { size: A4; margin: 2.2cm 2.0cm 2.2cm 2.5cm;
  @bottom-center { content: counter(page); font-family: 'Times New Roman', serif; font-size: 10.5pt; } }
@page :first { @bottom-center { content: none; } }
body { font-family: 'Times New Roman', Times, serif; font-size: %(body)spt; line-height: %(lh)s; color:#000; }
p { text-align: justify; margin: 0 0 %(pm)spt 0; orphans:3; widows:3; }
h1 { font-size: 17pt; text-align:center; margin: 22pt 0 12pt 0; page-break-after: avoid; text-transform: uppercase; }
h1.pb { page-break-before: always; margin-top: 0; }
h2 { font-size: 13.5pt; margin: 14pt 0 5pt 0; page-break-after: avoid; }
h3 { font-size: 12pt; font-style: italic; margin: 10pt 0 4pt 0; page-break-after: avoid; }
ul, ol { margin: 0 0 %(pm)spt 0; padding-left: 1.3cm; text-align: justify; } li { margin-bottom: 2pt; }
.cap { text-align:center; font-size: 10.5pt; margin: 4pt 0 10pt 0; }
.tcap { text-align:center; font-size: 10.5pt; font-weight:bold; margin: 8pt 0 3pt 0; page-break-after: avoid; }
.figure { text-align:center; page-break-inside: avoid; margin: 6pt 0; }
.figure img { max-width: 100%%; }
.tblock { page-break-inside: avoid; margin-bottom: 8pt; }
table { border-collapse: collapse; width: 100%%; font-size: 9.5pt; line-height: 1.15; }
th, td { border: 0.6pt solid #444; padding: 2.5pt 4pt; vertical-align: top; text-align: left; }
th { background: #dfe7f1; text-align:center; }
td.c { text-align: center; }
.eq { text-align:center; font-style: italic; margin: 6pt 0 8pt 0; position: relative; page-break-inside: avoid; }
.eq span.n { position:absolute; right:0; font-style: normal; }
.center { text-align:center; } .big { font-size: 16pt; font-weight:bold; }
.toc { font-size: 11pt; line-height: 1.45; } .toc div { display:flex; align-items:flex-end; } .toc .l1 { font-weight:bold; margin-top:4pt; }
.toc .l2 { padding-left: 0.6cm; } .toc .l3 { padding-left: 1.4cm; }
.toc .t { flex: 0 1 auto; } .toc .dots { flex: 1; border-bottom: 1.2pt dotted #000; margin: 0 3pt 3.5pt 3pt; min-width: 12pt; }
.toc .pg { width: 1.0cm; text-align:right; flex: none; }
.ref { text-align: left; margin-bottom: 4pt; padding-left: 1cm; text-indent: -1cm; font-size: 11pt; line-height: 1.2; }
.cover p { text-align:center; margin: 0 0 10pt 0; }
"""


def toc_page_lookup(pages, key):
    return pages.get(key, "")


def to_html(blocks, reg, prelims, refs_order, pages, style):
    out = [f"<html><head><meta charset='utf-8'><style>{CSS % style}</style></head><body>"]
    out.append(prelims_html(prelims, reg, pages))
    for b in blocks:
        t = b[0]
        if t in ("h1", "h2", "h3"):
            cls = ' class="pb"' if t == "h1" and b[1].startswith("Chapter 1 ") else ""
            out.append(f"<{t}{cls}>{inline_html(b[1])}</{t}>")
        elif t == "p":
            out.append(f"<p>{inline_html(resolve(reg, b[1]))}</p>")
        elif t in ("ul", "ol"):
            out.append(f"<{t}>" + "".join(f"<li>{inline_html(resolve(reg, i))}</li>" for i in b[1]) + f"</{t}>")
        elif t == "eq":
            lab = reg.labels[f"eq:{b[1]}"][0]
            out.append(f"<div class='eq'>{inline_html(b[2])}<span class='n'>{lab}</span></div>")
        elif t == "fig":
            lab = reg.labels[f"fig:{b[1]}"][0]
            out.append(f"<div class='figure'><img src='{b[2]}' style='width:{b[4]*0.8:.1f}cm'><div class='cap'><b>{lab}:</b> {inline_html(resolve(reg, b[3]))}</div></div>")
        elif t == "table":
            _, key, cap, head, rows = b[:5]
            opts = b[5] if len(b) > 5 else {}
            lab = reg.labels[f"table:{key}"][0]
            ws = opts.get("widths")
            s = f"<div class='tblock'><div class='tcap'>{lab}: {inline_html(resolve(reg, cap))}</div><table>"
            if ws:
                s += "<colgroup>" + "".join(f"<col style='width:{w}%'>" for w in ws) + "</colgroup>"
            s += "<tr>" + "".join(f"<th>{inline_html(resolve(reg, h))}</th>" for h in head) + "</tr>"
            for r in rows:
                s += "<tr>" + "".join(f"<td class='{'c' if opts.get('center') and i else ''}'>{inline_html(resolve(reg, str(c)))}</td>" for i, c in enumerate(r)) + "</tr>"
            out.append(s + "</table></div>")
        elif t == "pb":
            out.append("<div style='page-break-after:always'></div>")
    out.append("<h1>References</h1>")
    for i, k in enumerate(refs_order, 1):
        out.append(f"<div class='ref'>[{i}]&nbsp;&nbsp;{inline_html(reg.refs[k])}</div>")
    out.append("</body></html>")
    return "\n".join(out)


def prelims_html(pre, reg, pages):
    h = []
    c = pre["cover"]
    h.append("<div class='cover'>" + "".join(f"<p class='{x[0]}'>{inline_html(x[1])}</p>" if x[1] else "<p>&nbsp;</p>" for x in c) + "</div>")
    for title, paras in pre["pages"]:
        h.append(f"<h1 class='{'' if title == 'CERTIFICATE' else 'pb'}'>{title}</h1>")
        for p in paras:
            h.append(f"<p>{inline_html(p)}</p>" if p else "<p>&nbsp;</p>")
    # TOC, LOF, LOT
    for title, entries in (("Table of Contents", pre["toc"]), ("List of Figures", pre["lof"]), ("List of Tables", pre["lot"])):
        h.append(f"<h1 class='pb'>{title}</h1><div class='toc'>")
        for lvl, text, key in entries:
            h.append(f"<div class='l{lvl}'><span class='t'>{inline_html(text)}</span><span class='dots'></span><span class='pg'>{pages.get(key, '')}</span></div>")
        h.append("</div>")
    h.append("<h1 class='pb'>List of Abbreviations</h1><table><tr><th style='width:22%'>Abbreviation</th><th>Expansion</th></tr>")
    for a, e in pre["abbr"]:
        h.append(f"<tr><td><b>{html.escape(a)}</b></td><td>{html.escape(e)}</td></tr>")
    h.append("</table>")
    return "\n".join(h)


# ------------------------------------------------------------------ DOCX
def set_cell_bg(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), color); tcPr.append(shd)


def add_field(par, instr, cached=""):
    r = par.add_run(); f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), "begin"); r._r.append(f)
    r = par.add_run(); it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr; r._r.append(it)
    r = par.add_run(); f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), "separate"); r._r.append(f)
    par.add_run(cached)
    r = par.add_run(); f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), "end"); r._r.append(f)


def runs_into(par, text, size=None, bold=None, italic=None):
    for t, b, i, sup, sub in inline_runs(text):
        r = par.add_run(t)
        r.bold = True if (b or bold) else None
        r.italic = True if (i or italic) else None
        r.font.superscript = sup or None; r.font.subscript = sub or None
        if size:
            r.font.size = Pt(size)


def style_doc(doc, lh):
    st = doc.styles
    n = st["Normal"]; n.font.name = FONT; n.font.size = Pt(BODY_PT)
    n.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    n.paragraph_format.line_spacing = lh; n.paragraph_format.space_after = Pt(6)
    n.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name, size, it, center in (("Heading 1", 17, False, True), ("Heading 2", 13.5, False, False), ("Heading 3", 12, True, False)):
        h = st[name]; h.font.name = FONT; h.font.size = Pt(size); h.font.bold = True; h.font.italic = it
        h.font.color.rgb = RGBColor(0, 0, 0); h.font.all_caps = (name == "Heading 1"); h.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        h.element.rPr.rFonts.set(qn("w:ascii"), FONT); h.element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
        h.paragraph_format.space_before = Pt(14 if name != "Heading 1" else 0); h.paragraph_format.space_after = Pt(6)
        h.paragraph_format.keep_with_next = True
        h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    from docx.enum.style import WD_STYLE_TYPE
    for nm in ("FigureCaption", "TableCaption"):
        s = st.add_style(nm, WD_STYLE_TYPE.PARAGRAPH); s.base_style = st["Normal"]
        s.font.size = Pt(10.5); s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        s.paragraph_format.space_after = Pt(8); s.paragraph_format.line_spacing = 1.0
    st["TableCaption"].font.bold = True; st["TableCaption"].paragraph_format.keep_with_next = True
    st["TableCaption"].paragraph_format.space_before = Pt(6); st["TableCaption"].paragraph_format.space_after = Pt(3)


def to_docx(path, blocks, reg, prelims, refs_order, pages, style):
    doc = Document(); style_doc(doc, style["lh"])
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Cm(2.5), Cm(2.0), Cm(2.2), Cm(2.2)
    sec.different_first_page_header_footer = True
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(fp, "PAGE", "1")
    # update fields (TOC etc.) when the file is opened in Word
    settings = doc.settings.element; uf = OxmlElement("w:updateFields"); uf.set(qn("w:val"), "true"); settings.append(uf)

    def para(text="", align=None, size=None, bold=None, italic=None, after=None, style_name=None):
        p = doc.add_paragraph(style=style_name) if style_name else doc.add_paragraph()
        if align is not None: p.alignment = align
        if after is not None: p.paragraph_format.space_after = Pt(after)
        runs_into(p, text, size, bold, italic); return p

    def pagebreak():
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    C = WD_ALIGN_PARAGRAPH.CENTER
    for cls, text in prelims["cover"]:
        size = {"big": 18, "center": 12}.get(cls, 12)
        para(text, C, size, bold=(cls == "big") or None, after=8)
    for title, paras in prelims["pages"]:
        if title != "CERTIFICATE":
            pagebreak()
        h = doc.add_paragraph(); h.alignment = C; r = h.add_run(title); r.bold = True; r.font.size = Pt(17)
        for p in paras:
            para(p)
    for title, entries, style_name in (("Table of Contents", prelims["toc"], None), ("List of Figures", prelims["lof"], "FigureCaption"),
                                       ("List of Tables", prelims["lot"], "TableCaption")):
        pagebreak(); h = doc.add_paragraph(); h.alignment = C; r = h.add_run(title); r.bold = True; r.font.size = Pt(17)
        # field spanning the entries: Word rebuilds it from heading / caption styles when updated
        instr = {"Table of Contents": 'TOC \\o "1-3" \\h \\z \\u', "List of Figures": 'TOC \\h \\z \\t "FigureCaption,1"',
                 "List of Tables": 'TOC \\h \\z \\t "TableCaption,1"'}[title]
        first = True
        for lvl, text, key in entries:
            p = doc.add_paragraph(); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Cm({1: 0, 2: 0.6, 3: 1.4}[lvl]); p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.tab_stops.add_tab_stop(Cm(15.5), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            if first:
                for kind, txt in (("begin", None), ("instr", instr), ("separate", None)):
                    r = p.add_run()
                    if kind == "instr":
                        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = txt; r._r.append(it)
                    else:
                        f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), kind); r._r.append(f)
                first = False
            rr = p.add_run(f"{text}\t{pages.get(key, '')}")
            rr.font.size = Pt(11); rr.bold = True if lvl == 1 else None
            if entry_is_last(entries, (lvl, text, key)):
                r = p.add_run(); f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), "end"); r._r.append(f)
    pagebreak(); h = doc.add_paragraph(); h.alignment = C; r = h.add_run("List of Abbreviations"); r.bold = True; r.font.size = Pt(17)
    t = doc.add_table(rows=1, cols=2); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c, txt in zip(t.rows[0].cells, ("Abbreviation", "Expansion")):
        c.text = ""; rr = c.paragraphs[0].add_run(txt); rr.bold = True; rr.font.size = Pt(10.5); set_cell_bg(c, "DFE7F1")
    for a, e in prelims["abbr"]:
        cells = t.add_row().cells
        for c, txt, b in zip(cells, (a, e), (True, False)):
            c.text = ""; c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
            rr = c.paragraphs[0].add_run(txt); rr.font.size = Pt(10.5); rr.bold = b or None
            c.paragraphs[0].paragraph_format.space_after = Pt(1)

    first_h1 = True
    for b in blocks:
        tt = b[0]
        if tt == "h1":
            if b[1].startswith("Chapter 1 "):
                pagebreak()
            doc.add_heading(b[1], 1).paragraph_format.space_before = Pt(0 if b[1].startswith("Chapter 1 ") else 22)
        elif tt in ("h2", "h3"):
            doc.add_heading(b[1], int(tt[1]))
        elif tt == "p":
            para(resolve(reg, b[1]))
        elif tt in ("ul", "ol"):
            for i, item in enumerate(b[1], 1):
                p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(1.2); p.paragraph_format.first_line_indent = Cm(-0.6)
                p.paragraph_format.space_after = Pt(2)
                runs_into(p, ("•\u00a0\u00a0" if tt == "ul" else f"{i}.\u00a0\u00a0") + resolve(reg, item))
            doc.paragraphs[-1].paragraph_format.space_after = Pt(6)
        elif tt == "eq":
            lab = reg.labels[f"eq:{b[1]}"][0]
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.tab_stops.add_tab_stop(Cm(7.75), WD_TAB_ALIGNMENT.CENTER)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(15.5), WD_TAB_ALIGNMENT.RIGHT)
            p.paragraph_format.keep_together = True
            p.add_run("\t")
            runs_into(p, b[2], italic=True); p.add_run("\t" + lab)
        elif tt == "fig":
            lab = reg.labels[f"fig:{b[1]}"][0]
            p = doc.add_paragraph(); p.alignment = C; p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str(b[2]), width=Cm(b[4] * 0.8))
            cp = doc.add_paragraph(style="FigureCaption"); r = cp.add_run(f"{lab}: "); r.bold = True
            runs_into(cp, resolve(reg, b[3]))
        elif tt == "table":
            _, key, cap, head, rows = b[:5]
            opts = b[5] if len(b) > 5 else {}
            lab = reg.labels[f"table:{key}"][0]
            cp = doc.add_paragraph(style="TableCaption"); runs_into(cp, f"{lab}: {resolve(reg, cap)}", bold=True)
            t = doc.add_table(rows=1, cols=len(head)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            ws = opts.get("widths")
            for i, (c, txt) in enumerate(zip(t.rows[0].cells, head)):
                c.text = ""; pp = c.paragraphs[0]; pp.alignment = C; runs_into(pp, resolve(reg, txt), 9.5, bold=True); set_cell_bg(c, "DFE7F1")
                pp.paragraph_format.space_after = Pt(1); pp.paragraph_format.line_spacing = 1.0
            trPr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
            for r_ in rows:
                cells = t.add_row().cells
                for i, (c, txt) in enumerate(zip(cells, r_)):
                    c.text = ""; pp = c.paragraphs[0]; pp.alignment = C if (opts.get("center") and i) else WD_ALIGN_PARAGRAPH.LEFT
                    runs_into(pp, resolve(reg, str(txt)), 9.5); pp.paragraph_format.space_after = Pt(1); pp.paragraph_format.line_spacing = 1.0
                cant = OxmlElement("w:cantSplit"); cant.set(qn("w:val"), "true"); t.rows[-1]._tr.get_or_add_trPr().append(cant)
            if ws:
                t.autofit = False
                total = 15.5
                for row in t.rows:
                    for c, w in zip(row.cells, ws):
                        c.width = Cm(total * w / 100)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif tt == "pb":
            pagebreak()
    doc.add_heading("References", 1).paragraph_format.space_before = Pt(22)
    for i, k in enumerate(refs_order, 1):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(1.0); p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.line_spacing = 1.1; p.paragraph_format.space_after = Pt(4)
        runs_into(p, f"[{i}]\u00a0\u00a0{reg.refs[k]}", 11)
    doc.save(path)


def entry_is_last(entries, e):
    return entries[-1] == e
