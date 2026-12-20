"""Shared python-docx helpers for the Milestone 3 report and the research paper."""
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

FONT, MONO = "Carlito", "Consolas"
NAVY, BLUE, RED = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x2E, 0x53, 0x95), RGBColor(0xC0, 0x00, 0x00)
C = WD_ALIGN_PARAGRAPH.CENTER
J = WD_ALIGN_PARAGRAPH.JUSTIFY


def set_font(obj, name):
    obj.font.name = name
    rpr = obj.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), name)


class Doc:
    def __init__(self, body_pt=11, margin_in=1.0, h1_pt=15, h2_pt=12, rule=True, space_after=6):
        self.d = Document()
        self.body_pt = body_pt
        for s in self.d.sections:
            s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(margin_in)
        n = self.d.styles["Normal"]
        set_font(n, FONT)
        n.font.size = Pt(body_pt)
        n.paragraph_format.space_after = Pt(space_after)
        n.paragraph_format.line_spacing = 1.05
        for name, size, color, before in (("Heading 1", h1_pt, NAVY, 12), ("Heading 2", h2_pt, BLUE, 8)):
            st = self.d.styles[name]
            set_font(st, FONT)
            st.font.size, st.font.bold, st.font.italic = Pt(size), True, False
            st.font.color.rgb = color
            st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(3)
            st.paragraph_format.keep_with_next = True
        lb = self.d.styles["List Bullet"]
        set_font(lb, FONT)
        lb.font.size = Pt(body_pt)
        lb.paragraph_format.space_after = Pt(2)
        if rule:
            ppr = self.d.styles["Heading 1"].element.get_or_add_pPr()
            bdr, bottom = OxmlElement("w:pBdr"), OxmlElement("w:bottom")
            for k, v in (("w:val", "single"), ("w:sz", "8"), ("w:space", "2"), ("w:color", "1F3864")):
                bottom.set(qn(k), v)
            bdr.append(bottom)
            ppr.append(bdr)
        self._page_numbers(self.d.sections[0])

    def _page_numbers(self, section):
        fp = section.footer.paragraphs[0]
        fp.alignment = C
        for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
            r = fp.add_run()
            if kind:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), kind)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = text
            r._r.append(el)

    def runs(self, p, text, size=None, italic=False, color=None, bold=False):
        """`code` monospace; ^{x} superscript; _{x} subscript; **x** bold."""
        for part in re.split(r"(`[^`]+`|\^\{[^}]+\}|_\{[^}]+\}|\*\*[^*]+\*\*)", text):
            if not part:
                continue
            code = part.startswith("`")
            if code:
                r = p.add_run(part[1:-1])
                set_font(r, MONO)
                r.font.size = Pt((size or self.body_pt) - 1.5)
            elif part.startswith("^{"):
                r = p.add_run(part[2:-1])
                r.font.superscript = True
            elif part.startswith("_{"):
                r = p.add_run(part[2:-1])
                r.font.subscript = True
            elif part.startswith("**"):
                r = p.add_run(part[2:-2])
                r.font.bold = True
            else:
                r = p.add_run(part)
            if size and not code:
                r.font.size = Pt(size)
            if bold:
                r.font.bold = True
            r.font.italic = italic or None
            if color is not None:
                r.font.color.rgb = color
        return p

    def para(self, text, align=None, after=None, **kw):
        p = self.d.add_paragraph()
        if align is not None:
            p.alignment = align
        if after is not None:
            p.paragraph_format.space_after = Pt(after)
        return self.runs(p, text, **kw)

    def bullets(self, items):
        for t in items:
            self.runs(self.d.add_paragraph(style="List Bullet"), t)

    def h1(self, t):
        self.d.add_heading(t, level=1)

    def h2(self, t):
        self.d.add_heading(t, level=2)

    def page_break(self):
        self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def columns(self, n, new_section=True):
        """Starts a continuous section with n text columns."""
        sec = self.d.add_section(WD_SECTION.CONTINUOUS) if new_section else self.d.sections[-1]
        cols = sec._sectPr.find(qn("w:cols"))
        if cols is None:
            cols = OxmlElement("w:cols")
            sec._sectPr.append(cols)
        cols.set(qn("w:num"), str(n))
        cols.set(qn("w:space"), "360")
        return sec

    @staticmethod
    def _shade(cell, fill):
        tcpr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), fill)
        tcpr.append(shd)

    def table(self, caption, header, rows, widths=None, size=9.5, left_cols=(0,)):
        cap = self.para(caption, size=size + 0.5, italic=True, after=2)
        cap.paragraph_format.keep_with_next = True
        ncols = len(header) if header else len(rows[0])
        t = self.d.add_table(rows=1 if header else 0, cols=ncols)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        if header:
            for i, h in enumerate(header):
                c = t.rows[0].cells[i]
                c.text = ""
                self.runs(c.paragraphs[0], h, size=size, bold=True)
                self._shade(c, "D9E2F3")
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                self.runs(cells[i].paragraphs[0], str(v), size=size)
        if widths:
            for i, w in enumerate(widths):
                t.columns[i].width = Inches(w)
        last = len(t.rows) - 1
        for ri, row in enumerate(t.rows):
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for i, c in enumerate(row.cells):
                p = c.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.keep_with_next = ri < last  # keeps the table on one page
                if i not in left_cols:
                    p.alignment = C
                if widths:
                    c.width = Inches(widths[i])
        gap = self.d.add_paragraph()
        gap.paragraph_format.space_after = Pt(0)
        for r in gap.runs:
            r.font.size = Pt(4)
        return t

    def figure(self, path, caption, width_in, size=10):
        self.d.add_picture(path, width=Inches(width_in))
        p = self.d.paragraphs[-1]
        p.alignment = C
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(0)
        self.para(caption, align=C, size=size, italic=True)

    def code(self, lines, size=9):
        for line in lines:
            p = self.d.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.left_indent = Inches(0.3)
            r = p.add_run(line)
            set_font(r, MONO)
            r.font.size = Pt(size)

    def save(self, path, title, author):
        self.d.core_properties.title = title
        self.d.core_properties.author = author
        self.d.save(path)
