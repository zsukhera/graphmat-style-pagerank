#!/usr/bin/env python3
"""Renders draft/manuscript.md as a two-column .docx for reading and review.

    python tools/render.py [out.docx]          (run from paper/; needs python-docx)

Claim and evidence markers are removed and [@E...] citations become reference
numbers. The Markdown file stays the source of truth: edit it, never the .docx.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from docgen import C, J, Doc  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Pt  # noqa: E402

MS = "draft/manuscript.md"
COL = 3.3  # usable width of one column, inches
NUMBERED = ["Introduction", "Background and related work", "Implementation", "The GraphMat baseline",
            "Experimental setup", "Results", "BFS and SSSP", "Discussion", "Conclusion"]

text = open(MS, encoding="utf-8").read()
order = list(dict.fromkeys(re.findall(r"\[@(E[0-9]+)\]", text.split("<!-- references:start -->")[0])))
num = {e: i for i, e in enumerate(order, 1)}


def clean(s):
    s = re.sub(r"<!--.*?-->", "", s)
    s = re.sub(r"\[claim:C[0-9]+\]|\[evidence:[E0-9,\s]+\]", "", s)
    s = re.sub(r"\[@(E[0-9]+)\]", lambda m: f"[{num[m.group(1)]}]", s)
    s = re.sub(r"\[(\d+)\](?:\s*\[(\d+)\])+", lambda m: "[" + ", ".join(re.findall(r"\d+", m.group(0))) + "]", s)
    return re.sub(r"\s+", " ", s).strip()


def cells(line):
    # a non-breaking space keeps an empty cell at the font size of the table
    return [c.strip() or "\u00a0" for c in clean(line).strip().strip("|").split("|")]


doc = Doc(body_pt=9.5, margin_in=0.75, h1_pt=10.5, h2_pt=9.5, rule=False, space_after=4)
lines = text.splitlines()
i, title, sec, sub, caption, two_col, in_refs = 0, None, 0, 0, None, False, False
while i < len(lines):
    line = lines[i]
    if line.startswith("# DRAFT"):
        i += 1
        while not lines[i].startswith("# "):
            i += 1
        continue
    if line.startswith("# "):
        title = line[2:].strip()
        t = doc.para(title, align=C, after=6)
        t.runs[0].font.size, t.runs[0].font.bold = Pt(16), True
        i += 1
        while not lines[i].strip():
            i += 1
        who, where = clean(lines[i]).split(". ", 1)
        doc.para(who, align=C, size=10.5, after=1)
        doc.para(where, align=C, size=9.5, italic=True, after=1)
        doc.para("First draft, not for submission. Sources and claims have not yet been verified by the authors.",
                 align=C, size=9, italic=True, after=8)
    elif line.startswith("## "):
        name = line[3:].strip()
        in_refs = name == "References"
        if name == "Abstract":
            j = i + 1
            while not lines[j].strip():
                j += 1
            p = doc.para("", align=J, after=4)
            doc.runs(p, "Abstract. ", size=9.5, bold=True)
            doc.runs(p, clean(lines[j]), size=9.5)
            i = j
        else:
            if not two_col:
                doc.columns(2)
                two_col = True
            if name in NUMBERED:
                sec, sub = sec + 1, 0
                name = f"{sec}. {name}"
            doc.h1(name)
    elif line.startswith("### "):
        sub += 1
        doc.h2(f"{sec}.{sub} {line[4:].strip()}")
    elif line.startswith("```"):
        j = i + 1
        while not lines[j].startswith("```"):
            j += 1
        doc.code(lines[i + 1:j], size=7)
        doc.para("", after=2)
        i = j
    elif line.startswith("- "):
        j = i
        while j < len(lines) and lines[j].startswith("- "):
            j += 1
        doc.bullets([clean(x[2:]) for x in lines[i:j]])
        i = j - 1
    elif line.startswith("!["):
        m = re.match(r"!\[(.*?)\]\((.*?)\)", line)
        doc.figure(os.path.normpath(os.path.join(os.path.dirname(MS), m.group(2))), m.group(1), width_in=COL, size=8.5)
    elif line.startswith("|"):
        j = i
        while j < len(lines) and lines[j].startswith("|"):
            j += 1
        rows = [cells(x) for x in lines[i:j] if not re.match(r"^\|[-:| ]+\|\s*$", x)]
        n = len(rows[0])
        size = 7 if n >= 6 else 8
        em = 0.54 * size / 72  # inches per character, with a little room for the bold header

        def need(k, whole):  # widest cell of column k, or its widest unbreakable word
            return max(len(c) if whole else max(map(len, re.split(r" |(?<=-)(?=[A-Za-z])", c))) for c in (r[k] for r in rows)) + 1.5
        low, want = [need(k, False) * em for k in range(n)], [need(k, True) * em for k in range(n)]
        low = [m * min(1.0, COL / sum(low)) for m in low]
        spare = max(0.0, COL - sum(low))
        extra = sum(w - m for w, m in zip(want, low)) or 1.0
        widths = [m + min(w - m, spare * (w - m) / extra) for m, w in zip(low, want)]
        tbl = doc.table(caption or "", rows[0], rows[1:], widths=widths, size=size,
                        left_cols=(0, 1) if rows[0][1] in ("Graph", "Code") else (0,))
        margins = OxmlElement("w:tblCellMar")
        for side in ("left", "right"):
            e = OxmlElement("w:" + side)
            e.set(qn("w:w"), "40")
            e.set(qn("w:type"), "dxa")
            margins.append(e)
        tbl._tbl.tblPr.append(margins)
        caption, i = None, j - 1
    elif re.match(r"^Table \d+\. ", line):
        caption = clean(line)
    elif line.startswith("Index terms:"):
        p = doc.para("", align=J, after=8)
        doc.runs(p, "Index terms: ", size=9, bold=True)
        doc.runs(p, clean(line)[len("Index terms: "):], size=9, italic=True)
    elif in_refs and re.match(r"^\d+\. ", line):
        n, body = clean(line).split(". ", 1)
        doc.para(f"[{n}] {body}", size=8, after=2)
    elif line.strip() and not line.startswith("<!--"):
        doc.para(clean(line), align=J)
    i += 1

out = sys.argv[1] if len(sys.argv) > 1 else "GraphMat_PageRank_Paper_Draft1.docx"
doc.save(out, title, "Muhammad Mehdi, Zain Sukhera, Zaid Bin Umer")
print("wrote", out)
