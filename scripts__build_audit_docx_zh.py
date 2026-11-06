"""Build the audit document DOCX from AUDIT_ZH.md.

Same typography as the manuscript, without a TOC (it is a short technical annex
read alongside the paper).
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "AUDIT_ZH.md"
OUT = ROOT / "审查文档_中文版.docx"

BODY_CN, BODY_EN, HEAD_CN = "宋体", "Times New Roman", "黑体"


def set_run_font(run, cn=BODY_CN, en=BODY_EN, size=None, bold=None):
    run.font.name = en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold


def style_doc(doc: Document) -> None:
    n = doc.styles["Normal"]
    n.font.name = BODY_EN
    n.font.size = Pt(10.5)
    n.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_CN)
    n.paragraph_format.line_spacing = 1.5
    n.paragraph_format.space_after = Pt(4)
    n.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name, size in {"Heading 1": 14, "Heading 2": 12}.items():
        st = doc.styles[name]
        st.font.name = BODY_EN
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), HEAD_CN)
        st.paragraph_format.space_before = Pt(10)
        st.paragraph_format.space_after = Pt(5)
        st.paragraph_format.keep_with_next = True


def add_table(doc: Document, rows: list[list[str]]) -> None:
    n_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j in range(n_cols):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            if j > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if i > 0 else WD_ALIGN_PARAGRAPH.CENTER
            txt = row[j] if j < len(row) else ""
            set_run_font(p.add_run(txt), size=8.5, bold=(i == 0))
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single"); el.set(qn("w:sz"), "12")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    for edge in ("left", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "none"); el.set(qn("w:sz"), "0")
        borders.append(el)
    tblPr.append(borders)
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcB = OxmlElement("w:tcBorders")
        b = OxmlElement("w:bottom")
        b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "8")
        b.set(qn("w:color"), "000000")
        tcB.append(b); tcPr.append(tcB)


def add_inline(p, text: str) -> None:
    for tok in re.split(r"(\*\*.+?\*\*|`.+?`)", text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            set_run_font(p.add_run(tok[2:-2]), bold=True)
        elif tok.startswith("`") and tok.endswith("`"):
            set_run_font(p.add_run(tok[1:-1]), en="Consolas", size=9)
        else:
            set_run_font(p.add_run(tok))


def build() -> None:
    md = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()
    style_doc(doc)
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.top_margin = sec.bottom_margin = Cm(2.3)
    sec.left_margin = sec.right_margin = Cm(2.5)

    i = 0
    in_code = False
    while i < len(md):
        line = md[i].rstrip()

        if line.strip().startswith("```"):
            in_code = not in_code
            i += 1
            continue
        if in_code:
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.left_indent = Cm(0.6)
            set_run_font(p.add_run(line), en="Consolas", size=8.5)
            i += 1
            continue

        if not line.strip() or line.strip() == "---":
            i += 1
            continue

        if re.match(r"^#\s", line):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(12)
            set_run_font(p.add_run(re.sub(r"[*`]", "", line[1:])), cn=HEAD_CN,
                         size=16, bold=True)
            i += 1
            continue

        m = re.match(r"^(##|###)\s+(.*)$", line)
        if m:
            doc.add_heading(re.sub(r"[*`]", "", m.group(2)),
                            level=1 if m.group(1) == "##" else 2)
            i += 1
            continue

        if line.strip().startswith("|"):
            block = []
            while i < len(md) and md[i].strip().startswith("|"):
                block.append(md[i])
                i += 1
            rows = []
            for ln in block:
                if re.match(r"^\|[\s:\-|]+\|?$", ln.strip()):
                    continue
                rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
            if rows:
                add_table(doc, rows)
            continue

        if line.strip().startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.line_spacing = 1.45
            add_inline(p, line.strip()[2:])
            i += 1
            continue

        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0.74)
        add_inline(p, line)
        i += 1

    doc.core_properties.title = "审查文档：数据真实性、计算可复现性与结果完整性"
    doc.core_properties.subject = "4DVarNets-sea-current 结果审查"
    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
