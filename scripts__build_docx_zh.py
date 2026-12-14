"""Build the Chinese manuscript DOCX from PAPER_ZH_OPTIMIZED.md.

Layout
  page 1  title block
  page 2  table of contents (real Word TOC field, refreshed by
          scripts__finalize_docx_zh.py so it ships populated)
  page 3+ body: numbered headings, display equations as typeset images,
          embedded figures, three-line tables, DOI-bearing references.

Run:  python scripts__build_docx_zh.py
Then: python scripts__finalize_docx_zh.py
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "PAPER_ZH_OPTIMIZED.md"
OUT = ROOT / "论文手稿_中文优化版.docx"
EQDIR = ROOT / "_eq_zh"

BODY_CN = "宋体"
BODY_EN = "Times New Roman"
HEAD_CN = "黑体"

# Display equations, written as mathtext-safe lines. Each entry is a list of
# lines so multi-line equations stack inside one image.
EQUATIONS: list[list[str]] = [
    [
        r"$U(x) = \lambda_{\mathrm{obs}}\,\|\eta - y\|^{2}_{\Omega}"
        r" + \lambda_{\mathrm{sst}}\,\|G(\eta) - H(z)\|^{2}$",
        r"$\qquad + \lambda_{\Phi}\,\|x - \Phi(x)\|^{2}$",
        r"$\qquad + \mathbf{1}_{\mathrm{sqg}}\,\lambda_{\mathrm{sqg}}\,"
        r"\|(u,v) - A_{\mathrm{sqg}}(z,\eta)\|^{2}$",
        r"$\qquad + \mathbf{1}_{\mathrm{adv}}\,\lambda_{\mathrm{adv}}\,"
        r"\|\partial_t T + u\,\partial_x T + v\,\partial_y T"
        r" - \kappa\nabla^{2}T\|^{2}$",
    ],
    [r"$\hat{\psi}(k) = \dfrac{g}{f}\,\dfrac{\hat{h}(k)}{k\,L_d + 1}$"],
    [r"$\partial_t T = \dfrac{T_t - T_{t-1}}{\Delta t},"
     r"\qquad \Delta t = 86400\ \mathrm{s}$"],
    [r"$r_{\mathrm{adv}} = \partial_t T + u_t\,\partial_x T_t"
     r" + v_t\,\partial_y T_t - \kappa\nabla^{2}T_t$"],
    [r"$L_{uv}^{\sigma} = \mathrm{E}\!\left[\|e_{uv}\|^{2}"
     r"\left(\dfrac{\sigma_0}{\sigma}\right)^{2}\right]"
     r" + \sigma_0^{2}\,\mathrm{E}\!\left[\log^{2}"
     r"\!\left(\dfrac{\sigma}{\sigma_0}\right)\right]$"],
    [r"$dx = R\cos\phi\,\Delta\lambda,\qquad dy = R\,\Delta\phi$"],
    [r"$\tau_{uv} = 1 - \dfrac{\mathrm{MSE}_{uv}}{\mathrm{Var}_{uv}}$"],
]


def set_run_font(run, cn: str = BODY_CN, en: str = BODY_EN,
                 size: float | None = None, bold: bool | None = None,
                 colour: RGBColor | None = None) -> None:
    run.font.name = en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if colour is not None:
        run.font.color.rgb = colour


def style_document(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = BODY_EN
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_CN)
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(4)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for name, size in {"Heading 1": 15, "Heading 2": 12.5}.items():
        st = doc.styles[name]
        st.font.name = BODY_EN
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), HEAD_CN)
        st.paragraph_format.space_before = Pt(12 if name == "Heading 1" else 8)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.line_spacing = 1.35
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT


def add_page_number_footer(section) -> None:
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin")
    i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = "PAGE"
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
    run._r.append(b); run._r.append(i); run._r.append(e)
    set_run_font(run, size=9)


def render_equations() -> list[Path]:
    EQDIR.mkdir(exist_ok=True)
    plt.rcParams.update({
        "mathtext.fontset": "stix",
        "font.family": "serif",
    })
    paths = []
    for idx, lines in enumerate(EQUATIONS, start=1):
        n = len(lines)
        fig = plt.figure(figsize=(6.2, 0.42 * n + 0.12))
        for k, tex in enumerate(lines):
            fig.text(0.0, 1 - (k + 0.68) / n, tex, fontsize=11.5,
                     ha="left", va="center")
        path = EQDIR / f"eq_{idx}.png"
        fig.savefig(path, dpi=400, bbox_inches="tight",
                    pad_inches=0.03, transparent=False, facecolor="white")
        plt.close(fig)
        paths.append(path)
    return paths


def add_equation(doc: Document, image: Path, number: int) -> None:
    """Borderless two-column layout: typeset equation left, number right."""
    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Cm(14.6)
    table.columns[1].width = Cm(1.4)
    left, right = table.rows[0].cells
    left.width = Cm(14.6)
    right.width = Cm(1.4)

    lp = left.paragraphs[0]
    lp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    lp.paragraph_format.space_before = Pt(4)
    lp.paragraph_format.space_after = Pt(4)
    lp.add_run().add_picture(str(image), width=Cm(13.2))

    rp = right.paragraphs[0]
    rp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rp.paragraph_format.space_before = Pt(4)
    rp.paragraph_format.space_after = Pt(4)
    r = rp.add_run(f"({number})")
    set_run_font(r, size=10.5)


def add_table(doc: Document, rows: list[list[str]]) -> None:
    n_cols = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if j == 0
                           else WD_ALIGN_PARAGRAPH.RIGHT)
            if i == 0 and j > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(text)
            set_run_font(run, size=8.5, bold=(i == 0))

    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "12")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    for edge in ("left", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "none")
        el.set(qn("w:sz"), "0")
        el.set(qn("w:color"), "auto")
        borders.append(el)
    tblPr.append(borders)

    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcB = OxmlElement("w:tcBorders")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "8")
        bottom.set(qn("w:color"), "000000")
        tcB.append(bottom)
        tcPr.append(tcB)


def parse_table_block(lines: list[str]) -> list[list[str]]:
    rows = []
    for line in lines:
        if not line.strip().startswith("|"):
            continue
        if re.match(r"^\|[\s:\-|]+\|?$", line.strip()):
            continue
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def add_toc_field(paragraph) -> None:
    run = paragraph.add_run()
    b = OxmlElement("w:fldChar")
    b.set(qn("w:fldCharType"), "begin")
    b.set(qn("w:dirty"), "true")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = r'TOC \o "1-2" \h \z \u'
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "在 Word 中选中本行按 F9 可刷新目录"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (b, instr, sep, t, end):
        run._r.append(el)
    set_run_font(run, size=10.5)


def add_inline(paragraph, text: str, size: float | None = None) -> None:
    for tok in re.split(r"(\*\*.+?\*\*|`.+?`)", text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            set_run_font(paragraph.add_run(tok[2:-2]), bold=True, size=size)
        elif tok.startswith("`") and tok.endswith("`"):
            set_run_font(paragraph.add_run(tok[1:-1]), en="Consolas",
                         size=(size or 10.5) * 0.9)
        else:
            set_run_font(paragraph.add_run(tok), size=size)


def build(src: Path = SRC, out: Path = OUT) -> None:
    md = src.read_text(encoding="utf-8")
    lines = md.splitlines()
    doc = Document()
    style_document(doc)

    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.top_margin = sec.bottom_margin = Cm(2.4)
    sec.left_margin = sec.right_margin = Cm(2.6)
    add_page_number_footer(sec)

    eq_images = render_equations()

    # ---------------- title page ----------------
    title = lines[0].lstrip("# ").strip()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(60)
    p.paragraph_format.space_after = Pt(14)
    set_run_font(p.add_run(title), cn=HEAD_CN, size=19, bold=True)

    meta_lines = [l for l in lines[2:8]
                  if l.startswith("**稿件类型**") or l.startswith("**代码与结果**")
                  or l.startswith("**主要证据协议**")]
    for line in meta_lines:
        mp = doc.add_paragraph()
        mp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        mp.paragraph_format.space_after = Pt(4)
        r = mp.add_run(re.sub(r"\*\*(.+?)\*\*", r"\1", line))
        set_run_font(r, size=10)
        r.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---------------- contents page ----------------
    hp = doc.add_paragraph()
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hp.paragraph_format.space_after = Pt(12)
    set_run_font(hp.add_run("目录"), cn=HEAD_CN, size=15, bold=True)
    ph = doc.add_paragraph()
    set_run_font(ph.add_run("[[TOC]]"))
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---------------- body ----------------
    i = 0
    eq_no = 0
    while i < len(lines):
        line = lines[i].rstrip()

        if not line.strip() or line.strip() == "---":
            i += 1
            continue

        if i < 8 and (line.startswith("**稿件类型**") or
                      line.startswith("**代码与结果**") or
                      line.startswith("**主要证据协议**")):
            i += 1
            continue

        if re.match(r"^#\s", line):
            tp = doc.add_paragraph()
            tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            tp.paragraph_format.space_before = Pt(18)
            tp.paragraph_format.space_after = Pt(12)
            set_run_font(tp.add_run(re.sub(r"[*`]", "", line[1:].strip())),
                         cn=HEAD_CN, size=14, bold=True)
            i += 1
            continue

        m = re.match(r"^(##|###)\s+(.*)$", line)
        if m:
            text = re.sub(r"[*`]", "", m.group(2)).strip()
            doc.add_heading(text, level=1 if m.group(1) == "##" else 2)
            i += 1
            continue

        if line.strip() == "$$":
            i += 1
            while i < len(lines) and lines[i].strip() != "$$":
                i += 1
            i += 1
            if eq_no < len(eq_images):
                add_equation(doc, eq_images[eq_no], eq_no + 1)
            eq_no += 1
            continue

        if line.strip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            rows = parse_table_block(block)
            if rows:
                add_table(doc, rows)
            continue

        m = re.match(r"^!\[(.*?)\]\((.*?)\)", line)
        if m:
            fpath = ROOT / m.group(2).strip()
            if fpath.exists():
                fp = doc.add_paragraph()
                fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                fp.paragraph_format.space_before = Pt(8)
                fp.paragraph_format.space_after = Pt(2)
                fp.paragraph_format.keep_with_next = True
                fp.add_run().add_picture(str(fpath), width=Cm(14.2))
            i += 1
            continue

        m = re.match(r"^\*\*(图 \d+|表 \d+)", line)
        if m:
            text = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
            cp = doc.add_paragraph()
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.paragraph_format.space_before = Pt(2)
            cp.paragraph_format.space_after = Pt(10)
            set_run_font(cp.add_run(text), size=9)
            i += 1
            continue

        if line.startswith("**关键词**"):
            kp = doc.add_paragraph()
            kp.paragraph_format.space_before = Pt(6)
            kp.paragraph_format.space_after = Pt(10)
            set_run_font(kp.add_run(re.sub(r"\*\*(.+?)\*\*", r"\1", line)),
                         size=10)
            i += 1
            continue

        if line.strip().startswith("- "):
            bp = doc.add_paragraph(style="List Bullet")
            bp.paragraph_format.line_spacing = 1.5
            add_inline(bp, line.strip()[2:])
            i += 1
            continue

        if re.match(r"^[A-Z][A-Za-zÀ-ÿ\-]+,?\s+[A-Z]\.", line) and "doi.org" in line:
            rp = doc.add_paragraph()
            rp.paragraph_format.line_spacing = 1.3
            rp.paragraph_format.space_after = Pt(5)
            rp.paragraph_format.left_indent = Cm(0.8)
            rp.paragraph_format.first_line_indent = Cm(-0.8)
            rp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            set_run_font(rp.add_run(line.replace("*", "")), size=9)
            i += 1
            continue

        bp = doc.add_paragraph()
        bp.paragraph_format.first_line_indent = Cm(0.74)
        add_inline(bp, line)
        i += 1

    core = doc.core_properties
    core.title = title
    core.subject = "海表流反演；4DVarNet；NATL60 观测系统模拟试验"
    core.author = "4DVarNets-sea-current 研究项目"
    core.keywords = "海表流；4DVarNet；SST-SSH 协同；表层准地转；NATL60"
    doc.save(out)
    print("wrote", out, "| equations:", eq_no)


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        build(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        build()
