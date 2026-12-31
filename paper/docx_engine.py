# -*- coding: utf-8 -*-
"""Publication-Grade Academic Word (.docx) Typesetting Engine for NeumannNet-WSP Manuscript.

Produces a clean, submission-ready academic Word document with:
  - Standard academic typography (Times New Roman / Cambria body 10.5pt, clean section hierarchy, subtle navy/slate headings)
  - Full title block, author/affiliation placeholder, structured Abstract & Keywords box
  - Native Word academic "three-line" (booktabs-style) tables with bold headers, subtle alternating shading,
    exact top/mid/bottom rules, no vertical gridlines, and numbered captions
  - Centered high-resolution 300-DPI embedded figures with numbered captions
  - Clean shaded equation / mathematical proposition callout blocks
  - Numbered/author-year verified reference list read directly from `paper/verified_references.json`
  - Running header & page-numbered footer (Page X of Y)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import docx
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

NAVY = RGBColor(0x16, 0x32, 0x4F)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x52, 0x60, 0x6D)
BODY_DARK = RGBColor(0x1A, 0x1A, 0x1A)


def _set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top: int = 70, bottom: int = 70, left: int = 100, right: int = 100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_cell_borders(cell, top=None, bottom=None, left=None, right=None) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        if spec is None:
            el.set(qn("w:val"), "nil")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tcBorders.append(el)
    tcPr.append(tcBorders)


def _add_field(run, field_text: str) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> %s </w:instrText>' % (nsdecls("w"), field_text))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _set_para_bottom_border(paragraph, color: str = "16324F", sz: int = 8) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color}"/></w:pBdr>'
    )
    pPr.append(pBdr)


def _set_para_box(paragraph, fill_hex: str = "F4F7FA", border_hex: str = "CBD5E1") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))
    pPr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'<w:left w:val="single" w:sz="18" w:space="8" w:color="16324F"/>'
            f'<w:top w:val="single" w:sz="4" w:space="4" w:color="{border_hex}"/>'
            f'<w:bottom w:val="single" w:sz="4" w:space="4" w:color="{border_hex}"/>'
            f'<w:right w:val="single" w:sz="4" w:space="6" w:color="{border_hex}"/>'
            f"</w:pBdr>"
        )
    )


class AcademicDocxBuilder:
    """Clean academic manuscript builder supporting rich inline formatting, booktabs tables, figures & references."""

    def __init__(self, running_header: str = "NeumannNet: Programmable-by-Design Dual-Rail Neural Von Neumann Architecture") -> None:
        self.doc = Document()
        self._configure_page_and_styles(running_header)

    def _configure_page_and_styles(self, running_header: str) -> None:
        for sec in self.doc.sections:
            sec.page_width = Inches(8.5)
            sec.page_height = Inches(11.0)
            sec.top_margin = Inches(0.85)
            sec.bottom_margin = Inches(0.85)
            sec.left_margin = Inches(0.85)
            sec.right_margin = Inches(0.85)
            sec.different_first_page_header_footer = True

            # Running header on pages >= 2
            hdr = sec.header
            hp = hdr.paragraphs[0]
            hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            hr = hp.add_run(running_header)
            hr.font.name = "Times New Roman"
            hr.font.size = Pt(8.5)
            hr.font.italic = True
            hr.font.color.rgb = MUTED

            # Page number footer on pages >= 2
            ftr = sec.footer
            fp = ftr.paragraphs[0]
            fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r1 = fp.add_run("Page ")
            r1.font.name = "Times New Roman"; r1.font.size = Pt(9); r1.font.color.rgb = MUTED
            r2 = fp.add_run()
            r2.font.name = "Times New Roman"; r2.font.size = Pt(9); r2.font.color.rgb = MUTED
            _add_field(r2, "PAGE")
            r3 = fp.add_run(" of ")
            r3.font.name = "Times New Roman"; r3.font.size = Pt(9); r3.font.color.rgb = MUTED
            r4 = fp.add_run()
            r4.font.name = "Times New Roman"; r4.font.size = Pt(9); r4.font.color.rgb = MUTED
            _add_field(r4, "NUMPAGES")

        normal = self.doc.styles["Normal"]
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(10.5)
        normal.font.color.rgb = BODY_DARK
        normal.paragraph_format.line_spacing = 1.15
        normal.paragraph_format.space_after = Pt(5)

    def add_title_block(self, title: str, subtitle: str, authors: str, affiliation: str, code_url: str) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(17)
        r.font.bold = True
        r.font.color.rgb = NAVY

        if subtitle:
            ps = self.doc.add_paragraph()
            ps.alignment = WD_ALIGN_PARAGRAPH.CENTER
            ps.paragraph_format.space_after = Pt(6)
            rs = ps.add_run(subtitle)
            rs.font.name = "Times New Roman"
            rs.font.size = Pt(11.5)
            rs.font.italic = True
            rs.font.color.rgb = SLATE

        pa = self.doc.add_paragraph()
        pa.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pa.paragraph_format.space_after = Pt(2)
        ra = pa.add_run(authors)
        ra.font.name = "Times New Roman"
        ra.font.size = Pt(11)
        ra.font.bold = True
        ra.font.color.rgb = BODY_DARK

        paf = self.doc.add_paragraph()
        paf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paf.paragraph_format.space_after = Pt(2)
        raf = paf.add_run(affiliation)
        raf.font.name = "Times New Roman"
        raf.font.size = Pt(9.5)
        raf.font.color.rgb = MUTED

        pu = self.doc.add_paragraph()
        pu.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pu.paragraph_format.space_after = Pt(10)
        ru = pu.add_run(f"Code, Sealed Manifests & 15-Check Verifier: {code_url}")
        ru.font.name = "Consolas"
        ru.font.size = Pt(8.5)
        ru.font.color.rgb = NAVY
        _set_para_bottom_border(pu, color="16324F", sz=10)

    def add_abstract(self, abstract_text: str, keywords: Sequence[str]) -> None:
        h = self.doc.add_paragraph()
        h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        h.paragraph_format.space_before = Pt(4)
        h.paragraph_format.space_after = Pt(3)
        rh = h.add_run("Abstract")
        rh.font.name = "Times New Roman"
        rh.font.size = Pt(11.5)
        rh.font.bold = True
        rh.font.color.rgb = NAVY

        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.28)
        p.paragraph_format.right_indent = Inches(0.28)
        p.paragraph_format.line_spacing = 1.12
        p.paragraph_format.space_after = Pt(5)
        self._append_rich_runs(p, abstract_text, font_size=9.8)

        pk = self.doc.add_paragraph()
        pk.paragraph_format.left_indent = Inches(0.28)
        pk.paragraph_format.right_indent = Inches(0.28)
        pk.paragraph_format.space_after = Pt(10)
        rk1 = pk.add_run("Keywords: ")
        rk1.font.name = "Times New Roman"; rk1.font.size = Pt(9.5); rk1.font.bold = True; rk1.font.color.rgb = NAVY
        rk2 = pk.add_run(" · ".join(keywords))
        rk2.font.name = "Times New Roman"; rk2.font.size = Pt(9.5); rk2.font.italic = True; rk2.font.color.rgb = SLATE

    def add_h1(self, title: str) -> None:
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = NAVY
        _set_para_bottom_border(p, color="CBD5E1", sz=6)

    def add_h2(self, title: str) -> None:
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11.2)
        r.font.bold = True
        r.font.color.rgb = SLATE

    def add_h3(self, title: str) -> None:
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.5)
        r.font.bold = True
        r.font.italic = True
        r.font.color.rgb = SLATE

    def _append_rich_runs(self, p, text: str, font_size: float = 10.5, base_color=BODY_DARK) -> None:
        """Supports lightweight `**bold**` and `` `code` `` inline markup."""
        import re
        tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
        for tok in tokens:
            if not tok:
                continue
            if tok.startswith("**") and tok.endswith("**"):
                r = p.add_run(tok[2:-2])
                r.font.name = "Times New Roman"
                r.font.size = Pt(font_size)
                r.font.bold = True
                r.font.color.rgb = base_color
            elif tok.startswith("`") and tok.endswith("`"):
                r = p.add_run(tok[1:-1])
                r.font.name = "Consolas"
                r.font.size = Pt(max(8.0, font_size - 1.0))
                r.font.color.rgb = NAVY
            else:
                r = p.add_run(tok)
                r.font.name = "Times New Roman"
                r.font.size = Pt(font_size)
                r.font.color.rgb = base_color

    def add_body(self, text: str, space_after: float = 5.0) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(space_after)
        self._append_rich_runs(p, text, font_size=10.5)

    def add_bullet(self, text: str) -> None:
        p = self.doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(3)
        self._append_rich_runs(p, text, font_size=10.2)

    def add_equation_box(self, eq_text: str, eq_num: Optional[str] = None, label: Optional[str] = None) -> None:
        p = self.doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.right_indent = Inches(0.25)
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.15
        _set_para_box(p, fill_hex="F6F8FB", border_hex="CBD5E1")
        if label:
            rl = p.add_run(label + "\n")
            rl.font.name = "Times New Roman"; rl.font.size = Pt(9.5); rl.font.bold = True; rl.font.color.rgb = NAVY
        r = p.add_run(eq_text)
        r.font.name = "Cambria Math"
        r.font.size = Pt(10.0)
        r.font.color.rgb = BODY_DARK
        if eq_num:
            rn = p.add_run(f"    ({eq_num})")
            rn.font.name = "Times New Roman"; rn.font.size = Pt(9.5); rn.font.bold = True; rn.font.color.rgb = MUTED

    def add_figure(self, img_path: Path, caption: str, width_inches: float = 6.5) -> None:
        assert img_path.is_file(), f"Missing figure image: {img_path}"
        p_img = self.doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(3)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

        p_cap = self.doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_cap.paragraph_format.left_indent = Inches(0.15)
        p_cap.paragraph_format.right_indent = Inches(0.15)
        p_cap.paragraph_format.space_after = Pt(8)
        self._append_rich_runs(p_cap, caption, font_size=9.2, base_color=SLATE)

    def add_booktabs_table(
        self,
        caption: str,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        col_widths: Optional[Sequence[float]] = None,
        font_size: float = 8.4,
        highlight_last_row: bool = False,
    ) -> None:
        p_cap = self.doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_cap.paragraph_format.space_before = Pt(6)
        p_cap.paragraph_format.space_after = Pt(3)
        p_cap.paragraph_format.keep_with_next = True
        self._append_rich_runs(p_cap, caption, font_size=9.3, base_color=NAVY)

        n_cols = len(headers)
        table = self.doc.add_table(rows=1 + len(rows), cols=n_cols)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = col_widths is None

        # Header row
        hdr_cells = table.rows[0].cells
        for ci, htxt in enumerate(headers):
            c = hdr_cells[ci]
            if col_widths is not None:
                c.width = Inches(col_widths[ci])
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(c, "EDF2F7")
            _set_cell_margins(c, top=70, bottom=70, left=75, right=75)
            _set_cell_borders(c, top=("single", 12, "16324F"), bottom=("single", 8, "16324F"))
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            r = p.add_run(htxt)
            r.font.name = "Times New Roman"; r.font.size = Pt(font_size); r.font.bold = True; r.font.color.rgb = NAVY

        # Body rows
        for ri, row in enumerate(rows):
            rcells = table.rows[ri + 1].cells
            is_last = ri == len(rows) - 1
            bg = "EBF4FF" if (highlight_last_row and is_last) else ("F9FBFD" if ri % 2 == 1 else "FFFFFF")
            for ci, val in enumerate(row):
                c = rcells[ci]
                if col_widths is not None:
                    c.width = Inches(col_widths[ci])
                c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                _set_cell_shading(c, bg)
                _set_cell_margins(c, top=55, bottom=55, left=75, right=75)
                bot = ("single", 12, "16324F") if is_last else ("single", 2, "E2E8F0")
                _set_cell_borders(c, bottom=bot)
                p = c.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.05
                self._append_rich_runs(p, str(val), font_size=font_size, base_color=BODY_DARK)

        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)

    def add_references(self, refs: Sequence[Dict[str, str]]) -> None:
        self.add_h1("References")
        for idx, ref in enumerate(refs, 1):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.28)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.08
            r_num = p.add_run(f"[{idx}] ")
            r_num.font.name = "Times New Roman"; r_num.font.size = Pt(9.0); r_num.font.bold = True; r_num.font.color.rgb = NAVY
            r_au = p.add_run(f"{ref['authors']} ({ref['year']}). ")
            r_au.font.name = "Times New Roman"; r_au.font.size = Pt(9.0); r_au.font.color.rgb = BODY_DARK
            r_ti = p.add_run(f"{ref['title']}. ")
            r_ti.font.name = "Times New Roman"; r_ti.font.size = Pt(9.0); r_ti.font.italic = True; r_ti.font.color.rgb = BODY_DARK
            r_vn = p.add_run(f"{ref['venue']} ({ref['id']}).")
            r_vn.font.name = "Times New Roman"; r_vn.font.size = Pt(9.0); r_vn.font.color.rgb = SLATE

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(out_path))
