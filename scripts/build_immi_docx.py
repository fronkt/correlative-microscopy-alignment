"""Build a clean, publication-grade Springer IMMI .docx from paper/immi/manuscript.md.

Features:
  - US Letter, 1.0 in margins, Times New Roman 11 pt, 1.5 line spacing
  - Continuous line numbering & automatic centered page numbers in footer
  - Native Word tables (booktabs borders, shaded header, repeating header rows, cantSplit)
  - Full-width embedded figures linked to captions (keep_with_next)
  - Proper inline formatting (**bold**, *italic*, `code`, Unicode math symbols)
  - Optional PDF export via Microsoft Word COM automation for visual & Tribunal review
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MD = ROOT / "paper" / "immi" / "manuscript.md"
DEFAULT_FIG_DIR = ROOT / "paper" / "immi" / "figures"
DEFAULT_OUT = ROOT / "paper" / "immi" / "submission" / "Cai_IMMI_manuscript.docx"

FIG_FILES = {
    "1": "Fig1_shortcut_mechanism.png",
    "2": "Fig2_multivendor_remediation.png",
    "3": "Fig3_real_vendor_holdout.png",
    "4": "Fig4_detector_benchmark.png",
    "5": "Fig5_external_transfer.png",
    "S1": "FigS1_seed_and_ablation.png",
    "S2": "FigS2_ltt_and_tau.png",
}


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_booktabs(table) -> None:
    """Apply clean academic booktabs borders (top/bottom rule + header mid-rule)."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="222222"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="222222"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D8D8D8"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))


def set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    fld1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    instr = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> PAGE </w:instrText>')
    fld2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    fld3 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(fld3)


def add_continuous_line_numbers(section) -> None:
    sectPr = section._sectPr
    ln = parse_xml(f'<w:lnNumType {nsdecls("w")} w:countBy="1" w:restart="continuous"/>')
    sectPr.append(ln)


TOKEN_RE = re.compile(r"(\*\*(?:(?!\*\*).)+\*\*|\*[^*]+\*|`[^`]+`|~[^~]+~|\^[^^]+\^)")


MATH_FONT_RE = re.compile(r"([\u2016\u2211\u221A\u2264\u2265\u2260\u2248\u2208])")


def add_formatted_runs(
    p,
    text: str,
    base_size: float = 11.0,
    base_bold: bool = False,
    base_italic: bool = False,
    base_sub: bool = False,
    base_sup: bool = False,
) -> None:
    def _emit_plain(chunk: str) -> None:
        if not chunk:
            return
        # Prevent Word from breaking inside bracketed citation lists [7, 22, 23],
        # inside numeric ranges (280–1,940), or leaving an orphan em-dash after a slash (24.0–29.0 / —)
        chunk = re.sub(r"\[(\d+(?:[–,-]\s*\d+)*)\]", lambda m: "[" + m.group(1).replace(" ", "\u00a0") + "]", chunk)
        chunk = re.sub(r"(\d)\u2013(\d)", "\\1\u2060\u2013\u2060\\2", chunk)
        chunk = chunk.replace(" / \u2014", "\u00a0/\u00a0\u2014")
        # Route Unicode math symbols absent or fragile in Times New Roman (e.g. double-vertical norm ‖) to Cambria Math
        for seg in MATH_FONT_RE.split(chunk):
            if not seg:
                continue
            r = p.add_run(seg)
            r.font.name = "Cambria Math" if MATH_FONT_RE.fullmatch(seg) else "Times New Roman"
            r.font.size = Pt(base_size)
            r.bold = base_bold
            r.italic = base_italic
            if base_sub:
                r.font.subscript = True
            if base_sup:
                r.font.superscript = True

    pos = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            _emit_plain(text[pos : m.start()])
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            add_formatted_runs(p, tok[2:-2], base_size, True, base_italic, base_sub, base_sup)
        elif tok.startswith("*") and tok.endswith("*"):
            add_formatted_runs(p, tok[1:-1], base_size, base_bold, True, base_sub, base_sup)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(max(base_size - 1.5, 8.0))
            r.bold = base_bold
        elif tok.startswith("~") and tok.endswith("~"):
            add_formatted_runs(p, tok[1:-1], base_size, base_bold, base_italic, True, base_sup)
        elif tok.startswith("^") and tok.endswith("^"):
            inner = tok[1:-1]
            is_fn = bool(re.fullmatch(r"[a-z](?:,[a-z])*", inner))
            if is_fn and m.start() > 0 and text[m.start() - 1] not in (" ", "\t", "\u2009", "\u00a0"):
                _emit_plain("\u2009")
            add_formatted_runs(p, inner, base_size, base_bold, base_italic, base_sub, True)
            if is_fn and m.end() < len(text) and text[m.end()] not in (" ", "\t", ".", ",", ";", ":", ")", "]", "\u2009", "\u00a0"):
                _emit_plain("\u2009")
        pos = m.end()
    if pos < len(text):
        _emit_plain(text[pos:])


def parse_md_table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    def _split(row_s: str) -> list[str]:
        s = row_s.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        # Respect escaped pipes \|
        parts = re.split(r"(?<!\\)\|", s)
        return [c.replace(r"\|", "|").strip() for c in parts]

    headers = _split(lines[0])
    rows = []
    for ln in lines[2:]:
        if ln.strip():
            rows.append(_split(ln))
    return headers, rows


def suppress_line_numbers(paragraph) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pPr.append(parse_xml(f'<w:suppressLineNumbers {nsdecls("w")}/>'))


def _strip_md(text: str) -> str:
    return re.sub(r"[*`~^]", "", text or "").strip()


def add_md_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    ncols = len(headers)
    tbl = doc.add_table(rows=1 + len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_booktabs(tbl)
    fsz = 7.4 if ncols >= 10 else (7.8 if ncols >= 8 else (8.1 if ncols >= 6 else 8.5))
    pad_lr = 40 if ncols >= 10 else (52 if ncols >= 8 else (65 if ncols >= 6 else 80))
    keep_whole = len(rows) <= 18

    # Compute content-aware column widths totaling 6.50 in so ranges & matcher names don't break awkwardly
    col_weights = []
    col_is_num = []
    col_min_dxa = []
    for j in range(ncols):
        hdr_clean = _strip_md(headers[j])
        hdr_words = [w for w in re.split(r"\s+", hdr_clean) if w]
        hdr_max_word = max((len(w) for w in hdr_words), default=5)
        lens = [len(hdr_clean) * 0.68]
        max_tok = float(hdr_max_word)
        max_unbroken = float(hdr_max_word)
        num_like = 0
        non_empty = 0
        for rvals in rows:
            # Skip full-width merged subheader rows when sizing columns
            if len(rvals) > 1 and rvals[0].strip() and all(not c.strip() for c in rvals[1:]):
                continue
            val = _strip_md(rvals[j] if j < len(rvals) else "")
            if val:
                non_empty += 1
                if re.match(r"^[+\-−]?\d[\d.,/%±\[\]\s()–—−+×a-zA-Z]*$", val) and sum(ch.isdigit() for ch in val) >= max(1, len(val) // 3):
                    num_like += 1
                toks = [len(w) for w in re.split(r"[\s/]+", val) if w]
                if toks:
                    max_tok = max(max_tok, float(max(toks)))
                utoks = [len(w) for w in re.split(r"\s+", val) if w]
                if utoks:
                    # Cap unbroken-token floor at 13 chars so hyphenated long words don't starve neighbors
                    max_unbroken = max(max_unbroken, min(13.0, float(max(utoks))))
            lens.append(len(val))
        p90 = float(sorted(lens)[min(len(lens) - 1, int(0.90 * len(lens)))])
        w_est = max(6.8, min(36.0, max(p90 * 0.92, max_tok + 1.4)))
        if j == 0:
            w_est = max(w_est, 15.0 if ncols >= 8 else 13.5)
        col_weights.append(w_est)
        col_is_num.append(j > 0 and non_empty > 0 and (num_like / non_empty) >= 0.70)
        # Ensure every short header/numeric/matcher token fits without mid-word breaks
        col_min_dxa.append(int(round(max_unbroken * fsz * 11.2 + 2 * pad_lr + 60)))
    tot_w = sum(col_weights)
    col_dxa = [int(round(9360 * (w / tot_w))) for w in col_weights]
    # Enforce minimum unbroken-token widths if feasible within 9360 dxa
    if sum(col_min_dxa) <= 9100:
        deficit = 0
        for j in range(ncols):
            if col_dxa[j] < col_min_dxa[j]:
                deficit += col_min_dxa[j] - col_dxa[j]
                col_dxa[j] = col_min_dxa[j]
        if deficit > 0:
            surplus = [max(0, col_dxa[j] - col_min_dxa[j]) for j in range(ncols)]
            tot_surp = sum(surplus)
            if tot_surp > 0:
                for j in range(ncols):
                    if surplus[j] > 0:
                        col_dxa[j] -= int(round(deficit * (surplus[j] / tot_surp)))
    # Ensure exact sum = 9360 dxa (6.50 in)
    col_dxa[-1] += 9360 - sum(col_dxa)

    # Set explicit tblW, tblLayout=fixed, AND <w:tblGrid> so Word honors exact column widths in PDF export
    tblPr = tbl._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        for old in tblPr.findall(qn(tag)):
            tblPr.remove(old)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="9360" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tblGrid = tbl._tbl.tblGrid
    if tblGrid is not None:
        for old in list(tblGrid):
            tblGrid.remove(old)
        for dxa in col_dxa:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(dxa))
            tblGrid.append(gc)

    def _set_col_w(cell, dxa: int) -> None:
        tcPr = cell._tc.get_or_add_tcPr()
        for old in tcPr.findall(qn("w:tcW")):
            tcPr.remove(old)
        tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{dxa}" w:type="dxa"/>'))

    # Header row
    hdr_row = tbl.rows[0]
    set_row_header(hdr_row)
    for j, htxt in enumerate(headers):
        cell = hdr_row.cells[j]
        _set_col_w(cell, col_dxa[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "EDF2F7")
        set_cell_margins(cell, top=55, bottom=55, left=pad_lr, right=pad_lr)
        p = cell.paragraphs[0]
        suppress_line_numbers(p)
        if col_is_num[j]:
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.06
        if keep_whole:
            p.paragraph_format.keep_with_next = True
        add_formatted_runs(p, htxt, base_size=fsz, base_bold=True)

    # Body rows (auto-merge full-width Panel A/B subheader rows!)
    for i, rvals in enumerate(rows):
        row = tbl.rows[i + 1]
        set_row_cant_split(row)
        is_last = i == len(rows) - 1
        is_span_hdr = (
            ncols > 1
            and len(rvals) >= 1
            and rvals[0].strip() != ""
            and all((rvals[k].strip() == "" if k < len(rvals) else True) for k in range(1, ncols))
        )
        if is_span_hdr:
            merged = row.cells[0]
            for k in range(1, ncols):
                merged = merged.merge(row.cells[k])
            _set_col_w(merged, 9360)
            merged.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(merged, "E2E8F0")
            set_cell_margins(merged, top=48, bottom=48, left=pad_lr + 20, right=pad_lr + 20)
            p = merged.paragraphs[0]
            suppress_line_numbers(p)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            if not is_last:
                p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, rvals[0], base_size=fsz + 0.2, base_bold=True)
            continue

        bg = "FAFAFA" if i % 2 == 1 else "FFFFFF"
        for j in range(ncols):
            val = rvals[j] if j < len(rvals) else ""
            cell = row.cells[j]
            _set_col_w(cell, col_dxa[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if bg != "FFFFFF":
                set_cell_shading(cell, bg)
            set_cell_margins(cell, top=38, bottom=38, left=pad_lr, right=pad_lr)
            p = cell.paragraphs[0]
            suppress_line_numbers(p)
            if col_is_num[j]:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.06
            if keep_whole and not is_last:
                p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, val, base_size=fsz)

    spacer = doc.add_paragraph()
    suppress_line_numbers(spacer)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def build_docx(md_path: Path, fig_dir: Path, out_docx: Path, line_numbers: bool = True) -> None:
    raw = md_path.read_text(encoding="utf-8")
    # Strip optional YAML frontmatter
    if raw.startswith("---"):
        end_fm = raw.find("\n---", 3)
        if end_fm != -1:
            raw = raw[end_fm + 4 :].lstrip()

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    add_page_number_footer(sec)
    if line_numbers:
        add_continuous_line_numbers(sec)

    # Configure base Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.45
    normal.paragraph_format.space_after = Pt(6)

    for lvl, sz, col in ((1, 13.0, RGBColor(0x12, 0x28, 0x4C)), (2, 11.5, RGBColor(0x1B, 0x36, 0x5D)), (3, 11.0, RGBColor(0x2B, 0x45, 0x6B))):
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = "Times New Roman"
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = col
        st.paragraph_format.space_before = Pt(12 if lvl == 1 else 9)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.keep_with_next = True

    lines = raw.splitlines()
    i = 0
    in_refs = False
    in_figs_section = False
    embedded_figs: set[str] = set()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()

        if not s or s == "---":
            i += 1
            continue

        # Title (# ...)
        if s.startswith("# ") and not s.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.line_spacing = 1.2
            add_formatted_runs(p, s[2:].strip(), base_size=15.0, base_bold=True)
            i += 1
            continue

        # Headings
        if s.startswith("## "):
            title = s[3:].strip()
            in_refs = title.lower() == "references"
            in_figs_section = title.lower() in ("figures", "figure legends", "figure captions")
            if in_figs_section or in_refs:
                doc.add_page_break()
            p = doc.add_heading(level=1)
            add_formatted_runs(p, title, base_size=13.0, base_bold=True)
            i += 1
            continue

        if s.startswith("### "):
            p = doc.add_heading(level=2)
            add_formatted_runs(p, s[4:].strip(), base_size=11.5, base_bold=True)
            i += 1
            continue

        if s.startswith("#### "):
            p = doc.add_heading(level=3)
            add_formatted_runs(p, s[5:].strip(), base_size=11.0, base_bold=True, base_italic=True)
            i += 1
            continue

        # Markdown table block
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-\|]+\|$", lines[i + 1].strip()):
            tlines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tlines.append(lines[i])
                i += 1
            headers, rows = parse_md_table(tlines)
            add_md_table(doc, headers, rows)
            continue

        # Embedded figure caption marker (**Figure N.** or **Figure SN.** ...)
        fig_m = re.match(r"^\*\*Figure\s+(S?\d+)\.\*\*", s)
        if fig_m:
            fkey = fig_m.group(1)
            if in_figs_section and len(embedded_figs) > 0:
                doc.add_page_break()
            if fkey in FIG_FILES and fkey not in embedded_figs:
                img_p = fig_dir / FIG_FILES[fkey]
                if img_p.is_file():
                    p_img = doc.add_paragraph()
                    suppress_line_numbers(p_img)
                    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_img.paragraph_format.space_before = Pt(6)
                    p_img.paragraph_format.space_after = Pt(4)
                    p_img.paragraph_format.keep_with_next = True
                    p_img.add_run().add_picture(str(img_p), width=Inches(6.48))
                    embedded_figs.add(fkey)
            p_cap = doc.add_paragraph()
            p_cap.paragraph_format.space_before = Pt(2)
            p_cap.paragraph_format.space_after = Pt(10)
            p_cap.paragraph_format.line_spacing = 1.18
            add_formatted_runs(p_cap, s, base_size=9.5)
            i += 1
            continue

        # Table caption (**Table N.** or **Table SNa.** ...) -> keep_with_next
        if re.match(r"^\*\*Table\s+S?\d+[a-z]?\.\*\*", s):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.2
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, s, base_size=9.5)
            i += 1
            continue

        # Bullet list
        if s.startswith("- ") or s.startswith("* "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.line_spacing = 1.35
            p.paragraph_format.space_after = Pt(3)
            add_formatted_runs(p, s[2:].strip(), base_size=10.5)
            i += 1
            continue

        # Numbered references or numbered list
        num_m = re.match(r"^(\d+)\.\s+(.+)$", s)
        if num_m:
            p = doc.add_paragraph()
            if in_refs:
                p.paragraph_format.left_indent = Inches(0.32)
                p.paragraph_format.first_line_indent = Inches(-0.32)
                p.paragraph_format.line_spacing = 1.15
                p.paragraph_format.space_after = Pt(3)
                add_formatted_runs(p, f"{num_m.group(1)}. {num_m.group(2)}", base_size=9.5)
            else:
                p.paragraph_format.left_indent = Inches(0.28)
                p.paragraph_format.first_line_indent = Inches(-0.28)
                p.paragraph_format.line_spacing = 1.35
                p.paragraph_format.space_after = Pt(3)
                add_formatted_runs(p, f"{num_m.group(1)}. {num_m.group(2)}", base_size=10.5)
            i += 1
            continue

        # Numbered display equation: `$$ <expr> $$ (1)`
        eq_m = re.match(r"^\$\$\s*(.+?)\s*\$\$(?:\s*\((\d+)\))?$", s)
        if eq_m:
            expr, eq_no = eq_m.group(1), eq_m.group(2)
            tbl = doc.add_table(rows=1, cols=2)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = False
            set_row_cant_split(tbl.rows[0])
            tblPr = tbl._tbl.tblPr
            tblPr.append(
                parse_xml(
                    f'<w:tblBorders {nsdecls("w")}>'
                    '<w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
                    '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
                    "</w:tblBorders>"
                )
            )
            tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="9360" w:type="dxa"/>'))
            tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
            for c_idx, dxa in ((0, 8460), (1, 900)):
                cell = tbl.rows[0].cells[c_idx]
                tcPr = cell._tc.get_or_add_tcPr()
                tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{dxa}" w:type="dxa"/>'))
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_margins(cell, top=40, bottom=40, left=40, right=40)
            p_eq = tbl.rows[0].cells[0].paragraphs[0]
            suppress_line_numbers(p_eq)
            p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_eq.paragraph_format.space_before = Pt(2)
            p_eq.paragraph_format.space_after = Pt(2)
            p_eq.paragraph_format.line_spacing = 1.15
            add_formatted_runs(p_eq, expr, base_size=10.5)
            p_no = tbl.rows[0].cells[1].paragraphs[0]
            suppress_line_numbers(p_no)
            p_no.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p_no.paragraph_format.space_before = Pt(2)
            p_no.paragraph_format.space_after = Pt(2)
            if eq_no:
                add_formatted_runs(p_no, f"({eq_no})", base_size=10.5)
            sp = doc.add_paragraph()
            suppress_line_numbers(sp)
            sp.paragraph_format.space_before = Pt(0)
            sp.paragraph_format.space_after = Pt(3)
            i += 1
            continue

        # Blockquote (Formal Springer-style bordered Box kept together on one page)
        if s.startswith("> "):
            qlines = []
            while i < len(lines) and lines[i].strip().startswith("> "):
                qlines.append(lines[i].strip()[2:])
                i += 1
            tbl = doc.add_table(rows=1, cols=1)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            set_row_cant_split(tbl.rows[0])
            cell = tbl.rows[0].cells[0]
            set_cell_margins(cell, top=100, bottom=100, left=140, right=140)
            tcPr = cell._tc.get_or_add_tcPr()
            tcPr.append(
                parse_xml(
                    f'<w:tcBorders {nsdecls("w")}>'
                    '<w:left w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
                    '<w:top w:val="single" w:sz="10" w:space="0" w:color="222222"/>'
                    '<w:right w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
                    '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="222222"/>'
                    "</w:tcBorders>"
                )
            )
            for idx_q, ql in enumerate(qlines):
                qp = cell.paragraphs[0] if idx_q == 0 else cell.add_paragraph()
                qp.paragraph_format.space_before = Pt(0)
                qp.paragraph_format.space_after = Pt(3)
                qp.paragraph_format.line_spacing = 1.22
                add_formatted_runs(qp, ql, base_size=9.8)
            sp = doc.add_paragraph()
            suppress_line_numbers(sp)
            sp.paragraph_format.space_after = Pt(4)
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        add_formatted_runs(p, s, base_size=11.0)
        i += 1

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    print(f"Wrote DOCX: {out_docx} ({out_docx.stat().st_size:,} bytes; embedded figs: {sorted(embedded_figs)})")


def export_pdf_word(docx_path: Path, pdf_path: Path) -> bool:
    ps = (
        "$word = New-Object -ComObject Word.Application; "
        "$word.Visible = $false; "
        "$word.DisplayAlerts = 0; "
        f"$doc = $word.Documents.Open('{str(docx_path)}', $false, $true); "
        f"$doc.SaveAs([ref]'{str(pdf_path)}', [ref]17); "
        "$doc.Close($false); "
        "$word.Quit();"
    )
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[WARN] Word PDF export failed: {res.stderr.strip()}")
        return False
    print(f"Wrote PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", type=Path, default=DEFAULT_MD)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--pdf", type=Path, default=None, help="Optional PDF output path via Word COM")
    ap.add_argument("--no-line-numbers", action="store_true")
    args = ap.parse_args()

    build_docx(args.md, args.fig_dir, args.out, line_numbers=not args.no_line_numbers)
    if args.pdf is not None:
        export_pdf_word(args.out.resolve(), args.pdf.resolve())


if __name__ == "__main__":
    main()
