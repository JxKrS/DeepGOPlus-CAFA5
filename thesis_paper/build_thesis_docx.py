#!/usr/bin/env python3
r"""
UIT Capstone Thesis Word Builder (Pandoc + python-docx)
=======================================================
Builds a submission-ready Word (.docx) thesis from Markdown chapter files while
preserving 100% of the University of Information Technology (UIT) template's
formatting and applying all layout fixes from the thesis audits:

  * Fixes inherited UIT template typos on Cover Page 2 & Assessment Committee
  * Automatically splices # ACKNOWLEDGMENTS from Markdown into ACKNOWLEDGMENTS (p. i)
  * Inserts a compact single-page alphabetical LIST OF ABBREVIATIONS (51 entries)
  * Enforces uniform Times New Roman across styles, theme fonts, heading auto-numbers
    (numbering.xml), body runs, and ONLY already-existing headers/footers (preserving
    Consolas code & Cambria Math without ever creating blank header parts)
  * Ensures a clean single space suffix on Heading 1 numbering ('Chapter 1 Introduction')
  * Uses native <w:pageBreakBefore/> on Chapters 2-6, REFERENCES, and APPENDICES
    (no standalone manual page-break paragraphs that cause accidental blank pages)
  * Enforces keep_with_next / keep_together on all headings and widow_control on
    body paragraphs so headings never orphan at page bottoms
  * Moves section breaks directly onto the final content paragraph and strips stray
    empty collapsible headings (including inside SDT/field containers) so zero blank
    pages or blank Navigation Pane entries occur
  * Formats Figure/Table captions at 11.5 pt (1.15 spacing) with bold prefix ONLY
    and native Word SEQ caption fields so LIST OF FIGURES & LIST OF TABLES work
  * Adds outlineLvl=1 (without numPr) to Appendix A / B so they appear cleanly in
    the Table of Contents under APPENDICES with zero 6.2.1 auto-numbering
  * Applies explicit column-width ratios to wide CAFA5, Tier-3 control, and Appendix
    tables and clamps every embedded figure strictly within UIT usable page width

Prerequisites:
  1. Pandoc on PATH (https://pandoc.org/installing.html)
  2. Python packages:
       pip install python-docx lxml matplotlib numpy
"""

import argparse
import copy
import json
import re
import os
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from lxml import etree
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import nsdecls, qn
    from docx.shared import Pt
    HAS_DOCX_DEPS = True
    _DOCX_IMPORT_ERR: Optional[Exception] = None
except ImportError as exc:
    HAS_DOCX_DEPS = False
    _DOCX_IMPORT_ERR = exc
    Document = Any  # type: ignore[misc,assignment]


def require_docx_dependencies() -> None:
    if not HAS_DOCX_DEPS:
        sys.stderr.write(
            "ERROR: python-docx and lxml are required to build or inspect .docx files.\n"
            "Install them in your build environment with:\n"
            "    pip install python-docx lxml\n"
            f"(Import details: {_DOCX_IMPORT_ERR})\n"
        )
        sys.exit(1)


def detect_native_pandoc(requested: str = "pandoc") -> str:
    """Locate a native Linux/WSL2/conda `pandoc` executable (rejecting Windows `/mnt/*/*.exe` binaries)."""
    req_path = Path(requested)
    candidates: List[str] = []
    if req_path.is_file() and os.access(str(req_path), os.X_OK):
        candidates.append(str(req_path.resolve()))
    else:
        for d in os.environ.get("PATH", "").split(os.pathsep):
            if not d:
                continue
            cand = Path(d) / requested
            if cand.is_file() and os.access(str(cand), os.X_OK):
                candidates.append(str(cand))
        conda_prefix = os.environ.get("CONDA_PREFIX")
        if conda_prefix:
            c_bin = Path(conda_prefix) / "bin" / "pandoc"
            if c_bin.is_file() and os.access(str(c_bin), os.X_OK):
                candidates.append(str(c_bin))

    win_exes: List[str] = []
    for c in candidates:
        if c.lower().endswith(".exe") or c.startswith("/mnt/"):
            win_exes.append(c)
        else:
            return c

    if win_exes:
        raise RuntimeError(
            f"Native Linux/WSL2 'pandoc' not found; only Windows executable(s) {win_exes} were found on PATH, "
            "which cannot resolve WSL2 POSIX temporary paths (/tmp/*). Install native WSL2/conda pandoc."
        )
    raise RuntimeError(
        f"Pandoc executable '{requested}' not found in native WSL2/Linux PATH or CONDA_PREFIX.\n"
        "Install native Linux Pandoc (https://pandoc.org/installing.html) before building .docx."
    )


ABBREVIATIONS: List[Tuple[str, str]] = [
    ("AFP", "Automated Function Prediction"),
    ("AUPR", "Area Under the Precision-Recall Curve"),
    ("AUROC", "Area Under the Receiver Operating Characteristic Curve"),
    ("BCE", "Binary Cross-Entropy"),
    ("BLAST", "Basic Local Alignment Search Tool"),
    ("BP", "Biological Process (Gene Ontology subontology)"),
    ("CAFA", "Critical Assessment of Functional Annotation"),
    ("CC", "Cellular Component (Gene Ontology subontology)"),
    ("CI", "Confidence Interval"),
    ("CNN", "Convolutional Neural Network"),
    ("CPU", "Central Processing Unit"),
    ("DAG", "Directed Acyclic Graph"),
    ("DIAMOND", "Double Index Alignment of Next-generation Sequencing Data"),
    ("EL++", "Description Logic EL++"),
    ("FASTA", "FAST-All Sequence Alignment Tool and File Format"),
    ("FP16", "16-Bit Half-Precision Floating Point"),
    ("GCN", "Graph Convolutional Network"),
    ("GNN", "Graph Neural Network"),
    ("GO", "Gene Ontology"),
    ("GO-CAM", "Gene Ontology Causal Activity Modeling"),
    ("GPU", "Graphics Processing Unit"),
    ("GRN", "Gene Regulatory Network"),
    ("IC", "Information Content; also Inferred by Curator (GO evidence code)"),
    ("KG", "Knowledge Graph"),
    ("KNN", "k-Nearest Neighbors"),
    ("LSTM", "Long Short-Term Memory"),
    ("LTR", "Learning to Rank"),
    ("MF", "Molecular Function (Gene Ontology subontology)"),
    ("MLM", "Masked Language Modeling"),
    ("MLP", "Multilayer Perceptron"),
    ("MSA", "Multiple Sequence Alignment"),
    ("NLP", "Natural Language Processing"),
    ("OBO", "Open Biological and Biomedical Ontology (file format)"),
    ("PCA", "Principal Component Analysis"),
    ("PDB", "Protein Data Bank"),
    ("PFP", "Protein Function Prediction"),
    ("PLM", "Protein Language Model"),
    ("PPI", "Protein-Protein Interaction"),
    ("PPMI", "Positive Pointwise Mutual Information"),
    ("PSI-BLAST", "Position-Specific Iterated BLAST"),
    ("PSSM", "Position-Specific Scoring Matrix"),
    ("RAM", "Random Access Memory"),
    ("RNN", "Recurrent Neural Network"),
    ("RO", "Relation Ontology"),
    ("SemLap50", "Semantic Graph Laplacian Output Head (λ_lap = 50, K = 16, γ = 0.85)"),
    ("SVD", "Singular Value Decomposition"),
    ("SVM", "Support Vector Machine"),
    ("TOI", "Terms of Interest (CAFA5 evaluation filter)"),
    ("UniProtKB", "Universal Protein Resource Knowledgebase"),
    ("VRAM", "Video Random Access Memory"),
    ("WSL2", "Windows Subsystem for Linux 2"),
]

# Monospace, math, and symbol fonts that must never be overwritten by uniform body-font normalization
PRESERVED_FONTS: Set[str] = {
    "consolas",
    "courier new",
    "courier",
    "dejavu sans mono",
    "lucida console",
    "cambria math",
    "symbol",
    "wingdings",
    "wingdings 2",
    "wingdings 3",
    "webdings",
    "segoe ui symbol",
    "ms gothic",
}

PRESERVED_STYLE_KEYWORDS: Tuple[str, ...] = (
    "verbatim",
    "source code",
    "macro",
    "html code",
    "code",
)

MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
DRAWINGML_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


# ---------------------------------------------------------------------------
# Template Detection, Inspection & Typo Fixes
# ---------------------------------------------------------------------------
def is_toc_paragraph(paragraph) -> bool:
    """Detect Table of Contents / LoF / LoT entries so anchors never match inside ToC."""
    style_name = (paragraph.style.name if paragraph.style else "").lower()
    if style_name.startswith(("toc", "table of figures", "list of")):
        return True
    txt = paragraph.text.strip()
    if "\t" in txt and re.search(r"\t\s*([ivxlcdm]+|\d+)\s*$", txt, flags=re.IGNORECASE):
        return True
    p_el = paragraph._p
    parent = p_el.getparent()
    while parent is not None:
        if parent.tag == qn("w:sdt"):
            gallery = parent.find(".//" + qn("w:docPartGallery"))
            if gallery is not None and "table of contents" in (gallery.get(qn("w:val")) or "").lower():
                return True
        parent = parent.getparent()
    return False


def find_real_paragraph(
    doc: Document,
    pattern: str,
    start_idx: int = 0,
    prefer_heading: bool = False,
) -> Optional[int]:
    """Find first non-ToC paragraph matching `pattern` starting at `start_idx`."""
    rx = re.compile(pattern, flags=re.IGNORECASE)
    fallback_match: Optional[int] = None
    for idx in range(start_idx, len(doc.paragraphs)):
        p = doc.paragraphs[idx]
        if is_toc_paragraph(p):
            continue
        txt = p.text.strip()
        if not txt:
            continue
        if rx.search(txt):
            if not prefer_heading:
                return idx
            sname = (p.style.name if p.style else "").lower()
            if "heading" in sname or "chapter" in sname or "title" in sname:
                return idx
            if fallback_match is None:
                fallback_match = idx
    return fallback_match


def find_ack_end_element(ack_heading_el):
    """Find the first sibling after ACKNOWLEDGMENTS that starts TABLE OF CONTENTS."""
    if ack_heading_el is None:
        return None
    el = ack_heading_el.getnext()
    while el is not None:
        if el.tag == qn("w:sdt"):
            return el
        if el.tag == qn("w:p"):
            txt = "".join(t.text or "" for t in el.findall(".//" + qn("w:t"))).strip()
            if re.match(r"^TABLE OF CONTENTS$", txt, flags=re.IGNORECASE):
                return el
            instr = " ".join(i.text or "" for i in el.findall(".//" + qn("w:instrText")))
            if re.search(r"\bTOC\b", instr):
                return el
        el = el.getnext()
    return None


def style_chain_has_tag(doc: Document, style_name: Optional[str], tag_qname: str) -> bool:
    if not style_name:
        return False
    seen: Set[str] = set()
    try:
        st = doc.styles[style_name]
    except KeyError:
        return False
    while st is not None and st.name not in seen:
        seen.add(st.name)
        ppr = st.element.find(qn("w:pPr"))
        if ppr is not None and ppr.find(tag_qname) is not None:
            el = ppr.find(tag_qname)
            val = el.get(qn("w:val"))
            if val is None or val.lower() not in ("0", "false", "none"):
                return True
        st = getattr(st, "base_style", None)
    return False


def paragraph_or_style_has_numbering(doc: Document, style_name: Optional[str], sample_p=None) -> bool:
    if style_chain_has_tag(doc, style_name, qn("w:numPr")):
        return True
    if sample_p is not None:
        ppr = sample_p._p.find(qn("w:pPr"))
        if ppr is not None and ppr.find(qn("w:numPr")) is not None:
            return True
    return False


def detect_font_from_style(doc: Document, style_name: str, default: str = "Times New Roman") -> str:
    seen: Set[str] = set()
    try:
        st = doc.styles[style_name]
    except KeyError:
        return default
    while st is not None and st.name not in seen:
        seen.add(st.name)
        rpr = st.element.find(qn("w:rPr"))
        if rpr is not None:
            rfonts = rpr.find(qn("w:rFonts"))
            if rfonts is not None:
                for attr in ("w:ascii", "w:hAnsi", "w:cs"):
                    val = rfonts.get(qn(attr))
                    if val:
                        return val
        st = getattr(st, "base_style", None)
    styles_el = doc.styles.element
    rfonts = styles_el.find(".//" + qn("w:rPrDefault") + "/" + qn("w:rPr") + "/" + qn("w:rFonts"))
    if rfonts is not None:
        for attr in ("w:ascii", "w:hAnsi"):
            val = rfonts.get(qn(attr))
            if val:
                return val
    return default


def describe_style_formatting(doc: Document, style_name: str) -> str:
    """Return explicit font/theme, size, bold, and numbering info for a template style."""
    try:
        st = doc.styles[style_name]
    except KeyError:
        return "(not in template)"

    font_desc = None
    size_desc = None
    bold_desc = None
    seen: Set[str] = set()
    cur = st
    while cur is not None and cur.name not in seen:
        seen.add(cur.name)
        rpr = cur.element.find(qn("w:rPr"))
        if rpr is not None:
            if font_desc is None:
                rfonts = rpr.find(qn("w:rFonts"))
                if rfonts is not None:
                    explicit = rfonts.get(qn("w:ascii")) or rfonts.get(qn("w:hAnsi")) or rfonts.get(qn("w:cs"))
                    theme = rfonts.get(qn("w:asciiTheme")) or rfonts.get(qn("w:hAnsiTheme"))
                    if explicit:
                        font_desc = f"{explicit} (from {cur.name})"
                    elif theme:
                        font_desc = f"theme:{theme} (from {cur.name})"
            if size_desc is None:
                sz = rpr.find(qn("w:sz"))
                if sz is not None and (sz.get(qn("w:val")) or "").isdigit():
                    size_desc = f"{int(sz.get(qn('w:val'))) / 2:.1f}pt"
            if bold_desc is None:
                b = rpr.find(qn("w:b"))
                if b is not None:
                    val = b.get(qn("w:val"))
                    bold_desc = "bold" if (val is None or val.lower() not in ("0", "false")) else "regular"
        cur = getattr(cur, "base_style", None)

    if font_desc is None:
        font_desc = f"{detect_font_from_style(doc, style_name, default='default')} (docDefault)"
    parts = [font_desc]
    if size_desc:
        parts.append(size_desc)
    if bold_desc:
        parts.append(bold_desc)
    if style_chain_has_tag(doc, style_name, qn("w:numPr")):
        parts.append("auto-numbered")
    return ", ".join(parts)


def preview_paragraphs_after(doc: Document, start_idx: int, limit: int = 18) -> str:
    """Format a compact preview of non-empty non-ToC paragraphs from `start_idx` onward."""
    lines: List[str] = []
    for idx in range(max(0, start_idx), len(doc.paragraphs)):
        p = doc.paragraphs[idx]
        if is_toc_paragraph(p):
            continue
        txt = p.text.strip()
        if not txt:
            continue
        sname = p.style.name if p.style else "None"
        snippet = txt if len(txt) <= 75 else txt[:72] + "..."
        lines.append(f"  [{idx:3d}] ({sname}): {snippet}")
        if len(lines) >= limit:
            break
    return "\n".join(lines) if lines else "  (no non-empty non-ToC paragraphs found)"


def detect_template_layout(
    doc: Document,
    body_anchor: str,
    h1_override: Optional[str] = None,
    h2_override: Optional[str] = None,
    h3_override: Optional[str] = None,
) -> Dict:
    ack_idx = find_real_paragraph(doc, r"^ACKNOWLEDGMENTS?$", start_idx=0)
    abs_idx = find_real_paragraph(doc, r"^ABSTRACT$", start_idx=0)
    lot_idx = find_real_paragraph(doc, r"^LIST OF TABLES$", start_idx=0)
    search_body_from = (abs_idx + 1) if abs_idx is not None else 0
    body_idx = find_real_paragraph(doc, body_anchor, start_idx=search_body_from, prefer_heading=True)
    if body_idx is None:
        preview = preview_paragraphs_after(doc, search_body_from, limit=15)
        raise ValueError(
            f"Could not locate main body start matching '{body_anchor}' AFTER Abstract (idx={abs_idx}).\n"
            f"First non-empty paragraphs after Abstract:\n{preview}\n"
            "Run with --inspect-template to see all headings/styles, or pass --body-anchor \"<regex>\"."
        )

    ref_idx = find_real_paragraph(doc, r"^REFERENCES$", start_idx=body_idx + 1)
    app_idx = find_real_paragraph(doc, r"^APPENDICES$", start_idx=(ref_idx + 1 if ref_idx is not None else body_idx + 1))

    abstract_body_style = "Normal"
    if abs_idx is not None:
        for i in range(abs_idx + 1, body_idx):
            p = doc.paragraphs[i]
            if p.text.strip():
                abstract_body_style = p.style.name if p.style else "Normal"
                break

    all_style_names = {s.name for s in doc.styles}
    end_scan = ref_idx if ref_idx is not None else len(doc.paragraphs)
    h1_sample = doc.paragraphs[body_idx]
    h1_style = h1_override or (h1_sample.style.name if h1_sample.style else "Heading 1")
    h2_style = h2_override or ("Heading 2" if "Heading 2" in all_style_names else None)
    h3_style = h3_override or ("Heading 3" if "Heading 3" in all_style_names else None)
    caption_style = "Caption" if "Caption" in all_style_names else None

    h2_sample = None
    h3_sample = None
    main_body_style = None

    for i in range(body_idx + 1, end_scan):
        p = doc.paragraphs[i]
        txt = p.text.strip()
        if not txt:
            continue
        sname = p.style.name if p.style else "Normal"
        if caption_style is None and ("caption" in sname.lower() or re.match(r"^(Table|Figure)\s+\d+\.\d+", txt)):
            caption_style = sname
        if h2_sample is None and (sname == h2_style or "heading 2" in sname.lower()):
            h2_sample = p
            if not h2_override:
                h2_style = sname
        elif h3_sample is None and (sname == h3_style or "heading 3" in sname.lower()):
            h3_sample = p
            if not h3_override:
                h3_style = sname
        elif main_body_style is None and not any(k in sname.lower() for k in ("heading", "caption", "title", "toc")):
            if len(txt) > 25:
                main_body_style = sname

    if main_body_style is None:
        main_body_style = "Normal"

    h1_auto_num = paragraph_or_style_has_numbering(doc, h1_style, h1_sample)
    h2_auto_num = paragraph_or_style_has_numbering(doc, h2_style, h2_sample)
    h3_auto_num = paragraph_or_style_has_numbering(doc, h3_style, h3_sample)
    h1_page_break = style_chain_has_tag(doc, h1_style, qn("w:pageBreakBefore"))

    body_section = doc.sections[-1]
    usable_emu = int(body_section.page_width - body_section.left_margin - body_section.right_margin)
    usable_twips = max(int(round(usable_emu / 635.0)), 6000)
    body_font = detect_font_from_style(doc, main_body_style)

    return {
        "ack_idx": ack_idx,
        "lot_idx": lot_idx,
        "abs_idx": abs_idx,
        "body_idx": body_idx,
        "ref_idx": ref_idx,
        "app_idx": app_idx,
        "abstract_body_style": abstract_body_style,
        "main_body_style": main_body_style,
        "caption_style": caption_style,
        "h1_style": h1_style,
        "h2_style": h2_style,
        "h3_style": h3_style,
        "h1_auto_num": h1_auto_num,
        "h2_auto_num": h2_auto_num,
        "h3_auto_num": h3_auto_num,
        "h1_page_break": h1_page_break,
        "usable_emu": usable_emu,
        "usable_twips": usable_twips,
        "body_font": body_font,
    }


def fix_uit_template_typos(doc: Document) -> int:
    """Fix known typos inherited from UIT's official APIS template."""
    fixes = 0
    for p in doc.paragraphs:
        txt = p.text
        if re.match(r"^\s*NATIONAL UNIVERSITY HO\s*CHI\s*MINH CITY\s*$", txt, flags=re.IGNORECASE):
            for i, r in enumerate(p.runs):
                r.text = "VIETNAM NATIONAL UNIVERSITY HO CHI MINH CITY" if i == 0 else ""
            fixes += 1
        elif re.match(r"^\s*VIETNAM NATIONAL UNIVERSITY HOCHIMINH CITY\s*$", txt, flags=re.IGNORECASE):
            for i, r in enumerate(p.runs):
                r.text = "VIETNAM NATIONAL UNIVERSITY HO CHI MINH CITY" if i == 0 else ""
            fixes += 1
        elif "Decision . " in txt or "by Rector" in txt:
            new_txt = txt.replace("Decision . ", "Decision ")
            new_txt = re.sub(r"\.by Rector", ". by Rector", new_txt)
            if new_txt != txt:
                for i, r in enumerate(p.runs):
                    r.text = new_txt if i == 0 else ""
                fixes += 1
        elif re.search(r"^\s*3\s+[.\s]+-\s*Member\s*$", txt):
            new_txt = re.sub(r"-\s*Member\s*$", "- Member.", txt)
            if new_txt != txt:
                for i, r in enumerate(p.runs):
                    r.text = new_txt if i == 0 else ""
                fixes += 1
    return fixes


# ---------------------------------------------------------------------------
# Uniform Font Normalization & Heading 1 Space-Suffix Fix
# ---------------------------------------------------------------------------
def _is_inside_math(el) -> bool:
    cur = el
    while cur is not None:
        if isinstance(cur.tag, str) and cur.tag.startswith("{" + MATH_NS + "}"):
            return True
        cur = cur.getparent()
    return False


def _is_preserved_rfonts(rfonts_el) -> bool:
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        val = (rfonts_el.get(qn(attr)) or "").strip().lower()
        if val in PRESERVED_FONTS:
            return True
    return False


def _set_rfonts_explicit(rfonts_el, font_name: str) -> None:
    for theme_attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        key = qn(theme_attr)
        if key in rfonts_el.attrib:
            del rfonts_el.attrib[key]
    rfonts_el.set(qn("w:ascii"), font_name)
    rfonts_el.set(qn("w:hAnsi"), font_name)
    rfonts_el.set(qn("w:cs"), font_name)
    if qn("w:eastAsia") in rfonts_el.attrib:
        rfonts_el.set(qn("w:eastAsia"), font_name)


def enforce_uniform_font(doc: Document, font_name: str = "Times New Roman") -> Dict[str, int]:
    """
    Force `font_name` uniformly across:
      1. word/theme/theme1.xml (majorFont & minorFont so theme:majorHAnsi/minorHAnsi resolve cleanly)
      2. word/styles.xml (docDefaults, Heading 1-9, Normal, Body Text, Caption, TOC 1-9, etc.)
      3. word/numbering.xml (heading auto-numbers like 'Chapter 1', '1.1', '1.1.1')
      4. word/document.xml body runs and ONLY already-existing header/footer XML parts
         (avoids python-docx's sec.header._element getter, which silently creates new
         empty Header parts with bottom borders on sections like the cover page)

    Automatically preserves monospace code fonts (Consolas/Courier), OMML math (Cambria Math),
    and bullet/symbol fonts (Symbol/Wingdings).
    """
    counts = {"theme": 0, "styles": 0, "numbering": 0, "runs": 0}

    # 1. Theme fonts (word/theme/theme1.xml)
    try:
        for rel in doc.part.rels.values():
            if "theme" not in rel.reltype.lower():
                continue
            theme_part = rel.target_part
            theme_root = etree.fromstring(theme_part.blob)
            modified_theme = False
            for slot in ("majorFont", "minorFont"):
                for font_group in theme_root.findall(f".//{{{DRAWINGML_NS}}}{slot}"):
                    for tag in ("latin", "ea", "cs"):
                        node = font_group.find(f"{{{DRAWINGML_NS}}}{tag}")
                        if node is None:
                            continue
                        cur_face = (node.get("typeface") or "").strip()
                        if tag == "latin" or (cur_face and cur_face.lower() not in PRESERVED_FONTS):
                            if cur_face != font_name:
                                node.set("typeface", font_name)
                                counts["theme"] += 1
                                modified_theme = True
            if modified_theme:
                theme_part._blob = etree.tostring(
                    theme_root, xml_declaration=True, encoding="UTF-8", standalone=True
                )
    except Exception:
        pass

    # 2. Styles (word/styles.xml)
    styles_root = doc.styles.element
    for rfonts in styles_root.findall(".//" + qn("w:rFonts")):
        if _is_preserved_rfonts(rfonts):
            continue
        style_el = rfonts.getparent()
        while style_el is not None and style_el.tag != qn("w:style"):
            style_el = style_el.getparent()
        if style_el is not None:
            name_el = style_el.find(qn("w:name"))
            sname = (name_el.get(qn("w:val")) if name_el is not None else "") or ""
            sid = style_el.get(qn("w:styleId")) or ""
            combined = f"{sname} {sid}".lower()
            if any(k in combined for k in PRESERVED_STYLE_KEYWORDS):
                continue
        _set_rfonts_explicit(rfonts, font_name)
        counts["styles"] += 1

    # Explicitly pin key structural styles so they never rely on theme inheritance
    key_styles = {
        "Normal", "Body Text", "Title", "Subtitle", "Caption",
        "Heading 1", "Heading 2", "Heading 3", "Heading 4", "Heading 5", "Heading 6",
        "TOC 1", "TOC 2", "TOC 3", "TOC Heading", "List Paragraph",
    }
    for st in doc.styles:
        if st.name not in key_styles:
            continue
        rpr = st.element.find(qn("w:rPr"))
        if rpr is None:
            rpr = OxmlElement("w:rPr")
            st.element.append(rpr)
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.insert(0, rfonts)
        _set_rfonts_explicit(rfonts, font_name)

    # 3. Auto-numbering definitions (word/numbering.xml)
    try:
        num_root = doc.part.numbering_part.element
        for lvl in num_root.findall(".//" + qn("w:lvl")):
            num_fmt = lvl.find(qn("w:numFmt"))
            is_bullet = (num_fmt is not None and (num_fmt.get(qn("w:val")) or "").lower() == "bullet")
            rpr = lvl.find(qn("w:rPr"))
            if rpr is not None:
                rfonts = rpr.find(qn("w:rFonts"))
                if rfonts is not None and not is_bullet and not _is_preserved_rfonts(rfonts):
                    _set_rfonts_explicit(rfonts, font_name)
                    counts["numbering"] += 1
            elif not is_bullet:
                pstyle = lvl.find(qn("w:pStyle"))
                if pstyle is not None and "heading" in (pstyle.get(qn("w:val")) or "").lower():
                    rpr = OxmlElement("w:rPr")
                    rfonts = OxmlElement("w:rFonts")
                    _set_rfonts_explicit(rfonts, font_name)
                    rpr.append(rfonts)
                    lvl.append(rpr)
                    counts["numbering"] += 1
    except Exception:
        pass

    # 4. Document body runs + ONLY already-existing header/footer parts (read-only rel scan)
    containers = [doc.element.body]
    seen_ids = {id(doc.element.body)}
    for rel in doc.part.rels.values():
        reltype = rel.reltype.lower()
        if reltype.endswith("/header") or reltype.endswith("/footer"):
            hf_el = getattr(rel.target_part, "element", None)
            if hf_el is not None and id(hf_el) not in seen_ids:
                seen_ids.add(id(hf_el))
                containers.append(hf_el)

    for container in containers:
        for rfonts in container.findall(".//" + qn("w:rFonts")):
            if _is_inside_math(rfonts) or _is_preserved_rfonts(rfonts):
                continue
            _set_rfonts_explicit(rfonts, font_name)
            counts["runs"] += 1

    return counts


def fix_heading_numbering_spacing(doc: Document, h1_style: str = "Heading 1") -> int:
    """
    Ensure Heading 1 auto-numbering (e.g., 'Chapter %1') always inserts a clean
    single space between the generated prefix and the chapter title, preventing
    'Chapter 1Introduction' when <w:suff> is 'nothing' or a narrow tab stop
    collapses under 18 pt bold Times New Roman.
    """
    try:
        num_root = doc.part.numbering_part.element
    except Exception:
        return 0

    h1_style_ids: Set[str] = {"heading1", "heading 1"}
    target_abs_ilvls: Set[Tuple[str, str]] = set()

    # Resolve any numId/ilvl directly bound on Heading 1 in styles.xml
    try:
        st = doc.styles[h1_style]
        seen: Set[str] = set()
        while st is not None and st.name not in seen:
            seen.add(st.name)
            sid = (st.style_id or "").lower()
            if sid:
                h1_style_ids.add(sid)
            ppr = st.element.find(qn("w:pPr"))
            num_pr = ppr.find(qn("w:numPr")) if ppr is not None else None
            if num_pr is not None:
                nid_el = num_pr.find(qn("w:numId"))
                ilvl_el = num_pr.find(qn("w:ilvl"))
                nid = nid_el.get(qn("w:val")) if nid_el is not None else None
                ilvl = (ilvl_el.get(qn("w:val")) if ilvl_el is not None else "0") or "0"
                if nid:
                    for num_el in num_root.findall(qn("w:num")):
                        if num_el.get(qn("w:numId")) == nid:
                            abs_ref = num_el.find(qn("w:abstractNumId"))
                            if abs_ref is not None and abs_ref.get(qn("w:val")):
                                target_abs_ilvls.add((abs_ref.get(qn("w:val")), ilvl))
            st = getattr(st, "base_style", None)
    except KeyError:
        pass

    fixed = 0
    for abs_el in num_root.findall(qn("w:abstractNum")):
        abs_id = abs_el.get(qn("w:abstractNumId")) or ""
        for lvl in abs_el.findall(qn("w:lvl")):
            ilvl = lvl.get(qn("w:ilvl")) or "0"
            pstyle = lvl.find(qn("w:pStyle"))
            pstyle_val = (pstyle.get(qn("w:val")) or "").lower() if pstyle is not None else ""
            lvl_text_el = lvl.find(qn("w:lvlText"))
            lvl_text = (lvl_text_el.get(qn("w:val")) or "") if lvl_text_el is not None else ""

            is_chapter_lvl = (
                (abs_id, ilvl) in target_abs_ilvls
                or pstyle_val in h1_style_ids
                or bool(re.match(r"^\s*chapter\s+%\d", lvl_text, flags=re.IGNORECASE))
            )
            if not is_chapter_lvl or lvl_text_el is None:
                continue

            # Strip trailing spaces on lvlText and enforce ECMA-376 <w:suff w:val="space"/>
            # so Word always renders exactly one space ('Chapter 1 Introduction').
            cleaned_text = lvl_text.rstrip()
            if cleaned_text != lvl_text:
                lvl_text_el.set(qn("w:val"), cleaned_text)

            suff_el = lvl.find(qn("w:suff"))
            if suff_el is not None:
                if (suff_el.get(qn("w:val")) or "").lower() != "space":
                    suff_el.set(qn("w:val"), "space")
                    fixed += 1
            else:
                suff_el = OxmlElement("w:suff")
                suff_el.set(qn("w:val"), "space")
                # Valid ECMA-376 CT_Lvl order: w:suff sits immediately before w:lvlText
                lvl_text_el.addprevious(suff_el)
                fixed += 1

    return fixed


def inspect_template(template_path: Path, body_anchor: str) -> None:
    require_docx_dependencies()
    doc = Document(str(template_path))
    print(f"=== Inspecting Template: {template_path} ===")
    print(f"Paragraphs: {len(doc.paragraphs)} | Tables: {len(doc.tables)} | Sections: {len(doc.sections)}")
    sec = doc.sections[-1]
    print(
        f"Margins (cm): Top={sec.top_margin.cm:.2f}, Bottom={sec.bottom_margin.cm:.2f}, "
        f"Left={sec.left_margin.cm:.2f}, Right={sec.right_margin.cm:.2f}"
    )

    print("\n--- Key Template Styles (Font / Size / Weight) ---")
    key_styles = ["Normal", "Body Text", "Heading 1", "Heading 2", "Heading 3", "Caption", "Title", "TOC 1", "TOC 2", "TOC 3"]
    for sname in key_styles:
        if any(s.name == sname for s in doc.styles):
            print(f"  {sname:<12}: {describe_style_formatting(doc, sname)}")

    print("\n--- Non-ToC Headings & Structural Landmarks ---")
    landmark_rx = re.compile(
        r"^(ACKNOWLEDGMENTS?|TABLE OF CONTENTS|LIST OF|ABSTRACT|INTRODUCTION|CHAPTER\s+\d|REFERENCES|APPENDICES)\b",
        flags=re.IGNORECASE,
    )
    for idx, p in enumerate(doc.paragraphs):
        if is_toc_paragraph(p):
            continue
        txt = p.text.strip()
        if not txt:
            continue
        sname = p.style.name if p.style else "None"
        if any(k in sname.lower() for k in ("heading", "title", "chapter")) or landmark_rx.search(txt):
            snippet = txt if len(txt) <= 80 else txt[:77] + "..."
            print(f"  [{idx:3d}] ({sname}): {snippet}")

    try:
        info = detect_template_layout(doc, body_anchor)
        print("\n--- Auto-Detected UIT Template Structure ---")
        print(f"  ACKNOWLEDGMENTS index  : {info['ack_idx']}")
        print(f"  LIST OF TABLES index   : {info['lot_idx']}")
        print(f"  ABSTRACT heading index : {info['abs_idx']}")
        print(f"  Body start index       : {info['body_idx']}  ('{doc.paragraphs[info['body_idx']].text.strip()}')")
        print(f"  REFERENCES index       : {info['ref_idx']}")
        print(f"  APPENDICES index       : {info['app_idx']}")
        print(f"  Abstract body style    : {info['abstract_body_style']}")
        print(f"  Main body style        : {info['main_body_style']}  (font: {info['body_font']})")
        print(f"  Caption style          : {info['caption_style']}")
        print(f"  Heading 1 style        : {info['h1_style']}  (auto-numbered={info['h1_auto_num']}, pageBreakBefore={info['h1_page_break']})")
        print(f"  Heading 2 style        : {info['h2_style']}  (auto-numbered={info['h2_auto_num']})")
        print(f"  Heading 3 style        : {info['h3_style']}  (auto-numbered={info['h3_auto_num']})")
        print(f"  Usable page width      : {info['usable_twips']} twips ({info['usable_twips']/1440:.2f} in)")
    except Exception as exc:
        print(f"\n[WARN] Auto-detection failed:\n{exc}")


# ---------------------------------------------------------------------------
# Optional Auto-Fill Helper (metadata/alphas_validation_*.json)
# ---------------------------------------------------------------------------
def autofill_alphas(md: str, alphas_dir: Optional[Path]) -> str:
    if alphas_dir is None or not alphas_dir.is_dir():
        return md
    out_lines: List[str] = []
    for line in md.splitlines():
        m = re.search(r"`(alphas_validation[^`]*\.json)`", line)
        if m and "[Auto-fill]" in line:
            fp = alphas_dir / m.group(1)
            if fp.is_file():
                try:
                    raw_data = json.loads(fp.read_text(encoding="utf-8"))
                    data = raw_data.get("alphas", raw_data) if isinstance(raw_data, dict) else {}
                    mf = data.get("mf", data.get("MF", "[Auto-fill]"))
                    bp = data.get("bp", data.get("BP", "[Auto-fill]"))
                    cc = data.get("cc", data.get("CC", "[Auto-fill]"))
                    vals = [f"{v:.2f}" if isinstance(v, (int, float)) else str(v) for v in (mf, bp, cc)]
                    for v in vals:
                        line = line.replace("[Auto-fill]", v, 1)
                except Exception:
                    pass
        out_lines.append(line)
    return "\n".join(out_lines)


# ---------------------------------------------------------------------------
# Optional Alphabetical IEEE Re-indexing (for phu_luc_2 compliance if requested)
# ---------------------------------------------------------------------------
def _ascii_fold(text: str) -> str:
    """Fold diacritics to plain ASCII lowercase for consistent alphabetical sorting."""
    return (
        unicodedata.normalize("NFKD", text)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
        .strip()
    )


def extract_first_author_sort_key(ref_body: str) -> Tuple[str, str, int, int, str]:
    """
    Build a strict academic alphabetical sort key for an IEEE reference:
      (first_author_surname, first_author_initials, is_multi_author, year, body_lower)

    Correctly handles:
      * Two-author IEEE strings ('D. P. Kingma and J. Ba' -> 'kingma', not 'ba')
      * Compound surnames ('M. C. De Paolis Kaluza' -> 'de paolis kaluza')
      * Corporate authors ('The UniProt Consortium' -> 'uniprot consortium',
        'The Gene Ontology Consortium, ...' -> 'gene ontology consortium')
      * Single-author before multi-author and chronological year tie-breaking
    """
    quote_match = re.search(r'["""“]', ref_body)
    authors_part = ref_body[: quote_match.start()].strip().rstrip(",") if quote_match else ref_body.split(",")[0].strip()

    is_multi = 1 if (
        re.search(r"\bet al\.", authors_part, flags=re.IGNORECASE)
        or re.search(r"\band\b", authors_part)
        or "," in authors_part
    ) else 0

    first_author = authors_part.split(",")[0].strip()
    first_author = re.split(r"\s+and\s+", first_author, maxsplit=1)[0].strip()
    first_author = re.sub(r"\*?\bet al\.\*?", "", first_author, flags=re.IGNORECASE).strip()

    if re.match(r"^The\s+", first_author, flags=re.IGNORECASE):
        surname = _ascii_fold(re.sub(r"^The\s+", "", first_author, flags=re.IGNORECASE))
        given = ""
    else:
        tokens = first_author.split()
        idx = 0
        while idx < len(tokens) - 1 and tokens[idx].endswith("."):
            idx += 1
        given = _ascii_fold(" ".join(tokens[:idx]))
        surname = _ascii_fold(" ".join(tokens[idx:]) if idx < len(tokens) else first_author)

    pre_link = re.split(r"(?:\bdoi:\s*|\[Online\])", ref_body, maxsplit=1, flags=re.IGNORECASE)[0]
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", pre_link)
    year = int(years[-1]) if years else 9999

    return (surname, given, is_multi, year, _ascii_fold(ref_body))


def sort_references_alphabetically(
    abstract_md: Optional[str],
    chapters_md: str,
    references_md: Optional[str],
    appendices_md: Optional[str],
) -> Tuple[Optional[str], str, Optional[str], Optional[str]]:
    """Sort IEEE references alphabetically, remap all in-text [n] citations, and
    re-order contiguous multi-citation clusters ([X], [Y]) in ascending order."""
    if not references_md:
        return abstract_md, chapters_md, references_md, appendices_md

    entries: List[Tuple[int, str]] = []
    for block in re.split(r"\n\s*\n", references_md.strip()):
        m = re.match(r"^\[(\d+)\]\s+(.*)$", block.strip(), flags=re.DOTALL)
        if m:
            entries.append((int(m.group(1)), m.group(2).strip()))

    if not entries:
        return abstract_md, chapters_md, references_md, appendices_md

    sorted_entries = sorted(entries, key=lambda pair: extract_first_author_sort_key(pair[1]))
    old_to_new = {old_num: new_idx for new_idx, (old_num, _) in enumerate(sorted_entries, start=1)}

    def remap_text(text: Optional[str]) -> Optional[str]:
        if text is None:
            return None

        def repl_single(m: re.Match) -> str:
            n = int(m.group(1))
            return f"[{old_to_new.get(n, n)}]"

        remapped = re.sub(r"\[(\d+)\]", repl_single, text)

        def sort_cluster(m: re.Match) -> str:
            nums = [int(x) for x in re.findall(r"\[(\d+)\]", m.group(0))]
            return ", ".join(f"[{n}]" for n in sorted(nums))

        return re.sub(r"\[\d+\](?:\s*,\s*\[\d+\])+", sort_cluster, remapped)

    new_refs = "\n\n".join(f"[{idx}] {body}" for idx, (_, body) in enumerate(sorted_entries, start=1))
    return (
        remap_text(abstract_md),
        remap_text(chapters_md) or "",
        new_refs,
        remap_text(appendices_md),
    )


# ---------------------------------------------------------------------------
# Markdown Normalization & Splitting
# ---------------------------------------------------------------------------
def ensure_blank_lines_before_lists(md: str) -> str:
    lines = md.splitlines()
    out: List[str] = []
    list_rx = re.compile(r"^\s*(?:[-*+]\s+|\d+\.\s+)")
    in_code = False

    for line in lines:
        if line.strip().startswith("```"):
            in_code = not in_code
            out.append(line)
            continue
        if not in_code and list_rx.match(line) and out:
            prev = out[-1]
            if prev.strip() and not list_rx.match(prev) and not prev.lstrip().startswith(("#", ">", "|")):
                out.append("")
        out.append(line)
    return "\n".join(out)


def clean_inline_code_for_thesis(md: str) -> str:
    code_identifier_rx = re.compile(
        r"(\.(py|csv|txt|json|pkl|obo|npz|h5|sh|md|docx|pdf)\b|^--|_|[a-z][A-Z].*\(|==|!=|Output\b|Conv1D|MaxPooling1D|EarlyStopping|ModelCheckpoint|MAXLEN)"
    )

    def repl(match: re.Match) -> str:
        inner = match.group(1)
        if code_identifier_rx.search(inner):
            return match.group(0)
        return inner

    return re.sub(r"(?<!`)`([^`\n]+)`(?!`)", repl, md)


def strip_duplicate_heading_prefixes(
    md: str,
    strip_h1: bool,
    strip_h2: bool,
    strip_h3: bool,
) -> str:
    out_lines: List[str] = []
    for line in md.splitlines():
        if strip_h1 and re.match(r"^#\s+", line):
            line = re.sub(r"^#\s+Chapter\s+\d+\s*[:.\-–—]?\s*", "# ", line, flags=re.IGNORECASE)
        elif strip_h2 and re.match(r"^##\s+", line):
            line = re.sub(r"^##\s+\d+\.\d+\s+", "## ", line)
        elif strip_h3 and re.match(r"^###\s+", line):
            line = re.sub(r"^###\s+\d+\.\d+\.\d+\s+", "### ", line)
        out_lines.append(line)
    return "\n".join(out_lines)


def filter_missing_images(
    md: str,
    base_dir: Path,
    warnings: List[str],
    allow_missing_figures: bool = False,
) -> str:
    """Fail fast with exit code 1 on missing figure PNGs unless `allow_missing_figures=True` (HIGH-04 fix)."""
    missing_paths: List[str] = []

    def repl(m: re.Match) -> str:
        img_rel = m.group(1).strip()
        img_path = (base_dir / img_rel) if not Path(img_rel).is_absolute() else Path(img_rel)
        if img_path.is_file():
            return m.group(0)
        missing_paths.append(str(img_path))
        warnings.append(f"Missing figure image '{img_rel}'. Run: python thesis_paper/generate_thesis_figures.py")
        return f"*[Missing figure image: {img_rel} — run `python thesis_paper/generate_thesis_figures.py` before building]*"

    rewritten = re.sub(r"!\[[^\]]*\]\(([^)]+)\)", repl, md)
    if missing_paths and not allow_missing_figures:
        sys.stderr.write(
            "ERROR: Missing required figure PNG(s) referenced in Markdown:\n"
            + "\n".join(f"  - {p}" for p in missing_paths)
            + "\nGenerate figures first with `python thesis_paper/generate_thesis_figures.py` "
              "(or pass `--allow-missing-figures` to explicitly allow placeholder text).\n"
        )
        sys.exit(1)
    return rewritten


def prepare_markdown_sections(
    chapter_paths: List[Path],
    extract_acknowledgments: bool,
    extract_abstract: bool,
    strip_h1: bool,
    strip_h2: bool,
    strip_h3: bool,
    alphas_dir: Optional[Path] = None,
    sort_refs_alpha: bool = False,
    allow_missing_figures: bool = False,
) -> Tuple[Optional[str], Optional[str], str, Optional[str], Optional[str], List[str]]:
    """Combine and normalize Markdown sections.

    HIGH-04 fix: Unconditionally strips `# ABSTRACT` (and `# ACKNOWLEDGMENTS`) from `chapters_md`
    even when `extract_abstract=False`, so `# ABSTRACT` can NEVER leak into body chapters as Chapter 1.
    """
    ack_md: Optional[str] = None
    abstract_md: Optional[str] = None
    references_blocks: List[str] = []
    appendices_blocks: List[str] = []
    chapter_chunks: List[str] = []
    warnings: List[str] = []

    for path in chapter_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Markdown chapter file not found: {path}")
        raw = path.read_text(encoding="utf-8").strip()
        raw = autofill_alphas(raw, alphas_dir)

        for h4 in re.findall(r"^####\s+(.+)$", raw, flags=re.MULTILINE):
            warnings.append(f"[{path.name}] Found 4th-level heading (####): '{h4}'")

        ack_match = re.search(
            r"^#\s+ACKNOWLEDGMENTS?\s*\n(.*?)(?=\n---\s*\n|\n#\s+ABSTRACT\b|\n#\s+Chapter\s+1\b|\Z)",
            raw,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if ack_match:
            if extract_acknowledgments and ack_md is None:
                ack_md = clean_inline_code_for_thesis(ack_match.group(1).strip())
            raw = (raw[: ack_match.start()] + raw[ack_match.end() :]).strip()
            raw = re.sub(r"^---\s*\n+", "", raw).strip()

        abs_match = re.search(
            r"^#\s+ABSTRACT\s*\n(.*?)(?=\n---\s*\n|\n#\s+Chapter\s+1\b|\Z)",
            raw,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if abs_match:
            if extract_abstract and abstract_md is None:
                abstract_md = clean_inline_code_for_thesis(abs_match.group(1).strip())
            raw = (raw[: abs_match.start()] + raw[abs_match.end() :]).strip()
            raw = re.sub(r"^---\s*\n+", "", raw).strip()

        ref_match = re.search(
            r"^##\s+References(?:\s*\(IEEE Format\))?\s*\n(.*?)(?=\n#\s+|\Z)",
            raw,
            flags=re.IGNORECASE | re.DOTALL | re.MULTILINE,
        )
        if ref_match:
            references_blocks.append(ref_match.group(1).strip())
            raw = (raw[: ref_match.start()] + raw[ref_match.end() :]).strip()

        app_match = re.search(
            r"^#\s+APPENDICES\s*\n(.*?)(?=\Z)",
            raw,
            flags=re.IGNORECASE | re.DOTALL | re.MULTILINE,
        )
        if app_match:
            app_body = clean_inline_code_for_thesis(app_match.group(1).strip())
            appendices_blocks.append(app_body)
            raw = raw[: app_match.start()].strip()

        raw = re.sub(r"(?:^|\n)---[ \t]*(?=\n|\Z)", "\n\n", raw).strip()
        raw = ensure_blank_lines_before_lists(raw)
        raw = clean_inline_code_for_thesis(raw)
        raw = filter_missing_images(
            raw, path.parent, warnings, allow_missing_figures=allow_missing_figures
        )
        raw = strip_duplicate_heading_prefixes(raw, strip_h1, strip_h2, strip_h3)

        if raw:
            chapter_chunks.append(raw)

    chapters_md = "\n\n".join(chapter_chunks)
    references_md = "\n\n".join(references_blocks) if references_blocks else None
    appendices_md = "\n\n".join(appendices_blocks) if appendices_blocks else None

    if sort_refs_alpha:
        abstract_md, chapters_md, references_md, appendices_md = sort_references_alphabetically(
            abstract_md, chapters_md, references_md, appendices_md
        )

    return ack_md, abstract_md, chapters_md, references_md, appendices_md, warnings


# ---------------------------------------------------------------------------
# Pandoc Compilation
# ---------------------------------------------------------------------------
def compile_markdown_with_pandoc(
    markdown_text: str,
    reference_docx: Path,
    out_docx: Path,
    resource_path: Path,
    pandoc_bin: str = "pandoc",
) -> None:
    resolved_pandoc = detect_native_pandoc(pandoc_bin)

    with tempfile.NamedTemporaryFile("w", suffix=".md", encoding="utf-8", delete=False) as tmp_md:
        tmp_md.write(markdown_text)
        tmp_md_path = Path(tmp_md.name)

    cmd = [
        resolved_pandoc,
        str(tmp_md_path),
        "-f",
        "markdown+tex_math_dollars+pipe_tables+superscript+subscript+strikeout+raw_attribute",
        "-t",
        "docx",
        "--reference-doc",
        str(reference_docx),
        "--resource-path",
        str(resource_path),
        "-o",
        str(out_docx),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Pandoc failed (exit code {proc.returncode}):\n"
                f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
            )
    finally:
        if tmp_md_path.exists():
            tmp_md_path.unlink()


# ---------------------------------------------------------------------------
# Native Word SEQ Caption Fields (11.5 pt, Bold Prefix Only, Regular Body)
# ---------------------------------------------------------------------------
def make_word_field_runs(
    instr: str,
    display_text: str,
    font_name: str,
    size_half_pt: int = 23,
    bold: bool = True,
) -> List:
    """Create OOXML runs for a native Word complex field (11.5 pt = 23 half-pt)."""
    bold_xml = "<w:b/>" if bold else '<w:b w:val="0"/>'
    rpr = (
        f'<w:rPr><w:rFonts w:ascii="{font_name}" w:hAnsi="{font_name}"/>'
        f'{bold_xml}<w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/></w:rPr>'
    )
    return [
        parse_xml(f'<w:r {nsdecls("w")}>{rpr}<w:fldChar w:fldCharType="begin"/></w:r>'),
        parse_xml(f'<w:r {nsdecls("w")}>{rpr}<w:instrText xml:space="preserve"> {instr} </w:instrText></w:r>'),
        parse_xml(f'<w:r {nsdecls("w")}>{rpr}<w:fldChar w:fldCharType="separate"/></w:r>'),
        parse_xml(f'<w:r {nsdecls("w")}>{rpr}<w:t>{display_text}</w:t></w:r>'),
        parse_xml(f'<w:r {nsdecls("w")}>{rpr}<w:fldChar w:fldCharType="end"/></w:r>'),
    ]


def convert_paragraph_to_native_caption(
    p,
    label: str,
    chap_str: str,
    num_str: str,
    font_name: str,
    use_styleref: bool = True,
    reset_seq: bool = False,
    caption_pt: float = 11.5,
) -> None:
    """
    Replace plain 'Table 5.1. ...' or 'Figure 3.1. ...' prefix with native Word
    SEQ field codes so Word's LIST OF TABLES and LIST OF FIGURES populate automatically.
    Applies bold ONLY to the 'Figure X.Y.' / 'Table X.Y.' prefix and regular 11.5 pt
    weight to the description runs (preserving italic/subscript formatting).
    """
    prefix_rx = re.compile(r"^(Table|Figure)\s+[A-Z0-9]+\.\d+[.:]\s+")
    prefix_match = prefix_rx.match(p.text)
    if not prefix_match:
        return
    to_strip = len(prefix_match.group(0))
    size_half_pt = int(round(caption_pt * 2))

    p_el = p._p
    remaining = to_strip
    for child in list(p_el):
        if remaining <= 0:
            break
        if child.tag == qn("w:pPr"):
            continue
        if child.tag == qn("w:r"):
            t_els = child.findall(qn("w:t"))
            run_txt = "".join(t.text or "" for t in t_els)
            if len(run_txt) <= remaining:
                remaining -= len(run_txt)
                p_el.remove(child)
            else:
                new_txt = run_txt[remaining:]
                remaining = 0
                for idx_t, t_el in enumerate(t_els):
                    t_el.text = new_txt if idx_t == 0 else ""
                    t_el.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")

    for r in p.runs:
        r.bold = False
        r.font.name = font_name
        r.font.size = Pt(caption_pt)

    rpr_bold = (
        f'<w:rPr><w:rFonts w:ascii="{font_name}" w:hAnsi="{font_name}"/>'
        f'<w:b/><w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/></w:rPr>'
    )
    prefix_nodes = [
        parse_xml(f'<w:r {nsdecls("w")}>{rpr_bold}<w:t xml:space="preserve">{label} </w:t></w:r>')
    ]
    if use_styleref and chap_str.isdigit():
        prefix_nodes.extend(make_word_field_runs(r'STYLEREF 1 \s', chap_str, font_name, size_half_pt, bold=True))
        prefix_nodes.append(parse_xml(f'<w:r {nsdecls("w")}>{rpr_bold}<w:t>.</w:t></w:r>'))
        prefix_nodes.extend(make_word_field_runs(rf'SEQ {label} \* ARABIC \s 1', num_str, font_name, size_half_pt, bold=True))
    else:
        prefix_nodes.append(parse_xml(f'<w:r {nsdecls("w")}>{rpr_bold}<w:t>{chap_str}.</w:t></w:r>'))
        reset_flag = r" \r 1" if reset_seq else ""
        prefix_nodes.extend(make_word_field_runs(rf'SEQ {label} \* ARABIC{reset_flag}', num_str, font_name, size_half_pt, bold=True))

    prefix_nodes.append(
        parse_xml(f'<w:r {nsdecls("w")}>{rpr_bold}<w:t xml:space="preserve">. </w:t></w:r>')
    )

    ppr = p_el.find(qn("w:pPr"))
    insert_pos = (list(p_el).index(ppr) + 1) if ppr is not None else 0
    for offset, node in enumerate(prefix_nodes):
        p_el.insert(insert_pos + offset, node)


def clamp_drawing_widths(doc: Document, max_width_emu: int) -> None:
    """Proportionally shrink any embedded image wider than UIT's usable page width."""
    for drawing in doc.element.body.findall(".//" + qn("w:drawing")):
        extent = drawing.find(".//" + qn("wp:extent"))
        if extent is None:
            continue
        cx_str = extent.get("cx")
        cy_str = extent.get("cy")
        if not (cx_str and cy_str and cx_str.isdigit() and cy_str.isdigit()):
            continue
        cx, cy = int(cx_str), int(cy_str)
        if cx > max_width_emu:
            scale = max_width_emu / float(cx)
            new_cx = int(round(cx * scale))
            new_cy = int(round(cy * scale))
            extent.set("cx", str(new_cx))
            extent.set("cy", str(new_cy))
            for a_ext in drawing.findall(".//" + qn("a:xfrm") + "/" + qn("a:ext")):
                a_ext.set("cx", str(new_cx))
                a_ext.set("cy", str(new_cy))


# ---------------------------------------------------------------------------
# OOXML Helpers (Page Breaks, Outline Levels, Styles, Captions, Tables)
# ---------------------------------------------------------------------------
def set_page_break_before(p_el) -> None:
    if p_el is None:
        return
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        p_el.insert(0, ppr)
    if ppr.find(qn("w:pageBreakBefore")) is None:
        ppr.append(OxmlElement("w:pageBreakBefore"))


def clear_page_break_before(p_el) -> None:
    """Remove <w:pageBreakBefore/> from a paragraph so it never doubles a section break."""
    if p_el is None:
        return
    ppr = p_el.find(qn("w:pPr"))
    if ppr is not None:
        for old in list(ppr.findall(qn("w:pageBreakBefore"))):
            ppr.remove(old)


def strip_page_breaks_in_element(el) -> int:
    """Remove inline <w:br w:type='page'/> breaks inside `el` without touching text runs."""
    if el is None:
        return 0
    removed = 0
    for br in list(el.findall(".//" + qn("w:br"))):
        if br.get(qn("w:type")) == "page":
            parent = br.getparent()
            if parent is not None:
                parent.remove(br)
                removed += 1
    return removed


def has_section_break_between(parent_body, start_el, end_el) -> bool:
    """Return True if any sibling strictly between start_el and end_el carries a
    page-breaking <w:sectPr> (i.e., anything other than a 'continuous' section break)."""
    if start_el is None:
        return False
    in_range = False
    for child in list(parent_body):
        if child is start_el:
            in_range = True
            continue
        if child is end_el:
            break
        if in_range:
            sect_pr = child.find(qn("w:pPr") + "/" + qn("w:sectPr"))
            if sect_pr is not None:
                type_el = sect_pr.find(qn("w:type"))
                stype = (type_el.get(qn("w:val")) if type_el is not None else "nextPage") or "nextPage"
                if stype.lower() != "continuous":
                    return True
    return False


def get_styles_with_outline_lvl(doc: Document) -> Set[str]:
    """Return lowercase styleIds of paragraph styles that define or inherit an active <w:outlineLvl> (< 9)."""
    outline_ids: Set[str] = set()
    for st in doc.styles:
        if (st.element.get(qn("w:type")) or "").lower() != "paragraph":
            continue
        cur = st
        seen: Set[str] = set()
        has_lvl = False
        while cur is not None and cur.name not in seen:
            seen.add(cur.name)
            ppr = cur.element.find(qn("w:pPr"))
            ol = ppr.find(qn("w:outlineLvl")) if ppr is not None else None
            if ol is not None:
                val = (ol.get(qn("w:val")) or "").strip()
                has_lvl = (val != "9")
                break
            cur = getattr(cur, "base_style", None)
        if has_lvl and st.style_id:
            outline_ids.add(st.style_id.lower())
    return outline_ids


def _paragraph_has_text_or_media(p_el) -> bool:
    """Return True only if paragraph contains visible <w:t> text, images, or math
    (intentionally ignoring <w:fldChar> / <w:instrText> so field-end paragraphs
    with no visible text cannot remain collapsible headings)."""
    for tag in ("w:drawing", "w:pict", "w:object"):
        if p_el.find(".//" + qn(tag)) is not None:
            return True
    if p_el.find(f".//{{{MATH_NS}}}oMath") is not None or p_el.find(f".//{{{MATH_NS}}}oMathPara") is not None:
        return True
    txt = "".join(t.text or "" for t in p_el.findall(".//" + qn("w:t")))
    txt = txt.replace("\u200b", "").replace("\ufeff", "").replace("\u00a0", "")
    return bool(txt.strip())


def _is_collapsible_heading_p(p_el, outline_style_ids: Optional[Set[str]] = None) -> bool:
    """Return True if paragraph has an active <w:outlineLvl> (< 9) or a Heading/outline style."""
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        return False
    ol = ppr.find(qn("w:outlineLvl"))
    if ol is not None:
        val = (ol.get(qn("w:val")) or "").strip()
        if val != "9":
            return True
    pstyle = ppr.find(qn("w:pStyle"))
    if pstyle is not None:
        val = (pstyle.get(qn("w:val")) or "").lower()
        if val.startswith("heading") or (outline_style_ids and val in outline_style_ids):
            return True
    return False


def _strip_heading_traits(p_el, outline_style_ids: Optional[Set[str]] = None) -> None:
    """Strip outline level, numbering, and Heading/outline style from an empty paragraph."""
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        return
    for tag in ("w:outlineLvl", "w:numPr"):
        for old in list(ppr.findall(qn(tag))):
            ppr.remove(old)
    pstyle = ppr.find(qn("w:pStyle"))
    if pstyle is not None:
        val = (pstyle.get(qn("w:val")) or "").lower()
        if val.startswith("heading") or (outline_style_ids and val in outline_style_ids):
            ppr.remove(pstyle)


def cleanup_empty_headings_and_breaks(doc: Document, front_start_el=None) -> int:
    """
    Eliminate stray empty collapsible headings (which create blank Navigation Pane
    entries and extra whitespace/blank pages) and redundant empty page-break paragraphs,
    including empty paragraphs that carry <w:fldChar> (e.g., List of Tables field-end
    paragraphs) or live inside <w:sdt> content controls.
    """
    body = doc.element.body
    outline_style_ids = get_styles_with_outline_lvl(doc)
    passed_front = front_start_el is None
    cleaned = 0

    for child in list(body):
        if child is front_start_el:
            passed_front = True

        # Also clean empty collapsible headings nested inside <w:sdt> (ToC / LoF / LoT)
        if child.tag == qn("w:sdt"):
            for p_el in list(child.findall(".//" + qn("w:p"))):
                if _paragraph_has_text_or_media(p_el):
                    continue
                if _is_collapsible_heading_p(p_el, outline_style_ids):
                    _strip_heading_traits(p_el, outline_style_ids)
                    cleaned += 1
            continue

        if child.tag != qn("w:p"):
            continue
        if _paragraph_has_text_or_media(child):
            continue

        ppr = child.find(qn("w:pPr"))
        has_sect_pr = (ppr is not None and ppr.find(qn("w:sectPr")) is not None)
        has_field = (
            child.find(".//" + qn("w:fldChar")) is not None
            or child.find(".//" + qn("w:fldSimple")) is not None
        )
        is_heading = _is_collapsible_heading_p(child, outline_style_ids)
        has_inline_pb = any(
            br.get(qn("w:type")) == "page" for br in child.findall(".//" + qn("w:br"))
        )

        if has_sect_pr:
            if is_heading or has_inline_pb:
                collapse_section_break_carrier(child, outline_style_ids)
                cleaned += 1
            continue

        if not passed_front:
            if is_heading:
                _strip_heading_traits(child, outline_style_ids)
                cleaned += 1
            continue

        nxt = child.getnext()
        nxt_p = None
        if nxt is not None:
            nxt_p = nxt if nxt.tag == qn("w:p") else nxt.find(".//" + qn("w:p"))
        nxt_has_pbb = (
            nxt_p is not None
            and nxt_p.find(qn("w:pPr") + "/" + qn("w:pageBreakBefore")) is not None
        )

        if has_field:
            # Preserve the paragraph so Word fields (like LIST OF TABLES) stay intact,
            # but strip its collapsible heading traits and any redundant page break.
            if is_heading:
                _strip_heading_traits(child, outline_style_ids)
                cleaned += 1
            if has_inline_pb and nxt_has_pbb:
                strip_page_breaks_in_element(child)
                cleaned += 1
            continue

        if is_heading:
            if has_inline_pb and nxt_p is not None and not nxt_has_pbb:
                set_page_break_before(nxt_p)
            body.remove(child)
            cleaned += 1
        elif has_inline_pb and nxt_has_pbb:
            # Redundant empty page-break paragraph right before a pageBreakBefore heading
            body.remove(child)
            cleaned += 1

    return cleaned


def set_outline_level(p_el, level: int) -> None:
    """Attach <w:outlineLvl w:val="level"/> without <w:numPr> so Appendix A/B
    appear cleanly indented in Word's Table of Contents with zero 6.2.1 numbering."""
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        p_el.insert(0, ppr)
    for old in list(ppr.findall(qn("w:outlineLvl"))):
        ppr.remove(old)
    ppr.append(parse_xml(f'<w:outlineLvl {nsdecls("w")} w:val="{level}"/>'))


def remap_pandoc_styles(
    src_doc: Document,
    target_styles: Set[str],
    body_style: str,
    caption_style: Optional[str],
    h1_style: str,
    h2_style: Optional[str],
    h3_style: Optional[str],
    body_font: str,
    use_styleref_captions: bool = True,
    is_appendix: bool = False,
    add_chapter_pagebreaks: bool = False,
) -> None:
    src_style_names = {s.name for s in src_doc.styles}
    style_map: Dict[str, str] = {
        "First Paragraph": body_style,
        "Body Text": body_style,
        "Normal": body_style,
        "Compact": body_style,
        "Heading 1": h1_style,
    }
    if h2_style:
        style_map["Heading 2"] = h2_style
    if h3_style:
        style_map["Heading 3"] = h3_style

    caption_rx = re.compile(r"^(Table|Figure)\s+([A-Z0-9]+)\.(\d+)[.:]\s+")
    note_rx = re.compile(r"^(Note:|Source:)", flags=re.IGNORECASE)
    seq_seen_chap: Set[Tuple[str, str]] = set()
    h1_seen = 0

    for p in src_doc.paragraphs:
        sname = p.style.name if p.style else ""
        txt = p.text.strip()
        cap_match = caption_rx.match(txt)
        has_drawing = p._p.find(".//" + qn("w:drawing")) is not None

        if is_appendix and sname in ("Heading 2", "Heading 3"):
            if body_style in src_style_names:
                p.style = src_doc.styles[body_style]
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.keep_together = True
            set_outline_level(p._p, 1 if sname == "Heading 2" else 2)
            for r in p.runs:
                r.bold = True
                r.font.name = body_font
                r.font.size = Pt(13)
        elif has_drawing:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.keep_with_next = True
        elif cap_match:
            label, chap_str, num_str = cap_match.group(1), cap_match.group(2), cap_match.group(3)
            if caption_style and caption_style in target_styles and caption_style in src_style_names:
                p.style = src_doc.styles[caption_style]
            elif body_style in src_style_names:
                p.style = src_doc.styles[body_style]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8 if label == "Table" else 4)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.keep_with_next = (label == "Table")
            key = (label, chap_str)
            reset_seq = (not use_styleref_captions) and (key not in seq_seen_chap)
            seq_seen_chap.add(key)
            convert_paragraph_to_native_caption(
                p,
                label=label,
                chap_str=chap_str,
                num_str=num_str,
                font_name=body_font,
                use_styleref=use_styleref_captions,
                reset_seq=reset_seq,
                caption_pt=11.5,
            )
        elif note_rx.match(txt):
            if body_style in src_style_names:
                p.style = src_doc.styles[body_style]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.widow_control = True
            for r in p.runs:
                r.italic = True
                r.font.name = body_font
                r.font.size = Pt(10.5)
        elif sname in style_map:
            dst_name = style_map[sname]
            if dst_name in target_styles and dst_name in src_style_names:
                p.style = src_doc.styles[dst_name]
            if sname == "Heading 1":
                h1_seen += 1
                if add_chapter_pagebreaks and h1_seen > 1:
                    set_page_break_before(p._p)
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.keep_together = True
            elif sname in ("Heading 2", "Heading 3"):
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.keep_together = True
            else:
                p.paragraph_format.widow_control = True
        else:
            if any(k in sname.lower() for k in ("heading", "title")):
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.keep_together = True
            else:
                p.paragraph_format.widow_control = True

        for r in p.runs:
            if "\u200b" in r.text:
                r.text = r.text.replace("\u200b", "")
            if r.style and r.style.name == "Verbatim Char":
                r.style = None
                r.font.name = "Consolas"
                r.font.size = Pt(10.5)

    for tbl in src_doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    if body_style in src_style_names:
                        p.style = src_doc.styles[body_style]
                    for r in p.runs:
                        if "\u200b" in r.text:
                            r.text = r.text.replace("\u200b", "")
                        if r.style and r.style.name == "Verbatim Char":
                            r.style = None
                        r.font.name = body_font


def apply_fixed_column_widths(tbl, usable_twips: int, ratios: List[float]) -> None:
    """Assign exact twip column widths via w:tblGrid and per-cell w:tcW."""
    total_r = sum(ratios)
    col_twips = [int(round(usable_twips * (r / total_r))) for r in ratios]
    col_twips[-1] += usable_twips - sum(col_twips)

    tbl_el = tbl._tbl
    old_grid = tbl_el.find(qn("w:tblGrid"))
    if old_grid is not None:
        tbl_el.remove(old_grid)
    grid_xml = f'<w:tblGrid {nsdecls("w")}>' + "".join(
        f'<w:gridCol w:w="{w}"/>' for w in col_twips
    ) + "</w:tblGrid>"
    tbl_pr = tbl_el.tblPr
    tbl_pr.addnext(parse_xml(grid_xml))

    for row in tbl.rows:
        for c_idx, cell in enumerate(row.cells):
            if c_idx >= len(col_twips):
                continue
            tc_pr = cell._tc.get_or_add_tcPr()
            old_tcw = tc_pr.find(qn("w:tcW"))
            if old_tcw is not None:
                tc_pr.remove(old_tcw)
            tc_pr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{col_twips[c_idx]}" w:type="dxa"/>'))


def style_academic_tables(doc: Document, usable_twips: int, body_font: str) -> None:
    num_cell_rx = re.compile(
        r"^[+\-\u2212–—]?\d[\d.,]*(?:\s*[–—\-/]\s*[+\-\u2212–—]?\d[\d.,]*)*%?$"
        r"|^[—\-]$|^\[.+\]$|^[0-9a-f]{12}$"
    )

    for tbl in doc.tables:
        n_cols = len(tbl.columns)
        header_texts = [c.text.strip().lower() for c in tbl.rows[0].cells] if tbl.rows else []

        col_ratios: Optional[List[float]] = None
        if n_cols == 10:
            # Tables 5.1 & 5.2 (CAFA5 CNN-only & Hybrid)
            font_pt = 8.5
            pad_lr = 45
            col_ratios = [0.31] + [0.69 / 9.0] * 9
        elif n_cols == 7:
            # Tables 5.3, 5.4, 5.5, 5.6 (Class AUROC, Freq Bins, Tier-3 Controls, Strict Closure)
            font_pt = 8.5
            pad_lr = 45
            col_ratios = [0.32] + [0.68 / 6.0] * 6
        elif n_cols == 6 and any("stage 1" in h for h in header_texts):
            # Table 4.4 (Stage 1 frozen-feature ablation)
            font_pt = 8.5
            pad_lr = 45
            col_ratios = [0.24, 0.12, 0.12, 0.12, 0.12, 0.28]
        elif n_cols == 6:
            # Table 3.1 (Geometric diagnostics of GO embeddings)
            font_pt = 9.0
            pad_lr = 50
            col_ratios = [0.19, 0.27, 0.14, 0.13, 0.13, 0.14]
        elif n_cols == 5 and any("metadata" in h for h in header_texts):
            font_pt = 9.0
            pad_lr = 55
            col_ratios = [0.36, 0.40, 0.08, 0.08, 0.08]
        elif n_cols == 4 and any("α" in h or "alpha" in h for h in header_texts):
            # Table A.1 (Validation-tuned hybrid blending weights across 14 variants)
            font_pt = 9.5
            pad_lr = 70
            col_ratios = [0.61, 0.13, 0.13, 0.13]
        elif n_cols == 3 and any("sha-256" in h for h in header_texts):
            # Table B.2 (SHA-256 checksums of core artifacts)
            font_pt = 8.5
            pad_lr = 50
            col_ratios = [0.43, 0.17, 0.40]
        elif n_cols == 2 and any("script" in h for h in header_texts):
            # Table B.1 (Repository scripts & pipeline roles)
            font_pt = 9.5
            pad_lr = 65
            col_ratios = [0.27, 0.73]
        elif n_cols >= 6:
            font_pt = 9.0
            pad_lr = 55
        else:
            font_pt = 10.0
            pad_lr = 80

        tbl_pr = tbl._tbl.tblPr
        if tbl_pr is None:
            tbl_pr = OxmlElement("w:tblPr")
            tbl._tbl.insert(0, tbl_pr)

        for tag in ("w:tblW", "w:tblLayout", "w:tblBorders", "w:tblCellMar"):
            old = tbl_pr.find(qn(tag))
            if old is not None:
                tbl_pr.remove(old)

        layout_type = "fixed" if col_ratios is not None else "autofit"
        tbl_pr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{usable_twips}" w:type="dxa"/>'))
        tbl_pr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="{layout_type}"/>'))
        tbl_pr.append(
            parse_xml(
                f'<w:tblBorders {nsdecls("w")}>'
                '  <w:top w:val="single" w:sz="8" w:space="0" w:color="1F2937"/>'
                '  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="1F2937"/>'
                '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
                '  <w:left w:val="none"/>'
                '  <w:right w:val="none"/>'
                '  <w:insideV w:val="none"/>'
                "</w:tblBorders>"
            )
        )
        tbl_pr.append(
            parse_xml(
                f'<w:tblCellMar {nsdecls("w")}>'
                f'  <w:top w:w="48" w:type="dxa"/>'
                f'  <w:bottom w:w="48" w:type="dxa"/>'
                f'  <w:left w:w="{pad_lr}" w:type="dxa"/>'
                f'  <w:right w:w="{pad_lr}" w:type="dxa"/>'
                "</w:tblCellMar>"
            )
        )

        if col_ratios is not None:
            apply_fixed_column_widths(tbl, usable_twips, col_ratios)

        for r_idx, row in enumerate(tbl.rows):
            tr_pr = row._tr.get_or_add_trPr()
            if tr_pr.find(qn("w:cantSplit")) is None:
                tr_pr.append(OxmlElement("w:cantSplit"))
            if r_idx == 0 and tr_pr.find(qn("w:tblHeader")) is None:
                tr_pr.append(OxmlElement("w:tblHeader"))

            for c_idx, cell in enumerate(row.cells):
                tc_pr = cell._tc.get_or_add_tcPr()
                if r_idx == 0:
                    old_shd = tc_pr.find(qn("w:shd"))
                    if old_shd is not None:
                        tc_pr.remove(old_shd)
                    tc_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F1F5F9"/>'))

                cell_txt = cell.text.strip()
                is_sha_hdr = (r_idx == 0 and c_idx == 1 and "sha-256" in cell_txt.lower())
                is_stage1_num_hdr = (
                    r_idx == 0
                    and n_cols == 6
                    and any("stage 1" in h for h in header_texts)
                    and 1 <= c_idx <= 4
                )
                is_numeric = c_idx > 0 and (
                    (r_idx == 0 and n_cols >= 7)
                    or is_sha_hdr
                    or is_stage1_num_hdr
                    or bool(num_cell_rx.match(cell_txt))
                )
                for p in cell.paragraphs:
                    pf = p.paragraph_format
                    pf.space_before = Pt(0)
                    pf.space_after = Pt(1)
                    pf.line_spacing = 1.08
                    pf.first_line_indent = Pt(0)
                    pf.left_indent = Pt(0)
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if is_numeric else WD_ALIGN_PARAGRAPH.LEFT
                    for run in p.runs:
                        run.font.name = body_font
                        run.font.size = Pt(font_pt)
                        if r_idx == 0:
                            run.bold = True


def migrate_images_and_clone_elements(
    target_doc: Document,
    source_doc: Document,
) -> List:
    """
    Deep-copy XML body elements from source_doc, migrating both:
      1. Embedded figure image parts (r:embed relationships -> target_doc.part)
      2. Bullet/numbered list numbering definitions (word/numbering.xml)
    """
    cloned_elements = [
        copy.deepcopy(el)
        for el in source_doc.element.body
        if el.tag != qn("w:sectPr")
    ]

    r_embed_attr = qn("r:embed")
    rel_map: Dict[str, str] = {}
    for el in cloned_elements:
        for blip in el.findall(".//" + qn("a:blip")):
            old_rid = blip.get(r_embed_attr)
            if not old_rid:
                continue
            if old_rid not in rel_map:
                rel = source_doc.part.rels.get(old_rid)
                if rel is not None:
                    new_rid = target_doc.part.relate_to(rel.target_part, rel.reltype)
                    rel_map[old_rid] = new_rid
            if old_rid in rel_map:
                blip.set(r_embed_attr, rel_map[old_rid])

    referenced_num_ids: Set[int] = set()
    for el in cloned_elements:
        for num_id_el in el.findall(".//" + qn("w:numPr") + "/" + qn("w:numId")):
            val = num_id_el.get(qn("w:val"))
            if val is not None and val.isdigit() and int(val) > 0:
                referenced_num_ids.add(int(val))

    if not referenced_num_ids:
        return cloned_elements

    try:
        src_num_root = source_doc.part.numbering_part.element
        dst_num_root = target_doc.part.numbering_part.element
    except Exception:
        return cloned_elements

    existing_abs = [
        int(x.get(qn("w:abstractNumId")))
        for x in dst_num_root.findall(qn("w:abstractNum"))
        if (x.get(qn("w:abstractNumId")) or "").isdigit()
    ]
    existing_nums = [
        int(x.get(qn("w:numId")))
        for x in dst_num_root.findall(qn("w:num"))
        if (x.get(qn("w:numId")) or "").isdigit()
    ]
    next_abs_id = (max(existing_abs) + 1) if existing_abs else 1
    next_num_id = (max(existing_nums) + 1) if existing_nums else 1

    src_abs_by_id = {
        int(x.get(qn("w:abstractNumId"))): x
        for x in src_num_root.findall(qn("w:abstractNum"))
        if (x.get(qn("w:abstractNumId")) or "").isdigit()
    }
    src_num_by_id = {
        int(x.get(qn("w:numId"))): x
        for x in src_num_root.findall(qn("w:num"))
        if (x.get(qn("w:numId")) or "").isdigit()
    }

    abs_remap: Dict[int, int] = {}
    num_remap: Dict[int, int] = {}
    first_dst_num = dst_num_root.find(qn("w:num"))

    for old_num_id in sorted(referenced_num_ids):
        src_num = src_num_by_id.get(old_num_id)
        if src_num is None:
            continue
        abs_ref = src_num.find(qn("w:abstractNumId"))
        if abs_ref is None or not (abs_ref.get(qn("w:val")) or "").isdigit():
            continue
        old_abs_id = int(abs_ref.get(qn("w:val")))

        if old_abs_id not in abs_remap:
            src_abs = src_abs_by_id.get(old_abs_id)
            if src_abs is None:
                continue
            new_abs = copy.deepcopy(src_abs)
            new_abs.set(qn("w:abstractNumId"), str(next_abs_id))
            for pstyle in new_abs.findall(".//" + qn("w:pStyle")):
                pstyle.getparent().remove(pstyle)
            if first_dst_num is not None:
                first_dst_num.addprevious(new_abs)
            else:
                dst_num_root.append(new_abs)
            abs_remap[old_abs_id] = next_abs_id
            next_abs_id += 1

        new_num = copy.deepcopy(src_num)
        new_num.set(qn("w:numId"), str(next_num_id))
        new_abs_ref = new_num.find(qn("w:abstractNumId"))
        if new_abs_ref is not None:
            new_abs_ref.set(qn("w:val"), str(abs_remap[old_abs_id]))
        dst_num_root.append(new_num)
        num_remap[old_num_id] = next_num_id
        next_num_id += 1

    for el in cloned_elements:
        for num_id_el in el.findall(".//" + qn("w:numPr") + "/" + qn("w:numId")):
            val = num_id_el.get(qn("w:val"))
            if val is not None and val.isdigit() and int(val) in num_remap:
                num_id_el.set(qn("w:val"), str(num_remap[int(val)]))

    return cloned_elements


def insert_list_of_abbreviations(
    master_doc: Document,
    abs_heading_el,
    usable_twips: int,
    body_font: str,
) -> None:
    """Insert a compact single-page alphabetical LIST OF ABBREVIATIONS before ABSTRACT."""
    if abs_heading_el is None:
        return
    if find_real_paragraph(master_doc, r"^LIST OF ABBREVIATIONS$", start_idx=0) is not None:
        return

    heading_clone = copy.deepcopy(abs_heading_el)
    for child in list(heading_clone):
        if child.tag != qn("w:pPr"):
            heading_clone.remove(child)
    heading_clone.append(
        parse_xml(
            f'<w:r {nsdecls("w")}><w:rPr><w:rFonts w:ascii="{body_font}" w:hAnsi="{body_font}"/>'
            '<w:b/></w:rPr><w:t>LIST OF ABBREVIATIONS</w:t></w:r>'
        )
    )
    strip_page_breaks_in_element(heading_clone)
    strip_page_breaks_in_element(abs_heading_el)
    set_page_break_before(heading_clone)
    set_page_break_before(abs_heading_el)

    tmp_doc = Document()
    tbl = tmp_doc.add_table(rows=len(ABBREVIATIONS) + 1, cols=2)
    tbl.rows[0].cells[0].text = "Abbreviation"
    tbl.rows[0].cells[1].text = "Full Term"
    for idx, (abbr, full) in enumerate(ABBREVIATIONS, start=1):
        tbl.rows[idx].cells[0].text = abbr
        if "λ_lap" in full:
            p_cell = tbl.rows[idx].cells[1].paragraphs[0]
            before, after = full.split("λ_lap", 1)
            p_cell.add_run(before + "λ")
            r_sub = p_cell.add_run("lap")
            r_sub.font.subscript = True
            p_cell.add_run(after)
        else:
            tbl.rows[idx].cells[1].text = full
    style_academic_tables(tmp_doc, usable_twips=usable_twips, body_font=body_font)
    apply_fixed_column_widths(tbl, usable_twips, [0.22, 0.78])

    tbl_pr = tbl._tbl.tblPr
    old_mar = tbl_pr.find(qn("w:tblCellMar"))
    if old_mar is not None:
        tbl_pr.remove(old_mar)
    tbl_pr.append(
        parse_xml(
            f'<w:tblCellMar {nsdecls("w")}>'
            '  <w:top w:w="8" w:type="dxa"/>'
            '  <w:bottom w:w="8" w:type="dxa"/>'
            '  <w:left w:w="80" w:type="dxa"/>'
            '  <w:right w:w="80" w:type="dxa"/>'
            "</w:tblCellMar>"
        )
    )
    for row in tbl.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                for run in p.runs:
                    run.font.size = Pt(8.0)

    abs_heading_el.addprevious(heading_clone)
    abs_heading_el.addprevious(copy.deepcopy(tbl._tbl))


def collapse_section_break_carrier(p_el, outline_style_ids: Optional[Set[str]] = None) -> None:
    """Minimize an emptied paragraph carrying <w:sectPr> and strip heading/break traits
    so it never renders as a collapsible heading or creates an extra blank page."""
    strip_page_breaks_in_element(p_el)
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        return
    for tag in ("w:spacing", "w:rPr", "w:outlineLvl", "w:pageBreakBefore", "w:numPr"):
        for old in list(ppr.findall(qn(tag))):
            ppr.remove(old)
    pstyle = ppr.find(qn("w:pStyle"))
    if pstyle is not None:
        val = (pstyle.get(qn("w:val")) or "").lower()
        if val.startswith("heading") or (outline_style_ids and val in outline_style_ids):
            ppr.remove(pstyle)
    ppr.insert(0, parse_xml(f'<w:spacing {nsdecls("w")} w:before="0" w:after="0" w:line="24" w:lineRule="exact"/>'))
    ppr.insert(1, parse_xml(f'<w:rPr {nsdecls("w")}><w:sz w:val="2"/><w:szCs w:val="2"/></w:rPr>'))


def splice_between_elements(
    parent_body,
    start_el,
    end_el,
    replacement_elements: List,
    keep_start: bool = False,
) -> None:
    children = list(parent_body)
    in_range = False
    to_remove = []
    sect_carriers = []
    insert_before = end_el if end_el is not None else parent_body.find(qn("w:sectPr"))

    for child in children:
        if child is start_el:
            in_range = True
            if keep_start:
                continue
        if child is end_el:
            break
        if in_range and child.tag != qn("w:sectPr"):
            has_sect_pr = child.find(qn("w:pPr") + "/" + qn("w:sectPr")) is not None
            if has_sect_pr:
                for sub in list(child):
                    if sub.tag != qn("w:pPr"):
                        child.remove(sub)
                sect_carriers.append(child)
                if len(sect_carriers) == 1:
                    insert_before = child
            else:
                to_remove.append(child)

    for el in to_remove:
        parent_body.remove(el)

    for el in replacement_elements:
        if insert_before is not None:
            insert_before.addprevious(el)
        else:
            parent_body.append(el)

    # Prefer attaching the section break directly onto the last inserted paragraph
    # (ECMA-376 standard) so zero empty carrier paragraph remains to spill onto a blank page.
    if (
        len(sect_carriers) == 1
        and replacement_elements
        and replacement_elements[-1].tag == qn("w:p")
    ):
        last_p = replacement_elements[-1]
        carrier = sect_carriers[0]
        carrier_ppr = carrier.find(qn("w:pPr"))
        sect_pr = carrier_ppr.find(qn("w:sectPr")) if carrier_ppr is not None else None
        if sect_pr is not None and last_p.find(qn("w:pPr") + "/" + qn("w:sectPr")) is None:
            carrier_ppr.remove(sect_pr)
            last_ppr = last_p.find(qn("w:pPr"))
            if last_ppr is None:
                last_ppr = OxmlElement("w:pPr")
                last_p.insert(0, last_ppr)
            ppr_change = last_ppr.find(qn("w:pPrChange"))
            if ppr_change is not None:
                ppr_change.addprevious(sect_pr)
            else:
                last_ppr.append(sect_pr)
            parent_body.remove(carrier)
            sect_carriers.clear()

    for carrier in sect_carriers:
        collapse_section_break_carrier(carrier)


def configure_update_fields_on_open(doc: Document, enable: bool = False) -> None:
    """Control Word's updateFields flag (off by default to prevent startup dialog popup)."""
    settings = doc.settings.element
    for old in list(settings.findall(qn("w:updateFields"))):
        settings.remove(old)
    if enable:
        settings.append(parse_xml(f'<w:updateFields {nsdecls("w")} w:val="true"/>'))


def build_thesis(args: argparse.Namespace) -> None:
    require_docx_dependencies()
    resolved_pandoc = detect_native_pandoc(args.pandoc_bin)
    args.pandoc_bin = resolved_pandoc
    master_doc = Document(str(args.template))
    typo_fixes = fix_uit_template_typos(master_doc)
    if typo_fixes:
        print(f"[INFO] Fixed {typo_fixes} inherited UIT template typo(s) on cover/committee pages.")

    info = detect_template_layout(
        master_doc,
        body_anchor=args.body_anchor,
        h1_override=args.heading1_style,
        h2_override=args.heading2_style,
        h3_override=args.heading3_style,
    )
    target_font = info["body_font"] if args.keep_template_fonts else args.font

    print("[INFO] Detected UIT Template Configuration:")
    print(f"       ACK idx={info['ack_idx']} | ABSTRACT idx={info['abs_idx']} | Body start idx={info['body_idx']} | REFERENCES idx={info['ref_idx']} | APPENDICES idx={info['app_idx']}")
    print(f"       Styles: Body='{info['main_body_style']}' ({target_font}), Caption='{info['caption_style']}', H1='{info['h1_style']}', H2='{info['h2_style']}', H3='{info['h3_style']}'")

    strip_h1 = False if args.keep_heading_numbers else info["h1_auto_num"]
    strip_h2 = False if args.keep_heading_numbers else info["h2_auto_num"]
    strip_h3 = False if args.keep_heading_numbers else info["h3_auto_num"]

    do_update_ack = args.update_acknowledgments or args.update_abstract
    ack_md, abstract_md, chapters_md, references_md, appendices_md, warnings = prepare_markdown_sections(
        chapter_paths=args.chapters,
        extract_acknowledgments=do_update_ack,
        extract_abstract=args.update_abstract,
        strip_h1=strip_h1,
        strip_h2=strip_h2,
        strip_h3=strip_h3,
        alphas_dir=args.alphas_dir,
        sort_refs_alpha=args.sort_refs_alpha,
        allow_missing_figures=args.allow_missing_figures,
    )
    for w in warnings:
        print(f"[AUDIT WARN] {w}")

    target_style_names = {s.name for s in master_doc.styles}
    body_el = master_doc.element.body
    resource_dir = args.chapters[0].parent.resolve()

    ack_heading_el = master_doc.paragraphs[info["ack_idx"]]._p if info["ack_idx"] is not None else None
    ack_end_el = find_ack_end_element(ack_heading_el)
    abs_heading_el = master_doc.paragraphs[info["abs_idx"]]._p if info["abs_idx"] is not None else None
    body_start_el = master_doc.paragraphs[info["body_idx"]]._p
    ref_heading_el = master_doc.paragraphs[info["ref_idx"]]._p if info["ref_idx"] is not None else None
    app_heading_el = master_doc.paragraphs[info["app_idx"]]._p if info["app_idx"] is not None else None

    has_ref_sect_break = has_section_break_between(body_el, body_start_el, ref_heading_el)
    has_app_sect_break = has_section_break_between(body_el, ref_heading_el, app_heading_el)

    if ref_heading_el is not None:
        strip_page_breaks_in_element(ref_heading_el)
        if has_ref_sect_break:
            clear_page_break_before(ref_heading_el)
        else:
            set_page_break_before(ref_heading_el)

    if app_heading_el is not None:
        strip_page_breaks_in_element(app_heading_el)
        if has_app_sect_break:
            clear_page_break_before(app_heading_el)
        else:
            set_page_break_before(app_heading_el)

    if not args.no_abbreviations and abs_heading_el is not None:
        insert_list_of_abbreviations(master_doc, abs_heading_el, info["usable_twips"], target_font)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        if do_update_ack and ack_md and ack_heading_el is not None and ack_end_el is not None:
            print("[0/4] Compiling ACKNOWLEDGMENTS via Pandoc and splicing into front matter...")
            has_ack_sect_break = has_section_break_between(body_el, ack_heading_el, ack_end_el)
            strip_page_breaks_in_element(ack_end_el)
            target_p = ack_end_el if ack_end_el.tag == qn("w:p") else ack_end_el.find(".//" + qn("w:p"))
            if has_ack_sect_break:
                clear_page_break_before(target_p)
            else:
                set_page_break_before(target_p)
            ack_docx_path = tmp / "acknowledgments.docx"
            compile_markdown_with_pandoc(ack_md, args.template, ack_docx_path, resource_dir, args.pandoc_bin)
            ack_doc = Document(str(ack_docx_path))
            remap_pandoc_styles(
                ack_doc, target_style_names, info["abstract_body_style"], info["caption_style"],
                info["h1_style"], info["h2_style"], info["h3_style"], target_font,
            )
            ack_elements = migrate_images_and_clone_elements(master_doc, ack_doc)
            splice_between_elements(body_el, ack_heading_el, ack_end_el, ack_elements, keep_start=True)

        if args.update_abstract and abstract_md and abs_heading_el is not None:
            print("[1/4] Compiling ABSTRACT via Pandoc and splicing into front matter...")
            abs_docx_path = tmp / "abstract.docx"
            compile_markdown_with_pandoc(abstract_md, args.template, abs_docx_path, resource_dir, args.pandoc_bin)
            abs_doc = Document(str(abs_docx_path))
            remap_pandoc_styles(
                abs_doc, target_style_names, info["abstract_body_style"], info["caption_style"],
                info["h1_style"], info["h2_style"], info["h3_style"], target_font,
            )
            abs_elements = migrate_images_and_clone_elements(master_doc, abs_doc)
            splice_between_elements(body_el, abs_heading_el, body_start_el, abs_elements, keep_start=True)

        print("[2/4] Compiling Chapters 1-6 (native OMML math, SEQ captions, figures, tables)...")
        chap_docx_path = tmp / "chapters.docx"
        compile_markdown_with_pandoc(chapters_md, args.template, chap_docx_path, resource_dir, args.pandoc_bin)
        chap_doc = Document(str(chap_docx_path))
        remap_pandoc_styles(
            chap_doc, target_style_names, info["main_body_style"], info["caption_style"],
            info["h1_style"], info["h2_style"], info["h3_style"], target_font,
            use_styleref_captions=True,
            add_chapter_pagebreaks=not info["h1_page_break"],
        )
        style_academic_tables(chap_doc, usable_twips=info["usable_twips"], body_font=target_font)
        clamp_drawing_widths(chap_doc, max_width_emu=int(info["usable_emu"] * 0.99))
        chap_elements = migrate_images_and_clone_elements(master_doc, chap_doc)
        splice_between_elements(body_el, body_start_el, ref_heading_el, chap_elements, keep_start=False)

        if references_md:
            print("[3/4] Compiling IEEE References under template REFERENCES...")
            ref_docx_path = tmp / "references.docx"
            compile_markdown_with_pandoc(references_md, args.template, ref_docx_path, resource_dir, args.pandoc_bin)
            ref_doc = Document(str(ref_docx_path))
            remap_pandoc_styles(
                ref_doc, target_style_names, info["main_body_style"], info["caption_style"],
                info["h1_style"], info["h2_style"], info["h3_style"], target_font,
            )
            for p in ref_doc.paragraphs:
                pf = p.paragraph_format
                pf.left_indent = Pt(24)
                pf.first_line_indent = Pt(-24)
                pf.space_after = Pt(4)
                pf.widow_control = True
            ref_elements = migrate_images_and_clone_elements(master_doc, ref_doc)
            if ref_heading_el is not None:
                splice_between_elements(body_el, ref_heading_el, app_heading_el, ref_elements, keep_start=True)

        if appendices_md and app_heading_el is not None:
            print("[4/4] Compiling Appendices under template APPENDICES...")
            app_docx_path = tmp / "appendices.docx"
            compile_markdown_with_pandoc(appendices_md, args.template, app_docx_path, resource_dir, args.pandoc_bin)
            app_doc = Document(str(app_docx_path))
            remap_pandoc_styles(
                app_doc, target_style_names, info["main_body_style"], info["caption_style"],
                info["h1_style"], info["h2_style"], info["h3_style"], target_font,
                use_styleref_captions=False, is_appendix=True,
            )
            style_academic_tables(app_doc, usable_twips=info["usable_twips"], body_font=target_font)
            clamp_drawing_widths(app_doc, max_width_emu=int(info["usable_emu"] * 0.99))
            app_elements = migrate_images_and_clone_elements(master_doc, app_doc)
            splice_between_elements(body_el, app_heading_el, None, app_elements, keep_start=True)

    cleaned_empty = cleanup_empty_headings_and_breaks(master_doc, front_start_el=ack_heading_el)
    if cleaned_empty:
        print(f"[INFO] Removed/cleaned {cleaned_empty} stray blank collapsible heading(s) or redundant break(s).")

    h1_spacing_fixes = fix_heading_numbering_spacing(master_doc, h1_style=info["h1_style"])
    if h1_spacing_fixes:
        print(f"[INFO] Normalized Heading 1 numbering suffix to a single space ({h1_spacing_fixes} level(s)).")

    if not args.keep_template_fonts:
        fcounts = enforce_uniform_font(master_doc, font_name=target_font)
        print(
            f"[INFO] Enforced uniform '{target_font}' across document "
            f"(theme={fcounts['theme']}, styles={fcounts['styles']}, "
            f"numbering={fcounts['numbering']}, runs={fcounts['runs']}; "
            "preserved Consolas & Cambria Math)."
        )

    configure_update_fields_on_open(master_doc, enable=args.prompt_update_fields)
    master_doc.save(str(args.output))
    print(f"\n[OK] Successfully built UIT-formatted thesis -> {args.output}")
    print("Next step in Microsoft Word:")
    print("  Open the file (no startup popup), press Ctrl+A then F9 once (Update entire table) to populate ToC, List of Figures, and List of Tables, then press Ctrl+S.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_template = Path("thesis_paper/Draft thesis.docx")
    if not default_template.is_file() and (script_dir / "Draft thesis.docx").is_file():
        default_template = script_dir / "Draft thesis.docx"

    default_chapters = [
        script_dir / "chapter1_abstract_and_intro.md",
        script_dir / "chapter2_overview_and_literature_review.md",
        script_dir / "chapter3_methodology_and_setup.md",
        script_dir / "chapter5_results_discussion_conclusion.md",
    ]

    ap = argparse.ArgumentParser(
        description="Build a UIT-formatted Word thesis (.docx) from Markdown chapters while preserving all template styles."
    )
    ap.add_argument("--template", type=Path, default=default_template, help="Path to UIT template .docx (default: thesis_paper/Draft thesis.docx).")
    ap.add_argument("--output", type=Path, default=Path("LuuMinhChu_Capstone_Thesis_2026.docx"), help="Output .docx path.")
    ap.add_argument(
        "--chapters",
        type=Path,
        nargs="*",
        default=default_chapters,
        help="Ordered list of Markdown chapter files.",
    )
    ap.add_argument(
        "--body-anchor",
        type=str,
        default=r"^(?:\d+[.\s]+)?(Introduction|Chapter\s+1\b)",
        help="Regex matching first real body heading AFTER Abstract.",
    )
    ap.add_argument("--update-abstract", action="store_true", help="Replace template ABSTRACT (and ACKNOWLEDGMENTS if present) from Markdown.")
    ap.add_argument("--update-acknowledgments", action="store_true", help="Replace template ACKNOWLEDGMENTS with '# ACKNOWLEDGMENTS' from Markdown.")
    ap.add_argument("--allow-missing-figures", action="store_true", help="Allow building with placeholder warnings when figure PNGs are absent (default: fail fast).")
    ap.add_argument("--dry-run-sections", action="store_true", help="Validate Markdown splitting, ABSTRACT stripping, and figure existence without invoking Pandoc/docx.")
    ap.add_argument("--keep-heading-numbers", action="store_true", help="Keep manual heading numbers even if template auto-numbers.")
    ap.add_argument("--sort-refs-alpha", action="store_true", help="Sort IEEE references alphabetically by first author surname (per phu_luc_2) and remap all in-text [n] citations automatically.")
    ap.add_argument("--no-abbreviations", action="store_true", help="Skip inserting LIST OF ABBREVIATIONS before ABSTRACT.")
    ap.add_argument("--font", type=str, default="Times New Roman", help="Uniform thesis font enforced across theme, styles, numbering, and runs (default: Times New Roman).")
    ap.add_argument("--keep-template-fonts", action="store_true", help="Disable automatic uniform font normalization and keep the template's original theme/heading fonts.")
    ap.add_argument("--alphas-dir", type=Path, default=None, help="Optional path to metadata/ folder to auto-fill Appendix A hybrid alpha weights.")
    ap.add_argument("--prompt-update-fields", action="store_true", help="Enable Word updateFields=true (off by default to avoid startup popup).")
    ap.add_argument("--heading1-style", type=str, default=None, help="Override Heading 1 style name.")
    ap.add_argument("--heading2-style", type=str, default=None, help="Override Heading 2 style name.")
    ap.add_argument("--heading3-style", type=str, default=None, help="Override Heading 3 style name.")
    ap.add_argument("--pandoc-bin", type=str, default="pandoc", help="Path to native Linux/WSL2 pandoc executable.")
    ap.add_argument("--inspect-template", action="store_true", help="Inspect template anchors/styles/margins and exit.")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    if not args.chapters:
        sys.exit("ERROR: Provide at least one Markdown file via --chapters.")

    if args.dry_run_sections:
        _, _, chapters_md, references_md, appendices_md, warnings = prepare_markdown_sections(
            chapter_paths=args.chapters,
            extract_acknowledgments=args.update_acknowledgments or args.update_abstract,
            extract_abstract=args.update_abstract,
            strip_h1=True,
            strip_h2=True,
            strip_h3=True,
            alphas_dir=args.alphas_dir,
            sort_refs_alpha=args.sort_refs_alpha,
            allow_missing_figures=args.allow_missing_figures,
        )
        for w in warnings:
            print(f"[AUDIT WARN] {w}")
        first_h1 = next((ln for ln in chapters_md.splitlines() if ln.startswith("# ")), "")
        print(f"[DRY-RUN OK] First body H1='{first_h1}' | chapters_chars={len(chapters_md)} | "
              f"refs_present={references_md is not None} | app_present={appendices_md is not None}")
        return

    if not args.template.is_file():
        sys.exit(f"ERROR: Template file not found: {args.template}")

    if args.inspect_template:
        inspect_template(args.template, args.body_anchor)
        return

    try:
        build_thesis(args)
    except Exception as exc:
        sys.exit(f"BUILD FAILED: {exc}")


if __name__ == "__main__":
    main()