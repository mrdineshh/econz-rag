"""
src/output/one_pager_builder.py

One-page solution brief, built on the Econz DOCUMENT template.

The template supplies the brand (Poppins, the navy / blue / teal palette, the logo, the page setup and
the footer); the multi-page body is replaced by a single A4 page that carries, in order:

    value proposition  ->  solution components  ->  delivery phases  ->  outcomes  ->  contact

The content is the same grounded document content the document generator produced (short schema);
nothing is invented here. Because one page is the whole point, every block has a size budget and the
content is trimmed to a conservative height estimate before it is laid out.
"""
from __future__ import annotations

import re
import secrets
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src.generation.content_agent.template_resolver import ResolvedTemplate, TemplateResolver

_OUTPUT_DIR = Path(tempfile.gettempdir()) / "econz_docx_outputs"
_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Brand palette (read from the document template)
NAVY, BLUE, TEAL, GREY, WHITE = "001F3E", "0685C5", "189C9F", "5B6B7C", "FFFFFF"
SOFT, RULE = "F1EBDD", "D9D2C0"
FONT = "Poppins"

# Type scale for the page (points)
SIZE = {"title": 22, "subtitle": 11, "label": 8.5, "body": 10, "small": 9, "contact": 10.5}

# Page geometry (A4, inches) and the height the content may use, in points.
PAGE_W_IN, MARGIN_IN = 8.27, 0.6
CONTENT_W_PT = (PAGE_W_IN - 2 * MARGIN_IN) * 72
HEIGHT_BUDGET_PT = 670            # of ~730 usable: leaves slack for font substitution (Word and Google Docs differ)
_CHAR_W, _LINE_H = 0.60, 1.5      # Poppins: average glyph width and line height, x font size

# Per-block limits (characters) applied before layout
LIMITS = {"summary": 360, "component": 36, "what": 105, "products": 48, "phase": 34, "timeline": 16,
          "activities": 120, "outcome": 110, "title": 80, "subtitle": 120}
MAX_COMPONENTS, MAX_PHASES, MAX_OUTCOMES = 4, 3, 3


# ── text helpers ─────────────────────────────────────────────────────────────

def _company_name() -> str:
    from src.config import cfg
    return cfg.COMPANY_NAME


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = "; ".join(_clean(v) for v in value if v)
    text = re.sub(r"\[[\w\-]+\]", "", str(value))
    text = re.sub(r"\*\*?([^*]+)\*\*?", r"\1", text)
    text = re.sub(r"^[\s\-\*•]+", "", text)
    return " ".join(text.split())


def _shorten(text: str, limit: int) -> str:
    """Cut at a word boundary (preferring a sentence end) so text never runs past its block."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    sentence = max(cut.rfind(". "), cut.rfind("; "))
    if sentence > limit * 0.55:
        return cut[: sentence + 1].rstrip(" ;")
    return cut[: cut.rfind(" ")].rstrip(",;:- ") + "…"


def _lines(text: str, size_pt: float, width_pt: float) -> int:
    per_line = max(int(width_pt / (size_pt * _CHAR_W)), 1)
    count, cur = 1, 0
    for word in text.split():
        need = len(word) + (1 if cur else 0)
        if cur and cur + need > per_line:
            count, cur = count + 1, len(word)
        else:
            cur += need
    return count


def _h(text: str, size_pt: float, width_pt: float) -> float:
    return _lines(text, size_pt, width_pt) * size_pt * _LINE_H


# ── content model ────────────────────────────────────────────────────────────

def _as_list(v: Any) -> List[Any]:
    if isinstance(v, list):
        return v
    if isinstance(v, str) and v.strip():
        return [s for s in re.split(r"\n+|•", v) if s.strip()]
    return []


def normalise_content(content: Dict[str, Any], title: str = "") -> Dict[str, Any]:
    """Pull the blocks the page needs out of the generated content, tolerating the full document model."""
    summary = _clean(content.get("executive_summary") or content.get("key_message") or content.get("proposed_solution"))

    components = []
    for c in _as_list(content.get("solution_components")):
        if isinstance(c, dict):
            components.append({
                "name": _clean(c.get("component") or c.get("name") or c.get("title")),
                "what": _clean(c.get("what_it_does") or c.get("description")),
                "products": _clean(c.get("products")),
            })
        elif _clean(c):
            components.append({"name": _clean(c), "what": "", "products": ""})

    phases = []
    for p in _as_list(content.get("implementation_plan")):
        if isinstance(p, dict):
            name = re.sub(r"^\s*\d+\s*[\.\-:]?\s*(phase\s+\w+\s*:\s*)?", "", _clean(p.get("phase") or p.get("title")), flags=re.I)
            phases.append({"name": name, "timeline": _clean(p.get("timeline")), "activities": _clean(p.get("activities"))})
    if not phases:   # fall back to the four-step "how it works"
        for s in _as_list(content.get("how_it_works"))[:3]:
            name, _, rest = _clean(s).partition(":")
            phases.append({"name": name if rest else "", "timeline": "", "activities": rest or name})

    outcomes = []
    for o in _as_list(content.get("expected_outcomes") or content.get("measurable_outcomes")):
        if isinstance(o, dict):
            o = f"{o.get('kpi', '')}: {o.get('target_measurement', '')}".strip(": ")
        if _clean(o):
            outcomes.append(_clean(o))

    return {
        "title": _shorten(_clean(content.get("document_title")) or _clean(title), LIMITS["title"]),
        "subtitle": _shorten(_clean(content.get("document_subtitle") or content.get("key_message")), LIMITS["subtitle"]),
        "customer": _clean(content.get("customer_name")),
        "summary": _shorten(summary, LIMITS["summary"]),
        "components": [
            {"name": _shorten(c["name"], LIMITS["component"]), "what": _shorten(c["what"], LIMITS["what"]),
             "products": _shorten(c["products"], LIMITS["products"])}
            for c in components if c["name"]
        ][:MAX_COMPONENTS],
        "phases": [
            {"name": _shorten(p["name"], LIMITS["phase"]), "timeline": _shorten(p["timeline"], LIMITS["timeline"]),
             "activities": _shorten(p["activities"], LIMITS["activities"])}
            for p in phases if p["name"] or p["activities"]
        ][:MAX_PHASES],
        "outcomes": [_shorten(o, LIMITS["outcome"]) for o in outcomes][:MAX_OUTCOMES],
    }


def estimate_height_pt(c: Dict[str, Any], contact_lines: int = 1) -> float:
    """Conservative height of the page content in points (used to trim before layout and in tests)."""
    w = CONTENT_W_PT
    total = 16                                                           # eyebrow (the template header carries the logo)
    total += 14 + _h(c["title"], SIZE["title"], w) + _h(c["subtitle"], SIZE["subtitle"], w) + 14
    total += 22 + _h(c["summary"], SIZE["body"], w) + 6                  # label + value proposition
    if c["components"]:
        total += 22
        for comp in c["components"]:
            left = _h(comp["name"], SIZE["body"], w * 0.34) + _h(comp["products"], SIZE["small"], w * 0.34)
            right = _h(comp["what"], SIZE["body"], w * 0.62)
            total += max(left, right) + 10
    if c["phases"]:
        col = w / max(len(c["phases"]), 1) - 14
        total += 22 + max(_h(p["name"], SIZE["body"], col) + _h(p["timeline"], SIZE["small"], col)
                          + _h(p["activities"], SIZE["small"], col) for p in c["phases"]) + 14
    if c["outcomes"]:
        total += 22 + sum(_h(o, SIZE["body"], w - 16) + 3 for o in c["outcomes"]) + 6
    total += 18 + contact_lines * SIZE["contact"] * _LINE_H + 14         # contact band
    return total


def fit_to_page(c: Dict[str, Any], contact_lines: int = 1) -> Dict[str, Any]:
    """Trim the least important content until the estimated height fits one page."""
    c = {**c, "components": list(c["components"]), "outcomes": list(c["outcomes"]), "phases": list(c["phases"])}
    steps = 0
    while estimate_height_pt(c, contact_lines) > HEIGHT_BUDGET_PT and steps < 40:
        steps += 1
        if len(c["components"]) > 3:
            c["components"].pop()
        elif len(c["outcomes"]) > 2:
            c["outcomes"].pop()
        elif len(c["summary"]) > 220:
            c["summary"] = _shorten(c["summary"], int(len(c["summary"]) * 0.8))
        else:
            for p in c["phases"]:
                p["activities"] = _shorten(p["activities"], max(int(len(p["activities"]) * 0.8), 40))
            for comp in c["components"]:
                comp["what"] = _shorten(comp["what"], max(int(len(comp["what"]) * 0.85), 40))
    return c


# ── docx helpers ─────────────────────────────────────────────────────────────

def _shade(cell: Any, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _borders(cell: Any, **edges: Optional[str]) -> None:
    """edges: top/bottom/left/right = hex colour or None for no border."""
    tc_pr = cell._tc.get_or_add_tcPr()
    box = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        colour = edges.get(edge)
        el.set(qn("w:val"), "single" if colour else "nil")
        if colour:
            el.set(qn("w:sz"), "4")
            el.set(qn("w:color"), colour)
        box.append(el)
    tc_pr.append(box)


def _cell_margins(cell: Any, top=40, bottom=40, left=80, right=80) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{k}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tc_pr.append(mar)


def _para(container: Any, text: str = "", *, size: float = SIZE["body"], colour: str = NAVY, bold: bool = False,
          before: float = 0, after: float = 0, align: Any = None, first: bool = False) -> Any:
    p = container.paragraphs[0] if first and container.paragraphs else container.add_paragraph()
    pf = p.paragraph_format
    pf.space_before, pf.space_after, pf.line_spacing = Pt(before), Pt(after), 1.15
    if align is not None:
        p.alignment = align
    if text:
        _run(p, text, size=size, colour=colour, bold=bold)
    return p


def _run(p: Any, text: str, *, size: float, colour: str, bold: bool = False) -> Any:
    r = p.add_run(text)
    r.font.name = FONT
    r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = RGBColor.from_string(colour)
    return r


def _close_body(doc: Any) -> None:
    """
    A page body that ends with a table needs one more paragraph, and Word / Google Docs supply a normal
    11 pt one. The layout fills the page, so that paragraph would spill onto a blank second page. Make
    the closing paragraph exactly 1 pt tall (paragraph mark included) so it always fits.
    """
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = pf.space_after = Pt(0)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(1)
    mark = OxmlElement("w:rPr")
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "2")                      # half-points: 1 pt
    mark.append(size)
    p._p.get_or_add_pPr().append(mark)


def _table(doc: Any, rows: int, cols: int, widths_in: List[float]) -> Any:
    t = doc.add_table(rows=rows, cols=cols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for row in t.rows:
        for i, w in enumerate(widths_in):
            row.cells[i].width = Inches(w)
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
    return t


def _label(doc: Any, text: str, extra: float = 0) -> None:
    _para(doc, text.upper(), size=SIZE["label"], colour=BLUE, bold=True, before=8 + extra, after=3)


def _set_footer(section: Any, title: str) -> None:
    section.different_first_page_header_footer = False
    for p in section.footer.paragraphs:
        for r in p.runs:
            if "[Document title]" in r.text:
                r.text = r.text.replace("[Document title]", title)
        if "[Document title]" in p.text:       # placeholder split across runs
            first = p.runs[0] if p.runs else None
            if first is not None:
                first.text = p.text.replace("[Document title]", title)
                for r in p.runs[1:]:
                    r.text = ""


# ── build ────────────────────────────────────────────────────────────────────

def build_one_pager_docx(
    content: Dict[str, Any],
    title: str = "Solution brief",
    contact: Optional[Dict[str, str]] = None,
    output_path: Optional[Path] = None,
    resolved: Optional[ResolvedTemplate] = None,
) -> Path:
    """Build the one-page brief from the active DOCUMENT template; returns the saved .docx path."""
    resolved = resolved or TemplateResolver.resolve("document")
    if not resolved or not resolved.is_available or not resolved.local_path or not resolved.local_path.exists():
        raise RuntimeError(f"Cannot build one-pager: document template not available. Reason: {getattr(resolved, 'missing_reason', 'unknown')}")

    doc = docx.Document(str(resolved.local_path))

    name = _clean((contact or {}).get("name"))
    email = _clean((contact or {}).get("email"))
    contact_line = "   ·   ".join(x for x in (name, email) if x)
    c = fit_to_page(normalise_content(content, title), contact_lines=1)
    sections = 1 + bool(c["components"]) + bool(c["phases"]) + bool(c["outcomes"])
    extra = min(max((HEIGHT_BUDGET_PT - estimate_height_pt(c)) / (sections + 1), 0.0), 16.0)   # use the page, evenly

    # Replace the template body with a single page, keeping its styles, section and footer.
    body = doc.element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)
    section = doc.sections[0]
    section.left_margin = section.right_margin = Inches(MARGIN_IN)
    section.top_margin, section.bottom_margin = Inches(0.55), Inches(0.7)
    _set_footer(section, c["title"])

    # The template header already carries the one Econz logo (top right); the body starts with the label.
    eyebrow = "ONE-PAGE SOLUTION BRIEF" + (f"   \u00b7   {c['customer'].upper()}" if c["customer"] else "")
    _para(doc, eyebrow, size=SIZE["label"], colour=BLUE, bold=True, before=0, after=0)

    _para(doc, c["title"], size=SIZE["title"], colour=NAVY, bold=True, before=6, after=2)
    if c["subtitle"]:
        _para(doc, c["subtitle"], size=SIZE["subtitle"], colour=GREY, after=2)

    _label(doc, "Core value proposition", extra)
    _para(doc, c["summary"], size=SIZE["body"], colour=NAVY, after=2)

    if c["components"]:
        _label(doc, "Solution components", extra)
        t = _table(doc, len(c["components"]), 2, [2.4, 4.67])
        for row, comp in zip(t.rows, c["components"]):
            a, b = row.cells
            for cell in (a, b):
                _borders(cell, bottom=RULE)
                _cell_margins(cell, 45, 45, 60, 60)
            _para(a, comp["name"], size=SIZE["body"], colour=NAVY, bold=True, first=True)
            if comp["products"]:
                _para(a, comp["products"], size=SIZE["small"], colour=TEAL)
            _para(b, comp["what"], size=SIZE["body"], colour=NAVY, first=True)

    if c["phases"]:
        _label(doc, "Delivery phases", extra)
        n = len(c["phases"])
        t = _table(doc, 1, n, [(PAGE_W_IN - 2 * MARGIN_IN) / n] * n)
        for cell, ph in zip(t.rows[0].cells, c["phases"]):
            _shade(cell, SOFT)
            _borders(cell, top=BLUE)
            _cell_margins(cell, 70, 70, 110, 110)
            _para(cell, ph["name"], size=SIZE["body"], colour=NAVY, bold=True, first=True)
            if ph["timeline"]:
                _para(cell, ph["timeline"], size=SIZE["small"], colour=TEAL, bold=True, after=2)
            _para(cell, ph["activities"], size=SIZE["small"], colour=GREY)

    if c["outcomes"]:
        _label(doc, "Outcomes", extra)
        for o in c["outcomes"]:
            p = _para(doc, "", after=2)
            p.paragraph_format.left_indent = Inches(0.16)
            p.paragraph_format.first_line_indent = Inches(-0.16)
            _run(p, "▪  ", size=SIZE["body"], colour=TEAL, bold=True)
            _run(p, o, size=SIZE["body"], colour=NAVY)

    # contact band
    _para(doc, "", size=4, before=extra, after=4)
    band = _table(doc, 1, 2, [2.3, 4.77])
    a, b = band.rows[0].cells
    for cell in (a, b):
        _shade(cell, NAVY)
        _borders(cell)
        _cell_margins(cell, 90, 90, 140, 140)
    _para(a, "LET’S TALK", size=SIZE["label"], colour="7FD3D4", bold=True, first=True)
    _para(a, "Cloud Promise Delivered", size=SIZE["small"], colour=WHITE)
    _para(b, contact_line or _company_name(), size=SIZE["contact"], colour=WHITE, bold=True, first=True,
          align=WD_ALIGN_PARAGRAPH.RIGHT)
    _close_body(doc)

    if not output_path:
        output_path = _OUTPUT_DIR / f"econz_one_pager_{secrets.token_hex(12)}.docx"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    print(f"[ONE-PAGER] saved {output_path} (estimated content height {estimate_height_pt(c):.0f}pt of {HEIGHT_BUDGET_PT}pt)")
    return output_path
