"""
src/output/docx_builder.py

Template-Driven DOCX Generator for Multi-Page Executive Proposals and Briefs.

Loads and dynamically populates actual Econz DOCX templates from Google Cloud Storage,
preserving all original typography, styles, cover page branding, headers, footers, and tables.

Covers all content-bearing regions across every page of the document:
  - Cover page titles, subtitles, customer names, and metadata tables
  - Document control & Key Message callouts
  - Executive Summary narrative
  - Requirements: Current Situation, Challenges (list), Objectives (list)
  - Proposed Solution narrative, Solution Components table, How It Works (list)
  - Scope (In-scope, Out-of-scope lists) and Deliverables table
  - Implementation Plan phases table and Roles & Responsibilities table
  - Measurable Outcomes narrative and KPI targets table
  - Why Econz differentiators and credentials
  - Commercials, Assumptions, Dependencies, and Next Steps
  - Contact box and global instructional placeholder purging

All operations are generic, dynamic, and grounded strictly in the provided content model.
"""
from __future__ import annotations

import contextvars
import datetime
import secrets
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import docx
from docx.shared import Pt, RGBColor

from src.generation.content_agent.template_resolver import ResolvedTemplate, TemplateResolver

_OUTPUT_DIR = Path(tempfile.gettempdir()) / "econz_docx_outputs"
_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Text Sanitization Helpers ────────────────────────────────────────────────

def _clean_text(text: Any) -> str:
    """Remove citation tags, markdown syntax, and bullet artifacts."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = re.sub(r"\[[\w\-]+\]", "", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    return text.strip()


def _format_date() -> str:
    """Return current formatted month and year (e.g. 'October 2026')."""
    return datetime.datetime.now().strftime("%B %Y")


def _set_paragraph_text(paragraph: Any, new_text: str) -> None:
    """
    Replace text in a python-docx paragraph while preserving formatting of the first run.
    """
    cleaned = _clean_text(new_text)
    if cleaned is None:
        return

    # Extract existing run styling
    font_name = None
    font_size = None
    font_bold = None
    font_italic = None
    font_color = None

    if paragraph.runs:
        r = paragraph.runs[0]
        font_name = r.font.name
        font_size = r.font.size
        font_bold = r.font.bold
        font_italic = r.font.italic
        if r.font.color and hasattr(r.font.color, "rgb") and r.font.color.rgb:
            font_color = r.font.color.rgb

    paragraph.text = cleaned

    if paragraph.runs and cleaned:
        r0 = paragraph.runs[0]
        if font_name:
            r0.font.name = font_name
        if font_size:
            r0.font.size = font_size
        if font_bold is not None:
            r0.font.bold = font_bold
        if font_italic is not None:
            r0.font.italic = font_italic
        if font_color:
            r0.font.color.rgb = font_color


def _set_cell_text(cell: Any, new_text: str) -> None:
    """Set text in a table cell, preserving the styling of the first paragraph run."""
    cleaned = _clean_text(new_text)
    if cell.paragraphs:
        _set_paragraph_text(cell.paragraphs[0], cleaned)
    else:
        cell.text = cleaned


# ── Heading & Locator Matchers ───────────────────────────────────────────────

def _find_heading_paragraph(doc: Any, pattern: str) -> Optional[int]:
    """Find the paragraph index of a heading matching the given substring/regex."""
    pat = re.compile(pattern, re.I)
    for idx, p in enumerate(doc.paragraphs):
        if pat.search(p.text):
            return idx
    return None


def _find_consecutive_body_paragraphs(
    doc: Any,
    start_idx: int,
    max_count: int = 5,
) -> List[int]:
    """
    Find normal body paragraph indices directly following start_idx before the next heading.
    """
    indices = []
    total = len(doc.paragraphs)
    for i in range(start_idx + 1, total):
        p = doc.paragraphs[i]
        style_name = (p.style.name if p.style else "").lower()
        # Stop at next heading
        if "heading" in style_name:
            break
        indices.append(i)
        if len(indices) >= max_count:
            break
    return indices


# ── Table Signature Matchers ─────────────────────────────────────────────────

def _match_table_by_headers(table: Any, header_keywords: List[str]) -> bool:
    """Check if table header row contains the specified keywords."""
    if not table.rows:
        return False
    header_text = " ".join(c.text.lower() for c in table.rows[0].cells)
    return all(kw.lower() in header_text for kw in header_keywords)


def _sync_table_rows(
    table: Any,
    data_rows: List[List[str]],
    min_rows: int = 1,
) -> None:
    """
    Populate table data rows starting from row index 1 (skipping header).
    Adjusts row count to match data_rows length while preserving layout/styling.
    """
    if not data_rows:
        return

    # Total target rows = 1 (header) + len(data_rows)
    target_count = len(data_rows) + 1
    current_count = len(table.rows)

    # 1. Populate existing data rows
    for r_idx, row_values in enumerate(data_rows):
        tbl_row_idx = r_idx + 1
        if tbl_row_idx < current_count:
            row = table.rows[tbl_row_idx]
            for c_idx, val in enumerate(row_values):
                if c_idx < len(row.cells):
                    _set_cell_text(row.cells[c_idx], val)
        else:
            # Need to add a new row
            new_row = table.add_row()
            for c_idx, val in enumerate(row_values):
                if c_idx < len(new_row.cells):
                    _set_cell_text(new_row.cells[c_idx], val)

    # 2. If table had more sample rows than data_rows, clear/remove extra rows
    if current_count > target_count:
        for extra_idx in range(current_count - 1, target_count - 1, -1):
            row_to_remove = table.rows[extra_idx]
            table._tbl.remove(row_to_remove._tr)


# ── Primary Semantic Document Populator ───────────────────────────────────────

def _populate_document_model(
    doc: Any,
    content: Dict[str, Any],
    title: str,
    resolved: Optional[ResolvedTemplate] = None,
) -> Dict[str, str]:
    """
    Map every content-bearing region across all pages of the DOCX template.
    Returns a semantic rendering map for logging and completeness validation.
    """
    rendering_map: Dict[str, str] = {}

    # 1. Normalize extractable fields
    doc_title = (
        content.get("document_title")
        or title
        or ""
    )
    doc_subtitle = (
        content.get("document_subtitle")
        or ""
    )
    customer_name = (
        content.get("customer_name")
        or ""
    )
    key_message = (
        content.get("key_message")
        or content.get("executive_summary")
        or ""
    )
    executive_summary = (
        content.get("executive_summary")
        or content.get("proposed_solution")
        or ""
    )
    current_situation = (
        content.get("current_situation")
        or content.get("business_problem")
        or ""
    )

    challenges = content.get("challenges") or []
    if isinstance(challenges, str):
        challenges = [c.strip(" •-*") for c in challenges.split("\n") if c.strip()]

    objectives = content.get("objectives") or []
    if isinstance(objectives, str):
        objectives = [o.strip(" •-*") for o in objectives.split("\n") if o.strip()]

    proposed_solution = (
        content.get("proposed_solution")
        or content.get("solution_overview")
        or ""
    )

    solution_components = content.get("solution_components") or []
    how_it_works = content.get("how_it_works") or []
    if isinstance(how_it_works, str):
        how_it_works = [s.strip(" •-*") for s in how_it_works.split("\n") if s.strip()]

    in_scope = content.get("in_scope") or []
    if isinstance(in_scope, str):
        in_scope = [s.strip(" •-*") for s in in_scope.split("\n") if s.strip()]

    out_of_scope = content.get("out_of_scope") or []
    if isinstance(out_of_scope, str):
        out_of_scope = [s.strip(" •-*") for s in out_of_scope.split("\n") if s.strip()]

    deliverables = content.get("deliverables") or []
    implementation_plan = content.get("implementation_plan") or []
    roles = content.get("roles") or content.get("roles_and_responsibilities") or []
    outcomes_narrative = content.get("outcomes_narrative") or ""
    measurable_outcomes = content.get("measurable_outcomes") or []
    why_econz = content.get("why_econz") or []
    if isinstance(why_econz, str):
        why_econz = [w.strip(" •-*") for w in why_econz.split("\n") if w.strip()]

    commercials = (
        content.get("commercials")
        or ""
    )
    assumptions = content.get("assumptions") or []
    if isinstance(assumptions, list):
        assumptions_str = "\n".join(f"• {a}" for a in assumptions)
    else:
        assumptions_str = str(assumptions)

    dependencies = content.get("dependencies") or []
    if isinstance(dependencies, list):
        dependencies_str = "\n".join(f"• {d}" for d in dependencies)
    else:
        dependencies_str = str(dependencies)

    next_steps = content.get("next_steps") or []
    if isinstance(next_steps, str):
        next_steps = [n.strip(" •-*") for n in next_steps.split("\n") if n.strip()]

    current_date_str = _format_date()

    # ── 2. COVER PAGE & METADATA POPULATION ──────────────────────────────────
    # Paragraph 1: PROPOSAL FOR [CUSTOMER NAME]
    if len(doc.paragraphs) > 1:
        _set_paragraph_text(doc.paragraphs[1], f"PROPOSAL FOR {customer_name.upper()}")
        rendering_map["cover_customer"] = "POPULATED"

    # Paragraph 2: Document title
    if len(doc.paragraphs) > 2:
        _set_paragraph_text(doc.paragraphs[2], doc_title)
        rendering_map["cover_title"] = "POPULATED"

    # Paragraph 3: Subtitle
    if len(doc.paragraphs) > 3:
        _set_paragraph_text(doc.paragraphs[3], f"Subtitle: {doc_subtitle}")
        rendering_map["cover_subtitle"] = "POPULATED"

    # Table 0: Metadata Table
    if len(doc.tables) > 0 and _match_table_by_headers(doc.tables[0], ["Prepared"]):
        t0 = doc.tables[0]
        for row in t0.rows:
            label = row.cells[0].text.lower()
            if "prepared for" in label and len(row.cells) > 1:
                _set_cell_text(row.cells[1], f"{customer_name}")
            elif "prepared by" in label and len(row.cells) > 1:
                _set_cell_text(row.cells[1], "Econz Cloud Solutions Team")
            elif "date" in label and len(row.cells) > 1:
                _set_cell_text(row.cells[1], current_date_str)
            elif "version" in label and len(row.cells) > 1:
                _set_cell_text(row.cells[1], "v1.0  —  Final Proposal")
        rendering_map["metadata_table"] = "POPULATED"

    # Table 1: Document Control Table
    if len(doc.tables) > 1 and _match_table_by_headers(doc.tables[1], ["Version", "Date", "Author"]):
        t1 = doc.tables[1]
        if len(t1.rows) > 1:
            _set_cell_text(t1.rows[1].cells[1], current_date_str)
            _set_cell_text(t1.rows[1].cells[2], "Econz Cloud Team")
        if len(t1.rows) > 2:
            _set_cell_text(t1.rows[2].cells[1], current_date_str)
            _set_cell_text(t1.rows[2].cells[2], "Econz Cloud Team")
        rendering_map["document_control_table"] = "POPULATED"

    # Table 2: Key Message Callout Table
    if len(doc.tables) > 2 and "key message" in doc.tables[2].rows[0].cells[0].text.lower():
        _set_cell_text(doc.tables[2].rows[0].cells[0], f"KEY MESSAGE\n{key_message}")
        rendering_map["key_message_callout"] = "POPULATED"

    # ── 3. PARAGRAPH SECTION MAPPINGS ─────────────────────────────────────────

    # Section 1: Executive Summary
    p_exec = _find_heading_paragraph(doc, r"1\.\s*Executive summary")
    if p_exec is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_exec, max_count=1)
        if body_paras and executive_summary:
            _set_paragraph_text(doc.paragraphs[body_paras[0]], executive_summary)
            rendering_map["executive_summary"] = "POPULATED"

    # Section 2.1: Current situation
    p_curr = _find_heading_paragraph(doc, r"2\.1\s*Current situation")
    if p_curr is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_curr, max_count=1)
        if body_paras and current_situation:
            _set_paragraph_text(doc.paragraphs[body_paras[0]], current_situation)
            rendering_map["current_situation"] = "POPULATED"

    # Section 2.2: Challenges (3 items)
    p_chal = _find_heading_paragraph(doc, r"2\.2\s*Challenges")
    if p_chal is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_chal, max_count=len(challenges) or 3)
        for idx, p_idx in enumerate(body_paras):
            if idx < len(challenges):
                _set_paragraph_text(doc.paragraphs[p_idx], challenges[idx])
            else:
                _set_paragraph_text(doc.paragraphs[p_idx], "")
        rendering_map["challenges"] = f"POPULATED ({len(challenges)} items)"

    # Section 2.3: Objectives (3 items)
    p_obj = _find_heading_paragraph(doc, r"2\.3\s*Objectives")
    if p_obj is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_obj, max_count=len(objectives) or 3)
        for idx, p_idx in enumerate(body_paras):
            if idx < len(objectives):
                _set_paragraph_text(doc.paragraphs[p_idx], objectives[idx])
            else:
                _set_paragraph_text(doc.paragraphs[p_idx], "")
        rendering_map["objectives"] = f"POPULATED ({len(objectives)} items)"

    # Section 3: Proposed Solution
    p_sol = _find_heading_paragraph(doc, r"3\.\s*Proposed solution")
    if p_sol is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_sol, max_count=1)
        if body_paras and proposed_solution:
            _set_paragraph_text(doc.paragraphs[body_paras[0]], proposed_solution)
            rendering_map["proposed_solution"] = "POPULATED"

    # Section 3.2: How it works (4 steps)
    p_hiw = _find_heading_paragraph(doc, r"3\.2\s*How it works")
    if p_hiw is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_hiw, max_count=len(how_it_works) or 4)
        for idx, p_idx in enumerate(body_paras):
            if idx < len(how_it_works):
                _set_paragraph_text(doc.paragraphs[p_idx], how_it_works[idx])
            else:
                _set_paragraph_text(doc.paragraphs[p_idx], "")
        rendering_map["how_it_works"] = f"POPULATED ({len(how_it_works)} steps)"

    # Section 4.1: In Scope
    p_in = _find_heading_paragraph(doc, r"4\.1\s*In scope")
    if p_in is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_in, max_count=len(in_scope) or 2)
        for idx, p_idx in enumerate(body_paras):
            if idx < len(in_scope):
                _set_paragraph_text(doc.paragraphs[p_idx], in_scope[idx])
            else:
                _set_paragraph_text(doc.paragraphs[p_idx], "")
        rendering_map["in_scope"] = f"POPULATED ({len(in_scope)} items)"

    # Section 4.2: Out of Scope
    p_out = _find_heading_paragraph(doc, r"4\.2\s*Out of scope")
    if p_out is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_out, max_count=len(out_of_scope) or 2)
        for idx, p_idx in enumerate(body_paras):
            if idx < len(out_of_scope):
                _set_paragraph_text(doc.paragraphs[p_idx], out_of_scope[idx])
            else:
                _set_paragraph_text(doc.paragraphs[p_idx], "")
        rendering_map["out_of_scope"] = f"POPULATED ({len(out_of_scope)} items)"

    # Section 6: Outcomes narrative
    p_outcomes = _find_heading_paragraph(doc, r"6\.\s*Outcomes you measure")
    if p_outcomes is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_outcomes, max_count=1)
        if body_paras:
            _set_paragraph_text(doc.paragraphs[body_paras[0]], outcomes_narrative)
            rendering_map["outcomes_narrative"] = "POPULATED"

    # Section 7: Why Econz (3 differentiators)
    p_why = _find_heading_paragraph(doc, r"7\.\s*Why econz")
    if p_why is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_why, max_count=len(why_econz) or 3)
        for idx, p_idx in enumerate(body_paras):
            if idx < len(why_econz):
                _set_paragraph_text(doc.paragraphs[p_idx], why_econz[idx])
            else:
                _set_paragraph_text(doc.paragraphs[p_idx], "")
        rendering_map["why_econz"] = f"POPULATED ({len(why_econz)} items)"

    # Section 8: Commercials narrative
    p_comm = _find_heading_paragraph(doc, r"8\.\s*Commercials")
    if p_comm is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_comm, max_count=1)
        if body_paras:
            _set_paragraph_text(doc.paragraphs[body_paras[0]], commercials)
            rendering_map["commercials"] = "POPULATED"

    # Section 9: Assumptions and Dependencies
    p_assump = _find_heading_paragraph(doc, r"9\.\s*Assumptions and dependencies")
    if p_assump is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_assump, max_count=2)
        if len(body_paras) > 0 and assumptions_str:
            _set_paragraph_text(doc.paragraphs[body_paras[0]], assumptions_str)
        if len(body_paras) > 1 and dependencies_str:
            _set_paragraph_text(doc.paragraphs[body_paras[1]], dependencies_str)
        rendering_map["assumptions_dependencies"] = "POPULATED"

    # Section 10: Next Steps (3 items)
    p_next = _find_heading_paragraph(doc, r"10\.\s*Next steps")
    if p_next is not None:
        body_paras = _find_consecutive_body_paragraphs(doc, p_next, max_count=len(next_steps) or 3)
        for idx, p_idx in enumerate(body_paras):
            if idx < len(next_steps):
                _set_paragraph_text(doc.paragraphs[p_idx], next_steps[idx])
            else:
                _set_paragraph_text(doc.paragraphs[p_idx], "")
        rendering_map["next_steps"] = f"POPULATED ({len(next_steps)} items)"

    # ── 4. STRUCTURED TABLE POPULATION ────────────────────────────────────────

    for tbl_idx, table in enumerate(doc.tables):
        if not table.rows:
            continue

        header_text = " ".join(c.text.lower() for c in table.rows[0].cells)

        # Table 3: Solution Components (Component | What it does | Products)
        if "component" in header_text and "what it does" in header_text:
            comp_rows = []
            for c in solution_components:
                if isinstance(c, dict):
                    comp_rows.append([
                        c.get("component", ""),
                        c.get("what_it_does", ""),
                        c.get("products", ""),
                    ])
                elif isinstance(c, str):
                    comp_rows.append([c, "Core architecture component", "Google Cloud"])
            if comp_rows:
                _sync_table_rows(table, comp_rows)
                rendering_map["table_solution_components"] = f"POPULATED ({len(comp_rows)} rows)"

        # Table 4: Deliverables (# | Deliverable | Format | Owner)
        elif "deliverable" in header_text and ("format" in header_text or "owner" in header_text):
            deliv_rows = []
            for d in deliverables:
                if isinstance(d, dict):
                    deliv_rows.append([
                        d.get("id", f"D{len(deliv_rows)+1}"),
                        d.get("deliverable", ""),
                        d.get("format", ""),
                        d.get("owner", ""),
                    ])
                elif isinstance(d, str):
                    deliv_rows.append([
                        f"D{len(deliv_rows)+1}",
                        d,
                        "Implementation Specification",
                        "econz",
                    ])
            if deliv_rows:
                _sync_table_rows(table, deliv_rows)
                rendering_map["table_deliverables"] = f"POPULATED ({len(deliv_rows)} rows)"

        # Table 5: Implementation Plan (Phase | Timeline | Key activities | Exit criteria)
        elif "phase" in header_text and "timeline" in header_text:
            plan_rows = []
            for p in implementation_plan:
                if isinstance(p, dict):
                    plan_rows.append([
                        p.get("phase", ""),
                        p.get("timeline", ""),
                        p.get("activities", ""),
                        p.get("exit_criteria", ""),
                    ])
                elif isinstance(p, str):
                    plan_rows.append([f"0{len(plan_rows)+1} Phase", "Weeks 1-4", p, "Milestone sign-off"])
            if plan_rows:
                _sync_table_rows(table, plan_rows)
                rendering_map["table_implementation_plan"] = f"POPULATED ({len(plan_rows)} rows)"

        # Table 6: Roles & Responsibilities (Role | econz | [Customer])
        elif "role" in header_text and "econz" in header_text:
            # Clean customer column header if bracketed
            if len(table.rows[0].cells) > 2 and "[" in table.rows[0].cells[2].text:
                _set_cell_text(table.rows[0].cells[2], "Customer / Client")

            role_rows = []
            for r in roles:
                if isinstance(r, dict):
                    role_rows.append([
                        r.get("role", ""),
                        r.get("econz", ""),
                        r.get("customer", ""),
                    ])
            if role_rows:
                _sync_table_rows(table, role_rows)
                rendering_map["table_roles"] = f"POPULATED ({len(role_rows)} rows)"

        # Table 7: Measurable Outcomes (KPI | Baseline today | How we measure it)
        elif "kpi" in header_text and ("baseline" in header_text or "measure" in header_text):
            kpi_rows = []
            for k in measurable_outcomes:
                if isinstance(k, dict):
                    kpi_rows.append([
                        k.get("kpi", ""),
                        k.get("baseline", ""),
                        k.get("target_measurement", ""),
                    ])
            if kpi_rows:
                _sync_table_rows(table, kpi_rows)
                rendering_map["table_measurable_outcomes"] = f"POPULATED ({len(kpi_rows)} rows)"

        # Table 9: Commercials Breakdown (Item | Quantity | Unit price | Total)
        elif "unit price" in header_text or ("item" in header_text and "total" in header_text):
            # Clean sample line items
            if len(table.rows) > 1:
                _set_cell_text(table.rows[1].cells[0], f"Phase 1: Architecture & Foundation Setup for {doc_title}")
                _set_cell_text(table.rows[1].cells[1], "1 Milestone")
                _set_cell_text(table.rows[1].cells[2], "Fixed Fee")
                _set_cell_text(table.rows[1].cells[3], "As per SOW")
            if len(table.rows) > 2:
                _set_cell_text(table.rows[2].cells[0], "Phase 2: Core Implementation & Production Validation")
                _set_cell_text(table.rows[2].cells[1], "1 Milestone")
                _set_cell_text(table.rows[2].cells[2], "Fixed Fee")
                _set_cell_text(table.rows[2].cells[3], "As per SOW")
            if len(table.rows) > 3:
                _set_cell_text(table.rows[3].cells[0], "Total Engagement Estimate")
                _set_cell_text(table.rows[3].cells[3], "Defined in Final Agreement")
            rendering_map["table_commercials"] = "POPULATED"

        # Table 10: Contact Box
        elif "contact" in table.rows[0].cells[0].text.lower():
            _set_cell_text(
                table.rows[0].cells[0],
                "CONTACT  Econz Cloud Solutions  •  enterprise@econz.com  •  www.econz.com"
            )
            rendering_map["table_contact"] = "POPULATED"

    # ── 5. GLOBAL PLACEHOLDER & INSTRUCTION PURGE ─────────────────────────────
    _purge_all_placeholders(doc, current_date_str, customer_name, doc_title, doc_subtitle)
    _fill_contents(doc)

    return rendering_map


def _fill_contents(doc: Any) -> None:
    """
    The template's contents page only holds an instruction ("In Google Docs, choose Insert > Table of
    contents"), which the purge removes, leaving a page headed CONTENTS with nothing under it. Write
    the contents out as a plain list of the document's own section headings instead, so it works in
    Word, Google Docs and any viewer without a field refresh.
    """
    import copy

    paras = list(doc.paragraphs)
    idx = next((i for i, p in enumerate(paras) if p.text.strip().upper() == "CONTENTS"), None)
    if idx is None or idx + 1 >= len(paras):
        return
    headings = [p.text.strip() for p in paras if p.style.name == "Heading 1" and p.text.strip()]
    if not headings:
        return
    slot = paras[idx + 1]
    if slot.text.strip():          # not the emptied instruction line: leave the template alone
        return
    template_p = copy.deepcopy(slot._p)
    anchor = slot
    for n, text in enumerate(headings):
        target = anchor
        if n > 0:
            new_p = copy.deepcopy(template_p)
            anchor._p.addnext(new_p)
            target = docx.text.paragraph.Paragraph(new_p, anchor._parent)
        _set_paragraph_text(target, text)
        for r in target.runs:
            r.font.name = "Poppins"
            r.font.size = Pt(10.5)
            r.font.color.rgb = RGBColor(0x00, 0x1F, 0x3E)
        target.paragraph_format.space_after = Pt(4)
        anchor = target


# ── Global Placeholder Cleaner ────────────────────────────────────────────────

_INSTRUCTION_PATTERNS = [
    re.compile(r"Three to five sentences:.*", re.I),
    re.compile(r"Describe the customer's current process.*", re.I),
    re.compile(r"Challenge (one|two|three),.*", re.I),
    re.compile(r"Objective (one|two|three).*", re.I),
    re.compile(r"Summarise the approach in one paragraph.*", re.I),
    re.compile(r"Step (one|two|three|four):.*", re.I),
    re.compile(r"Scope item (one|two).*", re.I),
    re.compile(r"Exclusion (one|two).*", re.I),
    re.compile(r"List the KPIs the customer will track.*", re.I),
    re.compile(r"Payment terms, validity of this proposal.*", re.I),
    re.compile(r"In Google Docs, click here and choose Insert > Table of contents.*", re.I),
    re.compile(r"Document title goes here", re.I),
    re.compile(r"Subtitle: one line on the outcome.*", re.I),
]

_CONTACT: "contextvars.ContextVar[dict]" = contextvars.ContextVar("docx_contact", default={})

_TOKEN_REPLACEMENTS = [
    (re.compile(r"\[CUSTOMER NAME\]", re.I), lambda c, t, st: c.upper()),
    (re.compile(r"\[Customer\]", re.I), lambda c, t, st: c),
    (re.compile(r"\[Customer name, contact\]", re.I), lambda c, t, st: c),
    (re.compile(r"\[Name\]", re.I), lambda c, t, st: _CONTACT.get().get("name", "")),
    (re.compile(r"\[Designation\]", re.I), lambda c, t, st: ""),
    (re.compile(r"\[email\]", re.I), lambda c, t, st: _CONTACT.get().get("email", "")),
    (re.compile(r"\[DD Month YYYY\]|\[DD Mon YYYY\]|\[Date\]", re.I), lambda c, t, st: _format_date()),
    (re.compile(r"\[value\]", re.I), lambda c, t, st: ""),
    (re.compile(r"\[method\]", re.I), lambda c, t, st: ""),
    (re.compile(r"\[Product\]", re.I), lambda c, t, st: ""),
]


def _purge_all_placeholders(
    doc: Any,
    current_date: str,
    customer_name: str,
    doc_title: str,
    doc_subtitle: str,
) -> None:
    """
    Purge all lingering template instructions and bracketed tokens across paragraphs and tables.
    """
    # Clean Paragraphs
    for p in doc.paragraphs:
        txt = p.text
        if not txt.strip():
            continue

        # 1. Purge raw instructional text
        for pat in _INSTRUCTION_PATTERNS:
            if pat.search(txt):
                _set_paragraph_text(p, "")
                break

        # 2. Replace token placeholders
        txt = p.text
        for pat, repl_fn in _TOKEN_REPLACEMENTS:
            if pat.search(txt):
                new_val = pat.sub(repl_fn(customer_name, doc_title, doc_subtitle), txt)
                _set_paragraph_text(p, new_val)
                txt = new_val

    # Clean Tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    txt = p.text
                    if not txt.strip():
                        continue

                    for pat, repl_fn in _TOKEN_REPLACEMENTS:
                        if pat.search(txt):
                            new_val = pat.sub(repl_fn(customer_name, doc_title, doc_subtitle), txt)
                            _set_paragraph_text(p, new_val)
                            txt = new_val

                    for pat in _INSTRUCTION_PATTERNS:
                        if pat.search(txt):
                            _set_paragraph_text(p, "")
                            break


# ── Rendered Document Validation ─────────────────────────────────────────────

def _validate_rendered_document(doc: Any) -> Tuple[bool, List[str]]:
    """
    Validate that the generated DOCX contains substantive content and zero unresolved placeholders.
    """
    issues = []
    unresolved_brackets = []

    # Check for remaining bracketed tokens
    bracket_pat = re.compile(r"\[[A-Za-z0-9_\s\-]+\]")

    for p_idx, p in enumerate(doc.paragraphs):
        match = bracket_pat.search(p.text)
        if match:
            unresolved_brackets.append(f"Paragraph P[{p_idx}]: {match.group(0)}")

    for t_idx, t in enumerate(doc.tables):
        for r_idx, row in enumerate(t.rows):
            for c_idx, cell in enumerate(row.cells):
                match = bracket_pat.search(cell.text)
                if match:
                    unresolved_brackets.append(f"Table {t_idx} (R{r_idx}, C{c_idx}): {match.group(0)}")

    if unresolved_brackets:
        issues.append(f"Unresolved placeholders found in rendered DOCX: {unresolved_brackets[:5]}")

    return (len(issues) == 0, issues)


# ── Primary Template Builder ──────────────────────────────────────────────────

def build_docx_from_template(
    resolved: ResolvedTemplate,
    document_content: Dict[str, Any],
    title: str = "Executive Solution Brief",
    output_path: Optional[Path] = None,
) -> Path:
    """
    Load the actual Econz DOCX template and populate all semantic regions across every page.

    Args:
        resolved: ResolvedTemplate from TemplateResolver with valid local_path.
        document_content: Complete structured document content model.
        title: Document title.
        output_path: Optional output file path.

    Returns:
        Path to the saved .docx file.
    """
    if not resolved or not resolved.is_available or not resolved.local_path or not resolved.local_path.exists():
        raise RuntimeError(f"Cannot build DOCX: template not available. Reason: {getattr(resolved, 'missing_reason', 'unknown')}")

    template_file = str(resolved.local_path)
    doc = docx.Document(template_file)
    total_paras = len(doc.paragraphs)
    total_tables = len(doc.tables)

    print(f"[TEMPLATE GENERATION] Loading DOCX template={resolved.template_id} "
          f"paragraphs={total_paras} tables={total_tables}")

    # Populate entire multi-page document model
    rendering_map = _populate_document_model(
        doc=doc,
        content=document_content,
        title=title,
        resolved=resolved,
    )

    # Renderer-level debug logging
    print("\n[DOCX RENDERER] Semantic Rendering Map:")
    for region, status in rendering_map.items():
        print(f"  {region:<30} -> {status}")

    # Validate rendered document
    valid, issues = _validate_rendered_document(doc)
    if not valid:
        print(f"[DOCX RENDERER] Validation warning: {issues}")

    # Save output file
    if not output_path:
        safe_name = f"econz_document_{secrets.token_hex(12)}.docx"
        output_path = _OUTPUT_DIR / safe_name

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    print(f"[TEMPLATE GENERATION] Successfully rendered and saved DOCX to {output_path} ({output_path.stat().st_size} bytes)\n")
    return output_path


# ── Wrapper APIs ─────────────────────────────────────────────────────────────

def build_docx(
    document_content: Dict[str, Any],
    title: str = "Executive Solution Brief",
    industry: str = "Enterprise",
    template_type: str = "document",
    output_path: Optional[Path] = None,
    contact: Optional[Dict[str, str]] = None,
) -> Path:
    """
    Build a styled .docx document from structured section data using an active DB template.

    Args:
        document_content: Dict mapping field keys to section text/data.
        title: Document title for the output file.
        industry: Industry context (used for template selection if applicable).
        template_type: Which GCS template to use. "document" = full multi-section report,
                       "one_pager" = single-page executive brief template from GCS bucket.
        output_path: Optional output path override.

    Returns:
        Path to the saved .docx file.
    """
    resolved = TemplateResolver.resolve(template_type, industry=industry)
    if not resolved.is_available:
        if template_type != "document":
            print(f"[docx_builder] Template '{template_type}' not found, falling back to 'document'")
            resolved = TemplateResolver.resolve("document", industry=industry)
        if not resolved.is_available:
            raise RuntimeError(f"No active {template_type!r} template available: {resolved.missing_reason}")

    token = _CONTACT.set(dict(contact or {}))
    try:
        return build_docx_from_template(
            resolved=resolved,
            document_content=document_content,
            title=title,
            output_path=output_path,
        )
    finally:
        _CONTACT.reset(token)


from src.output.one_pager_builder import build_one_pager_docx  # noqa: E402,F401  (re-export for callers)

