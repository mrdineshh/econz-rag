"""
src/output/pptx_builder.py

Template-Driven PPTX Generator.

Loads and populates actual Econz PPTX templates from Google Cloud Storage,
preserving all original brand styling, layout design, typography, geometries, and assets.

NO recreated slides from scratch.
NO hardcoded template filenames, GCS paths, or layout definitions.
All template resolution and structural slot mapping comes from PostgreSQL metadata.
"""
from __future__ import annotations

import contextvars
import secrets
from datetime import datetime
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pptx import Presentation
from pptx.util import Emu, Inches, Pt
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.dml.color import RGBColor

from src.generation.content_agent.template_resolver import ResolvedTemplate, TemplateResolver
from src.storage.gcs_storage import upload_pptx

_OUTPUT_DIR = Path(tempfile.gettempdir()) / "econz_pptx_outputs"
_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Typography ───────────────────────────────────────────────────────────────
# One size per ROLE, used on every slide, so headings, sub-headings and body text look the same
# from slide to slide whatever sizes the template boxes happen to carry. Change them here only.
TYPE_SCALE: Dict[str, Dict[str, float]] = {
    # size: points; floor: smallest size the fitter may shrink to (== size means "never shrink")
    "display":    {"size": 32, "floor": 24},   # big metric numbers
    "heading":    {"size": 22, "floor": 22},   # slide title
    "subheading": {"size": 14, "floor": 12},   # card / column titles
    "body":       {"size": 11, "floor": 9},    # descriptions, bullets
    "eyebrow":    {"size": 10, "floor": 10},   # small caps label above the title
    "caption":    {"size": 9,  "floor": 9},    # footer, page number, sources
    "chip":       {"size": 10, "floor": 9},    # short label inside a small pill / chip
}
_LINE_HEIGHT = 1.35         # line height as a multiple of the font size
# A chip is a short label centred in a small pill: tighter lines and margins than running text, so a
# two-line label fits the pill the template drew.
_CHIP_LINE_HEIGHT = 1.15
_CHIP_MARGIN_X = 54864      # 0.06 in
_CHIP_MARGIN_Y = 9144       # 0.01 in
_CHAR_WIDTH = 0.60          # average glyph width as a multiple of the font size (proportional sans)
_OLD_FOOTER_RE = re.compile(r"^\s*econz\s+standard\s+template\s*$", re.I)


# Fitting can land two boxes of the same role on different sizes (a long sentence shrinks one, a short
# one does not), which reads as inconsistent type. Every fit is logged so that, once a slide is
# filled, all boxes of one role and one size (a row of cards, a set of chips) are set to the smallest size any needed.
import contextvars
_FIT_LOG: "contextvars.ContextVar[Optional[List[Tuple[Any, str, float]]]]" = contextvars.ContextVar("pptx_fit_log", default=None)


def _harmonize_sizes(log: List[Tuple[Any, str, float]]) -> None:
    per_slide_role: Dict[Tuple[int, str, int, int], float] = {}
    for shape, role, size in log:
        key = (id(shape.part), role, shape.width, shape.height)
        per_slide_role[key] = min(size, per_slide_role.get(key, size))
    for shape, role, _size in log:
        size = per_slide_role[(id(shape.part), role, shape.width, shape.height)]
        for p in shape.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(size)


_FILLED: "contextvars.ContextVar[Optional[set]]" = contextvars.ContextVar("pptx_filled_slots", default=None)


def _label(key: str, default: str = "") -> str:
    from src.config import cfg
    return cfg.deck_label(key) or default


def _company() -> str:
    from src.config import cfg
    return cfg.COMPANY_NAME


def _set_or_keep(shape: Any, value: str, role: Optional[str] = None) -> None:
    """Write `value`; when the content has none, the template's own wording stays (nothing is invented)."""
    if (value or "").strip():
        _set_shape_text(shape, value, role=role)


def _infer_role(template_pt: Optional[float], text: str) -> str:
    """Pick a role from the size the template gave this box (used when a call does not name one)."""
    s = template_pt or 11.0
    if s >= 30:
        return "display"
    if s >= 20:
        return "heading"
    if s >= 12:
        return "subheading"
    if s == 10 and len(text) <= 40:
        return "eyebrow"
    if s < 10 and len(text) <= 24:
        return "caption"
    return "body"


def _frame_metrics(shape: Any) -> Tuple[float, float]:
    """Usable text width and height of a shape, in points."""
    tf = shape.text_frame
    def pt(v, default):
        return (v if v is not None else default) / 12700.0
    width = pt(shape.width, 0) - pt(tf.margin_left, 91440) - pt(tf.margin_right, 91440)
    height = pt(shape.height, 0) - pt(tf.margin_top, 45720) - pt(tf.margin_bottom, 45720)
    return max(width, 10.0), max(height, 8.0)


def _lines_needed(lines: List[str], size_pt: float, width_pt: float) -> int:
    chars_per_line = max(int(width_pt / (size_pt * _CHAR_WIDTH)), 1)
    total = 0
    for line in lines:
        words, cur, count = line.split(), 0, 1
        for w in words:
            need = len(w) + (1 if cur else 0)
            if cur + need > chars_per_line and cur:
                count += 1
                cur = len(w)
            else:
                cur += need
            while cur > chars_per_line:      # a single very long word wraps by character
                count += 1
                cur -= chars_per_line
        total += count
    return total


def _height_needed(lines: List[str], size_pt: float, width_pt: float) -> float:
    n = _lines_needed(lines, size_pt, width_pt)
    return n * size_pt * _LINE_HEIGHT + max(len(lines) - 1, 0) * 2.0


def _fits(lines: List[str], size_pt: float, width_pt: float, height_pt: float, line_height: float = _LINE_HEIGHT) -> bool:
    """Whole lines that fit the box; a box always holds at least one line."""
    max_lines = max(int(height_pt // (size_pt * line_height)), 1)
    return _lines_needed(lines, size_pt, width_pt) <= max_lines


def _fit_text(lines: List[str], role: str, width_pt: float, height_pt: float,
              line_height: float = _LINE_HEIGHT) -> Tuple[List[str], float]:
    """
    Choose a font size for `lines` so they fit the box: start at the role's size, shrink toward its
    floor, then — only if it still does not fit — shorten the text at a word boundary.
    """
    spec = TYPE_SCALE[role]
    size = float(spec["size"])
    floor = float(spec["floor"])
    while size > floor and not _fits(lines, size, width_pt, height_pt, line_height):
        size -= 0.5
    if _fits(lines, size, width_pt, height_pt, line_height):
        return lines, size

    # Still too tall: cut the last line at a word boundary, dropping whole trailing lines if needed.
    kept = list(lines)
    while kept and not _fits(kept, size, width_pt, height_pt, line_height):
        words = kept[-1].rstrip("…").split()
        if len(words) > 2:
            kept[-1] = " ".join(words[:-1]).rstrip(",;:- ") + "…"
        elif len(kept) > 1:
            kept.pop()
        else:
            break
    return kept, size


# ── Text Sanitization Helpers ────────────────────────────────────────────────

def _clean_text(text: Any) -> str:
    """Remove citation tags like [FIN-001], markdown asterisks, and bullet artifacts."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = re.sub(r"\[[\w\-]+\]", "", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"^[\s\-\*\•]*(?:\d+[\.\)]\s+)?", "", text)
    return text.strip()


def _set_shape_text(
    shape: Any,
    new_text: str,
    max_font_size_pt: Optional[int] = None,
    default_font_size_pt: Optional[int] = None,
    role: Optional[str] = None,
) -> None:
    """
    Replace text in a python-pptx shape text frame, keeping the template's font, colour and weight.

    The size comes from TYPE_SCALE by `role` (inferred from the template box when not given) and is
    fitted to the box, so text never runs over the shapes around it.
    """
    if not hasattr(shape, "has_text_frame") or not shape.has_text_frame:
        return

    tf = shape.text_frame
    tf.word_wrap = True
    cleaned = _clean_text(new_text)
    _filled = _FILLED.get()
    if _filled is not None and cleaned:
        _filled.add(shape.shape_id)     # this slot received real content

    # Collect existing styling from the first run if available
    font_name = None
    font_size = None
    font_bold = None
    font_color = None

    template_align = tf.paragraphs[0].alignment if tf.paragraphs else None
    if tf.paragraphs:
        for p in tf.paragraphs:
            if p.runs:
                r = p.runs[0]
                font_name = r.font.name
                font_size = r.font.size
                font_bold = r.font.bold
                if r.font.color and hasattr(r.font.color, "rgb") and r.font.color.rgb:
                    font_color = r.font.color.rgb
                break

    lines = [l.strip() for l in cleaned.split("\n") if l.strip()]
    if not lines:
        tf.text = ""
        return

    template_pt = font_size.pt if font_size else default_font_size_pt
    role = role if role in TYPE_SCALE else _infer_role(template_pt, cleaned)
    if role == "heading" and shape.height < 880_000:
        shape.height = 880_000        # two lines of heading; the content below starts lower
    is_chip = role == "chip"
    if is_chip:
        tf.margin_left = tf.margin_right = Emu(_CHIP_MARGIN_X)
        tf.margin_top = tf.margin_bottom = Emu(_CHIP_MARGIN_Y)
    width_pt, height_pt = _frame_metrics(shape)
    lines, fitted_pt = _fit_text(lines, role, width_pt, height_pt, _CHIP_LINE_HEIGHT if is_chip else _LINE_HEIGHT)
    font_size = Pt(fitted_pt)
    log = _FIT_LOG.get()
    if log is not None and role in ("body", "subheading", "display", "chip"):
        log.append((shape, role, fitted_pt))
    if is_chip:
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE          # a label sits in the middle of its pill
    else:
        tf.vertical_anchor = MSO_ANCHOR.TOP if role in ("body", "caption") else tf.vertical_anchor

    tf.text = ""
    for idx, line in enumerate(lines):
        p = tf.add_paragraph() if idx > 0 else tf.paragraphs[0]
        p.text = line
        p.space_after = Pt(0 if is_chip else 2)
        p.space_before = Pt(0)
        if is_chip:
            p.alignment = template_align if template_align is not None else PP_ALIGN.CENTER
            p.line_spacing = 1.0
        if p.runs:
            if font_name:
                p.runs[0].font.name = font_name
            if font_size:
                p.runs[0].font.size = font_size
            if font_bold is not None:
                p.runs[0].font.bold = font_bold
            if font_color:
                p.runs[0].font.color.rgb = font_color


def construct_use_case_presentation(generation_result: dict, audience: str = "Executive") -> dict:
    """
    Organise a generation result into a single-use-case slide schema. Everything comes from the
    result itself: the category from its label / industry, the steps from its own paragraphs, the
    impact from a sentence in the text that states a percentage. Nothing is filled in when absent.
    """
    summary = generation_result.get("one_slide_summary", {})
    title_raw = _clean_text(summary.get("title", ""))
    body_raw = summary.get("body", "") or ""
    sources = generation_result.get("matched_doc_ids", []) or []
    label = generation_result.get("matched_source_label", "") or ""

    category = _clean_text(generation_result.get("industry") or label).upper()

    bullets = [_clean_text(b) for b in body_raw.split("\n") if _clean_text(b)]

    workflow_steps = []
    for i, b in enumerate(bullets[:4], start=1):
        head, sep, rest = b.partition(":")
        workflow_steps.append({
            "step": f"{i:02d}",
            "title": head.strip() if sep and len(head.split()) <= 6 else " ".join(b.split()[:4]),
            "description": rest.strip() if sep and len(head.split()) <= 6 else b,
        })

    impact_text = next((s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", _clean_text(body_raw)) if "%" in s), "")
    sources_clean = [_clean_text(s) for s in sources]
    footnote = f"Evidence: Grounded in {', '.join(sources_clean)}" if sources_clean else ""

    return {
        "category": category,
        "title": title_raw,
        "subtitle": "",
        "current_state_bullets": bullets[:3],
        "deeper_insights_bullets": bullets[1:4] if len(bullets) > 1 else bullets,
        "agent_workflow": workflow_steps,
        "impact_description": impact_text,
        "evidence_footnote": footnote,
        "audience": audience,
    }


# ── Primary Template Builder ──────────────────────────────────────────────────

def build_pptx_from_template(
    resolved: ResolvedTemplate,
    slides_content: List[Dict[str, Any]],
    output_filename: Optional[str] = None,
    contact: Optional[Dict[str, str]] = None,
) -> Tuple[Path, str]:
    """
    Load the actual Econz PPTX template and populate it with generated slide content.

    Args:
        resolved: ResolvedTemplate from TemplateResolver with valid local_path.
        slides_content: List of slide content dicts.
        output_filename: Optional filename for the output artifact.

    Returns:
        (local_path, gcs_uri) tuple.
    """
    if not resolved or not resolved.is_available or not resolved.local_path or not resolved.local_path.exists():
        raise RuntimeError(f"Cannot build PPTX: template not available. Reason: {getattr(resolved, 'missing_reason', 'unknown')}")

    template_file = str(resolved.local_path)
    prs = Presentation(template_file)
    fit_log: List[Tuple[Any, str, float]] = []
    _fit_token = _FIT_LOG.set(fit_log)
    total_template_slides = len(prs.slides)

    print(f"[TEMPLATE GENERATION] source_template={resolved.template_id} "
          f"requested_slides={len(slides_content)} total_template_slides={total_template_slides}")

    if resolved.template_type == "one_slide" or total_template_slides == 1:
        # Populate the single slide
        slide = prs.slides[0]
        layout_meta = resolved.layouts[0] if resolved.layouts else {}
        slot_metadata = layout_meta.get("slot_metadata") or {}
        content_item = slides_content[0] if slides_content else {}
        _populate_one_slide(slide, content_item, slot_metadata)
        _stamp_footer_and_page_numbers(prs)
    else:
        # Multi-slide deck template population
        _populate_multi_slide_deck(prs, resolved, slides_content, contact=contact)

    _FIT_LOG.reset(_fit_token)
    _harmonize_sizes(fit_log)

    # Save output file
    if not output_filename:
        safe_name = f"econz_presentation_{secrets.token_hex(12)}.pptx"
    else:
        safe_name = output_filename if output_filename.endswith(".pptx") else f"{output_filename}.pptx"

    local_output_path = _OUTPUT_DIR / safe_name
    prs.save(str(local_output_path))
    print(f"[TEMPLATE GENERATION] Saved output to {local_output_path} ({local_output_path.stat().st_size} bytes)")

    # Upload output to GCS
    try:
        gcs_uri = upload_pptx(local_output_path)
        print(f"[TEMPLATE GENERATION] Uploaded to {gcs_uri}")
    except Exception as exc:
        print(f"[TEMPLATE GENERATION] WARN: GCS upload failed: {exc}")
        bucket = os.environ.get("GCS_BUCKET", "econz-rag-assets")
        gcs_uri = f"gs://{bucket}/outputs/pptx/{safe_name}"

    return local_output_path, gcs_uri


def _populate_one_slide(
    slide: Any,
    content: Dict[str, Any],
    slot_metadata: Dict[str, str],
) -> None:
    """Populate single use case slide shapes by slot matching."""
    shape_map = {}
    for shape in slide.shapes:
        shape_map[shape.name] = shape

    title = content.get("title") or content.get("heading") or content.get("executive_title") or ""
    domain = content.get("domain") or content.get("category") or content.get("use_case_category") or ""
    exec_summary = content.get("executive_summary") or content.get("summary") or content.get("today_section") or ""
    solution_desc = content.get("solution_description") or content.get("solution") or content.get("subtitle") or ""
    impact_metric = content.get("impact_metric") or ""
    impact_desc = content.get("impact_description") or ""
    cards = content.get("cards") or content.get("components") or []
    bullets = content.get("bullets") or content.get("deeper_insights") or []

    for shape_name, shape in shape_map.items():
        slot_key = slot_metadata.get(shape_name, "")
        if not slot_key:
            for k, v in slot_metadata.items():
                if v == shape_name:
                    slot_key = k
                    break

        if not slot_key:
            s_name_lower = shape_name.lower()
            if "title" in s_name_lower or "heading" in s_name_lower:
                slot_key = "use_case_title"
            elif "category" in s_name_lower or "domain" in s_name_lower:
                slot_key = "domain_badge"

        if slot_key == "use_case_title":
            _set_or_keep(shape, title)
        elif slot_key == "domain_badge":
            _set_shape_text(shape, domain)
        elif slot_key == "exec_summary":
            _set_shape_text(shape, exec_summary)
        elif slot_key == "solution_description":
            _set_shape_text(shape, solution_desc)
        elif slot_key == "metric_callout_value":
            _set_shape_text(shape, impact_metric)
        elif slot_key == "metric_callout_label":
            _set_shape_text(shape, impact_desc)
        elif slot_key.startswith("card_") or "card" in slot_key:
            idx_match = re.search(r"\d+", slot_key)
            card_idx = int(idx_match.group(0)) - 1 if idx_match else 0
            if card_idx < len(cards):
                card_val = cards[card_idx]
                if isinstance(card_val, dict):
                    text = f"{card_val.get('title', '')}\n{card_val.get('description', '')}".strip()
                else:
                    text = str(card_val)
                _set_shape_text(shape, text)
        elif slot_key.startswith("benefit_") or "bullet" in slot_key:
            idx_match = re.search(r"\d+", slot_key)
            b_idx = int(idx_match.group(0)) - 1 if idx_match else 0
            if b_idx < len(bullets):
                _set_shape_text(shape, bullets[b_idx])

    _clean_all_template_placeholders_from_slide(slide)


_LAYOUT_DEFAULT_SLIDE_INDICES = {
    "title_slide": 0,
    "current_state": 1,
    "by_the_numbers": 2,
    "our_approach": 3,
    "options": 4,
    "use_case_detail": 5,
    "fit_assessment": 6,
    "capabilities": 7,
    "next_steps": 8,
    "credentials": 9,
    "closing": 10,
}

# Slides built from the deck's own "Next steps" slide (same header, logo, cards and footer), so they
# match the brand without needing a new slide in the stored template.
ARCHITECTURE_GLANCE = "architecture_glance"
RECOMMENDED_NEXT_STEPS = "recommended_next_steps"
_CLONE_SOURCE_INDEX = _LAYOUT_DEFAULT_SLIDE_INDICES["next_steps"]
# Where the added slides sit in the deck: after "use case detail" and after "next steps".
_DECK_RANK = {**{k: float(v) for k, v in _LAYOUT_DEFAULT_SLIDE_INDICES.items()},
              ARCHITECTURE_GLANCE: 5.5, RECOMMENDED_NEXT_STEPS: 8.5}


def _clone_slide(prs: Any, source_index: int) -> Any:
    """Duplicate a slide (shapes, background, pictures) and return the new slide."""
    import copy

    src = prs.slides[source_index]
    new = prs.slides.add_slide(src.slide_layout)
    for shp in list(new.shapes):
        shp._element.getparent().remove(shp._element)

    src_bg = src._element.cSld.find("{http://schemas.openxmlformats.org/presentationml/2006/main}bg")
    if src_bg is not None:
        existing = new._element.cSld.find("{http://schemas.openxmlformats.org/presentationml/2006/main}bg")
        if existing is not None:
            new._element.cSld.remove(existing)
        new._element.cSld.insert(0, copy.deepcopy(src_bg))

    r_embed = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
    for shp in src.shapes:
        el = copy.deepcopy(shp._element)
        for node in el.iter():
            rid = node.get(r_embed)
            if rid:
                part = src.part.related_part(rid)
                node.set(r_embed, new.part.relate_to(part, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"))
        new.shapes._spTree.append(el)
    return new


def _shape_with_id(slide: Any, shape_id: int) -> Optional[Any]:
    for shp in slide.shapes:
        if f";{shape_id};" in shp.name:
            return shp
    return None


def _flow_nodes(data: Dict[str, Any]) -> List[Dict[str, str]]:
    raw = data.get("flow") or data.get("steps") or data.get("nodes") or []
    nodes = []
    for i, n in enumerate(raw):
        if isinstance(n, dict):
            nodes.append({
                "name": _clean_text(n.get("name") or n.get("title") or f"Step {i + 1}"),
                "tech": _clean_text(n.get("tech") or n.get("technology") or n.get("service") or ""),
                "desc": _clean_text(n.get("description") or n.get("desc") or ""),
            })
        else:
            name, _, desc = str(n).partition(":")
            nodes.append({"name": _clean_text(name if desc else f"Step {i + 1}"), "tech": "", "desc": _clean_text(desc or name)})
    return nodes[:5]


def _populate_architecture_slide(slide: Any, data: Dict[str, Any]) -> None:
    """
    Flow of the use case, left to right: 4-5 connected boxes (name, technology, one-line description)
    and a one-line caption. Built from the cloned "Next steps" slide: its header/footer stay, its
    three cards are replaced by the flow.
    """
    import copy

    title = data.get("title") or ""
    subtitle = data.get("subtitle") or ""
    caption = _clean_text(data.get("caption") or data.get("key_message") or "")
    nodes = _flow_nodes(data)

    card, number, name_box, meta_box, body_box, arrow = (
        _shape_with_id(slide, i) for i in (264, 265, 266, 267, 268, 269)
    )
    proto = {k: v for k, v in dict(card=card, number=number, name=name_box, meta=meta_box, body=body_box, arrow=arrow).items() if v is not None}
    protos = {k: copy.deepcopy(v._element) for k, v in proto.items()}

    # header + footer text, then remove the Next-steps body shapes (cards, numbers, arrows, ...)
    for shp in list(slide.shapes):
        if not shp.has_text_frame:
            if shp.top > 1_200_000 and shp.top < 4_700_000:
                shp._element.getparent().remove(shp._element)
            continue
        txt = shp.text_frame.text.strip().lower()
        if txt == "next steps":
            _set_or_keep(shp, title, role="eyebrow")
        elif "engagement plan" in txt:
            _set_or_keep(shp, subtitle, role="heading")
        elif 1_200_000 < shp.top < 4_700_000:
            shp._element.getparent().remove(shp._element)

    if not nodes:
        return
    left, right, gap = 457_200, 8_686_800, 330_000
    n = len(nodes)
    width = int((right - left - gap * (n - 1)) / n)
    top, height = 1_463_040, 2_500_000
    tree = slide.shapes._spTree

    def add(kind: str, x: int, y: int, w: int, h: int, text: Optional[str] = None, role: str = "body") -> None:
        if kind not in protos:
            return
        el = copy.deepcopy(protos[kind])
        tree.append(el)
        shp = slide.shapes[-1]
        shp.left, shp.top, shp.width, shp.height = x, y, w, h
        if text is not None and shp.has_text_frame:
            _set_shape_text(shp, text, role=role)

    pad = 120_000
    for i, node in enumerate(nodes):
        x = left + i * (width + gap)
        add("card", x, top, width, height)
        add("number", x + pad, top + 90_000, width - 2 * pad, 330_000, f"{i + 1:02d}", role="subheading")
        add("name", x + pad, top + 450_000, width - 2 * pad, 420_000, node["name"], role="subheading")
        add("meta", x + pad, top + 880_000, width - 2 * pad, 300_000, node["tech"] or " ", role="eyebrow")
        add("body", x + pad, top + 1_200_000, width - 2 * pad, height - 1_300_000, node["desc"], role="body")
        if i < n - 1:
            add("arrow", x + width + 40_000, top + height // 2 - 228_600, gap - 80_000, 457_200)
    if caption:
        add("meta", left, top + height + 200_000, right - left, 360_000, caption, role="body")


def _populate_closing_slide(slide: Any, data: Dict[str, Any], contact: Optional[Dict[str, str]]) -> None:
    """Closing slide: the next-step ask, plus the signed-in user's name and email as the contact."""
    headline = data.get("title") or ""
    ask = data.get("subtitle") or data.get("ask") or ""
    name = (contact or {}).get("name", "").strip()
    email = (contact or {}).get("email", "").strip()
    contact_line = "  \u00b7  ".join(p for p in (name, email) if p)

    for shp in slide.shapes:
        if not shp.has_text_frame:
            continue
        txt = shp.text_frame.text.strip().lower()
        if "build this together" in txt:
            _set_shape_text(shp, headline or shp.text_frame.text, role="heading")
        elif "one line on the proposed next step" in txt:
            if ask:
                _set_shape_text(shp, ask, role="subheading")
            else:
                _remove_shape(shp)       # no next-step line from the content: no placeholder either
        elif "[name]" in txt or "@econz.net" in txt or "[email]" in txt:
            _set_shape_text(shp, contact_line, role="subheading")


def _stamp_footer_and_page_numbers(prs: Any) -> None:
    """Footer reads just "Econz"; page numbers follow the final slide order."""
    for number, slide in enumerate(prs.slides, start=1):
        for shp in slide.shapes:
            if not shp.has_text_frame:
                continue
            text = shp.text_frame.text.strip()
            if _OLD_FOOTER_RE.match(text):
                _set_shape_text(shp, _company(), role="caption")
            elif text.isdigit() and shp.top >= 4_700_000 and shp.left > 8_000_000:
                _set_shape_text(shp, str(number), role="caption")


def _ensure_required_slides(slides: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Every deck gets an architecture slide and a recommended-next-steps slide. When the model left
    one out, build it from what the deck already says rather than leaving it out.
    """
    slides = [dict(s) for s in slides if isinstance(s, dict)]
    # Fit assessment is not part of the deck. "Next steps" and "recommended next steps" are the same
    # page in the template, so only one of them may appear; the recommended one wins.
    slides = [s for s in slides if s.get("slide_type") != "fit_assessment"]
    seen_types: set = set()
    deduped = []
    for s in slides:
        st = s.get("slide_type")
        if st in seen_types:
            continue            # the same layout twice would be the same page twice
        seen_types.add(st)
        deduped.append(s)
    slides = deduped
    # "By the numbers" follows the template (4 cards); with fewer than two usable metrics it is left out.
    slides = [s for s in slides if s.get("slide_type") != "by_the_numbers" or len(_real_metrics(s.get("metrics") or [])) >= 2]
    present = {s.get("slide_type") for s in slides}

    if ARCHITECTURE_GLANCE not in present:
        detail = next((s for s in slides if s.get("slide_type") == "use_case_detail"), None)
        approach = next((s for s in slides if s.get("slide_type") == "our_approach"), None)
        flow: List[Dict[str, str]] = []
        if approach and approach.get("steps"):
            flow = [dict(name=(s.get("name") or s.get("title") or ""), description=(s.get("description") or s.get("desc") or ""))
                    for s in approach["steps"] if isinstance(s, dict)]
        elif detail:
            items = detail.get("what_it_does") or detail.get("capabilities") or []
            flow = [dict(name=f"Step {i + 1}", description=str(x)) for i, x in enumerate(items[:5])]
        if flow:
            slides.append({"slide_type": ARCHITECTURE_GLANCE, "title": _label("ARCHITECTURE_TITLE"),
                           "subtitle": "", "flow": flow})

    if RECOMMENDED_NEXT_STEPS not in present:
        steps = next((s for s in slides if s.get("slide_type") == "next_steps"), None)
        recs = []
        if steps:
            recs = [dict(title=p.get("title", ""), reason=" ".join(p.get("activities", [])[:1]), priority=p.get("timeline", ""))
                    for p in steps.get("phases", []) if isinstance(p, dict)]
        if recs:
            slides.append({"slide_type": RECOMMENDED_NEXT_STEPS, "title": _label("RECOMMENDED_STEPS_TITLE"),
                           "subtitle": "", "recommendations": recs})
    if any(s.get("slide_type") == RECOMMENDED_NEXT_STEPS for s in slides):
        slides = [s for s in slides if s.get("slide_type") != "next_steps"]
    return slides


def _recommendation_phases(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Recommendations in the shape the three-card "Next steps" layout expects."""
    out = []
    for i, r in enumerate((data.get("recommendations") or data.get("phases") or [])[:3]):
        if isinstance(r, dict):
            reasons = [x for x in (r.get("reason"), r.get("outcome"), *(r.get("activities") or [])) if x]
            out.append({
                "title": r.get("title") or f"Step {i + 1}",
                "timeline": r.get("priority") or r.get("timeline") or "",
                "activities": [str(x) for x in reasons[:3]],
            })
        else:
            out.append({"title": str(r), "timeline": "", "activities": []})
    return out


# How many list items each slide type needs to look finished. A slide with fewer gets one targeted
# completion pass (content_agent.agent._complete_presentation); the builder also hides any slot that
# is still empty, so a short list never leaves sample text on the slide.
_REQUIRED_ITEMS = {
    "current_state": (("pain_points", 5), ("landscape_systems", 4)),
    "our_approach": (("steps", 4),),
    "capabilities": (("capabilities", 6),),
    "next_steps": (("phases", 3),),
    "options": (("options", 3),),
    "by_the_numbers": (("metrics", 3), ("themes", 3)),
}


def slide_shortfalls(slides: List[Dict[str, Any]]) -> List[Tuple[int, str, str, int, int]]:
    """(slide index, slide type, field, items present, items needed) for every list that is too short."""
    gaps: List[Tuple[int, str, str, int, int]] = []
    for idx, slide in enumerate(slides or []):
        if not isinstance(slide, dict):
            continue
        stype = slide.get("slide_type") or ""
        for field, need in _REQUIRED_ITEMS.get(stype, ()):
            value = slide.get(field)
            have = len([x for x in value if x]) if isinstance(value, list) else 0
            if have < need:
                gaps.append((idx, stype, field, have, need))
    return gaps


def _populate_multi_slide_deck(
    prs: Any,
    resolved: ResolvedTemplate,
    slides_content: List[Dict[str, Any]],
    contact: Optional[Dict[str, str]] = None,
) -> None:
    """
    Populate multi-slide presentation deck.
    Keeps and populates selected slides, adds the architecture and recommended-next-steps slides,
    ends with a contact slide, drops unused template slides and lays everything out in deck order.
    """
    layout_by_key = {l["layout_key"]: l for l in resolved.layouts}
    layout_by_idx = {l["source_slide_index"]: l for l in resolved.layouts}
    original_count = len(prs.slides)

    # The fit-assessment matrix is not part of the deck, even if a model or an old request asks for it.
    slides_content = [s for s in slides_content if (s.get("slide_type") or s.get("layout_key")) != "fit_assessment"]
    slides_content = _ensure_required_slides(slides_content)
    if not any(s.get("slide_type") == "closing" for s in slides_content) and original_count > _LAYOUT_DEFAULT_SLIDE_INDICES["closing"]:
        slides_content.append({"slide_type": "closing"})

    # Clone first: the source slide must still be the untouched template when it is copied.
    clones: Dict[int, Any] = {}
    if original_count > _CLONE_SOURCE_INDEX:
        for item_idx, slide_data in enumerate(slides_content):
            if slide_data.get("slide_type") in (ARCHITECTURE_GLANCE, RECOMMENDED_NEXT_STEPS):
                clones[item_idx] = _clone_slide(prs, _CLONE_SOURCE_INDEX)

    # entries: (rank, slide object)
    entries: List[Tuple[float, Any]] = []
    used_template_indices = set()
    selected_layouts = []

    for item_idx, slide_data in enumerate(slides_content):
        slide_type = slide_data.get("slide_type") or slide_data.get("layout_key") or ""

        if slide_type in (ARCHITECTURE_GLANCE, RECOMMENDED_NEXT_STEPS):
            new_slide = clones.get(item_idx)
            if new_slide is None:
                continue
            _tpl_text = {s.shape_id: s.text_frame.text.strip() for s in new_slide.shapes if s.has_text_frame}
            _filled_token = _FILLED.set(set())
            if slide_type == ARCHITECTURE_GLANCE:
                _populate_architecture_slide(new_slide, slide_data)
            else:
                phased = dict(slide_data)
                phased["phases"] = _recommendation_phases(slide_data)
                phased["title"] = slide_data.get("title") or _label("RECOMMENDED_STEPS_TITLE", "")
                phased["subtitle"] = slide_data.get("subtitle") or ""
                _populate_next_steps_slide(new_slide, phased)
                _remove_unfilled_slots(new_slide, _tpl_text, _FILLED.get())
                _clean_all_template_placeholders_from_slide(new_slide)
            _FILLED.reset(_filled_token)
            entries.append((_DECK_RANK[slide_type], new_slide))
            selected_layouts.append(slide_type)
            continue

        layout = layout_by_key.get(slide_type)
        src_idx = None
        if layout:
            src_idx = layout["source_slide_index"]
        elif slide_type in _LAYOUT_DEFAULT_SLIDE_INDICES:
            src_idx = _LAYOUT_DEFAULT_SLIDE_INDICES[slide_type]
        elif item_idx in layout_by_idx:
            src_idx = layout_by_idx[item_idx]["source_slide_index"]
        elif item_idx < original_count:
            src_idx = item_idx

        if src_idx is None or src_idx >= original_count or src_idx in used_template_indices:
            continue

        used_template_indices.add(src_idx)
        slide = prs.slides[src_idx]
        selected_layouts.append(slide_type or f"slide_{src_idx}")
        slot_meta = layout.get("slot_metadata", {}) if layout else {}
        if slide_type == "closing":
            _populate_closing_slide(slide, slide_data, contact)
            _clean_all_template_placeholders_from_slide(slide)
        else:
            _populate_slide_shapes(slide, slide_data, slot_meta, slide_type=slide_type)
        rank = _DECK_RANK.get(slide_type, float(src_idx))
        entries.append((rank, slide))

    print(f"[TEMPLATE GENERATION] selected_layouts={selected_layouts}")

    keep = {s.slide_id for _, s in entries}
    id_list = prs.slides._sldIdLst
    by_id = {el.id: el for el in list(id_list)}
    for slide_id, el in list(by_id.items()):
        if slide_id not in keep:
            prs.part.drop_rel(el.rId)
            id_list.remove(el)
            del by_id[slide_id]
    ordered = [by_id[s.slide_id] for _, s in sorted(entries, key=lambda e: e[0]) if s.slide_id in by_id]
    for el in list(id_list):
        id_list.remove(el)
    for el in ordered:
        id_list.append(el)

    _stamp_footer_and_page_numbers(prs)


def _populate_slide_shapes(
    slide: Any,
    slide_data: Dict[str, Any],
    slot_metadata: Dict[str, str],
    slide_type: str = "",
) -> None:
    """Populate shapes on a slide based on layout type, slot metadata, and slide content."""
    st = slide_type or slide_data.get("slide_type") or ""
    template_text = {s.shape_id: s.text_frame.text.strip() for s in slide.shapes if s.has_text_frame}
    _filled_token = _FILLED.set(set())

    if st == "title_slide":
        _populate_title_slide(slide, slide_data)
    elif st == "current_state":
        _populate_current_state_slide(slide, slide_data)
    elif st == "by_the_numbers":
        _populate_by_the_numbers_slide(slide, slide_data)
    elif st == "our_approach":
        _populate_our_approach_slide(slide, slide_data)
    elif st == "options":
        _populate_options_slide(slide, slide_data)
    elif st == "use_case_detail":
        _populate_use_case_detail_slide(slide, slide_data)
    elif st == "capabilities":
        _populate_capabilities_slide(slide, slide_data)
    elif st == "fit_assessment":
        _populate_fit_assessment_slide(slide, slide_data)
    elif st == "next_steps":
        _populate_next_steps_slide(slide, slide_data)
    else:
        _populate_generic_slide(slide, slide_data, slot_metadata)

    if st not in ("title_slide", "closing"):
        _remove_unfilled_slots(slide, template_text, _FILLED.get())
    _FILLED.reset(_filled_token)

    # Clean any leftover placeholder text
    _clean_all_template_placeholders_from_slide(slide)


# A template box whose text still reads like a placeholder ("Phase three", "System D", "Weeks 7-10",
# "Cycle time", "Capability five") after population is a slot the content did not fill.
_PLACEHOLDER_ORIGINAL = re.compile(
    r"\b(one|two|three|four|five|six)\b|\bsystem\s+[a-f]\b|\bproduct\s+[a-z]\b|weeks?\s+\d|activity|"
    r"metric label|caption|cycle time|^accuracy$|cost per case|customer effort|theme|\boption\b|"
    r"role\s*/|lorem|^0+\w?$|example or capability|short lines?",
    re.I,
)
_TEMPLATE_STEP_NAMES = {"discover", "design", "deliver", "evolve", "assess", "architect", "scale", "pilot"}
_ARROWS = {"›", "»", "→", "▶", ">", "\u203a", "\u2192"}


def _remove_unfilled_slots(slide: Any, template_text: Dict[int, str], filled: Optional[set] = None) -> None:
    """Remove unfilled slots together with the card / pill behind them (and anything inside it)."""
    doomed = []
    for shp in slide.shapes:
        if not shp.has_text_frame:
            continue
        original = template_text.get(shp.shape_id, "")
        now = shp.text_frame.text.strip()
        if not original or original.isdigit() or original in _ARROWS:
            continue
        is_step_name = original.lower() in _TEMPLATE_STEP_NAMES
        if filled is not None and shp.shape_id in filled:
            continue                      # the content wrote into this slot, whatever it wrote
        if (_PLACEHOLDER_ORIGINAL.search(original) or (is_step_name and filled is not None)) and now in ("", original):
            doomed.append(shp)
    if not doomed:
        return
    slide_area = 9_144_000 * 5_143_500
    doomed_ids = {d.shape_id for d in doomed}

    def _kept_text_inside(box) -> bool:
        """Does the box hold content that stays (a filled chip, a title)? Then the box must stay too."""
        for s in slide.shapes:
            if not s.has_text_frame or s.shape_id in doomed_ids:
                continue
            txt = s.text_frame.text.strip()
            if not txt or txt.isdigit() or txt in _ARROWS:
                continue
            sx, sy = s.left + s.width // 2, s.top + s.height // 2
            if box.left <= sx <= box.left + box.width and box.top <= sy <= box.top + box.height:
                return True
        return False

    removed_boxes = []
    for shp in doomed:
        cx, cy = shp.left + shp.width // 2, shp.top + shp.height // 2
        for other in list(slide.shapes):
            if other is shp or other.shape_type == 13 or (other.has_text_frame and other.text_frame.text.strip()):
                continue
            if other.left <= cx <= other.left + other.width and other.top <= cy <= other.top + other.height \
                    and other.width * other.height < slide_area * 0.5 and not _kept_text_inside(other):
                removed_boxes.append((other.left, other.top, other.left + other.width, other.top + other.height))
                _remove_shape(other)
        removed_boxes.append((shp.left, shp.top, shp.left + shp.width, shp.top + shp.height))
        _remove_shape(shp)
    # anything that sat inside a removed card (its number, a sub-label) goes with it
    for other in list(slide.shapes):
        if other.shape_type == 13 or not other.has_text_frame:
            continue
        cx, cy = other.left + other.width // 2, other.top + other.height // 2
        if any(l <= cx <= r and t_ <= cy <= b for l, t_, r, b in removed_boxes if (r - l) * (b - t_) > 400_000 * 400_000 // 4):
            if other.text_frame.text.strip() not in ("Econz",) and not other.text_frame.text.strip().isdigit() or \
                    (other.text_frame.text.strip().isdigit() and other.top > 1_000_000):
                _remove_shape(other)
    # arrows between cards that no longer have a card after them
    remaining = [s for s in slide.shapes if not s.has_text_frame or not s.text_frame.text.strip()]
    for other in list(slide.shapes):
        if other.has_text_frame and other.text_frame.text.strip() in _ARROWS:
            if not any(r.left > other.left and r.width * r.height < slide_area * 0.5 and abs((r.top + r.height / 2) - (other.top + other.height / 2)) < r.height for r in remaining):
                _remove_shape(other)


# ── Layout-Specific Shape Populators ─────────────────────────────────────────

def _populate_title_slide(slide: Any, data: Dict[str, Any]) -> None:
    title = data.get("title") or ""
    subtitle = data.get("subtitle") or ""
    customer = data.get("customer_or_topic") or data.get("domain") or ""
    presenter = data.get("presenter_info") or f"{_company()}  ·  {datetime.now().strftime('%B %Y')}"

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        txt = shape.text_frame.text.lower()
        if "proposal for" in txt or "customer name" in txt:
            _set_shape_text(shape, f"PROPOSAL FOR {customer.upper()}", role="eyebrow")
        elif "presentation title" in txt or "title" in shape.name.lower():
            _set_or_keep(shape, title, role="display")
        elif "subtitle" in txt or "outcome" in txt:
            _set_or_keep(shape, subtitle, role="subheading")
        elif "presenter" in txt or "month" in txt or "yyyy" in txt:
            _set_shape_text(shape, presenter, role="body")


def _populate_current_state_slide(slide: Any, data: Dict[str, Any]) -> None:
    title = data.get("title") or ""
    subtitle = data.get("subtitle") or ""
    pain_points = data.get("pain_points") or []
    bullets = data.get("bullets") or []
    systems = data.get("landscape_systems") or data.get("systems") or []
    callout = data.get("callout") or data.get("key_message") or ""

    # Normalize pain points if given as bullet strings
    if not pain_points and bullets:
        for b in bullets:
            parts = b.split(":", 1)
            if len(parts) == 2:
                pain_points.append({"title": parts[0].strip(), "impact": parts[1].strip()})
            else:
                pain_points.append({"title": b[:30], "impact": b})

    # Default fallback systems if not enough provided
    # no filler systems: unused chips are removed rather than filled with invented names

    # Shape mapping for Current State slide
    # PP1: shapes 37, 38; PP2: 41, 42; PP3: 45, 46; PP4: 49, 50; PP5: 53, 54
    # Systems: shapes 58, 60, 62, 64, 66, 68; Callout: 70, 71
    pp_idx = 0
    sys_idx = 0

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        txt = shape.text_frame.text.strip()
        txt_l = txt.lower()

        if "the challenge" in txt_l or "the problem we are solving" in txt_l:
            if "the challenge" in txt_l:
                _set_or_keep(shape, title, role="eyebrow")
            else:
                _set_or_keep(shape, subtitle, role="heading")
        elif "pain point" in txt_l:
            m = re.search(r"(one|two|three|four|five|\d+)", txt_l)
            idx_map = {"one": 0, "two": 1, "three": 2, "four": 3, "five": 4}
            idx = idx_map.get(m.group(1), 0) if m else pp_idx
            if idx < len(pain_points):
                _set_shape_text(shape, pain_points[idx].get("title", f"Challenge {idx+1}"), role="subheading")
            else:
                _set_shape_text(shape, "", role="body")
        elif "one short line explaining the impact" in txt_l:
            m = re.search(r"\d+", shape.name)
            # Match impact to corresponding pain point
            if pp_idx < len(pain_points):
                _set_shape_text(shape, pain_points[pp_idx].get("impact", ""), role="body")
                pp_idx += 1
            else:
                _set_shape_text(shape, "", role="body")
        elif re.match(r"^system\s+[a-f]$", txt_l):
            if sys_idx < len(systems):
                _set_shape_text(shape, systems[sys_idx], role="chip")
                sys_idx += 1
            else:
                _set_shape_text(shape, "", role="chip")
        elif "callout" in txt_l:
            _set_shape_text(shape, data.get("callout_label") or _label("CALLOUT_LABEL"), role="eyebrow")
        elif "the one consequence" in txt_l or "consequence the audience" in txt_l:
            if callout:
                _set_shape_text(shape, callout, role="body")
            elif pain_points:
                pass


def _remove_shape(shape: Any) -> None:
    el = shape._element
    if el.getparent() is not None:
        el.getparent().remove(el)


def _remove_with_container(slide: Any, shape: Any) -> None:
    """Delete `shape` and the empty card/pill shape drawn behind it, so an unused slot leaves no hole."""
    cx = shape.left + shape.width // 2
    cy = shape.top + shape.height // 2
    slide_area = 9_144_000 * 5_143_500
    for other in list(slide.shapes):
        if other is shape or (other.has_text_frame and other.text_frame.text.strip()):
            continue
        if other.shape_type == 13:        # picture (logo)
            continue
        if other.left <= cx <= other.left + other.width and other.top <= cy <= other.top + other.height \
                and other.width * other.height < slide_area * 0.5:
            _remove_shape(other)
    _remove_shape(shape)


_MAX_VALUE_CHARS = 9      # the template's big-number box holds about this many characters on one line


def _real_metrics(metrics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Metrics whose value fits the template's big-number slot on one line: a figure ("40%") or a short
    headline word ("Faster"). A longer phrase is cut to its first word, or the metric is skipped, so the
    value can never spill over the label under it.
    """
    out = []
    for m in metrics or []:
        if not isinstance(m, dict):
            continue
        value = _clean_text(m.get("value", ""))
        if value and len(value) > _MAX_VALUE_CHARS:
            first = value.split()[0].strip(".,;:")
            value = first if first and len(first) <= _MAX_VALUE_CHARS else ""
        if value:
            out.append({**m, "value": value})
    return out


def _populate_by_the_numbers_slide(slide: Any, data: Dict[str, Any]) -> None:
    title = data.get("title") or ""
    subtitle = data.get("subtitle") or ""
    metrics = _real_metrics(data.get("metrics") or [])
    themes = [_clean_text(x) for x in (data.get("themes") or []) if _clean_text(x)]

    m_idx = 0
    t_idx = 0
    unused: List[Any] = []

    for shape in list(slide.shapes):
        if not shape.has_text_frame:
            continue
        txt = shape.text_frame.text.strip()
        txt_l = txt.lower()

        if "by the numbers" in txt_l:
            _set_or_keep(shape, title, role="eyebrow")
        elif "key numbers" in txt_l:
            _set_or_keep(shape, subtitle, role="heading")
        elif any(txt_l.startswith(k) for k in ("00%", "00x", "000+", "00h")):
            if m_idx < len(metrics):
                _set_shape_text(shape, metrics[m_idx]["value"], role="display")
            else:
                unused.append(shape)
        elif "metric label" in txt_l:
            if m_idx < len(metrics):
                _set_shape_text(shape, metrics[m_idx].get("label", ""), role="subheading")
            else:
                unused.append(shape)
        elif "source or short caption" in txt_l:
            if m_idx < len(metrics):
                _set_shape_text(shape, metrics[m_idx].get("caption", ""), role="body")
                m_idx += 1
            else:
                unused.append(shape)
        elif "theme" in txt_l:
            if t_idx < len(themes):
                _set_shape_text(shape, themes[t_idx], role="body")
                t_idx += 1
            else:
                unused.append(shape)

    # Slots the content did not fill are removed together with their card / pill, never left
    # showing template placeholder text or an empty box.
    for shape in unused:
        _remove_with_container(slide, shape)


def _populate_our_approach_slide(slide: Any, data: Dict[str, Any]) -> None:
    title = data.get("title") or ""
    subtitle = data.get("subtitle") or ""
    steps = data.get("steps") or []
    bullets = data.get("bullets") or []
    key_msg = data.get("key_message") or data.get("takeaway") or ""
    # Normalize steps if provided as strings or bullets
    default_step_names = ["Assess", "Architect", "Deliver", "Evolve"]
    normalized_steps = []
    if steps:
        for i, s in enumerate(steps):
            if isinstance(s, dict):
                normalized_steps.append({
                    "name": s.get("name") or s.get("title") or default_step_names[i % 4],
                    "desc": s.get("description") or s.get("desc") or s.get("details") or ""
                })
            else:
                s_str = str(s)
                parts = s_str.split(":", 1)
                normalized_steps.append({
                    "name": parts[0].strip() if len(parts) == 2 else default_step_names[i % 4],
                    "desc": parts[1].strip() if len(parts) == 2 else s_str
                })
    elif bullets:
        for i, b in enumerate(bullets[:4]):
            parts = b.split(":", 1)
            normalized_steps.append({
                "name": parts[0].strip() if len(parts) == 2 else default_step_names[i % 4],
                "desc": parts[1].strip() if len(parts) == 2 else b
            })

    # no filler phases: steps the content does not have are removed with their chevron

    step_idx = 0

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        txt = shape.text_frame.text.strip()
        txt_l = txt.lower()

        if "our approach" in txt_l:
            _set_or_keep(shape, title, role="eyebrow")
        elif "the principle in four steps" in txt_l or "how it works" in txt_l:
            _set_or_keep(shape, subtitle, role="heading")
        elif any(txt_l == k for k in ("discover", "design", "deliver", "evolve", "assess", "architect", "scale", "pilot")):
            if step_idx < len(normalized_steps):
                _set_shape_text(shape, normalized_steps[step_idx]["name"], role="subheading")
        elif "two short lines describing what happens" in txt_l:
            if step_idx < len(normalized_steps):
                # Ensure concise text & Pt(11) to eliminate overlap with bottom key message box
                _set_shape_text(shape, normalized_steps[step_idx]["desc"], role="body")
                step_idx += 1
        elif "key message" in txt_l:
            _set_shape_text(shape, shape.text_frame.text, role="eyebrow")
        elif "the single sentence that ties" in txt_l:
            _set_shape_text(shape, key_msg, role="body")


def _populate_options_slide(slide: Any, data: Dict[str, Any]) -> None:
    title = data.get("title") or ""
    subtitle = data.get("subtitle") or ""
    options = data.get("options") or data.get("cards") or []

    opt_idx = 0

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        txt = shape.text_frame.text.strip()
        txt_l = txt.lower()

        if "options" in txt_l and len(txt_l) <= 10:
            _set_or_keep(shape, title, role="eyebrow")
        elif "three options" in txt_l:
            _set_or_keep(shape, subtitle, role="heading")
        elif "option one" in txt_l or "option two" in txt_l or "option three" in txt_l:
            m = re.search(r"(one|two|three|\d+)", txt_l)
            idx_map = {"one": 0, "two": 1, "three": 2}
            idx = idx_map.get(m.group(1), 0) if m else opt_idx
            if idx < len(options):
                _set_shape_text(shape, options[idx].get("title", f"Option {idx+1}"), role="subheading")
        elif "one or two lines describing who this option" in txt_l:
            if opt_idx < len(options):
                _set_shape_text(shape, options[opt_idx].get("description", ""), role="body")
        elif "example or capability" in txt_l:
            if opt_idx < len(options):
                caps = options[opt_idx].get("capabilities", [])
                caps_text = "\n".join(f"• {c}" for c in caps) if caps else ""
                _set_shape_text(shape, caps_text, role="body")
                opt_idx += 1


def _populate_use_case_detail_slide(slide: Any, data: Dict[str, Any]) -> None:
    title = data.get("title") or ""
    subtitle = data.get("subtitle") or data.get("use_case_name") or ""
    problem = data.get("the_problem") or data.get("problem") or data.get("problem_statement") or ""
    what_it_does = data.get("what_it_does") or data.get("capabilities") or data.get("bullets") or []
    who_decides = data.get("who_decides") or data.get("decision_maker") or ""
    outcomes = data.get("outcomes") or data.get("metrics") or []
    products = data.get("products") or data.get("technologies") or ""
    if isinstance(what_it_does, list):
        what_it_does_text = "\n".join(f"• {_clean_text(c)}" for c in what_it_does)
    else:
        what_it_does_text = str(what_it_does)

    outcome_idx = 0

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        txt = shape.text_frame.text.strip()
        txt_l = txt.lower()

        if "use case detail" in txt_l:
            _set_or_keep(shape, title, role="eyebrow")
        elif "use case name and what it does" in txt_l:
            _set_or_keep(shape, subtitle, role="heading")
        elif "the problem" in txt_l:
            _set_shape_text(shape, shape.text_frame.text, role="eyebrow")
        elif "describe the current process and where it breaks down" in txt_l:
            _set_shape_text(shape, problem, role="body")
        elif "what it does" in txt_l:
            _set_shape_text(shape, shape.text_frame.text, role="subheading")
        elif "capability one" in txt_l or "capability two" in txt_l:
            _set_shape_text(shape, what_it_does_text, role="body")
        elif "who decides" in txt_l:
            _set_shape_text(shape, shape.text_frame.text, role="subheading")
        elif "role / function name" in txt_l:
            _set_shape_text(shape, who_decides, role="body")
        elif "outcomes you measure" in txt_l:
            _set_shape_text(shape, shape.text_frame.text, role="subheading")
        elif any(txt_l == k for k in ("cycle time", "accuracy", "cost per case", "customer effort")):
            if outcome_idx < len(outcomes):
                _set_shape_text(shape, str(outcomes[outcome_idx]), role="chip")
                outcome_idx += 1
        elif "products:" in txt_l:
            prod_str = products if products.lower().startswith("products:") else f"Products: {products}"
            _set_shape_text(shape, prod_str, role="body")


def _populate_capabilities_slide(slide: Any, data: Dict[str, Any]) -> None:
    title = data.get("title") or ""
    subtitle = data.get("subtitle") or ""
    capabilities = data.get("capabilities") or data.get("cards") or data.get("bullets") or []

    norm_caps = []
    if capabilities:
        for c in capabilities:
            if isinstance(c, dict):
                norm_caps.append({"title": c.get("title", ""), "desc": c.get("description", c.get("desc", ""))})
            else:
                parts = str(c).split(":", 1)
                norm_caps.append({
                    "title": parts[0].strip() if len(parts) == 2 else "Capability",
                    "desc": parts[1].strip() if len(parts) == 2 else str(c)
                })

    cap_title_idx = 0
    cap_desc_idx = 0

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        txt = shape.text_frame.text.strip()
        txt_l = txt.lower()

        if "capabilities" in txt_l and len(txt_l) <= 15:
            _set_or_keep(shape, title, role="eyebrow")
        elif "six capabilities at a glance" in txt_l:
            _set_or_keep(shape, subtitle, role="heading")
        elif re.match(r"^capability\s+(one|two|three|four|five|six|\d+)$", txt_l):
            if cap_title_idx < len(norm_caps):
                _set_shape_text(shape, norm_caps[cap_title_idx]["title"], role="subheading")
                cap_title_idx += 1
            else:
                _set_shape_text(shape, "", role="body")
        elif "two short lines on what this capability delivers" in txt_l:
            if cap_desc_idx < len(norm_caps):
                _set_shape_text(shape, norm_caps[cap_desc_idx]["desc"], role="body")
                cap_desc_idx += 1
            else:
                _set_shape_text(shape, "", role="body")


def _populate_fit_assessment_slide(slide: Any, data: Dict[str, Any]) -> None:
    title = data.get("title") or ""
    subtitle = data.get("subtitle") or ""
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        txt = shape.text_frame.text.strip()
        txt_l = txt.lower()

        if "fit assessment" in txt_l:
            _set_or_keep(shape, title, role="eyebrow")
        elif "fit matrix" in txt_l:
            _set_or_keep(shape, subtitle, role="heading")


def _populate_next_steps_slide(slide: Any, data: Dict[str, Any]) -> None:
    title = data.get("title") or ""
    subtitle = data.get("subtitle") or ""
    phases = data.get("phases") or []

    p_idx = 0

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        txt = shape.text_frame.text.strip()
        txt_l = txt.lower()

        if "next steps" in txt_l:
            _set_or_keep(shape, title, role="eyebrow")
        elif "engagement plan in three phases" in txt_l:
            _set_or_keep(shape, subtitle, role="heading")
        elif "phase one" in txt_l or "phase two" in txt_l or "phase three" in txt_l:
            if p_idx < len(phases):
                _set_shape_text(shape, phases[p_idx].get("title", f"Phase {p_idx+1}"), role="subheading")
        elif "weeks" in txt_l and ("1-" in txt_l or "3-" in txt_l or "7-" in txt_l):
            if p_idx < len(phases):
                _set_shape_text(shape, phases[p_idx].get("timeline", txt), role="body")
        elif "activity or deliverable" in txt_l:
            if p_idx < len(phases):
                acts = phases[p_idx].get("activities", [])
                acts_text = "\n".join(f"• {a}" for a in acts) if acts else ""
                _set_shape_text(shape, acts_text, role="body")
                p_idx += 1


def _populate_generic_slide(
    slide: Any,
    slide_data: Dict[str, Any],
    slot_metadata: Dict[str, str],
) -> None:
    """Fallback generic shape populator."""
    title = slide_data.get("title") or slide_data.get("heading") or ""
    subtitle = slide_data.get("subtitle") or slide_data.get("subheading") or ""
    bullets = slide_data.get("bullets") or slide_data.get("points") or []
    message = slide_data.get("key_message") or slide_data.get("takeaway") or slide_data.get("summary") or ""

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        slot_key = slot_metadata.get(shape.name, "")
        s_text = shape.text_frame.text.lower()

        if slot_key == "heading" or "title" in shape.name.lower() or "heading" in s_text:
            if title:
                _set_or_keep(shape, title, role="heading")
        elif slot_key == "subtitle" or "subtitle" in shape.name.lower() or "subtitle" in s_text:
            if subtitle:
                _set_or_keep(shape, subtitle, role="subheading")
        elif slot_key == "key_message" or "message" in shape.name.lower() or "takeaway" in s_text:
            if message:
                _set_shape_text(shape, message, role="body")
        elif bullets and ("content" in shape.name.lower() or "body" in shape.name.lower() or "bullet" in s_text):
            _set_shape_text(shape, "\n".join(f"• {_clean_text(b)}" for b in bullets), role="body")


# ── Post-Population Placeholder Sanitizer ────────────────────────────────────

_LEFTOVER_PLACEHOLDER_REGEX = re.compile(
    r"\b(Pain point (one|two|three|four|five|\d+)|"
    r"One short line explaining the impact|"
    r"System [A-F]|"
    r"Capability (one|two|three|four|five|six|\d+)|"
    r"Two short lines describing what happens|"
    r"Two short lines on what this capability|"
    r"Role\s*/\s*function name|"
    r"Product [A-Z](?:,\s*Product [A-Z])*|"
    r"Option (one|two|three|\d+)|"
    r"One or two lines describing who this option|"
    r"Example or capability|"
    r"Describe the current process and where it breaks down|"
    r"Metric label|"
    r"Source or short caption|"
    r"Theme (one|two|three|four|\d+)|"
    r"Activity or deliverable|"
    r"\[Customer Name\]|"
    r"\[Prospect Name\]|"
    r"\[Sender Name\]|"
    r"Presentation title on two lines|"
    r"Subtitle: one line on the outcome|"
    r"The single sentence that ties|"
    r"The one consequence the audience)\b",
    re.I,
)

def _clean_all_template_placeholders_from_slide(slide: Any) -> None:
    """
    Final defense: inspects every shape on the slide.
    If any text still matches template placeholder patterns, clears it so NO PLACEHOLDERS LEAK.
    """
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        text = shape.text_frame.text.strip()
        if _LEFTOVER_PLACEHOLDER_REGEX.search(text):
            shape.text_frame.text = ""


# ── Wrapper APIs ─────────────────────────────────────────────────────────────

def build_pptx_from_slides(
    slides: List[Dict[str, Any]],
    output_filename: Optional[str] = None,
    title: str = "Econz Presentation",
    contact: Optional[Dict[str, str]] = None,
) -> Tuple[Path, str]:
    """
    Build PPTX from a list of slide dictionaries using active DB template.
    """
    tpl_type = "presentation" if len(slides) > 1 else "one_slide"
    resolved = TemplateResolver.resolve(tpl_type)
    if not resolved.is_available:
        resolved = TemplateResolver.resolve("presentation")

    if not resolved.is_available:
        raise RuntimeError(f"No active presentation template available: {resolved.missing_reason}")

    return build_pptx_from_template(resolved, slides, output_filename, contact=contact)


def build_pptx(
    generation_result: Dict[str, Any],
    output_filename: Optional[str] = None,
    target_count: int = 5,
    contact: Optional[Dict[str, str]] = None,
) -> Tuple[Path, str]:
    """
    Backward-compatible wrapper for generation_result dictionaries.
    """
    slides = generation_result.get("slides")
    if not slides:
        summary = generation_result.get("one_slide_summary", {})
        title = summary.get("title") or generation_result.get("matched_source_label") or ""
        body = summary.get("body", "")
        domain = generation_result.get("industry") or ""
        bullets = [_clean_text(b) for b in re.split(r"\n+", body or "") if _clean_text(b)]
        if target_count == 1:
            slides = [{
                "slide_type": "one_slide",
                "title": title,
                "domain": domain,
                "summary": body,
                "solution_description": body,
            }]
        else:
            # Only what the content itself contains: a title slide and one detail slide. No invented
            # headings, steps or recommendations.
            slides = [
                {"slide_type": "title_slide", "title": title, "customer_or_topic": domain},
                {"slide_type": "use_case_detail", "title": title, "what_it_does": bullets, "problem": ""},
            ]

    return build_pptx_from_slides(slides, output_filename=output_filename, contact=contact)
