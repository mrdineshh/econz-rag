"""
scripts/register_templates.py

Phase 2 — Template Registration.

Discovers all .pptx and .docx template files in GCS and registers them
into PostgreSQL (template_registry, presentation_layouts, document_fields).

This script is idempotent — safe to re-run. Each re-run upserts metadata.

Usage:
    python scripts/register_templates.py

Environment:
    GCS_BUCKET   — GCS bucket name (required, e.g. econz-rag-assets)
    DATABASE_URL — PostgreSQL connection string (required in Cloud Run)

One-slide PPTX heuristic:
    Shapes in econz_use_case_one_slide_template.pptx already have semantic
    names like 'title', 'category_label', 'today_bullet_1', etc.
    The script reads these names and maps them directly to slot_metadata.

Master deck PPTX heuristic:
    Shapes in econz_use_case_deck_master_template.pptx use generic names
    like 'Google Shape;N;pM'. We classify each slide by its first text shape
    (the heading) and build a slide-index-based locator.

DOCX heuristic:
    econz_use_case_document_template.docx uses Heading 1 / Heading 2 styles.
    We map each heading to a field_key and store paragraph index as locator.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

GCS_BUCKET = os.environ.get("GCS_BUCKET", "econz-rag-assets")
TEMPLATES_PREFIX = "templates/"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _slug(text: str) -> str:
    """Convert heading text to a snake_case field_key."""
    text = re.sub(r"^\d+\.\s*", "", text.strip().lower())  # remove leading "1. "
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:60]


# ── PPTX Registration ─────────────────────────────────────────────────────────

_ONE_SLIDE_LAYOUT_MAP = {
    # slot_key -> list of shape names that match this key in the template
    "title":                  "title",
    "category_label":         "category_label",
    "subtitle":               "subtitle",
    "current_state_heading":  "today_heading",
    "current_state_1":        "today_bullet_1",
    "current_state_2":        "today_bullet_2",
    "current_state_3":        "today_bullet_3",
    "current_state_4":        "today_bullet_4",
    "workflow_1":             "workflow_step_1",
    "workflow_2":             "workflow_step_2",
    "workflow_3":             "workflow_step_3",
    "workflow_4":             "workflow_step_4",
    "insight_1":              "insight_1",
    "insight_2":              "insight_2",
    "insight_3":              "insight_3",
    "insight_4":              "insight_4",
    "insights_heading":       "insights_heading",
    "impact_title":           "impact_title",
    "impact_description":     "impact_description",
}

# Master deck slide classification by slide index title heuristic
_DECK_SLIDE_LAYOUTS = [
    # (slide_index_0based, layout_key, layout_type, ordering, is_required)
    (0, "title_slide",        "title",    0, True),
    (1, "current_state",      "content",  1, False),
    (2, "by_the_numbers",     "content",  2, False),
    (3, "our_approach",       "content",  3, False),
    (4, "options",            "content",  4, False),
    (5, "use_case_detail",    "content",  5, False),
    (6, "fit_assessment",     "content",  6, False),
    (7, "capabilities",       "content",  7, False),
    (8, "next_steps",         "content",  8, False),
    (9, "credentials",        "content",  9, False),
    (10, "closing",           "closing",  10, False),
]


def _register_pptx(blob, local_path: Path, template_id: str, gcs_path: str):
    """Register a PPTX template and its layouts."""
    from pptx import Presentation
    from src.storage.chat_store import (
        init_chat_tables, register_template, register_presentation_layout, set_active_template
    )

    prs      = Presentation(str(local_path))
    checksum = _sha256(local_path)
    is_one_slide = "one_slide" in Path(gcs_path).name.lower()

    template_type = "one_slide" if is_one_slide else "presentation"
    template_name = (
        "Econz One-Slide Use Case Template" if is_one_slide
        else "Econz Use Case Deck Master Template"
    )

    print(f"\n[register] PPTX template: {gcs_path}")
    print(f"  template_id   : {template_id}")
    print(f"  template_type : {template_type}")
    print(f"  slides        : {len(prs.slides)}")
    print(f"  checksum      : {checksum[:16]}...")

    # Upsert into template_registry
    register_template(
        template_id=template_id,
        template_type=template_type,
        template_name=template_name,
        version="v1",
        gcs_bucket=GCS_BUCKET,
        gcs_object_path=gcs_path,
        mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        checksum=checksum,
        metadata={
            "slide_count":    len(prs.slides),
            "slide_width_emu":  prs.slide_width,
            "slide_height_emu": prs.slide_height,
        },
    )

    if is_one_slide:
        _register_one_slide_layouts(prs, template_id)
    else:
        _register_deck_layouts(prs, template_id)

    set_active_template(template_id, template_type)
    print(f"  [OK] Registered + set active")


def _register_one_slide_layouts(prs, template_id: str):
    """Register the one-slide template (single slide, named shapes)."""
    from src.storage.chat_store import register_presentation_layout

    if not prs.slides:
        return

    slide = prs.slides[0]

    # Build shape_name -> text preview map
    shape_name_map = {}
    for shape in slide.shapes:
        if shape.has_text_frame:
            shape_name_map[shape.name] = shape.text_frame.text[:80]

    # Build slot_metadata: {shape_name: slot_key} (reverse of _ONE_SLIDE_LAYOUT_MAP)
    slot_metadata = {v: k for k, v in _ONE_SLIDE_LAYOUT_MAP.items() if v in shape_name_map}

    layout_id = f"{template_id}-slide-0"
    register_presentation_layout(
        layout_id=layout_id,
        template_id=template_id,
        layout_key="one_slide",
        layout_name="One Slide Use Case",
        source_slide_index=0,
        layout_type="one_slide",
        slot_metadata=slot_metadata,
        ordering=0,
        is_required=True,
        allowed_repeats=1,
        metadata={"shape_names": list(shape_name_map.keys())},
    )
    print(f"  Layout registered: one_slide (slide 0, {len(slot_metadata)} slots)")


def _register_deck_layouts(prs, template_id: str):
    """Register master deck layouts (one per slide)."""
    from src.storage.chat_store import register_presentation_layout

    slide_count = len(prs.slides)

    for slide_idx, layout_key, layout_type, ordering, is_required in _DECK_SLIDE_LAYOUTS:
        if slide_idx >= slide_count:
            print(f"  WARN: slide {slide_idx} not found in template (only {slide_count} slides)")
            continue

        slide = prs.slides[slide_idx]

        # Collect all shape names and their text previews for this slide
        shape_info = {}
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                shape_info[shape.name] = shape.text_frame.text[:80]

        # Build slot_metadata: for deck slides we store shape name -> semantic slot key
        # using keyword heuristics on shape text
        slot_metadata = _infer_deck_slots(shape_info, layout_key)

        layout_id = f"{template_id}-slide-{slide_idx}"
        register_presentation_layout(
            layout_id=layout_id,
            template_id=template_id,
            layout_key=layout_key,
            layout_name=layout_key.replace("_", " ").title(),
            source_slide_index=slide_idx,
            layout_type=layout_type,
            slot_metadata=slot_metadata,
            ordering=ordering,
            is_required=is_required,
            allowed_repeats=1 if not layout_key.endswith("detail") else 5,
            metadata={"shape_names": list(shape_info.keys())},
        )
        print(f"  Layout registered: {layout_key} (slide {slide_idx}, {len(slot_metadata)} slots)")


def _infer_deck_slots(shape_info: dict, layout_key: str) -> dict:
    """
    Infer slot_metadata for a master deck slide from shape text content.
    Maps shape_name -> semantic_slot_key.
    Heuristic: look for keyword matches in shape text.
    """
    slots = {}
    for shape_name, text_preview in shape_info.items():
        t = text_preview.lower()
        if any(kw in t for kw in ("heading", "section", layout_key.replace("_", " "))):
            slots[shape_name] = "heading"
        elif any(kw in t for kw in ("subtitle", "subheading", "supporting")):
            slots[shape_name] = "subtitle"
        elif any(kw in t for kw in ("key message", "takeaway", "message")):
            slots[shape_name] = "key_message"
        elif any(kw in t for kw in ("two short", "step", "discover", "design", "deliver", "evolve")):
            slots[shape_name] = f"step_{len([s for s in slots.values() if 'step' in s]) + 1}"
        elif any(kw in t for kw in ("metric", "label", "00%", "00x", "000+")):
            slots[shape_name] = f"metric_{len([s for s in slots.values() if 'metric' in s]) + 1}"
        elif any(kw in t for kw in ("option", "approach")):
            slots[shape_name] = f"option_{len([s for s in slots.values() if 'option' in s]) + 1}"
        elif any(kw in t for kw in ("problem", "challenge")):
            slots[shape_name] = "problem"
        elif any(kw in t for kw in ("capability", "product", "outcome")):
            slots[shape_name] = "capabilities"
        else:
            slots[shape_name] = f"content_{len(slots) + 1}"
    return slots


# ── DOCX Registration ─────────────────────────────────────────────────────────

# DOCX field mapping derived from Phase 0 inspection:
# heading text -> (field_key, element_type, ordering, is_required, max_words)
_DOCX_HEADING_FIELD_MAP = [
    # (heading_text_contains, field_key, field_label, element_type, ordering, is_required, max_words)
    ("executive summary",        "executive_summary",        "1. Executive summary",           "paragraph", 0,  True,  150),
    ("understanding",            "understanding_requirements","2. Understanding your requirements","paragraph",1, False, 200),
    ("current situation",        "current_situation",        "2.1 Current situation",          "paragraph", 2,  False, 150),
    ("challenges",               "challenges",               "2.2 Challenges",                 "paragraph", 3,  False, 150),
    ("objectives",               "objectives",               "2.3 Objectives",                 "paragraph", 4,  False, 100),
    ("proposed solution",        "proposed_solution",        "3. Proposed solution",           "paragraph", 5,  True,  200),
    ("solution components",      "solution_components",      "3.1 Solution components",        "paragraph", 6,  False, 150),
    ("how it works",             "how_it_works",             "3.2 How it works",               "paragraph", 7,  False, 150),
    ("scope and deliverables",   "scope_deliverables",       "4. Scope and deliverables",      "paragraph", 8,  False, 200),
    ("in scope",                 "in_scope",                 "4.1 In scope",                   "paragraph", 9,  False, 100),
    ("out of scope",             "out_of_scope",             "4.2 Out of scope",               "paragraph", 10, False, 100),
    ("deliverables",             "deliverables_list",        "4.3 Deliverables",               "paragraph", 11, False, 100),
    ("implementation plan",      "implementation_plan",      "5. Implementation plan",         "paragraph", 12, False, 200),
    ("investment",               "investment",               "6. Investment",                  "paragraph", 13, False, 150),
    ("next steps",               "next_steps",               "7. Next steps",                  "paragraph", 14, False, 100),
    ("why econz",                "why_econz",                "Why Econz",                      "paragraph", 15, False, 100),
    ("about econz",              "about_econz",              "About Econz",                    "paragraph", 16, False, 100),
]

# Cover page fields
_DOCX_COVER_FIELDS = [
    # (field_key, field_label, para_index, element_type, ordering, is_required, max_words)
    ("customer_name",   "Customer Name",   1,  "paragraph", -3, True,  10),
    ("document_title",  "Document Title",  2,  "paragraph", -2, True,  20),
    ("document_subtitle","Subtitle",       3,  "paragraph", -1, False, 30),
]


def _register_docx(blob, local_path: Path, template_id: str, gcs_path: str):
    """Register a DOCX template and its fields."""
    import docx as python_docx

    from src.storage.chat_store import (
        register_template, register_document_field, set_active_template
    )

    checksum = _sha256(local_path)
    doc = python_docx.Document(str(local_path))

    print(f"\n[register] DOCX template: {gcs_path}")
    print(f"  template_id  : {template_id}")
    print(f"  paragraphs   : {len(doc.paragraphs)}")
    print(f"  tables       : {len(doc.tables)}")
    print(f"  checksum     : {checksum[:16]}...")

    # Build paragraph index map: {lower_text: index} for heading matching
    para_index_map = {}
    for idx, para in enumerate(doc.paragraphs):
        text = para.text.strip()
        if text:
            para_index_map[text.lower()] = idx

    register_template(
        template_id=template_id,
        template_type="document",
        template_name="Econz Use Case Document Template",
        version="v1",
        gcs_bucket=GCS_BUCKET,
        gcs_object_path=gcs_path,
        mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        checksum=checksum,
        metadata={
            "paragraph_count": len(doc.paragraphs),
            "table_count": len(doc.tables),
            "styles_used": list({p.style.name for p in doc.paragraphs if p.style}),
        },
    )

    # Register cover page fields
    for field_key, field_label, para_idx, elem_type, ordering, is_required, max_words in _DOCX_COVER_FIELDS:
        field_id = f"{template_id}-{field_key}"
        locator  = {"type": "paragraph_index", "index": para_idx}
        register_document_field(
            field_id=field_id,
            template_id=template_id,
            field_key=field_key,
            field_label=field_label,
            element_type=elem_type,
            locator=locator,
            ordering=ordering,
            is_required=is_required,
            max_words=max_words,
        )
        print(f"  Cover field: {field_key} -> para[{para_idx}]")

    # Register body section fields
    for (heading_contains, field_key, field_label, elem_type,
         ordering, is_required, max_words) in _DOCX_HEADING_FIELD_MAP:

        # Find matching paragraph index
        matched_idx = None
        for text_lower, idx in para_index_map.items():
            if heading_contains in text_lower:
                matched_idx = idx
                break

        if matched_idx is None:
            print(f"  WARN: heading not found for '{heading_contains}' — registering with heuristic")

        field_id = f"{template_id}-{field_key}"
        locator  = {
            "type":            "after_heading",
            "heading_contains": heading_contains,
            "para_index":      matched_idx,  # fallback if heading search fails
        }
        register_document_field(
            field_id=field_id,
            template_id=template_id,
            field_key=field_key,
            field_label=field_label,
            element_type=elem_type,
            locator=locator,
            ordering=ordering,
            is_required=is_required,
            max_words=max_words,
        )
        status = f"para[{matched_idx}]" if matched_idx is not None else "NOT FOUND"
        print(f"  Section field: {field_key} -> {status}")

    set_active_template(template_id, "document")
    print(f"  [OK] Registered + set active")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    from src.storage.chat_store import init_chat_tables

    try:
        from google.cloud import storage
        client = storage.Client()
        bucket = client.bucket(GCS_BUCKET)
    except Exception as e:
        print(f"[register] ERROR: Cannot connect to GCS: {e}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Template Registration Script")
    print(f"  GCS Bucket : gs://{GCS_BUCKET}")
    print(f"  Prefix     : {TEMPLATES_PREFIX}")
    print(f"{'='*60}\n")

    # Ensure tables exist
    print("[register] Initialising database tables...")
    init_chat_tables()
    print("[register] Tables ready.\n")

    # List all template blobs
    blobs = list(bucket.list_blobs(prefix=TEMPLATES_PREFIX))
    template_blobs = [b for b in blobs if b.name.endswith((".pptx", ".docx"))]

    print(f"Found {len(template_blobs)} template files:")
    for b in template_blobs:
        print(f"  gs://{GCS_BUCKET}/{b.name}")
    print()

    results = {"registered": [], "failed": []}

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)

        for blob in template_blobs:
            gcs_path = blob.name
            filename = Path(gcs_path).name
            ext      = Path(gcs_path).suffix.lower()

            # Derive a stable template_id from the filename (without extension, snake_case)
            template_id = re.sub(r"[^a-z0-9]+", "-", filename.replace(ext, "").lower()).strip("-")

            local_file = tmp / filename
            print(f"Downloading: gs://{GCS_BUCKET}/{gcs_path}")
            blob.download_to_filename(str(local_file))
            print(f"  -> {local_file}  ({local_file.stat().st_size:,} bytes)")

            try:
                if ext == ".pptx":
                    _register_pptx(blob, local_file, template_id, gcs_path)
                elif ext == ".docx":
                    _register_docx(blob, local_file, template_id, gcs_path)
                results["registered"].append(gcs_path)
            except Exception as e:
                import traceback
                print(f"  [ERROR] Registration failed for {gcs_path}: {e}")
                traceback.print_exc()
                results["failed"].append({"gcs_path": gcs_path, "error": str(e)})

    print(f"\n{'='*60}")
    print(f"  Registration complete")
    print(f"  Registered : {len(results['registered'])}")
    print(f"  Failed     : {len(results['failed'])}")
    if results["failed"]:
        for f in results["failed"]:
            print(f"    FAIL: {f['gcs_path']} -> {f['error']}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
