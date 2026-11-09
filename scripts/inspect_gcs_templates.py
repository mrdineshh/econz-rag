"""
scripts/inspect_gcs_templates.py

Phase 0 — GCS Template Inspection.

Discovers all .pptx and .docx files under the templates/ prefix in GCS,
downloads them, and prints a full structural report:

  PPTX: slide count, layout name, shape names, placeholder names/idx
  DOCX: paragraph styles, heading text, table structure

Output saved to data/template_inspection_report.json

Usage:
    python scripts/inspect_gcs_templates.py

Requires:
    GOOGLE_APPLICATION_CREDENTIALS or ADC configured
    GCS_BUCKET env var (defaults to econz-rag-assets)
"""
from __future__ import annotations

import json
import os
import sys
import hashlib
import tempfile
from pathlib import Path

# ── path setup ───────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

GCS_BUCKET = os.environ.get("GCS_BUCKET", "econz-rag-assets")
TEMPLATES_PREFIX = "templates/"
OUTPUT_PATH = PROJECT_ROOT / "data" / "template_inspection_report.json"


# ── helpers ───────────────────────────────────────────────────────────────────

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _inspect_pptx(path: Path, gcs_path: str) -> dict:
    """Return full structural description of a PPTX file."""
    from pptx import Presentation
    from pptx.enum.shapes import PP_PLACEHOLDER

    prs = Presentation(str(path))
    slides_info = []

    for slide_idx, slide in enumerate(prs.slides):
        layout_name = slide.slide_layout.name if slide.slide_layout else "unknown"
        shapes_info = []
        placeholders_info = []

        for shape in slide.shapes:
            shape_entry = {
                "shape_id":   shape.shape_id,
                "shape_name": shape.name,
                "shape_type": str(shape.shape_type),
                "has_text":   shape.has_text_frame,
                "text_preview": "",
            }
            if shape.has_text_frame:
                full_text = shape.text_frame.text
                shape_entry["text_preview"] = full_text[:120].replace("\n", " ")
            shapes_info.append(shape_entry)

            # Placeholder details
            if shape.is_placeholder:
                ph = shape.placeholder_format
                placeholders_info.append({
                    "ph_idx":  ph.idx,
                    "ph_type": str(ph.type) if ph.type else "unknown",
                    "name":    shape.name,
                    "text":    shape.text_frame.text[:80].replace("\n", " ") if shape.has_text_frame else "",
                })

        # Detect title text for heuristic classification
        title_text = ""
        for shape in slide.shapes:
            if shape.is_placeholder and shape.placeholder_format.idx == 0:
                title_text = shape.text_frame.text[:80] if shape.has_text_frame else ""
                break
        if not title_text:
            for shape in slide.shapes:
                if shape.has_text_frame and shape.text_frame.text.strip():
                    title_text = shape.text_frame.text[:80].strip()
                    break

        slides_info.append({
            "slide_index":    slide_idx,
            "layout_name":    layout_name,
            "title_preview":  title_text.replace("\n", " "),
            "shape_count":    len(slide.shapes),
            "shapes":         shapes_info,
            "placeholders":   placeholders_info,
        })

    # Slide layout master info
    layout_names = []
    for layout in prs.slide_layouts:
        layout_names.append(layout.name)

    return {
        "gcs_path":       gcs_path,
        "local_path":     str(path),
        "checksum_sha256": _sha256(path),
        "file_size_bytes": path.stat().st_size,
        "slide_count":    len(prs.slides),
        "slide_width_emu": prs.slide_width,
        "slide_height_emu": prs.slide_height,
        "available_layouts": layout_names,
        "slides":          slides_info,
    }


def _inspect_docx(path: Path, gcs_path: str) -> dict:
    """Return full structural description of a DOCX file."""
    import docx as python_docx

    doc = python_docx.Document(str(path))
    paragraphs_info = []
    tables_info = []
    styles_used = set()

    for para_idx, para in enumerate(doc.paragraphs):
        style_name = para.style.name if para.style else "Normal"
        styles_used.add(style_name)
        text = para.text.strip()
        if text or style_name not in ("Normal", "Default Paragraph Font"):
            paragraphs_info.append({
                "index":      para_idx,
                "style":      style_name,
                "text":       text[:120],
                "run_count":  len(para.runs),
                "is_heading": style_name.startswith("Heading"),
            })

    for tbl_idx, table in enumerate(doc.tables):
        rows_info = []
        for row_idx, row in enumerate(table.rows):
            cells = [cell.text.strip()[:80] for cell in row.cells]
            rows_info.append({"row_index": row_idx, "cells": cells})
        tables_info.append({
            "table_index": tbl_idx,
            "row_count":   len(table.rows),
            "col_count":   len(table.columns),
            "rows":        rows_info[:5],  # preview first 5 rows
        })

    # Headers and footers
    sections_info = []
    for sec_idx, section in enumerate(doc.sections):
        hdr_text = " | ".join(p.text for p in section.header.paragraphs if p.text.strip()) if section.header else ""
        ftr_text = " | ".join(p.text for p in section.footer.paragraphs if p.text.strip()) if section.footer else ""
        sections_info.append({
            "section_index": sec_idx,
            "header_text":   hdr_text[:120],
            "footer_text":   ftr_text[:120],
        })

    return {
        "gcs_path":        gcs_path,
        "local_path":      str(path),
        "checksum_sha256": _sha256(path),
        "file_size_bytes": path.stat().st_size,
        "paragraph_count": len(doc.paragraphs),
        "table_count":     len(doc.tables),
        "styles_used":     sorted(styles_used),
        "sections":        sections_info,
        "paragraphs":      paragraphs_info,
        "tables":          tables_info,
    }


def run_inspection() -> dict:
    """Main inspection routine. Returns full report dict."""
    try:
        from google.cloud import storage
        client = storage.Client()
        bucket = client.bucket(GCS_BUCKET)
    except Exception as e:
        print(f"[inspect] ERROR: Cannot connect to GCS: {e}")
        return {"error": str(e), "gcs_bucket": GCS_BUCKET}

    print(f"\n{'='*60}")
    print(f"  GCS Template Inspector")
    print(f"  Bucket : gs://{GCS_BUCKET}")
    print(f"  Prefix : {TEMPLATES_PREFIX}")
    print(f"{'='*60}\n")

    # List all blobs
    blobs = list(bucket.list_blobs(prefix=TEMPLATES_PREFIX))
    template_blobs = [b for b in blobs if b.name.endswith((".pptx", ".docx"))]

    print(f"Found {len(blobs)} total blobs under '{TEMPLATES_PREFIX}'")
    print(f"Found {len(template_blobs)} template files (.pptx / .docx)\n")
    for b in template_blobs:
        print(f"  gs://{GCS_BUCKET}/{b.name}  ({b.size:,} bytes)")
    print()

    report = {
        "gcs_bucket":    GCS_BUCKET,
        "templates_prefix": TEMPLATES_PREFIX,
        "all_blobs":     [b.name for b in blobs],
        "pptx_templates": [],
        "docx_templates": [],
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)

        for blob in template_blobs:
            name = blob.name
            ext = Path(name).suffix.lower()
            local_file = tmp / Path(name).name

            print(f"Downloading: gs://{GCS_BUCKET}/{name}")
            blob.download_to_filename(str(local_file))
            print(f"  -> {local_file}  ({local_file.stat().st_size:,} bytes)")

            try:
                if ext == ".pptx":
                    info = _inspect_pptx(local_file, name)
                    report["pptx_templates"].append(info)
                    _print_pptx_summary(info)
                elif ext == ".docx":
                    info = _inspect_docx(local_file, name)
                    report["docx_templates"].append(info)
                    _print_docx_summary(info)
            except Exception as e:
                print(f"  [ERROR] Inspection failed: {e}")
                import traceback; traceback.print_exc()

    return report


def _print_pptx_summary(info: dict):
    print(f"\n  PPTX: {info['gcs_path']}")
    print(f"  Slides : {info['slide_count']}")
    print(f"  Size   : {info['file_size_bytes']:,} bytes")
    print(f"  SHA256 : {info['checksum_sha256'][:16]}...")
    print(f"  Dimensions: {info['slide_width_emu']} x {info['slide_height_emu']} EMU")
    print(f"  Available master layouts ({len(info['available_layouts'])}):")
    for lname in info['available_layouts'][:10]:
        print(f"    - {lname}")
    print(f"  Slide details:")
    for slide in info["slides"]:
        ph_names = [p["name"] for p in slide["placeholders"]]
        print(f"    Slide {slide['slide_index']+1:2d} | layout='{slide['layout_name']}' | "
              f"shapes={slide['shape_count']} | title='{slide['title_preview'][:50]}'")
        if ph_names:
            print(f"           placeholders: {ph_names}")
        # Print all shapes with text
        for sh in slide["shapes"]:
            if sh["has_text"] and sh["text_preview"]:
                print(f"           shape='{sh['shape_name']}' text='{sh['text_preview'][:60]}'")
    print()


def _print_docx_summary(info: dict):
    print(f"\n  DOCX: {info['gcs_path']}")
    print(f"  Paragraphs : {info['paragraph_count']}")
    print(f"  Tables     : {info['table_count']}")
    print(f"  Size       : {info['file_size_bytes']:,} bytes")
    print(f"  SHA256     : {info['checksum_sha256'][:16]}...")
    print(f"  Styles used: {info['styles_used']}")
    print(f"  Sections   : {len(info['sections'])}")
    for sec in info['sections']:
        print(f"    Section {sec['section_index']}: header='{sec['header_text'][:60]}' footer='{sec['footer_text'][:60]}'")
    print(f"  Headings & key paragraphs:")
    for para in info["paragraphs"]:
        if para["is_heading"] or para["style"] not in ("Normal", "Body Text"):
            print(f"    [{para['index']:3d}] style='{para['style']}' text='{para['text'][:70]}'")
    print(f"  Tables ({info['table_count']}):")
    for tbl in info["tables"]:
        print(f"    Table {tbl['table_index']}: {tbl['row_count']} rows x {tbl['col_count']} cols")
        for row in tbl["rows"][:3]:
            print(f"      row {row['row_index']}: {row['cells']}")
    print()


if __name__ == "__main__":
    report = run_inspection()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"  Report saved to: {OUTPUT_PATH}")
    print(f"  PPTX templates found : {len(report.get('pptx_templates', []))}")
    print(f"  DOCX templates found : {len(report.get('docx_templates', []))}")
    print(f"{'='*60}\n")
