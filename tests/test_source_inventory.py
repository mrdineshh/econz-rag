"""
tests/test_source_inventory.py

Unit tests for Phase 1 GCS Source Inventory & Validation.

All 8 tests required by the specification:
  Test 1 — Valid Markdown frontmatter              → VALID
  Test 2 — Missing required field (title)          → INVALID
  Test 3 — Industry/path mismatch                  → WARNING (not error)
  Test 4 — Content hash stability (same bytes)     → same SHA-256
  Test 5 — Document ID stability (same path)       → same doc_id
  Test 6 — Duplicate content detection             → warning on both records
  Test 7 — Unsupported file type                   → UNSUPPORTED_FILE_TYPE
  Test 8 — Malformed YAML continues scan           → one PARSE_ERROR, rest continue

These tests do NOT require GCS access — they test the pure logic functions
and use a mock blob object to exercise _build_record().

Run:
    python -m pytest tests/test_source_inventory.py -v
"""

import sys
import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone

# ── Ensure project root is on path ────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── Import module under test ───────────────────────────────────────────────────
from src.ingestion.source_inventory import (
    GCSSourceInventory,
    InventoryRecord,
    _compute_doc_id,
    _normalise_industry,
    _parse_yaml_frontmatter,
    _validate_frontmatter,
    _industry_from_path,
    SUPPORTED_EXTENSIONS,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

VALID_FRONTMATTER = """\
---
industry: BFSI
doc_type: use-cases
title: BFSI AI and Cloud Use Cases on Google Cloud
primary_audience: Sales
tags:
  - BFSI
  - banking
  - insurance
last_updated: 2026-09-22
---
# Body content here
"""

VALID_FRONTMATTER_BYTES = VALID_FRONTMATTER.encode("utf-8")


def _make_blob(
    object_name: str,
    content_bytes: bytes,
    content_type: str = "text/markdown",
    size: int | None = None,
) -> MagicMock:
    """Return a minimal mock of a google.cloud.storage.Blob."""
    blob = MagicMock()
    blob.name = object_name
    blob.size = size if size is not None else len(content_bytes)
    blob.content_type = content_type
    blob.generation = "123456789"
    blob.time_created = datetime(2026, 9, 1, tzinfo=timezone.utc)
    blob.updated = datetime(2026, 9, 22, tzinfo=timezone.utc)
    blob.download_as_bytes.return_value = content_bytes
    return blob


def _run_inventory_on_blobs(blobs: list) -> list[dict]:
    """
    Run GCSSourceInventory.scan() against a list of mock blobs
    without making any real GCS calls.
    """
    inv = GCSSourceInventory(bucket="test-bucket", source_prefix="sources/")
    with patch.object(inv, "_list_all_blobs", return_value=blobs):
        return inv.scan()


# ── Test 1: Valid Markdown frontmatter ────────────────────────────────────────

def test_valid_markdown_is_valid():
    """A properly formed .md file with all required fields → VALID."""
    blob = _make_blob("sources/bfsi/use-cases.md", VALID_FRONTMATTER_BYTES)
    records = _run_inventory_on_blobs([blob])

    assert len(records) == 1
    r = records[0]
    assert r["status"] == "VALID", f"Expected VALID, got {r['status']}: {r['errors']}"
    assert r["industry"] == "BFSI"
    assert r["doc_type"] == "use-cases"
    assert r["title"] == "BFSI AI and Cloud Use Cases on Google Cloud"
    assert r["primary_audience"] == "Sales"
    assert r["errors"] == []
    assert r["content_hash"] is not None


# ── Test 2: Missing required field (title) ────────────────────────────────────

def test_missing_required_field_is_invalid():
    """Missing 'title' must produce INVALID with a clear error message."""
    content = """\
---
industry: BFSI
doc_type: use-cases
primary_audience: Sales
tags:
  - BFSI
last_updated: 2026-09-22
---
"""
    blob = _make_blob("sources/bfsi/missing-title.md", content.encode("utf-8"))
    records = _run_inventory_on_blobs([blob])

    assert len(records) == 1
    r = records[0]
    assert r["status"] == "INVALID", f"Expected INVALID, got {r['status']}"
    assert any("Missing required field: title" in e for e in r["errors"]), (
        f"Expected 'Missing required field: title' in errors, got: {r['errors']}"
    )


# ── Test 3: Industry/path mismatch ────────────────────────────────────────────

def test_industry_path_mismatch_produces_warning():
    """
    Path says 'bfsi' but frontmatter says 'Healthcare'.
    This should produce a WARNING (not an error) and status may be VALID
    if all required fields are otherwise present.
    """
    content = """\
---
industry: Healthcare
doc_type: use-cases
title: Some Document
primary_audience: Sales
tags:
  - Healthcare
last_updated: 2026-09-22
---
"""
    blob = _make_blob("sources/bfsi/test-mismatch.md", content.encode("utf-8"))
    records = _run_inventory_on_blobs([blob])

    assert len(records) == 1
    r = records[0]
    # All required fields are present → VALID (mismatch is a warning, not error)
    assert r["status"] == "VALID", (
        f"Industry mismatch should be a WARNING not ERROR. Status={r['status']}, "
        f"errors={r['errors']}, warnings={r['warnings']}"
    )
    assert any("mismatch" in w.lower() for w in r["warnings"]), (
        f"Expected industry mismatch warning, got: {r['warnings']}"
    )


# ── Test 4: Content hash stability ────────────────────────────────────────────

def test_content_hash_is_stable():
    """The same bytes must always produce the same SHA-256 hash."""
    expected_hash = hashlib.sha256(VALID_FRONTMATTER_BYTES).hexdigest()

    blob1 = _make_blob("sources/bfsi/file-a.md", VALID_FRONTMATTER_BYTES)
    blob2 = _make_blob("sources/bfsi/file-b.md", VALID_FRONTMATTER_BYTES)

    records = _run_inventory_on_blobs([blob1, blob2])

    # Both should have the same hash
    assert records[0]["content_hash"] == expected_hash
    assert records[1]["content_hash"] == expected_hash

    # Running again on the same bytes should produce the same hash
    records2 = _run_inventory_on_blobs([blob1])
    assert records2[0]["content_hash"] == expected_hash


# ── Test 5: Document ID stability ─────────────────────────────────────────────

def test_document_id_is_stable():
    """Same source path must always produce the same document ID."""
    object_name = "sources/bfsi/use-cases.md"
    expected_id = "doc_bfsi_use_cases"

    id1 = _compute_doc_id(object_name)
    id2 = _compute_doc_id(object_name)
    id3 = _compute_doc_id(object_name)  # third invocation

    assert id1 == expected_id, f"Expected '{expected_id}', got '{id1}'"
    assert id1 == id2 == id3, "Document ID is not stable across calls"

    # Different paths → different IDs
    id_other = _compute_doc_id("sources/fintech/use-cases.md")
    assert id_other != id1, (
        f"Different paths must produce different IDs, got '{id_other}' and '{id1}'"
    )


# ── Test 6: Duplicate content detection ───────────────────────────────────────

def test_duplicate_content_hash_detected():
    """
    Two different source paths with identical bytes must be flagged
    as duplicate content (WARNING on both records, not an error).
    """
    blob_bfsi = _make_blob("sources/bfsi/use-cases.md", VALID_FRONTMATTER_BYTES)
    blob_fin = _make_blob("sources/fintech/use-cases.md", VALID_FRONTMATTER_BYTES)

    records = _run_inventory_on_blobs([blob_bfsi, blob_fin])
    assert len(records) == 2

    dup_warning_count = sum(
        1 for r in records
        if any("DUPLICATE_CONTENT_HASH" in w for w in (r.get("warnings") or []))
    )
    assert dup_warning_count == 2, (
        f"Expected DUPLICATE_CONTENT_HASH warning on both records, "
        f"got {dup_warning_count} warnings. Warnings: {[r['warnings'] for r in records]}"
    )


# ── Test 7: Unsupported file type ─────────────────────────────────────────────

def test_unsupported_file_type_recorded():
    """
    An unsupported file extension (e.g. .xyz) must produce
    UNSUPPORTED_FILE_TYPE — not silently ignored, not causing an exception.
    """
    blob = _make_blob(
        "sources/bfsi/example.xyz",
        b"some binary content",
        content_type="application/octet-stream",
    )
    records = _run_inventory_on_blobs([blob])

    assert len(records) == 1
    r = records[0]
    assert r["status"] == "UNSUPPORTED_FILE_TYPE", (
        f"Expected UNSUPPORTED_FILE_TYPE, got {r['status']}"
    )
    # Should still record basic object metadata
    assert r["file_extension"] == ".xyz"
    assert r["source_uri"] == "gs://test-bucket/sources/bfsi/example.xyz"


# ── Test 8: Malformed YAML does not stop scan ─────────────────────────────────

def test_malformed_yaml_does_not_stop_scan():
    """
    A file with malformed YAML frontmatter must be recorded as PARSE_ERROR.
    The remaining files in the scan must still be processed.
    """
    broken_content = b"""\
---
industry: [unclosed bracket
---
"""
    broken_blob = _make_blob("sources/bfsi/broken.md", broken_content)
    good_blob = _make_blob("sources/bfsi/use-cases.md", VALID_FRONTMATTER_BYTES)
    unsupported_blob = _make_blob("sources/bfsi/file.pdf", b"%PDF-1.4", content_type="application/pdf")

    records = _run_inventory_on_blobs([broken_blob, good_blob, unsupported_blob])
    assert len(records) == 3, f"Expected 3 records, got {len(records)}"

    statuses = {r["file_name"]: r["status"] for r in records}
    assert statuses["broken.md"] == "PARSE_ERROR", (
        f"Expected PARSE_ERROR for broken.md, got {statuses['broken.md']}"
    )
    assert statuses["use-cases.md"] == "VALID", (
        f"Expected VALID for use-cases.md, got {statuses['use-cases.md']}; "
        f"errors={[r['errors'] for r in records if r['file_name'] == 'use-cases.md']}"
    )
    assert statuses["file.pdf"] == "UNSUPPORTED_FILE_TYPE", (
        f"Expected UNSUPPORTED_FILE_TYPE for file.pdf, got {statuses['file.pdf']}"
    )


# ── Bonus: Industry normalisation ─────────────────────────────────────────────

def test_industry_normalisation():
    """bfsi / BFSI / Bfsi should all normalise to the same value."""
    assert _normalise_industry("bfsi") == _normalise_industry("BFSI")
    assert _normalise_industry("BFSI") == _normalise_industry("Bfsi")
    assert _normalise_industry("ai_genai") == _normalise_industry("AI_GENAI")
    assert _normalise_industry("AI & GenAI") == "AI_GENAI"


# ── Bonus: Document ID edge cases ─────────────────────────────────────────────

def test_document_id_hyphen_normalisation():
    """Hyphens in filenames should be normalised to underscores."""
    assert _compute_doc_id("sources/bfsi/technical-overview.md") == "doc_bfsi_technical_overview"
    assert _compute_doc_id("sources/google_workspace/call-pitch-script.md") == (
        "doc_google_workspace_call_pitch_script"
    )
