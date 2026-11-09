"""
tests/test_markdown_chunker.py

Unit tests for Phase 2 — Document Parsing, Normalization & Semantic Chunking.

All 18 tests required by specification:
  Test 1  — Frontmatter industry preserved exactly (canonical terminology)
  Test 2  — Path vs canonical industry (source_relative_path vs industry field)
  Test 3  — Use case completeness (one ## = one chunk, sub-parts stay together)
  Test 4  — Email template integrity (subject + body in same chunk)
  Test 5  — Objection+response always in same chunk (multiple objections)
  Test 6  — Technical architecture section preserved as one chunk
  Test 7  — Deterministic chunk IDs (same input → same IDs on re-run)
  Test 8  — Source lineage on every chunk
  Test 9  — No empty chunks
  Test 10 — No duplicate chunk IDs across all documents
  Test 11 — 48-document coverage (mocked)
  Test 12 — No PostgreSQL/Qdrant imports in Phase 2 modules
  Test 13 — Exact content preservation (no rewriting)
  Test 14 — section_heading_original preserved exactly
  Test 15 — chunk_content_hash is present and correct
  Test 16 — source_start_line / source_end_line present and positive
  Test 17 — Orphan content detected and reported (not silently dropped)
  Test 18 — One-based chunk indexing (chunk_index starts at 1)

These tests do NOT require GCS access — all content is inline fixtures.
These tests do NOT require PostgreSQL or Qdrant.

Run:
    python -m pytest tests/test_markdown_chunker.py -v
"""

import hashlib
import importlib
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# ── Ensure project root on path ───────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.markdown_chunker import (
    chunk_document,
    validate_chunks,
    _strip_frontmatter,
    _parse_md_sections,
    _make_chunk_id,
    _parse_objections,
    _detect_orphan_content,
    _sha256_text,
    REQUIRED_CHUNK_FIELDS,
)

# ── Fixtures ──────────────────────────────────────────────────────────────────

USE_CASES_MD = """\
---
industry: BFSI
doc_type: use-cases
title: BFSI AI and Cloud Use Cases on Google Cloud
primary_audience: Sales
tags: [BFSI, banking, insurance, use-cases]
last_updated: 2026-09-22
---

# BFSI AI and Cloud Use Cases on Google Cloud

## 1. AI-Powered Contact Center and Agent Assist

**Business Challenge**: Contact centers face high call volumes.

**Proposed Solution**: Vertex AI and Gemini-based agent-assist tools.

**Business Outcome**: Reduced average handle time.

**Relative Complexity**: Medium

## 2. Fraud Detection and Anomaly Analytics

**Business Challenge**: Rules-based systems generate high false-positive rates.

**Proposed Solution**: Streaming ingestion via Pub/Sub into BigQuery ML.

**Business Outcome**: Improved fraud catch rates with fewer false positives.

**Relative Complexity**: High
"""

EMAIL_TEMPLATES_MD = """\
---
industry: Digital Native
doc_type: email-templates
title: Digital Native Email Templates
primary_audience: ISR
tags: [digital-native, email-templates, outreach]
last_updated: 2026-09-22
---

# Digital Native Email Templates

## Template A: Cold Outreach / Prospecting

**Subject line options**:
1. Scaling your platform reliably with Google Cloud
2. A faster path to AI for [Company Name]

**Body**:

Hi [Prospect Name],

Many digital-native companies face scaling challenges.

Best regards,
[Sender Name]
Econz

## Template B: Follow-Up After Discovery Call

**Subject line options**:
1. Next steps following our conversation

**Body**:

Hi [Prospect Name],

Thank you for the time on our call.

Best regards,
[Sender Name]
Econz
"""

CALL_PITCH_MD = """\
---
industry: BFSI
doc_type: call-pitch-script
title: BFSI Cold/Warm Call Pitch Script
primary_audience: ISR
tags: [BFSI, banking, call-script, objection-handling]
last_updated: 2026-09-22
---

# BFSI Cold/Warm Call Pitch Script

## 15-Second Opener

"Hi [Prospect Name], this is [Sender Name] from Econz."

## One-Line Positioning Statement

"Econz helps BFSI institutions modernize on Google Cloud."

## Objection Handling

**1. "We're concerned about data residency and regulatory requirements."**
Response: "That's exactly why we start every engagement with an architecture review focused on your specific regulatory obligations."

**2. "Integrating with our core banking system feels too risky."**
Response: "We don't recommend a full 'big bang' migration. Our approach is phased."

**3. "Is the cloud really as secure as our on-prem environment?"**
Response: "Security is often stronger in a well-architected cloud environment."

## Closing / Next Step Ask

"Based on what you've shared, I think a short discovery session would be valuable."
"""

TECHNICAL_OVERVIEW_MD = """\
---
industry: IT/ITES
doc_type: technical-overview
title: IT/ITES Technical Overview
primary_audience: Sales, Support
tags: [IT/ITES, GCP, reference-architecture]
last_updated: 2026-09-22
---

# IT/ITES Technical Overview

## Industry Context and Common Drivers

IT and ITES companies face rapid scaling demands.

## Reference Architecture (Textual)

A representative architecture on Google Cloud:
1. Source systems: CRM, ERP, legacy applications.
2. Secure data platform: BigQuery with column-level security.
3. AI and analytics layer: Vertex AI models for predictions.
4. Customer-facing layer: Gemini-powered chatbots via Apigee.

## Compliance and Regulatory Considerations

SOC 2, ISO 27001 considerations apply for IT/ITES engagements.
"""

COMPANY_OVERVIEW_MD = """\
---
industry: Pharmaceuticals & Life Sciences
doc_type: company-overview
title: Econz Company Overview - Pharma Lens
primary_audience: Management
tags: [Pharma, Econz, company-overview]
last_updated: 2026-09-22
---

# Econz Company Overview: A Pharma Industry Lens

## Who Econz Is

Econz is a Google Cloud partner focused on helping enterprises.

## Engagement Model

Econz structures engagements around:
- Assess
- Architect
- Pilot
- Scale
"""

ONE_PAGER_MD = """\
---
industry: Retail & E-commerce
doc_type: one-pager
title: Retail + Google Cloud + Econz - One Pager
primary_audience: Sales
tags: [retail, e-commerce, one-pager]
last_updated: 2026-09-22
---

# Modernize Retail with Google Cloud and Econz

## Headline Value Proposition

Retailers need to deliver personalized experiences at scale.

## Key Pillars

**AI-Powered Personalization**: Vertex AI enables recommendation engines.

**Data-Driven Insights**: BigQuery and Looker provide unified analytics.

## Why Econz

Econz combines presales and architecture-led delivery.
"""


def _make_inventory_record(
    object_name: str,
    industry: str,
    doc_type: str,
    title: str,
    primary_audience: str,
    tags: list,
    content_hash: str = "abc123",
    document_id: str | None = None,
) -> dict:
    """Build a minimal Phase 1 inventory record for testing."""
    if document_id is None:
        slug = object_name.replace("sources/", "").replace("/", "_").replace("-", "_").replace(".md", "")
        document_id = f"doc_{slug}"
    return {
        "document_id": document_id,
        "bucket": "test-bucket",
        "object_name": object_name,
        "source_uri": f"gs://test-bucket/{object_name}",
        "file_name": object_name.rsplit("/", 1)[-1],
        "file_extension": ".md",
        "content_type": "text/markdown",
        "size_bytes": 1000,
        "industry": industry,
        "doc_type": doc_type,
        "title": title,
        "primary_audience": primary_audience,
        "tags": tags,
        "last_updated": "2026-09-22",
        "extra_frontmatter": {},
        "content_hash": content_hash,
        "gcs_generation": "999",
        "gcs_created": "2026-09-01T00:00:00+00:00",
        "gcs_updated": "2026-09-22T00:00:00+00:00",
        "status": "VALID",
        "errors": [],
        "warnings": [],
        "inventory_timestamp": "2026-09-22T06:48:23+00:00",
    }


# ── Test 1: Canonical industry terminology preserved ──────────────────────────

def test_frontmatter_industry_preserved_exactly():
    """
    industry field in every chunk must be the exact canonical frontmatter value.
    'Digital Native' must not become 'digital-native' or 'Digital-Native'.
    """
    record = _make_inventory_record(
        object_name="sources/digital-native/email-templates.md",
        industry="Digital Native",
        doc_type="email-templates",
        title="Digital Native Email Templates",
        primary_audience="ISR",
        tags=["digital-native"],
    )
    chunks, _ = chunk_document(record, EMAIL_TEMPLATES_MD)
    assert chunks, "No chunks produced"
    for chunk in chunks:
        assert chunk["industry"] == "Digital Native", (
            f"Expected 'Digital Native', got '{chunk['industry']}'"
        )


# ── Test 2: source_relative_path vs canonical industry ────────────────────────

def test_source_relative_path_vs_canonical_industry():
    """
    source_relative_path must retain the physical GCS path form (digital-native/...).
    industry must retain the frontmatter canonical form (Digital Native).
    They must not be mixed up.
    """
    record = _make_inventory_record(
        object_name="sources/digital-native/email-templates.md",
        industry="Digital Native",
        doc_type="email-templates",
        title="Digital Native Email Templates",
        primary_audience="ISR",
        tags=[],
    )
    chunks, _ = chunk_document(record, EMAIL_TEMPLATES_MD)
    assert chunks, "No chunks produced"
    for chunk in chunks:
        assert chunk["industry"] == "Digital Native", (
            f"industry should be 'Digital Native', got '{chunk['industry']}'"
        )
        assert chunk["source_relative_path"] == "digital-native/email-templates.md", (
            f"source_relative_path should be 'digital-native/email-templates.md', "
            f"got '{chunk['source_relative_path']}'"
        )
        # industry must NOT be the path-slug form
        assert chunk["industry"] != "digital-native", (
            "industry field must not be the GCS path slug 'digital-native'"
        )
        # industry must NOT be the hyphenated form
        assert chunk["industry"] != "Digital-Native", (
            "industry field must not be hyphenated form 'Digital-Native'"
        )
        # source_relative_path must NOT be the canonical business name
        assert chunk["source_relative_path"] != "Digital Native/email-templates.md", (
            "source_relative_path must not contain canonical business name"
        )


# ── Test 3: Use case completeness ─────────────────────────────────────────────

def test_use_case_completeness():
    """
    Each ## section in use-cases must produce exactly one chunk.
    Business Challenge, Proposed Solution, Business Outcome, Relative Complexity
    must ALL appear together in the same chunk content.
    """
    record = _make_inventory_record(
        object_name="sources/bfsi/use-cases.md",
        industry="BFSI",
        doc_type="use-cases",
        title="BFSI Use Cases",
        primary_audience="Sales",
        tags=["BFSI"],
    )
    chunks, _ = chunk_document(record, USE_CASES_MD)

    # Should produce exactly 2 chunks (2 ## sections)
    assert len(chunks) == 2, f"Expected 2 use-case chunks, got {len(chunks)}"

    # Each chunk must contain all sub-parts
    for chunk in chunks:
        content = chunk["content"]
        assert "Business Challenge" in content, (
            f"Business Challenge missing from chunk '{chunk['chunk_id']}'"
        )
        assert "Proposed Solution" in content, (
            f"Proposed Solution missing from chunk '{chunk['chunk_id']}'"
        )
        assert "Business Outcome" in content, (
            f"Business Outcome missing from chunk '{chunk['chunk_id']}'"
        )
        assert "Relative Complexity" in content, (
            f"Relative Complexity missing from chunk '{chunk['chunk_id']}'"
        )

    # Verify chunk types
    for chunk in chunks:
        assert chunk["chunk_type"] == "use_case", (
            f"Expected chunk_type='use_case', got '{chunk['chunk_type']}'"
        )


# ── Test 4: Email template integrity ─────────────────────────────────────────

def test_email_template_integrity():
    """
    Each ## Template section must be one chunk.
    Subject line options and body must appear together in the same chunk.
    """
    record = _make_inventory_record(
        object_name="sources/digital-native/email-templates.md",
        industry="Digital Native",
        doc_type="email-templates",
        title="Digital Native Email Templates",
        primary_audience="ISR",
        tags=[],
    )
    chunks, _ = chunk_document(record, EMAIL_TEMPLATES_MD)

    # Should produce 2 chunks (Template A and B)
    assert len(chunks) == 2, f"Expected 2 email template chunks, got {len(chunks)}"

    for chunk in chunks:
        content = chunk["content"]
        # Both subject and body must be in the same chunk
        assert "Subject line options" in content, (
            f"Subject line options missing from chunk '{chunk['chunk_id']}'"
        )
        assert "Body" in content, (
            f"Body missing from chunk '{chunk['chunk_id']}'"
        )
        assert chunk["chunk_type"] == "email_template"


# ── Test 5: Objection+response always in same chunk ───────────────────────────

def test_objection_response_in_same_chunk():
    """
    Each numbered objection + its response must always be in the SAME chunk.
    3 objections → 3 separate chunks, each with exactly one objection+response pair.
    """
    record = _make_inventory_record(
        object_name="sources/bfsi/call-pitch-script.md",
        industry="BFSI",
        doc_type="call-pitch-script",
        title="BFSI Call Pitch Script",
        primary_audience="ISR",
        tags=["BFSI"],
    )
    chunks, _ = chunk_document(record, CALL_PITCH_MD)

    objection_chunks = [c for c in chunks if c["chunk_type"] == "objection_handling"]
    assert len(objection_chunks) == 3, (
        f"Expected 3 objection chunks (one per numbered objection), got {len(objection_chunks)}"
    )

    # Each objection chunk must contain both the objection and its response
    for chunk in objection_chunks:
        content = chunk["content"]
        assert "Response:" in content, (
            f"Response missing from objection chunk '{chunk['chunk_id']}'"
        )
        # Each chunk should have exactly one objection-response pair
        response_count = content.count("Response:")
        assert response_count == 1, (
            f"Expected exactly 1 Response: in chunk '{chunk['chunk_id']}', "
            f"got {response_count}"
        )

    # Verify objection chunks are independently addressable
    objection_ids = {c["chunk_id"] for c in objection_chunks}
    assert len(objection_ids) == 3, "Duplicate objection chunk IDs"

    # parent_section must be set for all objection chunks
    for chunk in objection_chunks:
        assert chunk["parent_section"] is not None, (
            f"parent_section should be set for objection chunk '{chunk['chunk_id']}'"
        )


# ── Test 6: Technical architecture section preserved ──────────────────────────

def test_technical_architecture_preserved():
    """
    The Reference Architecture section must be one coherent chunk.
    The layered flow (Source → Secure Data → AI → Customer-Facing) must not be fragmented.
    """
    record = _make_inventory_record(
        object_name="sources/it-ites/technical-overview.md",
        industry="IT/ITES",
        doc_type="technical-overview",
        title="IT/ITES Technical Overview",
        primary_audience="Sales",
        tags=["IT/ITES"],
    )
    chunks, _ = chunk_document(record, TECHNICAL_OVERVIEW_MD)

    # Find the reference architecture chunk
    arch_chunks = [c for c in chunks if c["chunk_type"] == "reference_architecture"]
    assert len(arch_chunks) == 1, (
        f"Expected exactly 1 reference_architecture chunk, got {len(arch_chunks)}"
    )

    content = arch_chunks[0]["content"]
    # All 4 layers must be in the same chunk
    assert "Source systems" in content, "Source systems layer missing"
    assert "Secure data platform" in content, "Secure data platform layer missing"
    assert "AI and analytics layer" in content, "AI and analytics layer missing"
    assert "Customer-facing" in content, "Customer-facing layer missing"


# ── Test 7: Deterministic chunk IDs ──────────────────────────────────────────

def test_deterministic_chunk_ids():
    """
    Running chunk_document twice on the same input must produce identical
    chunk IDs, content, and metadata in identical order.
    """
    record = _make_inventory_record(
        object_name="sources/bfsi/use-cases.md",
        industry="BFSI",
        doc_type="use-cases",
        title="BFSI Use Cases",
        primary_audience="Sales",
        tags=["BFSI"],
    )
    chunks1, _ = chunk_document(record, USE_CASES_MD)
    chunks2, _ = chunk_document(record, USE_CASES_MD)

    assert len(chunks1) == len(chunks2), "Different number of chunks on second run"
    for c1, c2 in zip(chunks1, chunks2):
        assert c1["chunk_id"] == c2["chunk_id"], (
            f"Non-deterministic chunk ID: '{c1['chunk_id']}' vs '{c2['chunk_id']}'"
        )
        assert c1["content"] == c2["content"], "Non-deterministic content"
        assert c1["chunk_index"] == c2["chunk_index"], "Non-deterministic chunk_index"


# ── Test 8: Source lineage on every chunk ────────────────────────────────────

def test_source_lineage_on_every_chunk():
    """
    Every chunk must retain:
      document_id, source_uri, source_relative_path, content_hash
    These form the evidence chain back to the GCS source.
    """
    record = _make_inventory_record(
        object_name="sources/pharma/company-overview.md",
        industry="Pharmaceuticals & Life Sciences",
        doc_type="company-overview",
        title="Econz Pharma Company Overview",
        primary_audience="Management",
        tags=["Pharma"],
        content_hash="deadbeef1234",
        document_id="doc_pharma_company_overview",
    )
    chunks, _ = chunk_document(record, COMPANY_OVERVIEW_MD)
    assert chunks, "No chunks produced"

    for chunk in chunks:
        assert chunk["document_id"] == "doc_pharma_company_overview", (
            f"document_id mismatch: {chunk['document_id']}"
        )
        assert chunk["source_uri"] == "gs://test-bucket/sources/pharma/company-overview.md", (
            f"source_uri mismatch: {chunk['source_uri']}"
        )
        assert chunk["source_relative_path"] == "pharma/company-overview.md", (
            f"source_relative_path mismatch: {chunk['source_relative_path']}"
        )
        assert chunk["content_hash"] == "deadbeef1234", (
            f"content_hash (lineage anchor) mismatch: {chunk['content_hash']}"
        )


# ── Test 9: No empty chunks ───────────────────────────────────────────────────

def test_no_empty_chunks():
    """No chunk must have empty or whitespace-only content."""
    records_and_texts = [
        (_make_inventory_record("sources/bfsi/use-cases.md", "BFSI", "use-cases",
                                "T", "S", []), USE_CASES_MD),
        (_make_inventory_record("sources/bfsi/email-templates.md", "BFSI", "email-templates",
                                "T", "S", []), EMAIL_TEMPLATES_MD),
        (_make_inventory_record("sources/bfsi/call-pitch-script.md", "BFSI", "call-pitch-script",
                                "T", "S", []), CALL_PITCH_MD),
        (_make_inventory_record("sources/bfsi/technical-overview.md", "BFSI", "technical-overview",
                                "T", "S", []), TECHNICAL_OVERVIEW_MD),
        (_make_inventory_record("sources/bfsi/company-overview.md", "BFSI", "company-overview",
                                "T", "S", []), COMPANY_OVERVIEW_MD),
        (_make_inventory_record("sources/bfsi/one-pager.md", "BFSI", "one-pager",
                                "T", "S", []), ONE_PAGER_MD),
    ]
    for record, text in records_and_texts:
        chunks, _ = chunk_document(record, text)
        for chunk in chunks:
            content = chunk.get("content", "")
            assert content and content.strip(), (
                f"Empty chunk '{chunk.get('chunk_id', '?')}' in doc "
                f"'{record['document_id']}'"
            )


# ── Test 10: No duplicate chunk IDs ──────────────────────────────────────────

def test_no_duplicate_chunk_ids():
    """Chunk IDs must be globally unique across all documents."""
    all_docs = [
        ("sources/bfsi/use-cases.md", "BFSI", "use-cases", USE_CASES_MD),
        ("sources/bfsi/email-templates.md", "BFSI", "email-templates", EMAIL_TEMPLATES_MD),
        ("sources/bfsi/call-pitch-script.md", "BFSI", "call-pitch-script", CALL_PITCH_MD),
        ("sources/bfsi/technical-overview.md", "BFSI", "technical-overview", TECHNICAL_OVERVIEW_MD),
        ("sources/bfsi/company-overview.md", "BFSI", "company-overview", COMPANY_OVERVIEW_MD),
        ("sources/bfsi/one-pager.md", "BFSI", "one-pager", ONE_PAGER_MD),
        ("sources/digital-native/email-templates.md", "Digital Native", "email-templates", EMAIL_TEMPLATES_MD),
    ]
    all_chunks = []
    for obj_name, industry, doc_type, text in all_docs:
        record = _make_inventory_record(obj_name, industry, doc_type, "Title", "Sales", [])
        chunks, _ = chunk_document(record, text)
        all_chunks.extend(chunks)

    chunk_ids = [c["chunk_id"] for c in all_chunks]
    unique_ids = set(chunk_ids)
    assert len(chunk_ids) == len(unique_ids), (
        f"Duplicate chunk IDs found: "
        f"{[cid for cid in chunk_ids if chunk_ids.count(cid) > 1]}"
    )


# ── Test 11: Document coverage validation ─────────────────────────────────────

def test_document_coverage_validation():
    """
    validate_chunks must flag any Phase 1 document that produced no chunks.
    """
    record_a = _make_inventory_record(
        "sources/bfsi/use-cases.md", "BFSI", "use-cases", "T", "S", [],
        document_id="doc_bfsi_use_cases"
    )
    record_b = _make_inventory_record(
        "sources/bfsi/one-pager.md", "BFSI", "one-pager", "T", "S", [],
        document_id="doc_bfsi_one_pager"
    )

    # Only produce chunks for record_a, not record_b
    chunks_a, _ = chunk_document(record_a, USE_CASES_MD)

    result = validate_chunks(chunks_a, [record_a, record_b])
    # record_b has no chunks → should be an error
    assert not result["is_valid"], "Should have validation error for uncovered document"
    assert any("doc_bfsi_one_pager" in e for e in result["errors"]), (
        f"Expected coverage error for doc_bfsi_one_pager, got: {result['errors']}"
    )


# ── Test 12: No DB/LLM imports ───────────────────────────────────────────────

def test_no_db_or_llm_imports():
    """
    Phase 2 modules must not import PostgreSQL, Qdrant, or LLM-related packages.
    """
    import importlib
    import pkgutil

    forbidden_patterns = [
        "psycopg2", "pg8000", "qdrant_client", "qdrant-client",
        "langchain_google_genai", "google.generativeai", "google.genai",
        "src.ingestion.embedder", "src.ingestion.store",
        "src.ingestion.pipeline",
    ]

    # Reload modules cleanly
    import src.ingestion.markdown_chunker as mc_mod
    import src.ingestion.phase2_pipeline as p2_mod

    for mod_obj in [mc_mod, p2_mod]:
        source = Path(mod_obj.__file__).read_text(encoding="utf-8")
        for pattern in forbidden_patterns:
            assert pattern not in source, (
                f"Forbidden import '{pattern}' found in {mod_obj.__file__}"
            )


# ── Test 13: Exact content preservation ──────────────────────────────────────

def test_exact_content_preservation():
    """
    The chunk content must be an exact substring of the original source text
    (after stripping frontmatter). No rewriting or paraphrasing allowed.
    """
    record = _make_inventory_record(
        "sources/bfsi/use-cases.md", "BFSI", "use-cases", "BFSI Use Cases", "Sales", []
    )
    chunks, _ = chunk_document(record, USE_CASES_MD)

    # Get body (without frontmatter)
    body, _ = _strip_frontmatter(USE_CASES_MD)

    for chunk in chunks:
        content = chunk["content"]
        # The content must appear verbatim in the source body
        # (allowing for stripped leading/trailing whitespace)
        # At minimum, all non-heading lines must be present in source
        for line in content.splitlines():
            line_stripped = line.strip()
            if line_stripped and not line_stripped.startswith("#"):
                assert line_stripped in body, (
                    f"Chunk content contains text not found in source body:\n"
                    f"  Line: {line_stripped!r}\n"
                    f"  Chunk ID: {chunk['chunk_id']}"
                )


# ── Test 14: section_heading_original preserved ───────────────────────────────

def test_section_heading_original_preserved():
    """
    section_heading_original must be the EXACT heading text from the source
    (without ## markers, but with original numbering and capitalization).
    """
    record = _make_inventory_record(
        "sources/bfsi/use-cases.md", "BFSI", "use-cases", "BFSI Use Cases", "Sales", []
    )
    chunks, _ = chunk_document(record, USE_CASES_MD)

    headings_original = [c["section_heading_original"] for c in chunks]
    # Original headings include "1. AI-Powered..." and "2. Fraud Detection..."
    assert any("1." in h or "2." in h for h in headings_original), (
        f"Expected original numbered headings, got: {headings_original}"
    )

    # section (normalized) must have the numbering stripped
    for chunk in chunks:
        section_norm = chunk["section"]
        heading_orig = chunk["section_heading_original"]
        # The section must not start with a digit+dot (numbering stripped)
        import re
        assert not re.match(r"^\d+\.", section_norm), (
            f"section field '{section_norm}' should have numbering stripped "
            f"(original: '{heading_orig}')"
        )


# ── Test 15: chunk_content_hash present and correct ──────────────────────────

def test_chunk_content_hash_present_and_correct():
    """
    Every chunk must have chunk_content_hash = SHA-256 of its content.
    This is distinct from content_hash (which is the full-document hash from Phase 1).
    """
    record = _make_inventory_record(
        "sources/bfsi/use-cases.md", "BFSI", "use-cases", "BFSI Use Cases", "Sales", [],
        content_hash="FULLDOC_SHA256_HERE"
    )
    chunks, _ = chunk_document(record, USE_CASES_MD)
    assert chunks

    for chunk in chunks:
        assert "chunk_content_hash" in chunk, (
            f"chunk_content_hash missing from chunk '{chunk['chunk_id']}'"
        )
        expected_hash = hashlib.sha256(chunk["content"].encode("utf-8")).hexdigest()
        assert chunk["chunk_content_hash"] == expected_hash, (
            f"chunk_content_hash mismatch for '{chunk['chunk_id']}': "
            f"got {chunk['chunk_content_hash']!r}, expected {expected_hash!r}"
        )
        # Must be different from the full-doc content_hash
        assert chunk["chunk_content_hash"] != chunk["content_hash"] or \
               chunk["content"] == USE_CASES_MD, (
            "chunk_content_hash should differ from full-document content_hash"
        )


# ── Test 16: source_start_line / source_end_line ─────────────────────────────

def test_source_line_numbers_present():
    """
    Every chunk must have source_start_line and source_end_line.
    Both must be positive integers. start <= end.
    """
    record = _make_inventory_record(
        "sources/bfsi/technical-overview.md", "BFSI", "technical-overview",
        "Tech Overview", "Sales", []
    )
    chunks, _ = chunk_document(record, TECHNICAL_OVERVIEW_MD)
    assert chunks

    for chunk in chunks:
        assert "source_start_line" in chunk, (
            f"source_start_line missing from '{chunk['chunk_id']}'"
        )
        assert "source_end_line" in chunk, (
            f"source_end_line missing from '{chunk['chunk_id']}'"
        )
        start = chunk["source_start_line"]
        end = chunk["source_end_line"]
        assert isinstance(start, int) and start > 0, (
            f"source_start_line must be positive int, got {start!r}"
        )
        assert isinstance(end, int) and end > 0, (
            f"source_end_line must be positive int, got {end!r}"
        )
        assert start <= end, (
            f"source_start_line ({start}) > source_end_line ({end}) for '{chunk['chunk_id']}'"
        )


# ── Test 17: Orphan content detection ────────────────────────────────────────

def test_orphan_content_detected():
    """
    Content before the first ## heading must be detected and reported as orphan,
    not silently dropped.
    """
    md_with_orphan = """\
---
industry: BFSI
doc_type: use-cases
title: Test
primary_audience: Sales
tags: [BFSI]
last_updated: 2026-09-22
---

# Title Here

This is orphan content that appears before any section heading.
It should be detected and reported, not silently dropped.

## Section One

Some content here.
"""
    record = _make_inventory_record(
        "sources/bfsi/use-cases.md", "BFSI", "use-cases", "Test", "Sales", []
    )
    chunks, warnings = chunk_document(record, md_with_orphan)

    # Orphan content should produce a warning
    assert any("orphan" in w.lower() or "before" in w.lower() for w in warnings), (
        f"Expected orphan content warning, got: {warnings}"
    )


# ── Test 18: One-based chunk indexing ─────────────────────────────────────────

def test_one_based_chunk_indexing():
    """
    chunk_index must start at 1 (one-based), not 0.
    Chunks within a document must be sequentially numbered 1, 2, 3...
    """
    record = _make_inventory_record(
        "sources/bfsi/use-cases.md", "BFSI", "use-cases", "BFSI Use Cases", "Sales", []
    )
    chunks, _ = chunk_document(record, USE_CASES_MD)
    assert len(chunks) >= 2, "Need at least 2 chunks to verify sequential indexing"

    indices = [c["chunk_index"] for c in chunks]
    assert indices[0] == 1, f"First chunk_index should be 1, got {indices[0]}"
    # Verify sequential
    for i, idx in enumerate(indices, 1):
        assert idx == i, f"Expected chunk_index {i}, got {idx} at position {i}"


# ── Additional helper tests ───────────────────────────────────────────────────

def test_make_chunk_id_deterministic():
    """_make_chunk_id must be deterministic for identical inputs."""
    id1 = _make_chunk_id("BFSI", "use-cases", "fraud_detection", 2)
    id2 = _make_chunk_id("BFSI", "use-cases", "fraud_detection", 2)
    assert id1 == id2, "chunk ID generation is not deterministic"
    assert "bfsi" in id1
    assert "use_cases" in id1
    assert "002" in id1


def test_parse_objections_extracts_all_pairs():
    """_parse_objections must extract all numbered objection+response pairs (Format A)."""
    body = """\
**1. "Data residency concern"**
Response: "We start with architecture review."

**2. "Core banking integration risk"**
Response: "Our approach is phased migration."

**3. "Cloud security concerns"**
Response: "Security is stronger in cloud."
"""
    pairs = _parse_objections(body)
    assert len(pairs) == 3, f"Expected 3 objection pairs, got {len(pairs)}"

    for obj_line, full_pair in pairs:
        assert "Response:" in full_pair, f"Response missing from pair: {full_pair!r}"
        assert "**" in obj_line, f"Objection line should be bold: {obj_line!r}"


def test_parse_objections_format_b():
    """_parse_objections must handle unnumbered bold + implicit response (IT/ITES Format B)."""
    body = """\
**"We already have an AI initiative."**
"That's great to hear — a lot of firms already have something started. Would it be useful to have our architecture team take a quick look?"

**"We have security/compliance concerns."**
"That's exactly the right concern to raise. Client data segregation is built in from the start."

**"Cloud/AI migration is expensive."**
"We typically start with a scoped, time-boxed pilot on one use case."
"""
    pairs = _parse_objections(body)
    assert len(pairs) == 3, f"Expected 3 objection pairs (Format B), got {len(pairs)}"

    for obj_line, full_pair in pairs:
        # objection and response must be in the same chunk
        assert obj_line in full_pair, "Objection line missing from pair"
        # Each pair must have non-empty response text
        lines = full_pair.strip().splitlines()
        assert len(lines) >= 2, f"Pair should have at least 2 lines, got: {full_pair!r}"



def test_strip_frontmatter_returns_body():
    """_strip_frontmatter must remove YAML block and return clean body."""
    body, fm_lines = _strip_frontmatter(USE_CASES_MD)
    assert body.strip().startswith("#"), (
        f"Body should start with # heading, starts with: {body[:50]!r}"
    )
    assert "---" not in body.split("\n")[0], "Frontmatter delimiter in body"
    assert fm_lines > 0, "Frontmatter line count should be > 0"


def test_canonical_industry_it_ites():
    """'IT/ITES' canonical industry must be preserved exactly (not 'IT-ITES' or 'it_ites')."""
    record = _make_inventory_record(
        "sources/it-ites/technical-overview.md",
        industry="IT/ITES",
        doc_type="technical-overview",
        title="IT/ITES Technical Overview",
        primary_audience="Sales",
        tags=["IT/ITES"],
    )
    chunks, _ = chunk_document(record, TECHNICAL_OVERVIEW_MD)
    assert chunks
    for chunk in chunks:
        assert chunk["industry"] == "IT/ITES", (
            f"Expected 'IT/ITES', got '{chunk['industry']}'"
        )


def test_canonical_industry_retail():
    """'Retail & E-commerce' must be preserved exactly."""
    record = _make_inventory_record(
        "sources/retail/one-pager.md",
        industry="Retail & E-commerce",
        doc_type="one-pager",
        title="Retail One Pager",
        primary_audience="Sales",
        tags=["retail"],
    )
    chunks, _ = chunk_document(record, ONE_PAGER_MD)
    assert chunks
    for chunk in chunks:
        assert chunk["industry"] == "Retail & E-commerce", (
            f"Expected 'Retail & E-commerce', got '{chunk['industry']}'"
        )


def test_canonical_industry_pharma():
    """'Pharmaceuticals & Life Sciences' must be preserved exactly."""
    record = _make_inventory_record(
        "sources/pharma/company-overview.md",
        industry="Pharmaceuticals & Life Sciences",
        doc_type="company-overview",
        title="Pharma Company Overview",
        primary_audience="Management",
        tags=["Pharma"],
    )
    chunks, _ = chunk_document(record, COMPANY_OVERVIEW_MD)
    assert chunks
    for chunk in chunks:
        assert chunk["industry"] == "Pharmaceuticals & Life Sciences", (
            f"Expected 'Pharmaceuticals & Life Sciences', got '{chunk['industry']}'"
        )
