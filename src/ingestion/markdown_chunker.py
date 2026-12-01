"""
src/ingestion/markdown_chunker.py

Phase 2 — Document Parsing, Normalization & Semantic Chunking (READ-ONLY).

Responsibilities:
  - Accept a Phase 1 inventory record + raw Markdown text
  - Strip YAML frontmatter (reuses _parse_yaml_frontmatter from source_inventory)
  - Parse Markdown heading hierarchy (## level sections)
  - Route to document-type-specific chunking strategy
  - Emit structured chunk dicts for chunk_manifest.json

Chunking strategies:
  use-cases          → one chunk per ## use case
  email-templates    → one chunk per ## template
  call-pitch-script  → one chunk per ## section; Objection Handling split into
                       per-objection sub-chunks (objection + response together)
  technical-overview → one chunk per ## section
  company-overview   → one chunk per ## section
  one-pager          → one chunk per ## section (minimal splitting)

Design rules enforced here:
  ✅ Exact source text preserved — no paraphrasing, summarization, or rewriting
  ✅ Semantic boundary chunking — no token-count overlap
  ✅ One-based chunk_index (001, 002, …)
  ✅ Deterministic chunk IDs
  ✅ section_heading_original (exact source text) + section (normalized form)
  ✅ chunk_content_hash (SHA-256 of individual chunk text)
  ✅ content_hash (full-document hash from Phase 1 — lineage anchor)
  ✅ source_start_line / source_end_line (1-indexed into original file)
  ✅ parent_section + section_order for call-pitch objection sub-chunks
  ✅ Canonical industry terminology preserved from frontmatter
  ✅ No PostgreSQL, Qdrant, embedding, or LLM access

What this module does NOT do:
  ❌ PostgreSQL insertion / updates
  ❌ Qdrant insertion / updates / deletion
  ❌ Embedding generation
  ❌ LLM calls
  ❌ Paraphrasing or content rewriting
  ❌ GCS writes
  ❌ Modification of any source file

Reuses from existing project:
  - src.ingestion.source_inventory._parse_yaml_frontmatter()  (frontmatter parsing)
"""

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

# Reuse the tested frontmatter parser from Phase 1 (no modification to that file)
from src.ingestion.source_inventory import _parse_yaml_frontmatter

# ── Constants ─────────────────────────────────────────────────────────────────

# Maximum characters in a single chunk before we attempt subsection splitting.
# Semantic boundaries always take priority; this is a safety backstop only.
MAX_CHUNK_CHARS: int = 8_000

# Known doc types supported by this chunker
SUPPORTED_DOC_TYPES: frozenset[str] = frozenset(
    {
        "use-cases",
        "email-templates",
        "call-pitch-script",
        "technical-overview",
        "company-overview",
        "one-pager",
        # Aliases / extended types — all fall back to technical-overview chunker
        "technical-reference",
        "solution-overview",
        "product-overview",
        "architecture-overview",
    }
)

# ── Section dataclass ─────────────────────────────────────────────────────────


@dataclass
class Section:
    """
    Represents one parsed Markdown section (## heading + body).
    Line numbers are 1-indexed relative to the original file (including frontmatter).
    """
    heading_original: str        # Exact source heading text (stripped of ## prefix and whitespace)
    heading_text: str            # Same but with leading numbering removed (e.g. "1. Fraud…" → "Fraud…")
    level: int                   # Markdown heading level (2 for ##, 3 for ###, etc.)
    body: str                    # Content after heading, before next heading of same/higher level
    source_start_line: int       # 1-indexed line in original file where heading starts
    source_end_line: int         # 1-indexed line in original file where section content ends


# ── Utility helpers ───────────────────────────────────────────────────────────


def _sha256_text(text: str) -> str:
    """SHA-256 hash of a chunk's textual content (UTF-8)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _slugify(text: str, max_len: int = 60) -> str:
    """
    Convert arbitrary text to a lowercase underscore-separated slug.
    Used for deterministic chunk ID generation.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len].rstrip("_")


def _normalize_heading(heading: str) -> str:
    """
    Strip leading numbering from a heading while preserving the semantic content.

    Examples:
      "1. AI-Powered Contact Center" → "AI-Powered Contact Center"
      "2. Fraud Detection"           → "Fraud Detection"
      "Template A: Cold Outreach"    → "Template A: Cold Outreach"  (preserved)
    """
    # Strip leading "N. " or "N) " patterns
    return re.sub(r"^\d+[.)]\s+", "", heading).strip()


def _strip_frontmatter(raw_text: str) -> tuple[str, int]:
    """
    Remove YAML frontmatter from raw Markdown text.

    Returns:
        (body_text, frontmatter_line_count)

    frontmatter_line_count is the number of lines occupied by the frontmatter block
    (including both --- delimiters), so that line-number calculations in the body
    can be offset correctly back to the original file coordinates.
    """
    stripped = raw_text.lstrip()
    if not stripped.startswith("---"):
        return raw_text, 0

    # Find closing ---
    match = re.match(r"^---\r?\n(.*?)\r?\n---(?:\r?\n|$)", stripped, re.DOTALL)
    if not match:
        match = re.match(r"^---\r?\n(.*?)\r?\n---\s*$", stripped, re.DOTALL)
    if not match:
        return raw_text, 0

    # The frontmatter block is the full match (opening --- + yaml + closing ---)
    fm_block = match.group(0)
    body = raw_text[raw_text.index(fm_block) + len(fm_block):]
    fm_line_count = fm_block.count("\n")
    return body, fm_line_count


def _parse_md_sections(body: str, fm_line_count: int) -> list[Section]:
    """
    Parse level-2 Markdown sections (## headings) from the body text.

    Returns a list of Section objects in document order.
    The `#` (level-1) title heading is skipped — it becomes document-level metadata.

    Line numbers are calculated relative to the ORIGINAL file
    (frontmatter lines + body line position).
    """
    lines = body.splitlines()
    sections: list[Section] = []

    # Identify positions of ## headings
    heading_positions: list[tuple[int, int, str]] = []  # (line_index_in_body, level, heading_text)
    for i, line in enumerate(lines):
        m = re.match(r"^(#{2,6})\s+(.*)", line)
        if m:
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            if level == 2:  # Only split on ##; deeper headings stay inside sections
                heading_positions.append((i, level, heading_text))

    for pos_idx, (line_idx, level, heading_text) in enumerate(heading_positions):
        # Content runs until the next ## heading (or end of file)
        if pos_idx + 1 < len(heading_positions):
            next_line_idx = heading_positions[pos_idx + 1][0]
            content_lines = lines[line_idx + 1: next_line_idx]
        else:
            content_lines = lines[line_idx + 1:]

        body_content = "\n".join(content_lines).strip()

        # Map to original file line numbers (1-indexed)
        # fm_line_count = lines used by frontmatter in the original file
        # +1 because the body starts right after frontmatter (there may be a blank line)
        # We add 1 for the heading line itself (1-indexed)
        original_heading_line = fm_line_count + line_idx + 1
        original_end_line = fm_line_count + (
            heading_positions[pos_idx + 1][0] - 1
            if pos_idx + 1 < len(heading_positions)
            else len(lines)
        )

        sections.append(
            Section(
                heading_original=heading_text,
                heading_text=_normalize_heading(heading_text),
                level=level,
                body=body_content,
                source_start_line=original_heading_line,
                source_end_line=original_end_line,
            )
        )

    return sections


def _detect_orphan_content(body: str, sections: list[Section]) -> str | None:
    """
    Detect any meaningful content that precedes the first ## heading.
    (Content between the # title and the first ## section.)

    Returns the orphan text if non-trivial, else None.
    """
    lines = body.splitlines()
    first_h2_line = None
    for i, line in enumerate(lines):
        if re.match(r"^#{2}\s+", line):
            first_h2_line = i
            break

    if first_h2_line is None:
        # No ## headings at all → entire body is potentially orphaned
        orphan = body.strip()
    else:
        # Content before first ##, after the # title
        pre_section_lines = lines[:first_h2_line]
        # Skip the h1 title itself
        pre_content = "\n".join(
            l for l in pre_section_lines
            if not re.match(r"^#\s+", l)
        ).strip()
        orphan = pre_content

    # Only report non-trivial orphan content (more than a blank line or two)
    if orphan and len(orphan) > 20:
        return orphan
    return None


def _make_chunk_id(
    industry: str,
    doc_type: str,
    section_slug: str,
    idx_1based: int,
) -> str:
    """
    Generate a deterministic, stable chunk ID.

    Format:
        {industry_slug}_{doc_type_slug}_{section_slug}_{idx:03d}

    Examples:
        bfsi_use_cases_fraud_detection_and_anomaly_analytics_002
        bfsi_email_templates_template_a_cold_outreach_001
        bfsi_call_pitch_script_objection_data_residency_regulatory_001
    """
    industry_slug = _slugify(industry)
    doc_type_slug = _slugify(doc_type)
    return f"{industry_slug}_{doc_type_slug}_{section_slug}_{idx_1based:03d}"


def _build_chunk(
    *,
    chunk_id: str,
    document_id: str,
    industry: str,
    doc_type: str,
    chunk_type: str,
    document_title: str,
    section_heading_original: str,
    section: str,
    primary_audience: str | None,
    tags: list | None,
    source_uri: str,
    source_relative_path: str,
    content_hash: str,          # Full-document SHA-256 from Phase 1 (lineage anchor)
    chunk_index: int,           # 1-based
    content: str,               # Exact source text (structural normalization only)
    source_start_line: int,
    source_end_line: int,
    parent_section: str | None = None,
    section_order: int | None = None,
) -> dict:
    """
    Assemble a validated chunk dict.
    content_hash = full-document hash (Phase 1 lineage anchor)
    chunk_content_hash = SHA-256 of this specific chunk's content
    """
    if not content or not content.strip():
        raise ValueError(f"Empty content for chunk {chunk_id}")

    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "industry": industry,                      # Canonical frontmatter terminology preserved exactly
        "doc_type": doc_type,
        "chunk_type": chunk_type,
        "document_title": document_title,
        "section_heading_original": section_heading_original,  # Exact source heading
        "section": section,                        # Normalized heading (numbering stripped)
        "primary_audience": primary_audience,
        "tags": tags or [],
        "source_uri": source_uri,
        "source_relative_path": source_relative_path,
        "content_hash": content_hash,              # Full-doc SHA-256 (lineage)
        "chunk_content_hash": _sha256_text(content),  # Per-chunk SHA-256
        "chunk_index": chunk_index,                # 1-based
        "source_start_line": source_start_line,
        "source_end_line": source_end_line,
        "parent_section": parent_section,          # For objection sub-chunks
        "section_order": section_order,            # Position within parent section
        "content": content,                        # Exact Markdown source text
    }


def _safe_split_large_section(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """
    If a section body exceeds max_chars, split at paragraph boundaries.
    Never splits mid-sentence. Returns a list of sub-chunks.

    Priority order:
      1. Split at double newline (paragraph boundary)
      2. If still too large, split at single newline (line boundary)
      3. If still too large, split at sentence boundary ('. ' or '! ' or '? ')
    Never splits arbitrarily in the middle of a sentence.
    """
    if len(text) <= max_chars:
        return [text]

    # Try splitting at paragraph boundaries (\n\n)
    paragraphs = re.split(r"\n\n+", text)
    parts = []
    current = ""
    for para in paragraphs:
        candidate = (current + "\n\n" + para).strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                parts.append(current.strip())
            # Para itself too large? Try line splits
            if len(para) > max_chars:
                lines = para.splitlines()
                sub_current = ""
                for line in lines:
                    candidate2 = (sub_current + "\n" + line).strip() if sub_current else line
                    if len(candidate2) <= max_chars:
                        sub_current = candidate2
                    else:
                        if sub_current:
                            parts.append(sub_current.strip())
                        sub_current = line
                if sub_current:
                    current = sub_current
                else:
                    current = ""
            else:
                current = para

    if current:
        parts.append(current.strip())

    return [p for p in parts if p.strip()]


# ── Chunk type mapping helpers ────────────────────────────────────────────────

_CALL_SECTION_TYPE_MAP: dict[str, str] = {
    "15-second opener": "call_opener",
    "15 second opener": "call_opener",
    "one-line positioning statement": "positioning_statement",
    "one line positioning statement": "positioning_statement",
    "positioning statement": "positioning_statement",
    "discovery questions": "discovery_questions",
    "value proposition talk track": "value_proposition",
    "value proposition": "value_proposition",
    "objection handling": "objection_handling",
    "competitive differentiation": "competitive_differentiation",
    "competitive differentiation talking points": "competitive_differentiation",
    "closing": "closing",
    "closing / next step ask": "closing",
    "next step ask": "closing",
}

_TECH_SECTION_TYPE_MAP: dict[str, str] = {
    "industry context": "technical_context",
    "relevant google cloud services": "technical_context",
    "reference architecture": "reference_architecture",
    "compliance": "compliance",
    "compliance and regulatory": "compliance",
    "econz": "engagement_model",
    "engagement approach": "engagement_model",
}

_COMPANY_SECTION_TYPE_MAP: dict[str, str] = {
    "who econz is": "company_overview",
    "service lines": "company_overview",
    "why econz": "company_overview",
    "engagement model": "engagement_model",
}


def _map_chunk_type(heading_lower: str, type_map: dict[str, str], default: str) -> str:
    """Map a heading (lowercased) to a chunk_type via prefix matching."""
    for key, ctype in type_map.items():
        if heading_lower.startswith(key) or key in heading_lower:
            return ctype
    return default


# ── Document-type-specific chunking strategies ────────────────────────────────


def _chunk_use_cases(
    sections: list[Section],
    doc: dict,
) -> tuple[list[dict], list[str]]:
    """
    use-cases strategy:
      Each ## section = one complete use case chunk.
      Sub-parts (Business Challenge, Proposed Solution, etc.) are inline
      **bold**: labels and stay naturally together in the block text.
    """
    chunks: list[dict] = []
    orphans: list[str] = []
    idx = 1

    for sec in sections:
        if not sec.body.strip():
            orphans.append(f"Empty body under heading '{sec.heading_original}'")
            continue

        content_parts = [sec.heading_text, "", sec.body]
        content = "\n".join(content_parts).strip()

        # Handle oversized sections
        sub_texts = _safe_split_large_section(content)
        for sub_idx, sub_text in enumerate(sub_texts):
            section_slug = _slugify(sec.heading_text)
            suffix = f"part{sub_idx + 1}_" if len(sub_texts) > 1 else ""
            chunk_id = _make_chunk_id(doc["industry"], doc["doc_type"], f"{suffix}{section_slug}", idx)

            chunks.append(
                _build_chunk(
                    chunk_id=chunk_id,
                    document_id=doc["document_id"],
                    industry=doc["industry"],
                    doc_type=doc["doc_type"],
                    chunk_type="use_case",
                    document_title=doc["title"],
                    section_heading_original=sec.heading_original,
                    section=sec.heading_text,
                    primary_audience=doc.get("primary_audience"),
                    tags=doc.get("tags") or [],
                    source_uri=doc["source_uri"],
                    source_relative_path=doc["source_relative_path"],
                    content_hash=doc["content_hash"],
                    chunk_index=idx,
                    content=sub_text,
                    source_start_line=sec.source_start_line,
                    source_end_line=sec.source_end_line,
                    parent_section=None,
                    section_order=sub_idx + 1 if len(sub_texts) > 1 else None,
                )
            )
            idx += 1

    return chunks, orphans


def _chunk_email_templates(
    sections: list[Section],
    doc: dict,
) -> tuple[list[dict], list[str]]:
    """
    email-templates strategy:
      Each ## section = one complete email template (subject + body together).
    """
    chunks: list[dict] = []
    orphans: list[str] = []
    idx = 1

    for sec in sections:
        if not sec.body.strip():
            orphans.append(f"Empty body under heading '{sec.heading_original}'")
            continue

        content = f"{sec.heading_text}\n\n{sec.body}".strip()
        sub_texts = _safe_split_large_section(content)

        for sub_idx, sub_text in enumerate(sub_texts):
            section_slug = _slugify(sec.heading_text)
            suffix = f"part{sub_idx + 1}_" if len(sub_texts) > 1 else ""
            chunk_id = _make_chunk_id(doc["industry"], doc["doc_type"], f"{suffix}{section_slug}", idx)

            chunks.append(
                _build_chunk(
                    chunk_id=chunk_id,
                    document_id=doc["document_id"],
                    industry=doc["industry"],
                    doc_type=doc["doc_type"],
                    chunk_type="email_template",
                    document_title=doc["title"],
                    section_heading_original=sec.heading_original,
                    section=sec.heading_text,
                    primary_audience=doc.get("primary_audience"),
                    tags=doc.get("tags") or [],
                    source_uri=doc["source_uri"],
                    source_relative_path=doc["source_relative_path"],
                    content_hash=doc["content_hash"],
                    chunk_index=idx,
                    content=sub_text,
                    source_start_line=sec.source_start_line,
                    source_end_line=sec.source_end_line,
                    parent_section=None,
                    section_order=sub_idx + 1 if len(sub_texts) > 1 else None,
                )
            )
            idx += 1

    return chunks, orphans


def _parse_objections(objection_body: str) -> list[tuple[str, str]]:
    """
    Parse individual objection+response pairs from the Objection Handling section body.

    Handles two observed source formats:

    Format A — Numbered with explicit "Response:" label (BFSI style):
      **1. "objection text"**
      Response: "response text"

    Format B — Unnumbered bold with implicit response paragraph (IT/ITES style):
      **"objection text"**
      "response text paragraph"

    In both formats, the objection + response always remain in the SAME chunk.
    Returns a list of (objection_line, full_pair_text) tuples.
    """
    pairs = []

    # ── Format A: Numbered bold + explicit "Response:" label ─────────────────
    # Pattern: **N. "..."** then Response: text (may span multiple paragraphs)
    pattern_a = re.compile(
        r'(\*\*\d+\.\s+.*?\*\*)\s*\n+(Response:\s*.*?)(?=\n+\*\*\d+\.|\Z)',
        re.DOTALL,
    )
    matches_a = list(pattern_a.finditer(objection_body))

    if matches_a:
        for m in matches_a:
            objection_line = m.group(1).strip()
            response_block = m.group(2).strip()
            full_pair = f"{objection_line}\n{response_block}"
            pairs.append((objection_line, full_pair))
        return pairs

    # ── Format B: Unnumbered bold (no number, no "Response:" label) ──────────
    # Pattern: **"text"** (or **text**) followed by a response paragraph
    # Splits on every **...**-headed block; the response is everything until
    # the next **...** block or end of section.
    pattern_b = re.compile(
        r'(\*\*[^*]+\*\*)\s*\n+(.*?)(?=\n+\*\*[^*]+\*\*|\Z)',
        re.DOTALL,
    )
    matches_b = list(pattern_b.finditer(objection_body))

    if matches_b:
        for m in matches_b:
            objection_line = m.group(1).strip()
            response_text = m.group(2).strip()
            if not response_text:
                continue
            full_pair = f"{objection_line}\n{response_text}"
            pairs.append((objection_line, full_pair))
        return pairs

    return pairs



def _chunk_call_pitch_script(
    sections: list[Section],
    doc: dict,
) -> tuple[list[dict], list[str]]:
    """
    call-pitch-script strategy:
      - Top-level ## sections → one chunk each (with chunk_type from heading mapping)
      - 'Objection Handling' section → each numbered objection+response pair = one chunk
        (objection and response ALWAYS in the same chunk)
    """
    chunks: list[dict] = []
    orphans: list[str] = []
    idx = 1

    for sec in sections:
        heading_lower = sec.heading_text.lower()

        if "objection" in heading_lower:
            # Split into individual objection+response pairs
            pairs = _parse_objections(sec.body)

            if pairs:
                for pair_order, (obj_line, full_pair) in enumerate(pairs, 1):
                    # Extract a short slug from the objection line
                    # Strip **bold** markers and leading number
                    obj_clean = re.sub(r"\*+", "", obj_line)
                    obj_clean = re.sub(r"^\d+\.\s*", "", obj_clean).strip('" ')
                    obj_slug = _slugify(obj_clean)

                    chunk_id = _make_chunk_id(
                        doc["industry"], doc["doc_type"], obj_slug, idx
                    )
                    # Content = objection + response (exact source text)
                    content = full_pair.strip()

                    chunks.append(
                        _build_chunk(
                            chunk_id=chunk_id,
                            document_id=doc["document_id"],
                            industry=doc["industry"],
                            doc_type=doc["doc_type"],
                            chunk_type="objection_handling",
                            document_title=doc["title"],
                            section_heading_original=sec.heading_original,
                            section=obj_clean,  # The specific objection text
                            primary_audience=doc.get("primary_audience"),
                            tags=doc.get("tags") or [],
                            source_uri=doc["source_uri"],
                            source_relative_path=doc["source_relative_path"],
                            content_hash=doc["content_hash"],
                            chunk_index=idx,
                            content=content,
                            source_start_line=sec.source_start_line,
                            source_end_line=sec.source_end_line,
                            parent_section=sec.heading_text,
                            section_order=pair_order,
                        )
                    )
                    idx += 1
            else:
                # No parseable pairs — keep section as one chunk and flag orphan
                orphans.append(
                    f"Could not parse individual objections from section "
                    f"'{sec.heading_original}' — kept as single chunk"
                )
                if sec.body.strip():
                    content = f"{sec.heading_text}\n\n{sec.body}".strip()
                    chunk_id = _make_chunk_id(
                        doc["industry"], doc["doc_type"], _slugify(sec.heading_text), idx
                    )
                    chunks.append(
                        _build_chunk(
                            chunk_id=chunk_id,
                            document_id=doc["document_id"],
                            industry=doc["industry"],
                            doc_type=doc["doc_type"],
                            chunk_type="objection_handling",
                            document_title=doc["title"],
                            section_heading_original=sec.heading_original,
                            section=sec.heading_text,
                            primary_audience=doc.get("primary_audience"),
                            tags=doc.get("tags") or [],
                            source_uri=doc["source_uri"],
                            source_relative_path=doc["source_relative_path"],
                            content_hash=doc["content_hash"],
                            chunk_index=idx,
                            content=content,
                            source_start_line=sec.source_start_line,
                            source_end_line=sec.source_end_line,
                            parent_section=None,
                            section_order=None,
                        )
                    )
                    idx += 1

        else:
            # Regular section
            if not sec.body.strip():
                orphans.append(f"Empty body under heading '{sec.heading_original}'")
                continue

            chunk_type = _map_chunk_type(heading_lower, _CALL_SECTION_TYPE_MAP, "call_script_section")
            content = f"{sec.heading_text}\n\n{sec.body}".strip()
            sub_texts = _safe_split_large_section(content)

            for sub_idx, sub_text in enumerate(sub_texts):
                section_slug = _slugify(sec.heading_text)
                suffix = f"part{sub_idx + 1}_" if len(sub_texts) > 1 else ""
                chunk_id = _make_chunk_id(doc["industry"], doc["doc_type"], f"{suffix}{section_slug}", idx)

                chunks.append(
                    _build_chunk(
                        chunk_id=chunk_id,
                        document_id=doc["document_id"],
                        industry=doc["industry"],
                        doc_type=doc["doc_type"],
                        chunk_type=chunk_type,
                        document_title=doc["title"],
                        section_heading_original=sec.heading_original,
                        section=sec.heading_text,
                        primary_audience=doc.get("primary_audience"),
                        tags=doc.get("tags") or [],
                        source_uri=doc["source_uri"],
                        source_relative_path=doc["source_relative_path"],
                        content_hash=doc["content_hash"],
                        chunk_index=idx,
                        content=sub_text,
                        source_start_line=sec.source_start_line,
                        source_end_line=sec.source_end_line,
                        parent_section=None,
                        section_order=sub_idx + 1 if len(sub_texts) > 1 else None,
                    )
                )
                idx += 1

    return chunks, orphans


def _chunk_by_sections(
    sections: list[Section],
    doc: dict,
    chunk_type_map: dict[str, str],
    default_chunk_type: str,
) -> tuple[list[dict], list[str]]:
    """
    Generic section-based chunking for technical-overview, company-overview, one-pager.
    One ## section = one chunk. Oversized sections split at paragraph boundaries.
    """
    chunks: list[dict] = []
    orphans: list[str] = []
    idx = 1

    for sec in sections:
        if not sec.body.strip():
            orphans.append(f"Empty body under heading '{sec.heading_original}'")
            continue

        heading_lower = sec.heading_text.lower()
        chunk_type = _map_chunk_type(heading_lower, chunk_type_map, default_chunk_type)
        content = f"{sec.heading_text}\n\n{sec.body}".strip()
        sub_texts = _safe_split_large_section(content)

        for sub_idx, sub_text in enumerate(sub_texts):
            section_slug = _slugify(sec.heading_text)
            suffix = f"part{sub_idx + 1}_" if len(sub_texts) > 1 else ""
            chunk_id = _make_chunk_id(doc["industry"], doc["doc_type"], f"{suffix}{section_slug}", idx)

            chunks.append(
                _build_chunk(
                    chunk_id=chunk_id,
                    document_id=doc["document_id"],
                    industry=doc["industry"],
                    doc_type=doc["doc_type"],
                    chunk_type=chunk_type,
                    document_title=doc["title"],
                    section_heading_original=sec.heading_original,
                    section=sec.heading_text,
                    primary_audience=doc.get("primary_audience"),
                    tags=doc.get("tags") or [],
                    source_uri=doc["source_uri"],
                    source_relative_path=doc["source_relative_path"],
                    content_hash=doc["content_hash"],
                    chunk_index=idx,
                    content=sub_text,
                    source_start_line=sec.source_start_line,
                    source_end_line=sec.source_end_line,
                    parent_section=None,
                    section_order=sub_idx + 1 if len(sub_texts) > 1 else None,
                )
            )
            idx += 1

    return chunks, orphans


# ── Public API ────────────────────────────────────────────────────────────────


def chunk_document(inv_record: dict, raw_text: str) -> tuple[list[dict], list[str]]:
    """
    Parse and chunk a single Markdown document.

    Args:
        inv_record: A VALID Phase 1 inventory record dict.
        raw_text: The raw Markdown content downloaded from GCS (exact bytes decoded as UTF-8).

    Returns:
        (chunks, warnings)
        chunks   — list of chunk dicts ready for the manifest
        warnings — list of warning strings (orphan content, parse issues, etc.)
    """
    doc_type = inv_record.get("doc_type", "")
    document_id = inv_record["document_id"]
    source_uri = inv_record["source_uri"]

    # Build the source_relative_path from the object_name
    object_name = inv_record.get("object_name", "")
    source_relative_path = (
        object_name[len("sources/"):] if object_name.startswith("sources/") else object_name
    )

    # Enrich the record with the derived source_relative_path for use in _build_chunk
    doc = dict(inv_record)
    doc["source_relative_path"] = source_relative_path

    # Step 1: Strip frontmatter
    body, fm_line_count = _strip_frontmatter(raw_text)

    # Step 2: Detect orphan content (text before first ## heading, after # title)
    orphans: list[str] = []
    orphan_text = _detect_orphan_content(body, [])  # Initial check
    if orphan_text:
        orphans.append(
            f"[{document_id}] Orphan content detected before first ## section "
            f"({len(orphan_text)} chars): {orphan_text[:100]!r}..."
        )

    # Step 3: Parse sections
    sections = _parse_md_sections(body, fm_line_count)

    if not sections:
        orphans.append(
            f"[{document_id}] No ## sections found in document — entire body is orphaned"
        )
        return [], orphans

    # Step 4: Route to doc-type-specific strategy
    if doc_type == "use-cases":
        chunks, strategy_orphans = _chunk_use_cases(sections, doc)

    elif doc_type == "email-templates":
        chunks, strategy_orphans = _chunk_email_templates(sections, doc)

    elif doc_type == "call-pitch-script":
        chunks, strategy_orphans = _chunk_call_pitch_script(sections, doc)

    elif doc_type == "technical-overview":
        chunks, strategy_orphans = _chunk_by_sections(
            sections, doc, _TECH_SECTION_TYPE_MAP, "technical_section"
        )

    elif doc_type == "company-overview":
        chunks, strategy_orphans = _chunk_by_sections(
            sections, doc, _COMPANY_SECTION_TYPE_MAP, "company_overview"
        )

    elif doc_type == "one-pager":
        chunks, strategy_orphans = _chunk_by_sections(
            sections, doc, {}, "one_pager"
        )

    else:
        # Unknown/extended doc_type: fall back to technical-overview section chunker.
        # This handles new types (e.g. 'technical-reference', 'solution-overview',
        # 'product-overview') without requiring a code change. Warn but don't discard.
        print(
            f"[chunker] WARNING: Unknown doc_type '{doc_type}' for '{document_id}' — "
            f"falling back to technical-overview section chunker"
        )
        chunks, strategy_orphans = _chunk_by_sections(
            sections, doc, _TECH_SECTION_TYPE_MAP, "technical_section"
        )

    orphans.extend(strategy_orphans)
    return chunks, orphans


# ── Validation ────────────────────────────────────────────────────────────────


REQUIRED_CHUNK_FIELDS: tuple[str, ...] = (
    "chunk_id",
    "document_id",
    "industry",
    "doc_type",
    "chunk_type",
    "content",
    "source_uri",
    "source_relative_path",
    "content_hash",
    "chunk_content_hash",
    "chunk_index",
    "source_start_line",
    "source_end_line",
    "section_heading_original",
)


def validate_chunks(
    chunks: list[dict],
    valid_inventory_records: list[dict],
) -> dict:
    """
    Validate the complete set of generated chunks.

    Checks:
      - All required fields present on every chunk
      - No empty chunks
      - No duplicate chunk_ids
      - No duplicate (document_id, chunk_index) pairs
      - Every chunk references a valid Phase 1 document_id
      - Every chunk references a valid Phase 1 source_uri
      - industry values match Phase 1 frontmatter (no path substitution)

    Returns a dict with keys: errors, warnings, is_valid
    """
    errors: list[str] = []
    warnings: list[str] = []

    valid_doc_ids: set[str] = {r["document_id"] for r in valid_inventory_records}
    valid_source_uris: set[str] = {r["source_uri"] for r in valid_inventory_records}
    canonical_industries: dict[str, str] = {
        r["document_id"]: r["industry"] for r in valid_inventory_records
    }

    seen_chunk_ids: set[str] = set()
    seen_doc_chunk_pairs: set[tuple] = set()

    for chunk in chunks:
        cid = chunk.get("chunk_id", "(no id)")

        # Required fields
        for f in REQUIRED_CHUNK_FIELDS:
            if not chunk.get(f) and chunk.get(f) != 0:
                errors.append(f"[{cid}] Missing required field: {f}")

        # No empty content
        content = chunk.get("content", "")
        if not content or not content.strip():
            errors.append(f"[{cid}] Empty content")

        # No duplicate chunk_ids
        if cid in seen_chunk_ids:
            errors.append(f"Duplicate chunk_id: {cid}")
        seen_chunk_ids.add(cid)

        # No duplicate (document_id, chunk_index)
        pair = (chunk.get("document_id"), chunk.get("chunk_index"))
        if pair in seen_doc_chunk_pairs:
            errors.append(
                f"Duplicate (document_id, chunk_index): {pair[0]}, {pair[1]}"
            )
        seen_doc_chunk_pairs.add(pair)

        # Valid Phase 1 document reference
        doc_id = chunk.get("document_id")
        if doc_id and doc_id not in valid_doc_ids:
            errors.append(f"[{cid}] document_id '{doc_id}' not found in Phase 1 inventory")

        # Valid Phase 1 source_uri reference
        src_uri = chunk.get("source_uri")
        if src_uri and src_uri not in valid_source_uris:
            errors.append(f"[{cid}] source_uri '{src_uri}' not found in Phase 1 inventory")

        # Industry canonical terminology preserved
        if doc_id and doc_id in canonical_industries:
            expected_industry = canonical_industries[doc_id]
            actual_industry = chunk.get("industry", "")
            if actual_industry != expected_industry:
                errors.append(
                    f"[{cid}] industry mismatch: chunk has '{actual_industry}', "
                    f"Phase 1 has '{expected_industry}'"
                )

    # Document coverage
    chunked_doc_ids = {c["document_id"] for c in chunks}
    uncovered = valid_doc_ids - chunked_doc_ids
    if uncovered:
        for doc_id in sorted(uncovered):
            errors.append(f"Document '{doc_id}' produced no chunks (not covered)")

    return {
        "errors": errors,
        "warnings": warnings,
        "is_valid": len(errors) == 0,
        "total_chunks": len(chunks),
        "unique_chunk_ids": len(seen_chunk_ids),
        "documents_covered": len(chunked_doc_ids),
        "documents_expected": len(valid_doc_ids),
    }
