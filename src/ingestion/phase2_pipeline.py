"""
src/ingestion/phase2_pipeline.py

Phase 2 Orchestrator — Document Parsing, Normalization & Semantic Chunking.

Responsibilities:
  - Load Phase 1 source_inventory.json (input contract)
  - Filter to status == VALID records only
  - Sort deterministically by source_relative_path
  - For each valid document: download raw Markdown text from GCS (reuses gcs_storage.read_text)
  - Delegate chunking to markdown_chunker.chunk_document()
  - Validate the complete chunk set
  - Write artifacts/ingestion/chunk_manifest.json
  - Write artifacts/ingestion/phase2_chunking_report.txt

What this module does NOT do:
  ❌ PostgreSQL insertion / updates
  ❌ Qdrant insertion / updates / deletion
  ❌ Embedding generation
  ❌ LLM calls
  ❌ Rewriting or paraphrasing source content
  ❌ Writing to GCS source objects
  ❌ Re-running Phase 1 GCS discovery

Reuses from existing project:
  - src.storage.gcs_storage.read_text(gcs_uri)  (GCS download + UTF-8 decode)
"""

import json
import logging
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from src.storage.gcs_storage import read_text
from src.ingestion.markdown_chunker import chunk_document, validate_chunks

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("phase2_pipeline")

# ── Constants ─────────────────────────────────────────────────────────────────

PHASE2_VERSION = "phase_2"


# ── Inventory loading ─────────────────────────────────────────────────────────


def load_inventory(inventory_path: Path) -> tuple[list[dict], list[dict]]:
    """
    Load Phase 1 source_inventory.json.

    Returns:
        (valid_records, skipped_records)

    valid_records  — records with status == VALID (will be chunked)
    skipped_records — all other records (reported but not chunked)
    """
    if not inventory_path.exists():
        raise FileNotFoundError(
            f"Phase 1 inventory not found: {inventory_path}\n"
            "Run 'python scripts/run_source_inventory.py' first."
        )

    with open(inventory_path, encoding="utf-8") as f:
        all_records: list[dict] = json.load(f)

    valid = [r for r in all_records if r.get("status") == "VALID"]
    skipped = [r for r in all_records if r.get("status") != "VALID"]

    logger.info(
        "Inventory loaded: %d total records | %d valid | %d skipped",
        len(all_records), len(valid), len(skipped),
    )
    return valid, skipped


def _sort_key(record: dict) -> str:
    """
    Deterministic sort key for processing order.
    Sort by source_relative_path so repeated runs produce identical output.
    """
    object_name = record.get("object_name", "")
    if object_name.startswith("sources/"):
        return object_name[len("sources/"):]
    return object_name


# ── Main pipeline ─────────────────────────────────────────────────────────────


def run_phase2(
    inventory_path: Path,
    output_dir: Path,
) -> dict:
    """
    Run the full Phase 2 chunking pipeline.

    Args:
        inventory_path: Path to artifacts/ingestion/source_inventory.json
        output_dir: Directory to write chunk_manifest.json and phase2_chunking_report.txt

    Returns:
        Summary dict with counts and validation results.
    """
    generated_at = datetime.now(timezone.utc).isoformat()

    logger.info("=" * 60)
    logger.info("  PHASE 2 — DOCUMENT PARSING & SEMANTIC CHUNKING")
    logger.info("=" * 60)
    logger.info("Inventory : %s", inventory_path)
    logger.info("Output    : %s", output_dir)

    # ── Step 1: Load inventory ────────────────────────────────────────────────
    valid_records, skipped_records = load_inventory(inventory_path)

    # Sort deterministically by source_relative_path
    valid_records.sort(key=_sort_key)

    logger.info(
        "[1/%d] Processing %d valid documents (sorted by source_relative_path)",
        3, len(valid_records),
    )

    # ── Step 2: Download + Chunk ──────────────────────────────────────────────
    all_chunks: list[dict] = []
    all_warnings: list[str] = []
    processing_errors: list[dict] = []
    doc_chunk_counts: dict[str, int] = {}
    # Files whose CONTENT cannot be chunked. They are left out and reported; one bad file must not stop every other file.
    # (A failed download is different: it may be temporary, so it still stops the run.)
    skipped_documents: list[dict] = []

    def _skip(record: dict, reason: str) -> None:
        logger.warning("    SKIPPED %s: %s", record["document_id"], reason)
        skipped_documents.append({
            "document_id": record["document_id"],
            "file": record.get("object_name") or record["source_uri"],
            "reason": reason,
        })

    for i, record in enumerate(valid_records, 1):
        doc_id = record["document_id"]
        source_uri = record["source_uri"]
        doc_type = record.get("doc_type", "unknown")

        logger.info(
            "  [%02d/%02d] %s (%s | %s)",
            i, len(valid_records), doc_id, record.get("industry", "?"), doc_type,
        )

        try:
            # Download raw Markdown text from GCS (reuse existing utility)
            raw_text = read_text(source_uri, encoding="utf-8")
        except Exception as exc:
            msg = f"GCS download failed for {source_uri}: {exc}"
            logger.error(msg)
            processing_errors.append({
                "document_id": doc_id,
                "source_uri": source_uri,
                "reason": msg,
            })
            continue

        try:
            chunks, warnings = chunk_document(record, raw_text)
        except Exception as exc:
            _skip(record, f"it could not be split into sections ({type(exc).__name__}: {exc})")
            continue

        if not chunks:
            _skip(record, "it produced no content: it needs at least one '## ' section heading with text under it")
            all_warnings.extend(warnings)
            continue

        all_chunks.extend(chunks)
        all_warnings.extend(warnings)
        doc_chunk_counts[doc_id] = len(chunks)

        if warnings:
            for w in warnings:
                logger.warning("    %s", w)
        logger.info("    → %d chunks generated", len(chunks))

    documents_processed = len(doc_chunk_counts)
    documents_with_errors = len(processing_errors)

    # ── Step 3: Validate ──────────────────────────────────────────────────────
    logger.info("[2/3] Validating %d chunks...", len(all_chunks))
    skipped_ids = {s["document_id"] for s in skipped_documents}
    validation = validate_chunks(all_chunks, [r for r in valid_records if r["document_id"] not in skipped_ids])
    if skipped_documents and not all_chunks:
        validation["errors"].append("Every document was skipped: there is nothing to ingest")
        validation["is_valid"] = False

    for e in validation["errors"]:
        logger.error("  VALIDATION ERROR: %s", e)
    for w in validation["warnings"]:
        logger.warning("  VALIDATION WARNING: %s", w)

    if validation["is_valid"]:
        logger.info("  ✅ Validation passed — %d chunks, 0 errors", len(all_chunks))
    else:
        logger.error(
            "  ❌ Validation FAILED — %d errors", len(validation["errors"])
        )

    # ── Step 4: Write artifacts ───────────────────────────────────────────────
    logger.info("[3/3] Writing artifacts...")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build stats for report
    stats = _build_stats(
        valid_records=valid_records,
        skipped_records=skipped_records,
        all_chunks=all_chunks,
        doc_chunk_counts=doc_chunk_counts,
        processing_errors=processing_errors,
        all_warnings=all_warnings,
        validation=validation,
        generated_at=generated_at,
        inventory_path=inventory_path,
    )

    write_manifest(
        chunks=all_chunks,
        meta={
            "phase": PHASE2_VERSION,
            "source_inventory": str(inventory_path),
            "generated_at": generated_at,
            "documents_processed": documents_processed,
            "documents_skipped": len(skipped_records),
            "documents_with_errors": documents_with_errors,
            "chunks_generated": len(all_chunks),
            "validation_passed": validation["is_valid"],
            "validation_errors": validation["errors"],
            "skipped_documents": skipped_documents,
        },
        output_dir=output_dir,
    )

    write_report(stats=stats, output_dir=output_dir)

    return stats


def _build_stats(
    valid_records: list[dict],
    skipped_records: list[dict],
    all_chunks: list[dict],
    doc_chunk_counts: dict[str, int],
    processing_errors: list[dict],
    all_warnings: list[str],
    validation: dict,
    generated_at: str,
    inventory_path: Path,
) -> dict:
    """Build the summary statistics dict used for report generation and return value."""

    # By doc_type
    chunks_by_doc_type: dict[str, int] = Counter()
    docs_by_doc_type: dict[str, set] = defaultdict(set)
    for chunk in all_chunks:
        dt = chunk.get("doc_type", "unknown")
        chunks_by_doc_type[dt] += 1
        docs_by_doc_type[dt].add(chunk["document_id"])

    # By industry
    chunks_by_industry: dict[str, int] = Counter()
    docs_by_industry: dict[str, set] = defaultdict(set)
    for chunk in all_chunks:
        ind = chunk.get("industry", "unknown")
        chunks_by_industry[ind] += 1
        docs_by_industry[ind].add(chunk["document_id"])

    # By chunk_type
    chunks_by_chunk_type: Counter = Counter(c.get("chunk_type", "unknown") for c in all_chunks)

    return {
        "generated_at": generated_at,
        "inventory_path": str(inventory_path),
        "phase1_documents": len(valid_records),
        "documents_processed": len(doc_chunk_counts),
        "documents_skipped_phase1": len(skipped_records),
        "documents_with_errors": len(processing_errors),
        "processing_errors": processing_errors,
        "chunks_generated": len(all_chunks),
        "warnings": all_warnings,
        "validation": validation,
        "chunks_by_doc_type": dict(chunks_by_doc_type),
        "docs_by_doc_type": {k: sorted(v) for k, v in docs_by_doc_type.items()},
        "chunks_by_industry": dict(chunks_by_industry),
        "docs_by_industry": {k: sorted(v) for k, v in docs_by_industry.items()},
        "chunks_by_chunk_type": dict(chunks_by_chunk_type),
        "doc_chunk_counts": doc_chunk_counts,
    }


# ── Output writers ────────────────────────────────────────────────────────────


def write_manifest(
    chunks: list[dict],
    meta: dict,
    output_dir: Path,
) -> Path:
    """Write chunk_manifest.json to output_dir."""
    manifest = {**meta, "chunks": chunks}
    manifest_path = output_dir / "chunk_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)
    logger.info("Written manifest: %s (%d chunks)", manifest_path, len(chunks))
    return manifest_path


def write_report(stats: dict, output_dir: Path) -> Path:
    """Write phase2_chunking_report.txt to output_dir."""
    report = _format_report(stats)
    report_path = output_dir / "phase2_chunking_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info("Written report: %s", report_path)
    # Reconfigure stdout to UTF-8 on Windows before printing Unicode content
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    print("\n" + report)
    return report_path


def _format_report(stats: dict) -> str:
    """Format the human-readable chunking report."""
    sep = "=" * 60
    lines = [
        sep,
        "  GCS SEMANTIC CHUNKING -- PHASE 2",
        sep,
        "",
        f"  Generated at      : {stats['generated_at']}",
        f"  Source inventory  : {stats['inventory_path']}",
        "",
        sep,
        "  DOCUMENT COVERAGE",
        sep,
        f"  Phase 1 valid docs : {stats['phase1_documents']}",
        f"  Documents processed: {stats['documents_processed']}",
        f"  Documents skipped  : {stats['documents_skipped_phase1']}",
        f"  Processing errors  : {stats['documents_with_errors']}",
        f"  Total chunks       : {stats['chunks_generated']}",
        "",
    ]

    # Document-type table
    lines += [
        sep,
        "  CHUNKS BY DOCUMENT TYPE",
        sep,
        f"  {'Document Type':<30} {'Docs':>6}  {'Chunks':>7}",
        f"  {'-'*30} {'------':>6}  {'-------':>7}",
    ]
    total_docs = 0
    total_chunks = 0
    for dt in sorted(stats["chunks_by_doc_type"].keys()):
        c_count = stats["chunks_by_doc_type"][dt]
        d_count = len(stats["docs_by_doc_type"].get(dt, []))
        lines.append(f"  {dt:<30} {d_count:>6}  {c_count:>7}")
        total_docs += d_count
        total_chunks += c_count
    lines += [
        f"  {'-'*30} {'------':>6}  {'-------':>7}",
        f"  {'Total':<30} {stats['documents_processed']:>6}  {stats['chunks_generated']:>7}",
        "",
    ]

    # Industry table
    lines += [
        sep,
        "  CHUNKS BY INDUSTRY",
        sep,
        f"  {'Industry':<36} {'Docs':>5}  {'Chunks':>7}",
        f"  {'-'*36} {'-----':>5}  {'-------':>7}",
    ]
    for ind in sorted(stats["chunks_by_industry"].keys()):
        c_count = stats["chunks_by_industry"][ind]
        d_count = len(stats["docs_by_industry"].get(ind, []))
        lines.append(f"  {ind:<36} {d_count:>5}  {c_count:>7}")
    lines += [
        f"  {'-'*36} {'-----':>5}  {'-------':>7}",
        f"  {'Total':<36} {stats['documents_processed']:>5}  {stats['chunks_generated']:>7}",
        "",
    ]

    # Chunk type breakdown
    lines += [
        sep,
        "  CHUNKS BY TYPE",
        sep,
    ]
    for ct, cnt in sorted(stats["chunks_by_chunk_type"].items(), key=lambda x: -x[1]):
        lines.append(f"  {ct:<40} {cnt:>5}")
    lines.append("")

    # Per-document chunk counts
    lines += [
        sep,
        "  PER-DOCUMENT CHUNK COUNTS",
        sep,
    ]
    for doc_id in sorted(stats["doc_chunk_counts"].keys()):
        lines.append(f"  {doc_id:<55} {stats['doc_chunk_counts'][doc_id]:>4} chunks")
    lines.append("")

    # Warnings
    if stats["warnings"]:
        lines += [
            sep,
            "  WARNINGS",
            sep,
        ]
        for w in stats["warnings"]:
            lines.append(f"  [WARN] {w}")
        lines.append("")

    # Processing errors
    if stats["processing_errors"]:
        lines += [
            sep,
            "  PROCESSING ERRORS",
            sep,
        ]
        for e in stats["processing_errors"]:
            lines.append(f"  [ERR] {e['document_id']}: {e['reason']}")
        lines.append("")

    # Validation
    validation = stats["validation"]
    lines += [
        sep,
        "  VALIDATION RESULTS",
        sep,
        f"  Status             : {'[PASSED]' if validation['is_valid'] else '[FAILED]'}",
        f"  Total chunks       : {validation['total_chunks']}",
        f"  Unique chunk IDs   : {validation['unique_chunk_ids']}",
        f"  Documents covered  : {validation['documents_covered']} / {validation['documents_expected']}",
        f"  Validation errors  : {len(validation['errors'])}",
    ]
    if validation["errors"]:
        lines.append("")
        for e in validation["errors"]:
            lines.append(f"    ERROR: {e}")
    lines.append("")
    lines.append(sep)

    return "\n".join(lines)
