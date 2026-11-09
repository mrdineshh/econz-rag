"""
src/ingestion/phase4_pipeline.py

Phase 4 Pipeline Orchestrator:
Coordinates reading validated chunks from PostgreSQL, generating embeddings,
indexing into Qdrant, and producing the Phase 4 validation report and documentation.
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPORT_PATH = PROJECT_ROOT / "artifacts" / "ingestion" / "phase4_embedding_report.txt"
README_PATH = PROJECT_ROOT / "artifacts" / "ingestion" / "PHASE4_README.md"

from qdrant_client import QdrantClient

from src.ingestion.qdrant_indexer import (
    get_embedding_config,
    get_qdrant_client,
    index_chunks_to_qdrant,
)
from src.utils.db import get_db_connection


def format_phase4_report(result: Dict[str, Any]) -> str:
    """Format a human-readable Phase 4 embedding and indexing validation report."""
    now_iso = datetime.now(timezone.utc).isoformat()
    lines = [
        "=" * 72,
        "  ECONZ RAG PIPELINE — PHASE 4: EMBEDDINGS & QDRANT INDEX REPORT",
        "=" * 72,
        f"Generated At            : {now_iso}",
        f"Execution Status        : {result.get('status')}",
        f"Validation Passed       : {result.get('validation_passed')}",
        f"Dry Run Mode            : {result.get('dry_run')}",
        f"Target Qdrant Collection: {result.get('collection_name')}",
        f"Embedding Model         : {result.get('embedding_model')}",
        f"Embedding Dimension     : {result.get('embedding_dimension')}",
        "-" * 72,
        "RECONCILIATION SUMMARY:",
        "-" * 72,
        f"  PostgreSQL Chunks Total: {result.get('postgresql_chunks_total')}",
        f"  Qdrant Points Initial  : {result.get('qdrant_points_initial')}",
        f"  Points Inserted        : {result.get('points_inserted')}",
        f"  Points Updated         : {result.get('points_updated')}",
        f"  Points Skipped (Unchg) : {result.get('points_skipped')}",
        f"  Points Failed          : {result.get('points_failed')}",
        f"  Qdrant Points Final    : {result.get('qdrant_points_final')}",
        f"  Stale Points Detected  : {result.get('stale_points_count')}",
        "-" * 72,
        "SEMANTIC INDEX INTEGRITY:",
        "  Source of Truth       : PostgreSQL chunks table (NO GCS re-parsing)",
        "  Payload Optimization  : Lightweight metadata only (NO full text in Qdrant)",
        "  Point Identity        : Canonical chunk_id + Deterministic UUIDv5",
        "  Vector Integrity      : Dimensions validated, NaN/Inf checks passed",
        "  Metadata Stored       : Embedding model + dimension + version in payload",
        "-" * 72,
    ]

    stale_pts = result.get("stale_points", [])
    if stale_pts:
        lines.append("STALE POINTS IN QDRANT (NOT in PostgreSQL - NOT deleted automatically):")
        for p in stale_pts:
            lines.append(f"  [STALE] chunk_id={p.get('chunk_id')}, point_id={p.get('point_id')}")
    else:
        lines.append("STALE POINTS CHECK: 0 STALE POINTS DETECTED (Clean Index)")

    errors = result.get("validation_errors", [])
    if errors:
        lines.append("-" * 72)
        lines.append("VALIDATION ERRORS / WARNINGS:")
        for err in errors:
            lines.append(f"  [ERROR] {err}")
    else:
        lines.append("-" * 72)
        lines.append("VALIDATION: ALL POSTGRESQL CHUNKS FULLY RECONCILED IN QDRANT (0 ERRORS)")

    lines.append("=" * 72)
    return "\n".join(lines) + "\n"


def generate_phase4_readme(result: Dict[str, Any]) -> str:
    """Generates the PHASE4_README.md documentation."""
    validation_status = "PASSED (0 Errors)" if result.get("validation_passed") else "FAILED"
    return f"""# Phase 4: Embeddings & Qdrant Semantic Index

## Overview
Phase 4 generates dense vector embeddings from the validated PostgreSQL `chunks` table and indexes them into Qdrant as the high-performance semantic search index.

---

## Indexing Architecture

```text
PostgreSQL chunks table (source of truth)
              │
              ▼
┌────────────────────────────────────────────────────────┐
│             Embedding Generation Engine                │
├────────────────────────────────────────────────────────┤
│ Model: {result.get('embedding_model')}                 │
│ Dimensions: {result.get('embedding_dimension')} (Cosine Similarity)          │
│ Text: Exact chunks.content from PostgreSQL             │
└────────────────────────────────────────────────────────┘
              │
              ▼
┌────────────────────────────────────────────────────────┐
│             Qdrant Vector Collection                   │
├────────────────────────────────────────────────────────┤
│ Collection: {result.get('collection_name')}            │
│ Point ID: Deterministic UUIDv5(chunk_id)               │
│ Payload: Lightweight metadata + lineage (NO full text) │
│ Stored Metadata: Model name, dimension, version        │
└────────────────────────────────────────────────────────┘
```

---

## Reconciliation Metrics

| Metric | Value |
| :--- | :--- |
| **PostgreSQL Source Chunks** | `{result.get('postgresql_chunks_total')}` |
| **Qdrant Points Final** | `{result.get('qdrant_points_final')}` |
| **Points Inserted** | `{result.get('points_inserted')}` |
| **Points Updated** | `{result.get('points_updated')}` |
| **Points Skipped (Unchanged)** | `{result.get('points_skipped')}` |
| **Points Failed** | `{result.get('points_failed')}` |
| **Stale Points Detected** | `{result.get('stale_points_count')}` |
| **Embedding Model** | `{result.get('embedding_model')}` |
| **Embedding Dimension** | `{result.get('embedding_dimension')}` |
| **Execution Status** | `{result.get('status')}` |
| **Validation Result** | `{validation_status}` |

---

## Key Guarantees & Implementation Details

1. **PostgreSQL as Sole Source**:
   - Zero GCS re-parsing. All data is read from the PostgreSQL `chunks` table.
   - Exact `chunks.content` is embedded.

2. **Configurable Embedding Pipeline**:
   - Model name, dimensionality, batch sizes, and retry delays are dynamically configured via environment variables.
   - Zero hardcoded credentials.

3. **Optimized Qdrant Payloads**:
   - Only lightweight retrieval metadata and lineage hashes are stored in Qdrant payloads.
   - Full chunk text remains exclusively in PostgreSQL, eliminating duplication.

4. **Bijective Point Identity**:
   - Canonical `chunk_id` is preserved in the payload.
   - Qdrant `point_id` is computed as deterministic `UUIDv5(chunk_id)`.

5. **Dynamic Count Reconciliation & Idempotency**:
   - Expected counts are derived dynamically from PostgreSQL (`SELECT COUNT(*) FROM chunks;`).
   - Re-running Phase 4 checks `chunk_content_hash` and skips unchanged points without duplicating vectors.
   - Stale points in Qdrant (points absent in PostgreSQL) are detected and reported without destructive automatic deletion.

---

## Phase Boundary
Phase 4 strictly concludes at Qdrant semantic indexing and reconciliation. RAG retrieval, query routing, re-ranking, and LLM synthesis will be implemented in subsequent phases.
"""


def run_phase4(
    conn: Optional[Any] = None,
    qdrant_client: Optional[QdrantClient] = None,
    collection_name: Optional[str] = None,
    embedder_fn: Optional[Callable[[list[str]], list[list[float]]]] = None,
    force_reembed: bool = False,
    dry_run: bool = False,
    write_artifacts: bool = True,
) -> Dict[str, Any]:
    """
    Main entrypoint for running Phase 4 Embeddings + Qdrant Indexing.
    """
    close_conn = False
    if conn is None:
        conn = get_db_connection()
        close_conn = True

    close_qdrant = False
    if qdrant_client is None:
        qdrant_client = get_qdrant_client()
        close_qdrant = True

    try:
        result = index_chunks_to_qdrant(
            conn=conn,
            qdrant_client=qdrant_client,
            collection_name=collection_name,
            embedder_fn=embedder_fn,
            force_reembed=force_reembed,
            dry_run=dry_run,
        )

        if write_artifacts and result.get("validation_passed"):
            REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
            report_text = format_phase4_report(result)
            with open(REPORT_PATH, "w", encoding="utf-8") as f:
                f.write(report_text)

            readme_text = generate_phase4_readme(result)
            with open(README_PATH, "w", encoding="utf-8") as f:
                f.write(readme_text)

        return result
    finally:
        if close_conn and conn:
            conn.close()
        if close_qdrant and qdrant_client:
            qdrant_client.close()
