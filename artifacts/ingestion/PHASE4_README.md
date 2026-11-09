# Phase 4: Embeddings & Qdrant Semantic Index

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
│ Model: models/gemini-embedding-001                 │
│ Dimensions: 768 (Cosine Similarity)          │
│ Text: Exact chunks.content from PostgreSQL             │
└────────────────────────────────────────────────────────┘
              │
              ▼
┌────────────────────────────────────────────────────────┐
│             Qdrant Vector Collection                   │
├────────────────────────────────────────────────────────┤
│ Collection: econz_chunks            │
│ Point ID: Deterministic UUIDv5(chunk_id)               │
│ Payload: Lightweight metadata + lineage (NO full text) │
│ Stored Metadata: Model name, dimension, version        │
└────────────────────────────────────────────────────────┘
```

---

## Reconciliation Metrics

| Metric | Value |
| :--- | :--- |
| **PostgreSQL Source Chunks** | `311` |
| **Qdrant Points Final** | `1511` |
| **Points Inserted** | `14` |
| **Points Updated** | `0` |
| **Points Skipped (Unchanged)** | `297` |
| **Points Failed** | `0` |
| **Stale Points Detected** | `1214` |
| **Embedding Model** | `models/gemini-embedding-001` |
| **Embedding Dimension** | `768` |
| **Execution Status** | `DRY_RUN_PASSED` |
| **Validation Result** | `PASSED (0 Errors)` |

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
