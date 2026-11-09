"""
src/ingestion/pipeline.py

Orchestrates the full ingestion flow:
  discover PDFs → load text → chunk → embed → store (Embedded Qdrant + SQLite)
"""

from pathlib import Path
from collections import defaultdict

from src.ingestion.pdf_loader import load_all_pdfs
from src.ingestion.chunker import chunk_all_documents
from src.ingestion.embedder import embed_chunks
from src.ingestion.store import (
    get_qdrant_client,
    ensure_collection,
    upsert_chunks_to_qdrant,
    get_db_connection,
    ensure_metadata_schema,
    upsert_document_metadata,
)


def run_ingestion(project_root: Path, recreate_collection: bool = False) -> dict:
    """
    Full ingestion pipeline.

    Args:
        project_root: Path to repository root.
        recreate_collection: If True, clears existing vector data.
    """
    print("\n" + "=" * 60)
    print("  INGESTION PIPELINE — START")
    print("=" * 60)

    # ── Step 1: Load PDFs ─────────────────────────────────────────
    print("\n[1/4] Loading PDFs...")
    docs = load_all_pdfs(project_root, verbose=True)
    print(f"  Loaded {len(docs)} documents.")

    # ── Step 2: Chunk ─────────────────────────────────────────────
    print("\n[2/4] Chunking documents...")
    chunks = chunk_all_documents(docs, verbose=True)
    print(f"  Total chunks: {len(chunks)}")

    # ── Step 3: Embed ─────────────────────────────────────────────
    print("\n[3/4] Embedding chunks with text-embedding-004...")
    chunks = embed_chunks(chunks, verbose=True)

    # ── Step 4: Store ─────────────────────────────────────────────
    print("\n[4/4] Storing to local Qdrant + SQLite...")

    # Qdrant
    qclient = get_qdrant_client()
    ensure_collection(qclient, recreate=recreate_collection)
    upsert_chunks_to_qdrant(qclient, chunks, verbose=True)
    qclient.close()

    # SQLite
    chunk_counts: dict[str, int] = defaultdict(int)
    doc_meta: dict[str, dict] = {}
    for chunk in chunks:
        chunk_counts[chunk["doc_id"]] += 1
        doc_meta[chunk["doc_id"]] = {
            "doc_id": chunk["doc_id"],
            "filename": chunk["filename"],
            "industry": chunk["industry"],
            "doc_type": chunk["doc_type"],
            "source_path": chunk["source_path"],
        }

    docs_for_db = [
        {**meta, "chunk_count": chunk_counts[doc_id]}
        for doc_id, meta in doc_meta.items()
    ]

    db_conn = get_db_connection()
    ensure_metadata_schema(db_conn)
    upsert_document_metadata(db_conn, docs_for_db)
    db_conn.close()

    summary = {
        "documents_ingested": len(docs),
        "total_chunks": len(chunks),
        "storage": "Local Embedded (Qdrant + SQLite)",
    }

    print("\n" + "=" * 60)
    print("  INGESTION PIPELINE — COMPLETE")
    print(f"  Documents : {summary['documents_ingested']}")
    print(f"  Chunks    : {summary['total_chunks']}")
    print(f"  Storage   : {summary['storage']}")
    print("=" * 60)

    return summary
