"""
src/ingestion/store.py

Storage layer for the RAG Engine:
  1. Qdrant: Stores vectors and metadata payload.
     - Embedded mode locally (persisted to ./data/qdrant_db/)
     - Remote mode via QDRANT_URL env var
  2. Metadata DB (Cloud SQL PostgreSQL):
     - Connects via Cloud SQL Python Connector using DATABASE_URL env var.
     - Table: ingested_documents (doc-level tracking)

Notes:
  - %s placeholders (pg8000 / psycopg2 style).
  - ON CONFLICT syntax is identical between SQLite and PostgreSQL.
  - source_path now stores GCS URIs: gs://econz-rag-assets/sources/<industry>/<file>
"""

import os
import hashlib
from pathlib import Path
from datetime import datetime, timezone

from src.utils.db import get_db_connection

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

QDRANT_STORAGE_PATH = str(DATA_DIR / "qdrant_db")
COLLECTION_NAME = os.environ.get("QDRANT_COLLECTION_NAME", "econz_chunks")
VECTOR_SIZE = 768
UPSERT_BATCH = 50


def _chunk_id_to_int(chunk_id: str) -> int:
    """Generate a consistent positive integer ID for Qdrant points."""
    return int(hashlib.sha256(chunk_id.encode()).hexdigest(), 16) % (10 ** 15)


# ── Qdrant ────────────────────────────────────────────────────────────────────

def get_qdrant_client() -> QdrantClient:
    """Returns an embedded or remote Qdrant client."""
    qdrant_url = os.environ.get("QDRANT_URL")
    if qdrant_url:
        return QdrantClient(url=qdrant_url, timeout=30)
    from src.ingestion.qdrant_indexer import get_shared_qdrant_client
    return get_shared_qdrant_client()


def ensure_collection(client: QdrantClient, recreate: bool = False):
    """Ensure the target Qdrant collection exists."""
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in collections:
        if recreate:
            client.delete_collection(COLLECTION_NAME)
            print(f"  [Qdrant] Dropped existing collection '{COLLECTION_NAME}'")
        else:
            print(f"  [Qdrant] Collection '{COLLECTION_NAME}' already exists — appending.")
            return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )
    print(f"  [Qdrant] Created collection '{COLLECTION_NAME}' (dim={VECTOR_SIZE}, Cosine)")


def upsert_chunks_to_qdrant(client: QdrantClient, chunks: list[dict], verbose: bool = True):
    """Batch upsert points with payload into Qdrant."""
    points = []
    for chunk in chunks:
        point_id = _chunk_id_to_int(chunk["chunk_id"])
        payload = {
            "chunk_id":    chunk["chunk_id"],
            "doc_id":      chunk["doc_id"],
            "filename":    chunk["filename"],
            "industry":    chunk["industry"],
            "doc_type":    chunk["doc_type"],
            "source_path": chunk["source_path"],   # GCS URI after migration
            "text":        chunk["text"],
            "chunk_index": chunk["chunk_index"],
        }
        points.append(PointStruct(id=point_id, vector=chunk["vector"], payload=payload))

    total = len(points)
    for start in range(0, total, UPSERT_BATCH):
        batch = points[start: start + UPSERT_BATCH]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)
        if verbose:
            print(f"  [Qdrant] Upserted {min(start + UPSERT_BATCH, total)}/{total} chunks")


# ── Metadata DB (PostgreSQL) ──────────────────────────────────────────────────

def ensure_metadata_schema(conn):
    """Create the ingested_documents table in PostgreSQL (idempotent)."""
    cur = conn.cursor()
    try:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS ingested_documents (
                id           SERIAL PRIMARY KEY,
                doc_id       TEXT NOT NULL UNIQUE,
                filename     TEXT NOT NULL,
                industry     TEXT NOT NULL,
                doc_type     TEXT NOT NULL,
                source_path  TEXT NOT NULL,
                chunk_count  INTEGER NOT NULL DEFAULT 0,
                ingested_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_ingested_doc_type ON ingested_documents(doc_type);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_ingested_industry  ON ingested_documents(industry);")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    print("  [DB] Table 'ingested_documents' ready.")


def upsert_document_metadata(conn, docs_with_chunk_counts: list[dict]):
    """Insert or update document-level tracking records."""
    now_iso = datetime.now(timezone.utc).isoformat()
    cur = conn.cursor()
    try:
        for doc in docs_with_chunk_counts:
            cur.execute("""
                INSERT INTO ingested_documents
                    (doc_id, filename, industry, doc_type, source_path, chunk_count, ingested_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(doc_id) DO UPDATE SET
                    chunk_count = EXCLUDED.chunk_count,
                    source_path = EXCLUDED.source_path,
                    ingested_at = EXCLUDED.ingested_at;
            """, (
                doc["doc_id"],
                doc["filename"],
                doc["industry"],
                doc["doc_type"],
                doc["source_path"],   # GCS URI e.g. gs://econz-rag-assets/sources/fintech/FIN-001.pdf
                doc["chunk_count"],
                now_iso,
            ))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    print(f"  [DB] Upserted {len(docs_with_chunk_counts)} document records.")
