"""
src/ingestion/qdrant_indexer.py

Phase 4: Embeddings + Qdrant Semantic Index

Generates dense vector embeddings from validated PostgreSQL chunks and stores them
in Qdrant as the high-performance semantic index.

Features:
  - Source of truth: Reads exclusively from PostgreSQL `chunks` table.
  - Configurable embedding model, dimension, batch size, retries.
  - Vector validation: dimensions matching and checking for NaN/Inf.
  - Deterministic UUIDv5 point IDs with canonical `chunk_id` preserved in payload.
  - Lightweight retrieval payload without duplicating full text content.
  - Embedding model + dimension metadata stored in Qdrant payload.
  - Dynamic chunk count reconciliation (no hardcoded counts).
  - Idempotent upserts (hash-based change detection).
  - Stale Qdrant point detection (reported without automatic deletion).
"""

import json
import math
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# Load environment if present
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_QDRANT_STORAGE = str(PROJECT_ROOT / "data" / "qdrant_db")

# ── Configuration Helpers ──────────────────────────────────────────────────────

def get_embedding_config() -> Dict[str, Any]:
    """
    Returns the active embedding configuration from environment variables.
    All parameters are fully configurable.
    """
    return {
        "model": os.environ.get("EMBEDDING_MODEL", "models/gemini-embedding-001"),
        "dimension": int(os.environ.get("EMBEDDING_DIMENSION", "768")),
        "batch_size": int(os.environ.get("EMBEDDING_BATCH_SIZE", "20")),
        "max_retries": int(os.environ.get("EMBEDDING_MAX_RETRIES", "3")),
        "retry_delay_s": float(os.environ.get("EMBEDDING_RETRY_DELAY_S", "2.0")),
        "collection_name": os.environ.get("QDRANT_COLLECTION_NAME", "econz_chunks"),
        "storage_path": os.environ.get("QDRANT_STORAGE_PATH", DEFAULT_QDRANT_STORAGE),
        "version": "phase_4_v1",
    }


def chunk_id_to_point_id(chunk_id: str) -> str:
    """
    Generates a deterministic UUIDv5 string from the canonical chunk_id.
    Ensures 1-to-1 bijective mapping between PostgreSQL chunk_id and Qdrant point_id.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def validate_vector(vector: List[float], expected_dim: int) -> Tuple[bool, Optional[str]]:
    """
    Validates vector length and checks for invalid NaN or Inf values.
    """
    if not isinstance(vector, (list, tuple)):
        return False, "Vector is not a list/tuple"
    if len(vector) != expected_dim:
        return False, f"Vector dimension mismatch: expected {expected_dim}, got {len(vector)}"
    for idx, val in enumerate(vector):
        if not isinstance(val, (int, float)):
            return False, f"Non-numeric value at index {idx}: {val}"
        if math.isnan(val):
            return False, f"NaN value found at index {idx}"
        if math.isinf(val):
            return False, f"Inf value found at index {idx}"
    return True, None


# ── Embedding Client & Batch Generator ────────────────────────────────────────

def get_genai_client() -> Any:
    """
    Returns an authenticated google.genai Client using environment variables.
    """
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY or GOOGLE_API_KEY environment variable is not set.\n"
            "Set it in your terminal or in the .env file."
        )
    # One client per key: the underlying HTTP session keeps its connection open, so repeated
    # embedding calls skip the TLS handshake instead of paying it every time.
    with _genai_clients_lock:
        client = _genai_clients.get(api_key)
        if client is None:
            from google import genai
            from src.utils.gemini_client import _TimedClient     # so query-embedding calls appear in the per-turn timing
            client = _TimedClient(genai.Client(api_key=api_key))
            _genai_clients[api_key] = client
        return client


_genai_clients: Dict[str, Any] = {}
_genai_clients_lock = threading.Lock()


def embed_text_batch(
    texts: List[str],
    model: str,
    dimension: int,
    client: Optional[Any] = None,
    max_retries: int = 3,
    retry_delay_s: float = 2.0,
) -> List[List[float]]:
    """
    Embeds a list of strings using the configured Google embedding model.
    Validates dimensions and NaN/Inf for each returned vector.
    """
    if not texts:
        return []

    if client is None:
        client = get_genai_client()

    from google.genai import types

    for attempt in range(1, max_retries + 1):
        try:
            result = client.models.embed_content(
                model=model,
                contents=texts,
                config=types.EmbedContentConfig(
                    output_dimensionality=dimension,
                ),
            )
            vectors = []
            for idx, emb in enumerate(result.embeddings):
                v = list(emb.values)
                valid, err = validate_vector(v, dimension)
                if not valid:
                    raise ValueError(f"Invalid embedding vector at index {idx}: {err}")
                vectors.append(v)
            return vectors

        except Exception as e:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Embedding failed after {max_retries} attempts for model '{model}': {e}"
                ) from e
            time.sleep(retry_delay_s * attempt)

    return []


# ── Qdrant Client & Collection Management ──────────────────────────────────────

def get_qdrant_client(
    url: Optional[str] = None,
    api_key: Optional[str] = None,
    path: Optional[str] = None,
) -> QdrantClient:
    """
    Returns a Qdrant client connected via remote URL or local embedded storage.
    """
    qdrant_url = url or os.environ.get("QDRANT_URL")
    qdrant_api_key = api_key or os.environ.get("QDRANT_API_KEY")

    if qdrant_url:
        return QdrantClient(url=qdrant_url, api_key=qdrant_api_key, timeout=30)

    storage_path = path or os.environ.get("QDRANT_STORAGE_PATH", DEFAULT_QDRANT_STORAGE)
    if storage_path == ":memory:":
        return QdrantClient(":memory:")

    Path(storage_path).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=storage_path)


class SharedQdrantClient:
    """
    Handle to the process-wide Qdrant client. Everything is delegated to the real client, except
    close(), which does nothing: code written for a private client (`...finally: client.close()`)
    must not be able to shut down the connection every other request is using.
    """

    def __init__(self, client: QdrantClient):
        self._client = client

    def close(self) -> None:  # intentionally a no-op
        return None

    def __getattr__(self, name: str):
        return getattr(self._client, name)


_shared_qdrant: Dict[Tuple, SharedQdrantClient] = {}
_shared_qdrant_lock = threading.Lock()


def release_shared_qdrant_clients() -> None:
    """Really close the shared client(s) (process shutdown, or tests that need the folder free)."""
    with _shared_qdrant_lock:
        clients, _ = list(_shared_qdrant.values()), _shared_qdrant.clear()
    for handle in clients:
        try:
            handle._client.close()
        except Exception:
            pass


def get_shared_qdrant_client() -> SharedQdrantClient:
    """
    Process-wide Qdrant client for the request path.

    With the embedded (local-folder) store, opening a client costs ~240 ms (measured) against ~9 ms
    for the search itself, and a second client on the same folder fails outright with "already
    accessed by another instance" — so concurrent requests used to break each other. One shared,
    thread-safe client fixes both. Never close it from request code.
    """
    key = (
        os.environ.get("QDRANT_URL"),
        os.environ.get("QDRANT_API_KEY"),
        os.environ.get("QDRANT_STORAGE_PATH", DEFAULT_QDRANT_STORAGE),
    )
    with _shared_qdrant_lock:
        client = _shared_qdrant.get(key)
        if client is None:
            client = SharedQdrantClient(get_qdrant_client())
            _shared_qdrant[key] = client
        return client


def ensure_qdrant_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
    distance: Distance = Distance.COSINE,
    recreate: bool = False,
) -> None:
    """
    Ensures the specified Qdrant collection exists with the required vector dimension.
    """
    collections = [c.name for c in client.get_collections().collections]
    if collection_name in collections:
        if recreate:
            client.delete_collection(collection_name)
        else:
            return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_size, distance=distance),
    )


# ── PostgreSQL Data Extraction ────────────────────────────────────────────────

def fetch_chunks_from_postgres(conn: Any) -> List[Dict[str, Any]]:
    """
    Reads all chunks from the PostgreSQL `chunks` table.
    Reads dynamically from the DB without hardcoding the chunk count.
    """
    cur = conn.cursor()
    try:
        cur.execute("""
            SELECT
                chunk_id, document_id, section_id, industry, doc_type, chunk_type,
                chunk_index, document_title, section_heading_original, section,
                parent_section, section_order, primary_audience, tags,
                source_uri, source_relative_path, content_hash, chunk_content_hash,
                source_start_line, source_end_line, content
            FROM chunks
            WHERE chunk_index >= 0
            ORDER BY document_id, chunk_index;
        """)
        rows = cur.fetchall()
        chunks = []
        for r in rows:
            # Handle dictionary-like rows or indexed tuples
            if hasattr(r, "keys"):
                c = dict(r)
            else:
                c = {
                    "chunk_id": r[0],
                    "document_id": r[1],
                    "section_id": r[2],
                    "industry": r[3],
                    "doc_type": r[4],
                    "chunk_type": r[5],
                    "chunk_index": r[6],
                    "document_title": r[7],
                    "section_heading_original": r[8],
                    "section": r[9],
                    "parent_section": r[10],
                    "section_order": r[11],
                    "primary_audience": r[12],
                    "tags": r[13],
                    "source_uri": r[14],
                    "source_relative_path": r[15],
                    "content_hash": r[16],
                    "chunk_content_hash": r[17],
                    "source_start_line": r[18],
                    "source_end_line": r[19],
                    "content": r[20],
                }

            # Normalize JSONB tags
            if isinstance(c.get("tags"), str):
                try:
                    c["tags"] = json.loads(c["tags"])
                except Exception:
                    pass

            chunks.append(c)
        return chunks
    finally:
        cur.close()


def fetch_existing_qdrant_points(client: QdrantClient, collection_name: str) -> Dict[str, Dict[str, Any]]:
    """
    Scrolls the Qdrant collection to retrieve all existing points.
    Returns a mapping from canonical `chunk_id` -> point summary {point_id, chunk_content_hash, payload}.
    """
    existing_points: Dict[str, Dict[str, Any]] = {}
    collections = [c.name for c in client.get_collections().collections]
    if collection_name not in collections:
        return existing_points

    offset = None
    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            limit=250,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for rec in records:
            payload = rec.payload or {}
            canonical_chunk_id = payload.get("chunk_id")
            if canonical_chunk_id:
                existing_points[canonical_chunk_id] = {
                    "point_id": rec.id,
                    "chunk_content_hash": payload.get("chunk_content_hash"),
                    "payload": payload,
                }
            else:
                # If point lacks chunk_id in payload, track by point_id string
                existing_points[str(rec.id)] = {
                    "point_id": rec.id,
                    "chunk_content_hash": payload.get("chunk_content_hash"),
                    "payload": payload,
                }

        if next_offset is None:
            break
        offset = next_offset

    return existing_points


def fetch_retired_chunk_ids(conn: Any) -> Set[str]:
    """Chunks that a replaced file no longer contains (marked with a negative chunk_index by Phase 3)."""
    cur = conn.cursor()
    try:
        cur.execute("SELECT chunk_id FROM chunks WHERE chunk_index < 0;")
        return {row[0] for row in cur.fetchall()}
    finally:
        cur.close()


# ── Indexing & Reconciliation Engine ──────────────────────────────────────────

def index_chunks_to_qdrant(
    conn: Any,
    qdrant_client: QdrantClient,
    collection_name: Optional[str] = None,
    embedder_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    force_reembed: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Main indexing engine: reads PostgreSQL chunks, computes embeddings, and indexes into Qdrant.

    Args:
        conn: PostgreSQL database connection.
        qdrant_client: QdrantClient instance.
        collection_name: Target collection name (defaults to configured name).
        embedder_fn: Optional custom embedding function (for testing or overrides).
        force_reembed: If True, re-embeds all chunks regardless of matching content hashes.
        dry_run: If True, generates embeddings and validates without upserting to Qdrant.

    Returns:
        Structured execution result dictionary with metrics and reconciliation status.
    """
    config = get_embedding_config()
    target_collection = collection_name or config["collection_name"]
    model_name = config["model"]
    dim = config["dimension"]
    batch_size = config["batch_size"]

    # 1. Ensure Qdrant collection exists
    ensure_qdrant_collection(qdrant_client, target_collection, vector_size=dim)

    # 2. Fetch chunks dynamically from PostgreSQL
    pg_chunks = fetch_chunks_from_postgres(conn)
    total_pg_chunks = len(pg_chunks)

    # 3. Fetch existing Qdrant points
    existing_qdrant = fetch_existing_qdrant_points(qdrant_client, target_collection)

    # 4. Detect stale points (points in Qdrant whose chunk_id is NOT in PostgreSQL)
    pg_chunk_ids: Set[str] = {c["chunk_id"] for c in pg_chunks}
    # Points of retired chunks are removed from this index (a copy, when run by ingest_all): the text they point to was replaced.
    retired_ids = fetch_retired_chunk_ids(conn)
    retired_point_ids = [pt["point_id"] for cid, pt in existing_qdrant.items() if cid in retired_ids]
    stale_points: List[Dict[str, Any]] = []
    for cid, pt in existing_qdrant.items():
        if cid not in pg_chunk_ids and cid not in retired_ids:
            stale_points.append({"chunk_id": cid, "point_id": pt["point_id"]})

    # 5. Classify operations (inserted, updated, skipped)
    chunks_to_embed: List[Dict[str, Any]] = []
    skipped_chunks: List[Dict[str, Any]] = []
    updated_chunk_ids: Set[str] = set()
    inserted_chunk_ids: Set[str] = set()

    for chunk in pg_chunks:
        cid = chunk["chunk_id"]
        chash = chunk["chunk_content_hash"]

        if cid in existing_qdrant and not force_reembed:
            existing_hash = existing_qdrant[cid]["chunk_content_hash"]
            if existing_hash == chash:
                skipped_chunks.append(chunk)
                continue
            else:
                updated_chunk_ids.add(cid)
                chunks_to_embed.append(chunk)
        else:
            inserted_chunk_ids.add(cid)
            chunks_to_embed.append(chunk)

    result = {
        "status": "PENDING",
        "phase": "phase_4",
        "collection_name": target_collection,
        "embedding_model": model_name,
        "embedding_dimension": dim,
        "postgresql_chunks_total": total_pg_chunks,
        "qdrant_points_initial": len(existing_qdrant),
        "points_inserted": 0,
        "points_updated": 0,
        "points_skipped": len(skipped_chunks),
        "points_failed": 0,
        "points_retired": 0,
        "stale_points_count": len(stale_points),
        "stale_points": stale_points,
        "validation_passed": False,
        "validation_errors": [],
        "dry_run": dry_run,
    }

    # 6. Generate embeddings in batches for new/updated chunks
    points_to_upsert: List[PointStruct] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    if chunks_to_embed:
        for start_idx in range(0, len(chunks_to_embed), batch_size):
            batch = chunks_to_embed[start_idx : start_idx + batch_size]
            texts = [c["content"] for c in batch]

            try:
                if embedder_fn:
                    vectors = embedder_fn(texts)
                else:
                    vectors = embed_text_batch(
                        texts=texts,
                        model=model_name,
                        dimension=dim,
                        max_retries=config["max_retries"],
                        retry_delay_s=config["retry_delay_s"],
                    )

                if len(vectors) != len(batch):
                    raise RuntimeError(
                        f"Embedding count mismatch: batch size {len(batch)}, returned {len(vectors)} vectors"
                    )

                for chunk, vector in zip(batch, vectors):
                    valid, err = validate_vector(vector, dim)
                    if not valid:
                        raise ValueError(f"Vector validation error for chunk {chunk['chunk_id']}: {err}")

                    point_id = chunk_id_to_point_id(chunk["chunk_id"])

                    # Build lightweight payload (omits full text content)
                    payload = {
                        "chunk_id": chunk["chunk_id"],  # Canonical identifier
                        "document_id": chunk["document_id"],
                        "section_id": chunk["section_id"],
                        "industry": chunk["industry"],
                        "doc_type": chunk["doc_type"],
                        "chunk_type": chunk["chunk_type"],
                        "chunk_index": chunk["chunk_index"],
                        "document_title": chunk["document_title"],
                        "section_heading_original": chunk["section_heading_original"],
                        "section": chunk["section"],
                        "parent_section": chunk.get("parent_section"),
                        "section_order": chunk.get("section_order"),
                        "primary_audience": chunk.get("primary_audience"),
                        "tags": chunk.get("tags", []),
                        "source_uri": chunk["source_uri"],
                        "source_relative_path": chunk["source_relative_path"],
                        "content_hash": chunk["content_hash"],
                        "chunk_content_hash": chunk["chunk_content_hash"],
                        "source_start_line": chunk["source_start_line"],
                        "source_end_line": chunk["source_end_line"],
                        "embedding_model": model_name,
                        "embedding_dim": dim,
                        "embedding_version": config["version"],
                        "indexed_at": now_iso,
                    }

                    points_to_upsert.append(PointStruct(id=point_id, vector=vector, payload=payload))

                    if chunk["chunk_id"] in updated_chunk_ids:
                        result["points_updated"] += 1
                    else:
                        result["points_inserted"] += 1

            except Exception as e:
                result["points_failed"] += len(batch)
                result["validation_errors"].append(f"Batch embedding failed: {e}")
                result["status"] = "FAILED"
                return result

    # 7. Upsert to Qdrant if not dry run
    if not dry_run and points_to_upsert:
        upsert_batch_size = 50
        for start_idx in range(0, len(points_to_upsert), upsert_batch_size):
            pts_batch = points_to_upsert[start_idx : start_idx + upsert_batch_size]
            qdrant_client.upsert(collection_name=target_collection, points=pts_batch)

    # Only after every new vector is in: a failed embedding returns above and removes nothing.
    if not dry_run and retired_point_ids:
        qdrant_client.delete(collection_name=target_collection, points_selector=retired_point_ids)
        result["points_retired"] = len(retired_point_ids)

    # 8. Count Reconciliation & Final Validation
    final_count = qdrant_client.count(collection_name=target_collection).count
    result["qdrant_points_final"] = final_count

    # Every PostgreSQL chunk must have exactly one point. Points whose chunk_id is NOT in PostgreSQL (the "stale" ones above) are reported
    # and never deleted, so they are not part of the comparison: an index can legitimately hold content this pipeline does not manage
    # (the production index holds 1,214 older PDF-derived points next to the Markdown pipeline's own). Comparing the raw totals made
    # every run against such an index fail even though all chunks were indexed.
    managed_final = final_count - len(stale_points)
    result["qdrant_points_managed"] = managed_final

    if not dry_run:
        if managed_final != total_pg_chunks:
            extra = f", plus {len(stale_points)} other point(s) not in PostgreSQL that were left as they are" if stale_points else ""
            result["validation_errors"].append(
                f"Reconciliation mismatch: PostgreSQL has {total_pg_chunks} chunks, Qdrant has {managed_final} points for them{extra}"
            )

    if result["validation_errors"]:
        result["status"] = "RECONCILIATION_FAILED"
        result["validation_passed"] = False
    else:
        result["status"] = "DRY_RUN_PASSED" if dry_run else "SUCCESS"
        result["validation_passed"] = True

    return result
