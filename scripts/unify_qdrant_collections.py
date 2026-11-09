"""
scripts/unify_qdrant_collections.py

Consolidates all Qdrant vectors into ONE single collection (`econz_chunks`):
- Merges 1,214 legacy PDF chunks from `econz_knowledge`
- Merges 297 new Markdown chunks from `econz_chunks` / `chunk_manifest.json`
- Normalizes all payload fields (both `text` and `content`, `doc_id` and `document_id`, `filename`, `industry`, `doc_type`, etc.)
- Deletes `econz_knowledge` so ONLY ONE collection exists in the vector database.
"""

import json
import os
import sys
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

PROJECT_ROOT = Path(__file__).parent.parent
QDRANT_PATH = PROJECT_ROOT / "data" / "qdrant_db"
UNIFIED_COLLECTION = os.environ.get("QDRANT_COLLECTION_NAME", "econz_chunks")
MANIFEST_PATH = PROJECT_ROOT / "artifacts" / "ingestion" / "chunk_manifest.json"


def unify_collections():
    print(f"============================================================")
    print(f"Unifying Qdrant Vector Collections into ONE Collection: '{UNIFIED_COLLECTION}'")
    print(f"Database Path: {QDRANT_PATH}")
    print(f"============================================================")

    client = QdrantClient(path=str(QDRANT_PATH))
    existing_collections = [c.name for c in client.get_collections().collections]
    print(f"Current existing collections: {existing_collections}")

    # 1. Load manifest text mapping for Phase 2/3/4 chunks
    manifest_chunks_by_id = {}
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            mdata = json.load(f)
            for ch in mdata.get("chunks", []):
                cid = ch.get("chunk_id")
                if cid:
                    manifest_chunks_by_id[cid] = ch
        print(f"[1/5] Loaded {len(manifest_chunks_by_id)} chunks from manifest: {MANIFEST_PATH.name}")

    all_unified_points: list[PointStruct] = []
    seen_chunk_ids = set()

    # 2. Extract points from `econz_chunks` (new dataset)
    if "econz_chunks" in existing_collections:
        print("[2/5] Scrolling points from 'econz_chunks'...")
        offset = None
        new_count = 0
        while True:
            records, offset = client.scroll(
                collection_name="econz_chunks",
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for rec in records:
                payload = dict(rec.payload or {})
                cid = payload.get("chunk_id") or str(rec.id)
                seen_chunk_ids.add(cid)

                # Hydrate text from manifest if not present in payload
                if cid in manifest_chunks_by_id:
                    m_item = manifest_chunks_by_id[cid]
                    if not payload.get("text"):
                        payload["text"] = m_item.get("content", "")
                    if not payload.get("content"):
                        payload["content"] = m_item.get("content", "")
                    if not payload.get("filename"):
                        payload["filename"] = Path(m_item.get("source_relative_path", "")).name

                # Normalize keys
                text = payload.get("text") or payload.get("content") or ""
                doc_id = payload.get("document_id") or payload.get("doc_id") or ""
                filename = payload.get("filename") or (Path(payload.get("source_relative_path", "")).name if payload.get("source_relative_path") else f"{doc_id}.md")
                industry = payload.get("industry", "General")
                doc_type = payload.get("doc_type", "use_case")

                normalized_payload = {
                    **payload,
                    "chunk_id": cid,
                    "doc_id": doc_id,
                    "document_id": doc_id,
                    "filename": filename,
                    "industry": industry,
                    "doc_type": doc_type,
                    "text": text,
                    "content": text,
                    "source_path": payload.get("source_path") or payload.get("source_uri") or "",
                    "source_uri": payload.get("source_uri") or payload.get("source_path") or "",
                }

                all_unified_points.append(
                    PointStruct(
                        id=rec.id,
                        vector=rec.vector,
                        payload=normalized_payload,
                    )
                )
                new_count += 1

            if offset is None:
                break
        print(f"      Retrieved {new_count} points from 'econz_chunks'.")

    # 3. Extract points from `econz_knowledge` (legacy dataset)
    if "econz_knowledge" in existing_collections:
        print("[3/5] Scrolling points from 'econz_knowledge'...")
        offset = None
        old_count = 0
        point_id_counter = 100000  # distinct integer ID space if UUID collisions exist
        while True:
            records, offset = client.scroll(
                collection_name="econz_knowledge",
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for rec in records:
                payload = dict(rec.payload or {})
                cid = payload.get("chunk_id") or str(rec.id)
                if cid in seen_chunk_ids:
                    continue  # already loaded
                seen_chunk_ids.add(cid)

                text = payload.get("text") or payload.get("content") or ""
                doc_id = payload.get("doc_id") or payload.get("document_id") or ""
                filename = payload.get("filename") or f"{doc_id}.pdf"
                industry = payload.get("industry", "General")
                doc_type = payload.get("doc_type", "use_case")

                normalized_payload = {
                    **payload,
                    "chunk_id": cid,
                    "doc_id": doc_id,
                    "document_id": doc_id,
                    "filename": filename,
                    "industry": industry,
                    "doc_type": doc_type,
                    "text": text,
                    "content": text,
                    "source_path": payload.get("source_path") or payload.get("source_uri") or "",
                    "source_uri": payload.get("source_uri") or payload.get("source_path") or "",
                }

                pid = rec.id
                all_unified_points.append(
                    PointStruct(
                        id=pid,
                        vector=rec.vector,
                        payload=normalized_payload,
                    )
                )
                old_count += 1

            if offset is None:
                break
        print(f"      Retrieved {old_count} points from 'econz_knowledge'.")

    print(f"[4/5] Total unified points prepared: {len(all_unified_points)}")

    # 4. Recreate unified collection cleanly
    # Delete existing old collection and recreate unified collection
    if "econz_knowledge" in existing_collections:
        print("      Deleting legacy collection 'econz_knowledge'...")
        client.delete_collection("econz_knowledge")

    if "phase0_test" in existing_collections:
        print("      Deleting test collection 'phase0_test'...")
        client.delete_collection("phase0_test")

    # Recreate unified collection
    print(f"      Recreating single unified collection '{UNIFIED_COLLECTION}'...")
    client.recreate_collection(
        collection_name=UNIFIED_COLLECTION,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
    )

    # 5. Batch upload all unified points
    print(f"[5/5] Upserting {len(all_unified_points)} points into '{UNIFIED_COLLECTION}'...")
    batch_size = 100
    for i in range(0, len(all_unified_points), batch_size):
        batch = all_unified_points[i:i + batch_size]
        client.upsert(
            collection_name=UNIFIED_COLLECTION,
            points=batch,
        )
        print(f"      Upserted batch {i + 1} - {min(i + batch_size, len(all_unified_points))}...")

    # Verification
    final_collections = [c.name for c in client.get_collections().collections]
    final_count = client.count(UNIFIED_COLLECTION).count
    client.close()

    print("\n============================================================")
    print("  UNIFICATION SUCCESSFUL!")
    print(f"  Active Collections in Qdrant : {final_collections}")
    print(f"  Total Chunks in '{UNIFIED_COLLECTION}': {final_count}")
    print("============================================================\n")


if __name__ == "__main__":
    unify_collections()
