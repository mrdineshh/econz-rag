"""
scripts/check_qdrant.py — Local Embedded Qdrant Check

Tests Qdrant in local embedded mode.
No Docker required.
"""

import sys
from pathlib import Path

STORAGE_PATH = str(Path(__file__).parent.parent / "data" / "qdrant_db")
COLLECTION = "phase0_test"
VECTOR_SIZE = 4
DUMMY_VECTOR = [0.1, 0.2, 0.3, 0.4]
DUMMY_PAYLOAD = {"doc_id": "doc-001", "source": "local-test", "score": 0.99}

print("=" * 60)
print("Qdrant Write + Read Round-Trip (Embedded Mode)")
print(f"  Storage: {STORAGE_PATH}")
print(f"  Collection: {COLLECTION}")
print("=" * 60)

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct
except ImportError as e:
    print(f"[FAIL] qdrant-client import failed: {e}")
    sys.exit(1)

client = None
try:
    client = QdrantClient(path=STORAGE_PATH)
    print("\n  [OK] Initialized Embedded Qdrant engine")

    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION in existing:
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )
    print(f"  [OK] Created collection '{COLLECTION}'")

    client.upsert(
        collection_name=COLLECTION,
        points=[PointStruct(id=1, vector=DUMMY_VECTOR, payload=DUMMY_PAYLOAD)],
    )
    print(f"  [OK] Upserted point id=1 with payload {DUMMY_PAYLOAD}")

    # Use query_points (modern Qdrant client API)
    response = client.query_points(
        collection_name=COLLECTION,
        query=DUMMY_VECTOR,
        limit=1,
        with_payload=True,
    )
    hits = response.points
    assert len(hits) == 1, f"Expected 1 result, got {len(hits)}"
    hit = hits[0]
    print(f"  [OK] Query returned 1 hit (id={hit.id}, score={hit.score:.4f})")

    for key, expected in DUMMY_PAYLOAD.items():
        assert hit.payload.get(key) == expected, f"Mismatch for '{key}'"
    print("  [OK] Metadata round-trip verified")

    client.delete_collection(COLLECTION)
    print(f"  [OK] Cleaned up collection '{COLLECTION}'")

    client.close()
    print("\n[PASS] Qdrant write + read round-trip succeeded (Embedded Mode).")
    sys.exit(0)

except Exception as e:
    print(f"\n[FAIL] Qdrant test failed: {e}")
    if client:
        client.close()
    sys.exit(1)
