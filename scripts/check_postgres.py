"""
check_postgres.py — Phase 0
Proves the local Postgres instance works end-to-end:
  1. Connects using psycopg2 (no ORM)
  2. Creates a throwaway table
  3. Inserts one row
  4. Reads it back
  5. Confirms the values match
  6. Drops the table

Prerequisites:
    docker compose up -d postgres
    pip install psycopg2-binary

Exit codes:
    0 — PASS
    1 — FAIL
"""

import os
import sys

# ── Connection params (defaults match docker-compose.yml; override via the environment) ──
DB_HOST     = os.environ.get("POSTGRES_HOST", "localhost")
DB_PORT     = int(os.environ.get("POSTGRES_PORT", "5432"))
DB_NAME     = os.environ.get("POSTGRES_DB", "econz_dev")
DB_USER     = os.environ.get("POSTGRES_USER", "econz_user")
DB_PASSWORD = os.environ.get("POSTGRES_PASSWORD")
if not DB_PASSWORD:
    sys.exit("Set POSTGRES_PASSWORD (the same value docker-compose uses) before running this check.")
TABLE_NAME  = "phase0_throwaway"

DSN = (
    f"host={DB_HOST} "
    f"port={DB_PORT} "
    f"dbname={DB_NAME} "
    f"user={DB_USER} "
    f"password={DB_PASSWORD}"
)

DUMMY_ROW = {
    "doc_id":   "doc-001",
    "content":  "Hello from Phase 0",
    "score":    0.99,
}

print("=" * 60)
print("Phase 0 — Postgres Write + Read Round-Trip Check")
print(f"  Host : {DB_HOST}:{DB_PORT}")
print(f"  DB   : {DB_NAME}")
print(f"  User : {DB_USER}")
print("=" * 60)

# ── Import ─────────────────────────────────────────────────────────────────────
try:
    import psycopg2
except ImportError as e:
    print(f"[FAIL] psycopg2 import failed: {e}")
    sys.exit(1)

# ── 1. Connect ────────────────────────────────────────────────────────────────
conn = None
try:
    conn = psycopg2.connect(DSN)
    conn.autocommit = False
    print("\n  [OK] Connected to Postgres")
except Exception as e:
    print(f"\n[FAIL] Cannot connect to Postgres at {DB_HOST}:{DB_PORT}")
    print(f"       {type(e).__name__}: {e}")
    print("       Make sure 'docker compose up -d' has been run.")
    sys.exit(1)

cur = conn.cursor()

try:
    # ── 2. Create throwaway table ─────────────────────────────────────────────
    cur.execute(f"DROP TABLE IF EXISTS {TABLE_NAME};")
    cur.execute(f"""
        CREATE TABLE {TABLE_NAME} (
            id      SERIAL PRIMARY KEY,
            doc_id  TEXT    NOT NULL,
            content TEXT    NOT NULL,
            score   FLOAT   NOT NULL
        );
    """)
    print(f"  [OK] Created table '{TABLE_NAME}'")

    # ── 3. Insert one row ─────────────────────────────────────────────────────
    cur.execute(
        f"INSERT INTO {TABLE_NAME} (doc_id, content, score) VALUES (%s, %s, %s) RETURNING id;",
        (DUMMY_ROW["doc_id"], DUMMY_ROW["content"], DUMMY_ROW["score"]),
    )
    inserted_id = cur.fetchone()[0]
    conn.commit()
    print(f"  [OK] Inserted row  (id={inserted_id}, doc_id={DUMMY_ROW['doc_id']!r})")

    # ── 4. Read it back ───────────────────────────────────────────────────────
    cur.execute(
        f"SELECT doc_id, content, score FROM {TABLE_NAME} WHERE id = %s;",
        (inserted_id,),
    )
    row = cur.fetchone()
    assert row is not None, "No row returned after insert"
    doc_id, content, score = row
    print(f"  [OK] Read back row — doc_id={doc_id!r}, content={content!r}, score={score}")

    # ── 5. Validate values ────────────────────────────────────────────────────
    assert doc_id  == DUMMY_ROW["doc_id"],  f"doc_id mismatch: {doc_id!r}"
    assert content == DUMMY_ROW["content"], f"content mismatch: {content!r}"
    assert abs(score - DUMMY_ROW["score"]) < 1e-6, f"score mismatch: {score}"
    print("  [OK] All values match — round-trip verified")

    # ── 6. Drop throwaway table ───────────────────────────────────────────────
    cur.execute(f"DROP TABLE {TABLE_NAME};")
    conn.commit()
    print(f"  [OK] Dropped table '{TABLE_NAME}'")

    print("\n[PASS] Postgres write + read round-trip succeeded.")
    sys.exit(0)

except AssertionError as e:
    conn.rollback()
    print(f"[FAIL] Data mismatch: {e}")
    sys.exit(1)

except Exception as e:
    conn.rollback()
    print(f"[FAIL] Unexpected error: {type(e).__name__}: {e}")
    sys.exit(1)

finally:
    if cur:
        cur.close()
    if conn:
        conn.close()
