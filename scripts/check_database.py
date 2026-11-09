"""
scripts/check_database.py — Relational Metadata Database Check

Uses SQLite locally (built into Python standard library, zero setup).
If Postgres credentials are configured and available, it can test Postgres.
"""

import sys
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "data" / "econz_metadata.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
TABLE_NAME = "phase0_test"

print("=" * 60)
print("Metadata Database Check (Embedded SQLite)")
print(f"  Database Path: {DB_PATH}")
print("=" * 60)

try:
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    print("\n  [OK] Connected to local SQLite database")

    cur.execute(f"DROP TABLE IF EXISTS {TABLE_NAME};")
    cur.execute(f"""
        CREATE TABLE {TABLE_NAME} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT NOT NULL,
            content TEXT NOT NULL,
            score REAL NOT NULL
        );
    """)
    print(f"  [OK] Created table '{TABLE_NAME}'")

    cur.execute(
        f"INSERT INTO {TABLE_NAME} (doc_id, content, score) VALUES (?, ?, ?);",
        ("doc-001", "Hello from Local RAG", 0.99),
    )
    conn.commit()
    inserted_id = cur.lastrowid
    print(f"  [OK] Inserted row id={inserted_id}")

    cur.execute(
        f"SELECT doc_id, content, score FROM {TABLE_NAME} WHERE id = ?;",
        (inserted_id,),
    )
    row = cur.fetchone()
    assert row is not None
    assert row[0] == "doc-001" and row[1] == "Hello from Local RAG" and abs(row[2] - 0.99) < 1e-6
    print(f"  [OK] Read back row: doc_id={row[0]!r}, content={row[1]!r}, score={row[2]}")

    cur.execute(f"DROP TABLE {TABLE_NAME};")
    conn.commit()
    print(f"  [OK] Cleaned up table '{TABLE_NAME}'")

    conn.close()
    print("\n[PASS] Database write + read round-trip succeeded (Embedded SQLite).")
    sys.exit(0)

except Exception as e:
    print(f"\n[FAIL] Database test failed: {e}")
    sys.exit(1)
