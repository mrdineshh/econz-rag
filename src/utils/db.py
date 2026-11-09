"""
src/utils/db.py

Database connection factory.

Mode is controlled by the DATABASE_URL environment variable:
  - Not set / empty        → raises RuntimeError (Cloud SQL is required)
  - postgresql+...         → Cloud SQL Postgres via cloud-sql-python-connector + pg8000
  - sqlite:///...          → SQLite (for automated tests only)

Usage:
    conn = get_db_connection()
    rows = conn.execute("SELECT * FROM conversations")
    conn.close()

Row access is dict-style in all modes:
    row["session_id"]   # works for both pg8000 and sqlite3.Row
"""

import os
import sqlite3
import threading
import time
from pathlib import Path

# Load environment if present
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ── Connection helpers ────────────────────────────────────────────────────────

def _get_postgres_connection():
    """
    Returns a pg8000 connection via the Cloud SQL Python Connector.

    Expects DATABASE_URL in one of these forms:
      postgresql://user:pass@/dbname?host=/cloudsql/PROJECT:REGION:INSTANCE
      postgresql+pg8000://...   (connector injects credentials automatically)

    Or uses individual env vars:
      CLOUD_SQL_CONNECTION_NAME  e.g. my-project:asia-south1:econz-rag-db
      DB_USER, DB_PASS, DB_NAME
    """
    try:
        from google.cloud.sql.connector import Connector
        import pg8000.native
    except ImportError as e:
        raise RuntimeError(
            "Cloud SQL connector not installed. Run: "
            "pip install cloud-sql-python-connector[pg8000] pg8000"
        ) from e

    connection_name = (os.environ.get("CLOUD_SQL_CONNECTION_NAME") or "").strip()
    db_user = (os.environ.get("DB_USER") or "").strip()
    db_pass = (os.environ.get("DB_PASS") or "").strip()
    db_name = (os.environ.get("DB_NAME", "econz_rag") or "").strip()

    if not connection_name:
        raise RuntimeError(
            "CLOUD_SQL_CONNECTION_NAME env var is required. "
            "Format: PROJECT_ID:REGION:INSTANCE_NAME"
        )
    if not db_user or not db_pass:
        raise RuntimeError(
            "DB_USER and DB_PASS env vars are required for Cloud SQL connection."
        )

    try:
        # Reuse an idle connection when there is one: opening a Cloud SQL connection (TLS + auth)
        # takes 100-300 ms and one request used to open 4-6 of them.
        reused = _pool_checkout()
        if reused is not None:
            return _PooledConnection(reused[0], reused[1])

        conn = _get_connector(Connector).connect(
            connection_name,
            "pg8000",
            user=db_user,
            password=db_pass,
            db=db_name,
        )

        # Wrap so that cursor() returns dict-like rows matching sqlite3.Row API
        conn._is_postgres = True
        return _PooledConnection(conn, time.monotonic())
    except Exception as e:
        # A silent switch to a local SQLite file would split the data store (and lose chat
        # history on an ephemeral disk), so it must be an explicit opt-in.
        if os.environ.get("ALLOW_SQLITE_FALLBACK", "").lower() in ("1", "true", "yes"):
            print(f"[db] Cloud SQL connection failed ({e}), falling back to SQLite store.")
            return _get_sqlite_connection()
        raise RuntimeError(f"Cloud SQL connection failed: {e}") from e


# ── Small connection pool (Postgres only) ─────────────────────────────────────
# Idle connections are kept for reuse. A connection is retired after MAX_AGE (Cloud SQL / NAT drop
# long-idle sockets) and is pinged before reuse if it has been idle for a while, so a dead one is
# replaced instead of failing a user's request. SQLite connections are cheap and not pooled.
POOL_MAX_IDLE = int(os.environ.get("DB_POOL_MAX_IDLE", "5"))
POOL_MAX_AGE_S = float(os.environ.get("DB_POOL_MAX_AGE_S", "240"))
POOL_PING_AFTER_S = float(os.environ.get("DB_POOL_PING_AFTER_S", "20"))

_pool: list = []          # [(raw_connection, created_monotonic, last_used_monotonic)]
_pool_lock = threading.Lock()


def _discard(raw) -> None:
    try:
        raw.close()
    except Exception:
        pass


def _pool_checkout():
    """Return (raw_connection, created_at) of a healthy idle connection, or None."""
    while True:
        with _pool_lock:
            if not _pool:
                return None
            raw, created, last_used = _pool.pop()
        now = time.monotonic()
        if now - created > POOL_MAX_AGE_S:
            _discard(raw)
            continue
        if now - last_used > POOL_PING_AFTER_S:
            try:
                cur = raw.cursor()
                cur.execute("SELECT 1")
                cur.fetchall()
                cur.close()
                raw.rollback()
            except Exception:
                _discard(raw)
                continue
        return raw, created


def _pool_checkin(raw, created) -> None:
    with _pool_lock:
        if len(_pool) < POOL_MAX_IDLE:
            _pool.append((raw, created, time.monotonic()))
            return
    _discard(raw)


def pool_clear() -> None:
    """Close every idle pooled connection (used on shutdown and by tests)."""
    with _pool_lock:
        idle, _pool[:] = list(_pool), []
    for raw, _, _ in idle:
        _discard(raw)


_connector = None
_connector_lock = threading.Lock()


def _get_connector(connector_cls):
    """One process-wide Cloud SQL Connector (it owns background threads; don't create one per call)."""
    global _connector
    with _connector_lock:
        if _connector is None:
            _connector = connector_cls()
        return _connector


def close_connector() -> None:
    """Close the pooled connections and the shared connector (call on application shutdown)."""
    global _connector
    pool_clear()
    with _connector_lock:
        if _connector is not None:
            try:
                _connector.close()
            finally:
                _connector = None


def _get_sqlite_connection():
    """
    Returns a SQLite connection (for local / fallback / automated tests).
    """
    db_url = os.environ.get("DATABASE_URL", "")
    if db_url.startswith("sqlite:///"):
        db_path = db_url.replace("sqlite:///", "", 1)
    else:
        db_path = str(PROJECT_ROOT / "data" / "econz_metadata.db")

    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def get_db_connection():
    """
    Returns a database connection based on DATABASE_URL or Cloud SQL env vars.

    All connections return dict-accessible rows: row["column_name"]
    """
    db_url = os.environ.get("DATABASE_URL", "")
    conn_name = os.environ.get("CLOUD_SQL_CONNECTION_NAME")

    if not db_url and not conn_name:
        raise RuntimeError(
            "DATABASE_URL or CLOUD_SQL_CONNECTION_NAME environment variable is not set. "
            "Set it to your Cloud SQL connection string:\n"
            "  postgresql://user:pass@/dbname?host=/cloudsql/PROJECT:REGION:INSTANCE\n"
            "Or set CLOUD_SQL_CONNECTION_NAME + DB_USER + DB_PASS + DB_NAME."
        )

    if db_url and db_url.lower().startswith("sqlite"):
        return _get_sqlite_connection()

    # Postgres / Cloud SQL path
    return _get_postgres_connection()


# ── Dict-row wrapper for pg8000 ───────────────────────────────────────────────

class _DictRow(dict):
    """
    A dict subclass that also supports index access (row[0]) for backward compat.
    pg8000 returns tuples; we zip with column names to make it dict-like.
    """
    def __init__(self, columns: list[str], values: tuple):
        super().__init__(zip(columns, values))
        self._values = values

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._values[key]
        return super().__getitem__(key)

    def get(self, key, default=None):
        return super().get(key, default)


class _DictCursor:
    """Wraps a pg8000 cursor to return _DictRow objects."""

    def __init__(self, cursor):
        self._cur = cursor

    @property
    def lastrowid(self):
        # pg8000 does not have lastrowid — use RETURNING id in queries
        return None

    @property
    def rowcount(self):
        return self._cur.rowcount

    @property
    def description(self):
        return self._cur.description

    def _wrap(self, row):
        if row is None:
            return None
        cols = [d[0] for d in (self._cur.description or [])]
        return _DictRow(cols, row)

    def execute(self, sql, params=None):
        if params is not None:
            self._cur.execute(sql, params)
        else:
            self._cur.execute(sql)
        return self

    def fetchone(self):
        return self._wrap(self._cur.fetchone())

    def fetchall(self):
        cols = [d[0] for d in (self._cur.description or [])]
        return [_DictRow(cols, row) for row in (self._cur.fetchall() or [])]

    def __iter__(self):
        cols = [d[0] for d in (self._cur.description or [])]
        for row in self._cur:
            yield _DictRow(cols, row)

    def close(self):
        self._cur.close()


class _DictConnectionWrapper:
    """
    Wraps a pg8000 connection to expose the sqlite3-compatible API
    that the rest of the codebase expects:
      - conn.execute(sql, params)  → single-shot query
      - conn.cursor()              → _DictCursor
      - conn.commit() / rollback()
      - with conn: ... (auto-commit / rollback context manager)
      - conn.close()
    """

    def __init__(self, conn):
        self._conn = conn

    def cursor(self):
        return _DictCursor(self._conn.cursor())

    def execute(self, sql, params=None):
        cur = _DictCursor(self._conn.cursor())
        cur.execute(sql, params)
        return cur

    def commit(self):
        self._conn.commit()

    def rollback(self):
        self._conn.rollback()

    def close(self):
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            self._conn.commit()
        else:
            self._conn.rollback()
        return False  # don't suppress exceptions


class _PooledConnection(_DictConnectionWrapper):
    """
    A Postgres connection that goes back to the pool on close() instead of being closed.
    Anything left uncommitted is rolled back first so the next borrower starts clean.
    """

    def __init__(self, conn, created_at: float):
        super().__init__(conn)
        self._created_at = created_at
        self._released = False

    def close(self):
        if self._released:          # callers sometimes close twice; the second must be a no-op
            return
        self._released = True
        try:
            self._conn.rollback()
        except Exception:
            _discard(self._conn)    # the connection is unusable: never return it to the pool
            return
        _pool_checkin(self._conn, self._created_at)
