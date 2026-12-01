"""
src/health/store.py

The system health tables, created on first use (PostgreSQL or SQLite).

  health_issues       one row per distinct problem, however often it happens
  health_issue_users  who it happened to (a hash, never the address), so severity can rise with the number of people
  health_questions    every question asked, with how it went; the weak ones are listed for an admin
  health_checks       the latest result of each self-check
  health_meta         small facts: last run, AI analyses used today, daily summary sent
"""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from src.storage.request_store import _is_sqlite, _ph, _rows, _text
from src.utils.db import get_db_connection

SEVERITIES = ("low", "medium", "high", "critical")
SERIOUS = ("high", "critical")
KEEP_QUESTIONS_DAYS = 90
_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()


def user_hash(user: str) -> str:
    return hashlib.sha256((user or "").lower().encode("utf-8")).hexdigest()[:16] if user else ""


def _ensure_tables(conn: Any) -> None:
    from src.storage.chat_store import _db_key
    key = _db_key()
    if key in _INITIALISED:
        return
    with _INIT_LOCK:
        if _is_sqlite(conn):
            pk, ts, nullable_ts = "INTEGER PRIMARY KEY AUTOINCREMENT", "TEXT NOT NULL DEFAULT (datetime('now'))", "TEXT"
        else:
            pk, ts, nullable_ts = "BIGSERIAL PRIMARY KEY", "TIMESTAMPTZ NOT NULL DEFAULT NOW()", "TIMESTAMPTZ"
        cur = conn.cursor()
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS health_issues (
                id           {pk},
                fingerprint  TEXT NOT NULL UNIQUE,
                source       TEXT NOT NULL,
                kind         TEXT NOT NULL,
                title        TEXT NOT NULL,
                detail       TEXT NOT NULL DEFAULT '',
                clicks       TEXT NOT NULL DEFAULT '[]',
                severity     TEXT NOT NULL DEFAULT 'medium',
                status       TEXT NOT NULL DEFAULT 'open',
                hits         INTEGER NOT NULL DEFAULT 1,
                users        INTEGER NOT NULL DEFAULT 0,
                reopened     INTEGER NOT NULL DEFAULT 0,
                notified     INTEGER NOT NULL DEFAULT 0,
                ai_text      TEXT NOT NULL DEFAULT '',
                ai_fix       TEXT NOT NULL DEFAULT '',
                resolved_by  TEXT NOT NULL DEFAULT '',
                first_seen   {ts},
                last_seen    {ts},
                resolved_at  {nullable_ts}
            )""")
        cur.execute("CREATE TABLE IF NOT EXISTS health_issue_users (fingerprint TEXT NOT NULL, user_hash TEXT NOT NULL, PRIMARY KEY (fingerprint, user_hash))")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS health_questions (
                id           {pk},
                user_email   TEXT NOT NULL DEFAULT '',
                session_id   TEXT NOT NULL DEFAULT '',
                question     TEXT NOT NULL,
                outcome      TEXT NOT NULL,
                weak         INTEGER NOT NULL DEFAULT 0,
                latency_ms   INTEGER NOT NULL DEFAULT 0,
                reviewed     INTEGER NOT NULL DEFAULT 0,
                created_at   {ts}
            )""")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS health_checks (
                name        TEXT PRIMARY KEY,
                label       TEXT NOT NULL,
                status      TEXT NOT NULL,
                detail      TEXT NOT NULL DEFAULT '',
                checked_at  {ts}
            )""")
        cur.execute("CREATE TABLE IF NOT EXISTS health_meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.commit()
        _INITIALISED.add(key)


def _run(work):
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        result = work(conn, conn.cursor(), _ph(conn))
        conn.commit()
        return result
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _now(conn: Any) -> str:
    return "datetime('now')" if _is_sqlite(conn) else "NOW()"


def _since(conn: Any, hours: int) -> str:
    return f"datetime('now', '-{int(hours)} hours')" if _is_sqlite(conn) else f"NOW() - INTERVAL '{int(hours)} hours'"


def escalate(base: str, hits: int, users: int) -> str:
    """Severity rises as more people or hits are affected."""
    steps = 2 if hits >= 50 or users >= 8 else 1 if hits >= 10 or users >= 3 else 0
    return SEVERITIES[min(SEVERITIES.index(base) + steps, len(SEVERITIES) - 1)]


def _issue(row: Dict[str, Any]) -> Dict[str, Any]:
    try:
        clicks = json.loads(row["clicks"] or "[]")
    except ValueError:
        clicks = []
    return {"id": int(row["id"]), "source": row["source"], "kind": row["kind"], "title": row["title"], "detail": row["detail"], "clicks": clicks,
            "severity": row["severity"], "status": row["status"], "hits": int(row["hits"]), "users": int(row["users"]),
            "reopened": int(row["reopened"]), "ai_text": row["ai_text"], "ai_fix": row["ai_fix"], "resolved_by": row["resolved_by"],
            "first_seen": _text(row["first_seen"]), "last_seen": _text(row["last_seen"]), "resolved_at": _text(row["resolved_at"])}


def upsert_issue(fingerprint: str, source: str, kind: str, title: str, detail: str, clicks: List[str], base: str, user: str) -> Dict[str, Any]:
    """Count one occurrence. Returns {issue, tell}: tell is 'new', 'returned', 'worse' or '' (nothing new to tell the admins)."""
    def work(conn, cur, p):
        now = _now(conn)
        cur.execute(f"SELECT * FROM health_issues WHERE fingerprint = {p}", (fingerprint,))
        rows = _rows(cur)
        who = user_hash(user)
        if who:
            cur.execute(f"INSERT INTO health_issue_users (fingerprint, user_hash) VALUES ({p},{p}) ON CONFLICT DO NOTHING", (fingerprint, who))
        cur.execute(f"SELECT COUNT(*) AS n FROM health_issue_users WHERE fingerprint = {p}", (fingerprint,))
        users = int(_rows(cur)[0]["n"])
        tell = ""
        if not rows:
            severity = escalate(base, 1, users)
            tell = "new" if severity in SERIOUS else ""
            cur.execute(f"INSERT INTO health_issues (fingerprint, source, kind, title, detail, clicks, severity, users, notified) "
                        f"VALUES ({p},{p},{p},{p},{p},{p},{p},{p},{p})",
                        (fingerprint, source, kind, title, detail, json.dumps(clicks), severity, users, 1 if tell else 0))
        else:
            old = rows[0]
            hits = int(old["hits"]) + 1
            severity = escalate(base, hits, users)
            if SEVERITIES.index(old["severity"]) > SEVERITIES.index(severity):
                severity = old["severity"]
            returned = old["status"] == "resolved"
            notified = 0 if returned else int(old["notified"])
            if severity in SERIOUS and not notified:
                tell, notified = ("returned" if returned else "worse"), 1
            cur.execute(f"UPDATE health_issues SET hits = {p}, users = {p}, severity = {p}, status = 'open', detail = {p}, clicks = {p}, "
                        f"reopened = reopened + {p}, notified = {p}, last_seen = {now}, resolved_at = NULL, resolved_by = '' WHERE fingerprint = {p}",
                        (hits, users, severity, detail, json.dumps(clicks), 1 if returned else 0, notified, fingerprint))
        cur.execute(f"SELECT * FROM health_issues WHERE fingerprint = {p}", (fingerprint,))
        return {"issue": _issue(_rows(cur)[0]), "tell": tell}
    return _run(work)


def list_issues(limit: int = 200) -> List[Dict[str, Any]]:
    def work(conn, cur, p):
        cur.execute(f"SELECT * FROM health_issues ORDER BY CASE status WHEN 'open' THEN 0 ELSE 1 END, "
                    f"CASE severity WHEN 'critical' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END, last_seen DESC LIMIT {int(limit)}")
        return [_issue(r) for r in _rows(cur)]
    return _run(work)


def get_issue(issue_id: int) -> Optional[Dict[str, Any]]:
    def work(conn, cur, p):
        cur.execute(f"SELECT * FROM health_issues WHERE id = {p}", (int(issue_id),))
        rows = _rows(cur)
        return _issue(rows[0]) if rows else None
    return _run(work)


def set_issue_status(issue_id: int, status: str, by: str) -> bool:
    def work(conn, cur, p):
        if status == "resolved":
            cur.execute(f"UPDATE health_issues SET status = 'resolved', resolved_at = {_now(conn)}, resolved_by = {p}, notified = 0 WHERE id = {p}", (by, int(issue_id)))
        else:
            cur.execute(f"UPDATE health_issues SET status = 'open', resolved_at = NULL, resolved_by = '' WHERE id = {p}", (int(issue_id),))
        return bool(cur.rowcount)
    return _run(work)


def resolve_by_fingerprint(fingerprint: str, by: str) -> None:
    def work(conn, cur, p):
        cur.execute(f"UPDATE health_issues SET status = 'resolved', resolved_at = {_now(conn)}, resolved_by = {p}, notified = 0 "
                    f"WHERE fingerprint = {p} AND status = 'open'", (by, fingerprint))
    _run(work)


def save_analysis(issue_id: int, text: str, fix: str) -> None:
    def work(conn, cur, p):
        cur.execute(f"UPDATE health_issues SET ai_text = {p}, ai_fix = {p} WHERE id = {p}", (text, fix, int(issue_id)))
    _run(work)


def issues_without_analysis(limit: int = 10) -> List[Dict[str, Any]]:
    def work(conn, cur, p):
        cur.execute(f"SELECT * FROM health_issues WHERE status = 'open' AND ai_text = '' AND severity IN ('high', 'critical') "
                    f"ORDER BY CASE severity WHEN 'critical' THEN 0 ELSE 1 END, last_seen DESC LIMIT {int(limit)}")
        return [_issue(r) for r in _rows(cur)]
    return _run(work)


# ── Questions ──

def add_question(user_email: str, session_id: str, question: str, outcome: str, weak: bool, latency_ms: int) -> None:
    def work(conn, cur, p):
        cur.execute(f"INSERT INTO health_questions (user_email, session_id, question, outcome, weak, latency_ms) VALUES ({p},{p},{p},{p},{p},{p})",
                    ((user_email or "").lower(), session_id or "", question, outcome, 1 if weak else 0, int(latency_ms)))
        cur.execute(f"DELETE FROM health_questions WHERE created_at < {_since(conn, 24 * KEEP_QUESTIONS_DAYS)}")
    _run(work)


def flag_disliked(user_email: str, session_id: str, question: str) -> None:
    """A thumbs down: mark the stored question weak, or add it when it is not there."""
    def work(conn, cur, p):
        cur.execute(f"SELECT id FROM health_questions WHERE user_email = {p} AND session_id = {p} AND question = {p} ORDER BY id DESC LIMIT 1",
                    ((user_email or "").lower(), session_id or "", question))
        rows = _rows(cur)
        if rows:
            cur.execute(f"UPDATE health_questions SET outcome = 'disliked', weak = 1, reviewed = 0 WHERE id = {p}", (rows[0]["id"],))
        else:
            cur.execute(f"INSERT INTO health_questions (user_email, session_id, question, outcome, weak) VALUES ({p},{p},{p},'disliked',1)",
                        ((user_email or "").lower(), session_id or "", question))
    _run(work)


def weak_questions(limit: int = 100) -> List[Dict[str, Any]]:
    def work(conn, cur, p):
        cur.execute(f"SELECT id, user_email, question, outcome, latency_ms, created_at FROM health_questions WHERE weak = 1 AND reviewed = 0 "
                    f"ORDER BY id DESC LIMIT {int(limit)}")
        return [{"id": int(r["id"]), "user_email": r["user_email"], "question": r["question"], "outcome": r["outcome"],
                 "latency_ms": int(r["latency_ms"]), "created_at": _text(r["created_at"])} for r in _rows(cur)]
    return _run(work)


def review_question(question_id: int) -> bool:
    def work(conn, cur, p):
        cur.execute(f"UPDATE health_questions SET reviewed = 1 WHERE id = {p}", (int(question_id),))
        return bool(cur.rowcount)
    return _run(work)


def question_counts(hours: int = 24) -> Dict[str, int]:
    def work(conn, cur, p):
        cur.execute(f"SELECT COUNT(*) AS n, COALESCE(SUM(weak), 0) AS w FROM health_questions WHERE created_at >= {_since(conn, hours)}")
        row = _rows(cur)[0]
        return {"questions": int(row["n"]), "weak": int(row["w"])}
    return _run(work)


# ── Checks and meta ──

def save_check(name: str, label: str, ok: bool, detail: str) -> None:
    def work(conn, cur, p):
        cur.execute(f"INSERT INTO health_checks (name, label, status, detail, checked_at) VALUES ({p},{p},{p},{p},{_now(conn)}) "
                    f"ON CONFLICT (name) DO UPDATE SET label = EXCLUDED.label, status = EXCLUDED.status, detail = EXCLUDED.detail, checked_at = EXCLUDED.checked_at",
                    (name, label, "ok" if ok else "failing", detail))
    _run(work)


def list_checks() -> List[Dict[str, Any]]:
    def work(conn, cur, p):
        cur.execute("SELECT name, label, status, detail, checked_at FROM health_checks")
        return [{"name": r["name"], "label": r["label"], "status": r["status"], "detail": r["detail"], "checked_at": _text(r["checked_at"])} for r in _rows(cur)]
    return _run(work)


def get_meta(name: str) -> str:
    def work(conn, cur, p):
        cur.execute(f"SELECT value FROM health_meta WHERE name = {p}", (name,))
        rows = _rows(cur)
        return str(rows[0]["value"]) if rows else ""
    return _run(work)


def set_meta(name: str, value: str) -> None:
    def work(conn, cur, p):
        cur.execute(f"INSERT INTO health_meta (name, value) VALUES ({p},{p}) ON CONFLICT (name) DO UPDATE SET value = EXCLUDED.value", (name, value))
    _run(work)


def today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def parse_time(value: str) -> Optional[datetime]:
    try:
        stamp = datetime.fromisoformat((value or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def minutes_ago(minutes: int) -> datetime:
    return datetime.now(timezone.utc) - timedelta(minutes=minutes)
