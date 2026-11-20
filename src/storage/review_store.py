"""
src/storage/review_store.py

Answers that users rated (helpful or not), with the answer itself, so the administrator can say whether the answer
was right. Two judgements about one answer:

  user_rating   the user's own: "up" (helpful) or "down" (not helpful), with an optional reason
  status        the administrator's: "pending" (not reviewed yet), "correct" or "wrong", with a note

One table, created on first use (PostgreSQL or SQLite), like the other stores. A user changing their rating updates
the same row and never undoes the administrator's verdict. Recording never blocks or breaks the user's rating.
"""
from __future__ import annotations

import json
import re
import threading
from typing import Any, Dict, List

from src.utils.db import get_db_connection

_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()

STATUSES = ("pending", "correct", "wrong")
RATINGS = ("up", "down")
MAX_ANSWER_CHARS = 12000
MAX_QUERY_CHARS = 1000
MAX_REASON_CHARS = 500
MAX_NOTE_CHARS = 1000
MAX_SOURCES = 20


class ReviewError(ValueError):
    """The change cannot be made; the message is safe to show."""


def _is_sqlite(conn: Any) -> bool:
    return type(conn).__module__.startswith("sqlite3")


def _ph(conn: Any) -> str:
    return "?" if _is_sqlite(conn) else "%s"


def _ensure_tables(conn: Any) -> None:
    from src.storage.chat_store import _db_key
    key = _db_key()
    if key in _INITIALISED:
        return
    with _INIT_LOCK:
        cur = conn.cursor()
        if _is_sqlite(conn):
            pk, ts, nullable_ts = "INTEGER PRIMARY KEY AUTOINCREMENT", "TEXT NOT NULL DEFAULT (datetime('now'))", "TEXT"
        else:
            pk, ts, nullable_ts = "BIGSERIAL PRIMARY KEY", "TIMESTAMPTZ NOT NULL DEFAULT NOW()", "TIMESTAMPTZ"
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS answer_reviews (
                id           {pk},
                user_id      TEXT NOT NULL,
                user_email   TEXT NOT NULL DEFAULT '',
                session_id   TEXT NOT NULL,
                turn_index   INTEGER NOT NULL,
                query        TEXT NOT NULL DEFAULT '',
                answer       TEXT NOT NULL DEFAULT '',
                badge        TEXT NOT NULL DEFAULT '',
                sources      TEXT NOT NULL DEFAULT '[]',
                user_rating  TEXT NOT NULL,
                user_reason  TEXT NOT NULL DEFAULT '',
                status       TEXT NOT NULL DEFAULT 'pending',
                admin_note   TEXT NOT NULL DEFAULT '',
                reviewed_by  TEXT NOT NULL DEFAULT '',
                created_at   {ts},
                updated_at   {ts},
                reviewed_at  {nullable_ts},
                UNIQUE (user_id, session_id, turn_index)
            )""")
        conn.commit()
        _add_missing_columns(conn, cur)
        _INITIALISED.add(key)


# The follow-up workflow (a reviewed answer becomes an engineering improvement that is verified before it is closed).
# Added to an existing table in place, so nothing already stored is touched.
_WORKFLOW_COLUMNS = (
    ("evidence_refs", "TEXT NOT NULL DEFAULT '[]'"),      # the evidence (chunk / document references) the answer was built from
    ("app_revision", "TEXT NOT NULL DEFAULT ''"),         # which deployed revision produced the answer
    ("category", "TEXT NOT NULL DEFAULT ''"),             # what kind of fault it was (see CATEGORIES)
    ("assignee", "TEXT NOT NULL DEFAULT ''"),
    ("resolution", "TEXT NOT NULL DEFAULT ''"),           # what was done about it
    ("workflow", "TEXT NOT NULL DEFAULT 'open'"),         # open -> triaged -> test_added -> closed
    ("verified_case", "TEXT NOT NULL DEFAULT ''"),        # the evaluation case that now covers it
    ("verified_by", "TEXT NOT NULL DEFAULT ''"),
    ("verified_report", "TEXT NOT NULL DEFAULT ''"),      # the gate report that showed the case passing
    ("expectation_check", "TEXT NOT NULL DEFAULT ''"),    # the user's written expectation checked against the library: supported | unsupported | unchecked
    ("expectation_basis", "TEXT NOT NULL DEFAULT ''"),    # why, in one sentence
)


def _existing_columns(conn: Any, cur: Any) -> set:
    if _is_sqlite(conn):
        cur.execute("PRAGMA table_info(answer_reviews)")
        return {(r["name"] if hasattr(r, "keys") else r[1]) for r in cur.fetchall()}
    cur.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'answer_reviews'")
    return {(r["column_name"] if hasattr(r, "keys") else r[0]) for r in cur.fetchall()}


def _add_missing_columns(conn: Any, cur: Any) -> None:
    have = _existing_columns(conn, cur)
    for name, definition in _WORKFLOW_COLUMNS:
        if name not in have:
            cur.execute(f"ALTER TABLE answer_reviews ADD COLUMN {name} {definition}")
    for name, definition in (("triaged_at", "TEXT" if _is_sqlite(conn) else "TIMESTAMPTZ"),
                             ("closed_at", "TEXT" if _is_sqlite(conn) else "TIMESTAMPTZ")):
        if name not in have:
            cur.execute(f"ALTER TABLE answer_reviews ADD COLUMN {name} {definition}")
    conn.commit()


def record_rating(
    user_id: str, user_email: str, session_id: str, turn_index: int, query: str, answer: str, badge: str,
    sources: List[str], rating: str, reason: str = "", evidence_refs: Any = None, app_revision: str = "",
) -> None:
    """
    Keep a copy of the answer a user rated, for the administrator to review. Never raises: a problem here must not
    stop the user's rating from being saved.
    """
    if rating not in RATINGS:
        return
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p = _ph(conn)
            cur = conn.cursor()
            now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
            cur.execute(
                f"SELECT id FROM answer_reviews WHERE user_id = {p} AND session_id = {p} AND turn_index = {p}",
                (user_id, session_id, int(turn_index)))
            if cur.fetchall():
                # the user changed their mind or added a reason: the administrator's verdict is left alone
                cur.execute(
                    f"UPDATE answer_reviews SET user_rating = {p}, user_reason = {p}, updated_at = {now}, "
                    f"expectation_check = CASE WHEN user_reason = {p} THEN expectation_check ELSE '' END "
                    f"WHERE user_id = {p} AND session_id = {p} AND turn_index = {p}",
                    (rating, (reason or "")[:MAX_REASON_CHARS], (reason or "")[:MAX_REASON_CHARS],
                     user_id, session_id, int(turn_index)))
            else:
                cur.execute(
                    f"INSERT INTO answer_reviews (user_id, user_email, session_id, turn_index, query, answer, badge, "
                    f"sources, user_rating, user_reason, evidence_refs, app_revision) "
                    f"VALUES ({p},{p},{p},{p},{p},{p},{p},{p},{p},{p},{p},{p})",
                    (user_id, user_email or "", session_id, int(turn_index), (query or "")[:MAX_QUERY_CHARS],
                     (answer or "")[:MAX_ANSWER_CHARS], (badge or "")[:100],
                     json.dumps([str(s)[:200] for s in (sources or [])][:MAX_SOURCES]),
                     rating, (reason or "")[:MAX_REASON_CHARS],
                     json.dumps(_clean_refs(evidence_refs))[:20000], (app_revision or "")[:100]))
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        print(f"[review_store] rating not kept for review ({type(exc).__name__}: {exc})")


def save_expectation_check(user_id: str, session_id: str, turn_index: int, reason: str, verdict: str, basis: str) -> bool:
    """
    Keep the result of checking what a user expected against the library. Only applied while the answer still has that
    same written reason (an edited note is checked again). Never raises.
    """
    if verdict not in ("supported", "unsupported", "unchecked"):
        return False
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p = _ph(conn)
            cur = conn.cursor()
            cur.execute(
                f"UPDATE answer_reviews SET expectation_check = {p}, expectation_basis = {p} "
                f"WHERE user_id = {p} AND session_id = {p} AND turn_index = {p} AND user_reason = {p}",
                (verdict, (basis or "")[:300], user_id, session_id, int(turn_index), (reason or "")[:MAX_REASON_CHARS]))
            changed = cur.rowcount
            conn.commit()
            return bool(changed)
        finally:
            conn.close()
    except Exception as exc:
        print(f"[review_store] expectation check not kept ({type(exc).__name__}: {exc})")
        return False


def _clean_refs(refs: Any) -> List[Dict[str, Any]]:
    """Evidence references as short plain dicts ({chunk_id, document_id, section}); never chunk text."""
    out = []
    for r in (refs or [])[:60]:
        if isinstance(r, dict):
            out.append({k: str(r.get(k, ""))[:200] for k in ("chunk_id", "document_id", "section") if r.get(k) not in (None, "")})
        elif isinstance(r, str):
            out.append({"chunk_id": r[:200]})
    return [o for o in out if o]


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _rows(cur: Any) -> List[Dict[str, Any]]:
    return [dict(r) if hasattr(r, "keys") else r for r in cur.fetchall()]


def list_reviews(status: str = "pending", rating: str = "any", limit: int = 100) -> Dict[str, Any]:
    """
    Rated answers, "not helpful" first and then newest first, with how many are pending / correct / wrong.
    `status`: pending | correct | wrong | all.  `rating`: up | down | any.
    """
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        limit = max(1, min(int(limit), 500))
        where, args = [], []
        if status in STATUSES:
            where.append(f"status = {p}")
            args.append(status)
        if rating in RATINGS:
            where.append(f"user_rating = {p}")
            args.append(rating)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        cur.execute(
            "SELECT id, user_id, user_email, session_id, turn_index, query, answer, badge, sources, user_rating, "
            "user_reason, status, admin_note, reviewed_by, created_at, updated_at, reviewed_at, evidence_refs, "
            "app_revision, category, assignee, resolution, workflow, verified_case, verified_by, verified_report "
            f"FROM answer_reviews {clause} "
            f"ORDER BY CASE WHEN user_rating = 'down' THEN 0 ELSE 1 END, updated_at DESC, id DESC LIMIT {limit}",
            tuple(args))
        rows = _rows(cur)

        cur.execute("SELECT status, COUNT(*) AS n FROM answer_reviews GROUP BY status")
        counts = {s: 0 for s in STATUSES}
        for r in _rows(cur):
            counts[r["status"]] = int(r["n"])

        out = []
        for r in rows:
            try:
                sources = json.loads(r["sources"] or "[]")
            except ValueError:
                sources = []
            try:
                refs = json.loads(r["evidence_refs"] or "[]")
            except ValueError:
                refs = []
            out.append({
                "id": int(r["id"]), "user_email": r["user_email"], "query": r["query"], "answer": r["answer"],
                "badge": r["badge"], "sources": sources, "user_rating": r["user_rating"],
                "user_reason": r["user_reason"], "status": r["status"], "admin_note": r["admin_note"],
                "reviewed_by": r["reviewed_by"], "created_at": _text(r["created_at"]),
                "updated_at": _text(r["updated_at"]), "reviewed_at": _text(r["reviewed_at"]),
                "evidence_refs": refs, "app_revision": r["app_revision"], "category": r["category"],
                "assignee": r["assignee"], "resolution": r["resolution"], "workflow": r["workflow"],
                "verified_case": r["verified_case"], "verified_by": r["verified_by"], "verified_report": r["verified_report"],
            })
        return {"reviews": out, "counts": counts}
    finally:
        conn.close()


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "about", "give", "show", "tell", "please", "more",
    "what", "which", "how", "can", "could", "would", "should", "have", "has", "are", "was", "were", "any", "some",
    "your", "their", "them", "they", "you", "use", "case", "cases", "need", "needs", "want", "wants", "like",
}


def _words(text: str) -> set:
    """The words of a question that say what it is about."""
    return {w for w in re.findall(r"[a-z][a-z0-9&/+-]{3,}", (text or "").lower()) if w not in _STOPWORDS}


def lessons_for(query: str, limit: int = 3, min_shared: int = 2, min_score: float = 0.5) -> List[Dict[str, Any]]:
    """
    Reviewed answers to questions like `query`, to guide the next answer.

      "wrong"   only when the administrator wrote what it should have said (without that there is nothing to learn)
      "correct" an answer the administrator confirmed

    A question matches when it shares at least `min_shared` words and at least `min_score` of the shorter question's
    words. Best match first, then newest; one lesson per distinct question, and a correction beats a confirmation.
    Returns [] when nothing matches or the table cannot be read: guidance is a bonus, never a requirement.
    """
    wanted = _words(query)
    if len(wanted) < 2:
        return []
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute(
                "SELECT id, query, answer, status, admin_note FROM answer_reviews "
                "WHERE status IN ('correct', 'wrong') ORDER BY reviewed_at DESC, id DESC LIMIT 500")
            rows = _rows(cur)
            # What a user said they expected, once the library was shown to support it, and no administrator has judged
            # that answer. These come after the administrator's own reviews, so a reviewer always wins.
            cur.execute(
                "SELECT id, query, answer, 'wrong' AS status, user_reason AS admin_note FROM answer_reviews "
                "WHERE status = 'pending' AND user_rating = 'down' AND expectation_check = 'supported' "
                "AND user_reason <> '' ORDER BY updated_at DESC, id DESC LIMIT 200")
            rows = rows + _rows(cur)
        finally:
            conn.close()
    except Exception as exc:
        print(f"[review_store] lessons unavailable ({type(exc).__name__}: {exc})")
        return []

    best: Dict[str, Dict[str, Any]] = {}
    for rank, r in enumerate(rows):                                   # rows are newest first
        note = (r["admin_note"] or "").strip()
        if r["status"] == "wrong" and not note:
            continue
        theirs = _words(r["query"])
        shared = wanted & theirs
        if len(shared) < min_shared:
            continue
        score = len(shared) / max(1, min(len(wanted), len(theirs)))
        if score < min_score:
            continue
        key = " ".join(sorted(theirs))
        lesson = {"verdict": r["status"], "question": r["query"], "answer": r["answer"], "note": note,
                  "score": round(score, 3), "_rank": rank}
        held = best.get(key)
        if held is None or (lesson["verdict"] == "wrong" and held["verdict"] != "wrong"):
            best[key] = lesson
    ordered = sorted(best.values(), key=lambda l: (-l["score"], l["_rank"]))
    for lesson in ordered:
        lesson.pop("_rank", None)
    return ordered[:limit]


def pending_count() -> int:
    """How many rated answers are waiting for the administrator. 0 when the table cannot be read (it feeds a badge)."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) AS n FROM answer_reviews WHERE status = 'pending'")
            row = cur.fetchone()
            return int(list(row.values())[0] if hasattr(row, "values") else row[0])
        finally:
            conn.close()
    except Exception:
        return 0


def set_verdict(review_id: int, verdict: str, note: str, admin_email: str) -> bool:
    """
    The administrator's verdict on an answer: "correct", "wrong", or "pending" to take it back.
    Returns False when there is no such review.
    """
    if verdict not in STATUSES:
        raise ReviewError("The verdict must be 'correct', 'wrong' or 'pending'.")
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
        if verdict == "pending":
            cur.execute(
                f"UPDATE answer_reviews SET status = 'pending', admin_note = {p}, reviewed_by = '', reviewed_at = NULL WHERE id = {p}",
                ((note or "")[:MAX_NOTE_CHARS], int(review_id)))
        else:
            cur.execute(
                f"UPDATE answer_reviews SET status = {p}, admin_note = {p}, reviewed_by = {p}, reviewed_at = {now} WHERE id = {p}",
                (verdict, (note or "")[:MAX_NOTE_CHARS], admin_email or "", int(review_id)))
        changed = cur.rowcount
        conn.commit()
        return bool(changed)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── From a reviewed answer to a verified engineering fix ─────────────────────────────────────────────────────────────
#
#   rated -> reviewed (correct / wrong + note) -> triaged (category, assignee, resolution) -> test_added (an evaluation case
#   now covers it) -> closed (the gate showed that case passing). A reviewer's comment never becomes knowledge-base
#   content on its own: it becomes a regression-test CANDIDATE that a person turns into assertions.

CATEGORIES = (
    "incorrect_retrieval", "incorrect_query_interpretation", "missing_conversation_context", "unsupported_claims",
    "incorrect_citations", "poor_response_structure", "deliverable_generation_failure", "performance_issue", "ui_issue", "other",
)
WORKFLOW = ("open", "triaged", "test_added", "closed")

# Which evaluation areas (src/evaluation/release_gate.CATEGORIES) a fault category is tested under; None = not testable by the
# conversation evaluation (a UI fault needs a UI test).
_EVAL_AREAS = {
    "incorrect_retrieval": ["B"], "incorrect_query_interpretation": ["A"], "missing_conversation_context": ["C"],
    "unsupported_claims": ["G"], "incorrect_citations": ["G"], "poor_response_structure": ["B"],
    "deliverable_generation_failure": ["F"], "performance_issue": ["L"], "ui_issue": None, "other": ["B"],
}


def _one(review_id: int) -> Dict[str, Any] | None:
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        cur = conn.cursor()
        cur.execute(f"SELECT * FROM answer_reviews WHERE id = {_ph(conn)}", (int(review_id),))
        rows = _rows(cur)
        return rows[0] if rows else None
    finally:
        conn.close()


def _update(review_id: int, fields: Dict[str, Any], stamp: str = "") -> bool:
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p, cur = _ph(conn), conn.cursor()
        now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
        sets = ", ".join(f"{k} = {p}" for k in fields) + (f", {stamp} = {now}" if stamp else "") + f", updated_at = {now}"
        cur.execute(f"UPDATE answer_reviews SET {sets} WHERE id = {p}", (*fields.values(), int(review_id)))
        changed = cur.rowcount
        conn.commit()
        return bool(changed)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def triage(review_id: int, category: str, assignee: str = "", resolution: str = "") -> bool:
    """Say what kind of fault it was, who owns it and what was done. Only a reviewed answer can be triaged."""
    if category not in CATEGORIES:
        raise ReviewError("The category must be one of: " + ", ".join(CATEGORIES) + ".")
    review = _one(review_id)
    if review is None:
        return False
    if review["status"] == "pending":
        raise ReviewError("Review the answer first (correct or wrong); only a reviewed answer can be triaged.")
    if review["workflow"] == "closed":
        raise ReviewError("This review is closed.")
    fields = {"category": category, "assignee": (assignee or "")[:200], "resolution": (resolution or "")[:MAX_NOTE_CHARS]}
    if review["workflow"] == "open":
        fields["workflow"] = "triaged"
    return _update(review_id, fields, stamp="triaged_at")


def candidate_case(review_id: int) -> Dict[str, Any] | None:
    """
    A DRAFT evaluation case for a reviewed answer (None if there is no such review). It carries the question, the reviewer's
    verdict and note, and `needs_expectation: true`: a person must write what the right answer looks like (the `expect`
    block) before it can join eval/conversation_gold.json. Nothing is added to the knowledge base.
    """
    review = _one(review_id)
    if review is None:
        return None
    if review["status"] == "pending":
        raise ReviewError("Only a reviewed answer (correct or wrong) can become a test.")
    category = review["category"] or "other"
    areas = _EVAL_AREAS.get(category)
    if areas is None:
        raise ReviewError("A UI fault cannot be covered by the conversation evaluation: it needs a UI test.")
    try:
        refs = json.loads(review["evidence_refs"] or "[]")
    except ValueError:
        refs = []
    note = (review["admin_note"] or "").strip()
    case: Dict[str, Any] = {
        "id": f"review_{int(review['id'])}",
        "severity": "major",
        "categories": areas + (["J"] if review["status"] == "wrong" and note else []),
        "why": f"Reviewer verdict '{review['status']}' on an answer rated '{review['user_rating']}': {note or review['user_reason'] or 'no note'}",
        "needs_expectation": True,
        "from_review": {"id": int(review["id"]), "category": category, "app_revision": review["app_revision"],
                        "badge": review["badge"], "evidence_refs": refs, "answer_shown": review["answer"][:1500]},
        "turns": [{"say": review["query"], "expect": {"outcome": ["library", "ideas", "refused", "clarify"], "TODO": "write what the right answer must contain / must not contain"}}],
    }
    if review["status"] == "wrong" and note:
        case["setup"] = {"reviews": [{"question": review["query"], "verdict": "wrong", "note": note}]}
    return case


def mark_test_added(review_id: int, case_id: str) -> bool:
    """Record the evaluation case that now covers this review. Needs a triaged review and a well-formed case id."""
    if not re.fullmatch(r"[a-z0-9_]{3,80}", case_id or ""):
        raise ReviewError("The case id must be lowercase letters, digits and underscores (3-80 characters).")
    review = _one(review_id)
    if review is None:
        return False
    if review["workflow"] not in ("triaged", "test_added"):
        raise ReviewError("Triage the review first (category, assignee, resolution).")
    return _update(review_id, {"workflow": "test_added", "verified_case": case_id})


def close_review(review_id: int, verified_by: str, report: str) -> bool:
    """
    Close a review. Allowed only after a test was added AND someone confirms the gate showed that case passing, naming the
    report (the server cannot run the evaluation itself: it is run on a machine with the library and the model).
    """
    if not (verified_by or "").strip() or not (report or "").strip():
        raise ReviewError("To close a review, say who verified it and which evaluation report showed the case passing.")
    review = _one(review_id)
    if review is None:
        return False
    if review["workflow"] != "test_added" or not review["verified_case"]:
        raise ReviewError("A review can be closed only after a test was added for it.")
    return _update(review_id, {"workflow": "closed", "verified_by": verified_by[:200], "verified_report": report[:200]}, stamp="closed_at")


def workflow_counts() -> Dict[str, int]:
    """How many reviewed answers are in each workflow step (for the quality overview); zeros when unreadable."""
    counts = {w: 0 for w in WORKFLOW}
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute("SELECT workflow, COUNT(*) AS n FROM answer_reviews WHERE status IN ('correct', 'wrong') GROUP BY workflow")
            for r in _rows(cur):
                counts[r["workflow"]] = int(r["n"])
        finally:
            conn.close()
    except Exception:
        pass
    return counts
