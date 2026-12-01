"""
src/storage/request_store.py

Use cases that people asked for and the library does not have, for the administrator to act on: who asked, what
they asked for, whether they were declined or given ideas, and whether it has been handled.

One table, created on first use (PostgreSQL or SQLite), like the other stores. The same person asking for the
same thing again is one open request that counts up (not a new row each time), and the list shows when other
people asked for the same thing, so the most wanted gaps stand out. Recording never blocks or breaks an answer.
"""
from __future__ import annotations

import re
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from src.utils.db import get_db_connection

_INIT_LOCK = threading.Lock()
_INITIALISED: set = set()

STATUSES = ("open", "handled")
# what the person was told: no use case / ideas from existing capabilities / "what do you want to achieve?"
OUTCOMES = ("declined", "ideas", "needs_goal", "feedback", "no_match", "proposed")
RETENTION_DAYS = 15                # submitted material is kept this long, whether or not the use case is added
MAX_MATERIAL_CHARS = 60_000
MAX_BRIEF_CHARS = 700
# Only a NEW use case the library lacks, with a stated topic, is something the administrator has to decide on. "What do you want to
# achieve?" is a question back to the user, not a request yet: when they answer, that answer is recorded (declined / ideas).
# (Older "needs_goal" rows stay readable.)
# "feedback": a user rated an answer not useful and wrote what they expected, and the library does not hold it.
# "no_match": the answer was out of scope for any other reason (nothing in the library matched, or no direct evidence for the topic).
RECORDED_OUTCOMES = ("declined", "ideas", "feedback", "no_match")
# "proposed": the person chose to send their attached material to the team as a proposed new case (see submit_material).
MAX_REQUEST_CHARS = 1000
MAX_NOTE_CHARS = 1000
MAX_TOPIC_CHARS = 200            # what the administrator reads: a topic, not a pasted document
MERGE_SIMILARITY = 0.6           # the same person asking for the same thing in other words is one request

# A reply to a question the assistant asked, or a bare acknowledgement: never a request for anything.
_NOT_A_TOPIC_RE = re.compile(
    r"^\s*(skip|no|none|nope|yes|yeah|yep|ok|okay|sure|fine|thanks?|thank you|go ahead|do it|continue|more|next|stop|"
    r"just (draft|write|do) it|draft it|you decide|not now|don'?t know|n/?a|no details|generic)\b[\s.!?]*$",
    re.I,
)
# A test message (the release runbook asks for the [QA] tag): it must never reach the administrator's list.
_TEST_MESSAGE_RE = re.compile(r"^\s*\[\s*(qa|test)\s*\]", re.I)
_STOPWORDS = frozenset("""a an the and or of for to in on at by with from as is are be it its this that these those i we you they he she me my our
your their give show want wants need needs wanted looking look find use case cases usecase usecases idea ideas about some few any one new please
can could would should will have has had get make create do does""".split())


# "create sales pitch for 3rd topic", "make a deck on the second one", "draft an email about that": a request to MAKE something from an
# earlier answer. It names nothing the library lacks, so there is nothing for the administrator to add.
_MAKE_RE = re.compile(r"^\s*(?:please\s+|can you\s+|could you\s+)?(make|create|generate|build|draft|prepare|write|produce)\b", re.I)
_DELIVERABLE_WORDS = frozenset("""pitch pitches sales deck decks presentation presentations ppt slides slide email emails mail document documents doc
one pager onepager report proposal outreach script summary brief topic topics point points section sections item items first second third fourth
fifth sixth seventh eighth ninth tenth previous above last earlier same another other next""".split())
_MAKE_VERBS = frozenset("make create generate build draft prepare write produce please".split())
_ORDINAL_RE = re.compile(r"\b\d+(st|nd|rd|th)\b", re.I)


def is_make_from_earlier_answer(text: str) -> bool:
    """A request to make a pitch / email / deck / document that names no subject of its own (only 'the 3rd topic', 'this', 'the second one')."""
    if not _MAKE_RE.match(text or ""):
        return False
    words = [_stem(w) for w in re.findall(r"[a-z0-9]+", _ORDINAL_RE.sub(" ", text.lower())) if w not in _STOPWORDS and len(w) > 1]
    ignored = {_stem(d) for d in _DELIVERABLE_WORDS | _MAKE_VERBS}
    left = [w for w in words if w not in ignored]
    return len(left) == 0


# Words that show someone wants a use case / solution / capability built (rather than a fact, a price, small talk or an off-topic question).
_USE_CASE_ASK_RE = re.compile(
    r"\buse[- ]?cases?\b|\bsolutions?\b|\bcapabilit(?:y|ies)\b|\bautomat\w*|\bagents?\b|\bchat-?bots?\b|\bassistants?\b|\bplatforms?\b|\bworkflows?\b|"
    r"\b(?:ai|genai|ml)\s+(?:for|to|in)\b|\b(?:help|helps|helping)\s+(?:us|with|me)\b|\b(?:improve|reduce|predict|monitor|detect|optimi[sz]e|streamline|digiti[sz]e|"
    r"cut|speed up|forecast)\w*\b",
    re.I,
)


def looks_like_use_case_request(text: str) -> bool:
    """Whether the words ask for a use case, solution or capability (the only thing the administrator can add to the library)."""
    return bool(_USE_CASE_ASK_RE.search(text or ""))


# Words that make a question GENERAL ("what use cases does Econz have, by industry?", "give me some use cases", "show me all use cases"):
# it names no particular thing, so a refusal of it is not someone wanting a use case that is missing. The industries the library
# already holds are in the same list: "use cases for healthcare" that was refused is a fault in the answer, not a gap in the library.
_GENERAL_WORDS = frozenset("""me my i us the a an and or of for to in on at by with from as is are be was were it its this that these those there here
please just also so if then than into over under out up down not no yes ok okay now
what which who how why does do did can could would will you your we our their they econz use case cases usecase usecases
solution solutions capability capabilities available have has had any all every each some few many more other another various different
types type kinds kind sort list show give tell share provide offer offers offered by industry industries sector sectors domain domains library
knowledge base catalogue catalog portfolio overview examples example ideas idea help helps get see know find explore browse about let
healthcare health manufacturing retail ecommerce bfsi nbfc fintech pharma pharmaceuticals life sciences it ites digital native cloud ai genai
workspace google""".split())


def names_something_specific(text: str) -> bool:
    """Whether the request names a particular subject (after general words and the library's own industries are set aside)."""
    words = [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 1 and w not in _GENERAL_WORDS]
    return len(words) >= 1


class RequestError(ValueError):
    """The change cannot be made; the message is safe to show."""


def _is_sqlite(conn: Any) -> bool:
    return type(conn).__module__.startswith("sqlite3")


def _ph(conn: Any) -> str:
    return "?" if _is_sqlite(conn) else "%s"


def request_key(text: str) -> str:
    """The same request in different case, spacing or punctuation counts as the same request."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()[:300]


def _stem(word: str) -> str:
    """A light stem, so 'manage' / 'management' and 'easy' / 'easily' count as one word."""
    if word.endswith("ily") and len(word) > 5:
        word = word[:-3] + "y"
    for suffix in ("ements", "ement", "ments", "ment", "ings", "ing", "ness", "ies", "es", "ed", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def _content_words(text: str) -> set:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _STOPWORDS and len(w) > 1}


def same_topic(a: str, b: str) -> bool:
    """Two phrasings of one request: they share most of their content words (no model call)."""
    wa, wb = _content_words(a), _content_words(b)
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= MERGE_SIMILARITY


def is_test_message(message: str) -> bool:
    """A message tagged [QA] / [test]: it must never reach the administrator."""
    return bool(_TEST_MESSAGE_RE.match(message or ""))


def requests_of(user_id: str, limit: int = 50) -> List[str]:
    """What this person asked for (their request texts, newest first); [] when the table cannot be read."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p, cur = _ph(conn), conn.cursor()
            cur.execute(f"SELECT request FROM use_case_requests WHERE user_id = {p} ORDER BY id DESC LIMIT {int(limit)}", (user_id,))
            return [r["request"] for r in _rows(cur)]
        finally:
            conn.close()
    except Exception:
        return []


def title_matches_request(request: str, title: str) -> bool:
    """
    Whether a use case that was just added is what someone asked for: most of the words of its title appear in their request. (Not the
    symmetric rule used to merge two requests: a short title inside a long request is still the thing they wanted.) A one-word title is
    too ambiguous to say.
    """
    wt, wr = _content_words(title), _content_words(request)
    return len(wt) >= 2 and len(wt & wr) / len(wt) >= 0.67


def topic_for(message: str, resolved: str = "", follow_up: bool = False) -> str:
    """
    What the administrator should see as the thing this person wants; "" when the message is not a request for anything.
    A reply to the assistant's own question ("skip", "ok"), a test message ([QA] ...) or a message with no topic in it is
    never a request. A follow-up ("ok just give me a use case anyway") is about the topic it follows, so that topic is used.
    A pasted document is shortened to its start: the request is the topic, not the text.
    """
    text = " ".join((message or "").split())
    if not text or _NOT_A_TOPIC_RE.match(text) or _TEST_MESSAGE_RE.match(text):
        return ""
    resolved = " ".join((resolved or "").split())
    if is_make_from_earlier_answer(text):
        return ""                      # "create sales pitch for 3rd topic": not a use case anyone is missing
    if follow_up and resolved and not _TEST_MESSAGE_RE.match(resolved):
        text = resolved
    if len(text) > 400:
        marker = "... [pasted material]"
        return text[:MAX_TOPIC_CHARS - len(marker)].rstrip() + marker
    text = text[:MAX_TOPIC_CHARS]
    if not names_something_specific(text):
        return ""                      # a general question ("what use cases does Econz have, by industry?") is not a missing use case
    # (a one-word subject is enough when the words clearly ask for a use case: "show me use cases for aviation")
    return text if (len(_content_words(text)) >= 2 or looks_like_use_case_request(text)) else ""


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
            CREATE TABLE IF NOT EXISTS use_case_requests (
                id            {pk},
                user_id       TEXT NOT NULL,
                user_email    TEXT NOT NULL DEFAULT '',
                user_name     TEXT NOT NULL DEFAULT '',
                request       TEXT NOT NULL,
                request_key   TEXT NOT NULL,
                outcome       TEXT NOT NULL DEFAULT 'declined',
                asked_count   INTEGER NOT NULL DEFAULT 1,
                status        TEXT NOT NULL DEFAULT 'open',
                admin_note    TEXT NOT NULL DEFAULT '',
                handled_by    TEXT NOT NULL DEFAULT '',
                created_at    {ts},
                last_asked_at {ts},
                handled_at    {nullable_ts}
            )""")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_requests_key ON use_case_requests (request_key)")
        conn.commit()
        _add_material_columns(conn, cur)
        _INITIALISED.add(key)


# Material the person attached (a customer brief, a report ...), added to an existing table in place so nothing already stored is touched.
#   material_brief      what the material is, written for the administrator by the utility model (no file text)
#   material_names      the attached file names
#   material_text       the file text, ONLY when the person chose "send this to the team"; deleted after RETENTION_DAYS
#   material_expires_at when that text is deleted
def _add_material_columns(conn: Any, cur: Any) -> None:
    if _is_sqlite(conn):
        cur.execute("PRAGMA table_info(use_case_requests)")
        have = {(r["name"] if hasattr(r, "keys") else r[1]) for r in cur.fetchall()}
        ts = "TEXT"
    else:
        cur.execute("SELECT column_name FROM information_schema.columns WHERE table_name = 'use_case_requests'")
        have = {(r["column_name"] if hasattr(r, "keys") else r[0]) for r in cur.fetchall()}
        ts = "TIMESTAMPTZ"
    for name, definition in (("material_brief", "TEXT NOT NULL DEFAULT ''"), ("material_names", "TEXT NOT NULL DEFAULT ''"),
                             ("material_text", "TEXT NOT NULL DEFAULT ''"), ("material_expires_at", ts)):
        if name not in have:
            cur.execute(f"ALTER TABLE use_case_requests ADD COLUMN {name} {definition}")
    conn.commit()


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def purge_expired() -> int:
    """Delete the text of submitted material that has been kept RETENTION_DAYS, whether or not the use case was added. The brief stays.
    Returns how many were cleared. Never raises."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p = _ph(conn)
            cur = conn.cursor()
            cur.execute(f"UPDATE use_case_requests SET material_text = '', material_expires_at = NULL "
                        f"WHERE material_text <> '' AND material_expires_at IS NOT NULL AND material_expires_at < {p}",
                        (_now_utc().isoformat(),))
            cleared = cur.rowcount or 0
            conn.commit()
            return int(cleared)
        finally:
            conn.close()
    except Exception as exc:
        print(f"[request_store] expired material not cleared ({type(exc).__name__}: {exc})")
        return 0


def record_request(user_id: str, user_email: str, user_name: str, request: str, outcome: str,
                   material_brief: str = "", material_names: str = "") -> Optional[int]:
    """
    Note that `user_id` asked for a use case the library does not have. Never raises: telling the
    administrator must not break answering the user. `material_brief` / `material_names` describe attached material the request is about
    (the file text is never stored here). Returns the request's id, or None when nothing was recorded.
    """
    text = " ".join((request or "").split())[:MAX_REQUEST_CHARS]
    key = request_key(text)
    # Only a new use case with a stated topic needs the administrator; replies, tests and "what do you want?" do not.
    if not text or not key or outcome not in RECORDED_OUTCOMES or _NOT_A_TOPIC_RE.match(text) or _TEST_MESSAGE_RE.match(text):
        return None
    brief, names = " ".join((material_brief or "").split())[:MAX_BRIEF_CHARS], (material_names or "")[:300]
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p = _ph(conn)
            cur = conn.cursor()
            now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
            cur.execute(
                f"SELECT id FROM use_case_requests WHERE user_id = {p} AND request_key = {p} AND status = 'open' "
                f"ORDER BY id DESC LIMIT 1", (user_id, key))
            rows = cur.fetchall()
            if not rows:
                # the same person asking for the same thing in other words is still one open request
                cur.execute(f"SELECT id, request_key FROM use_case_requests WHERE user_id = {p} AND status = 'open' "
                            f"ORDER BY id DESC LIMIT 50", (user_id,))
                rows = [r for r in _rows(cur) if same_topic(key, r["request_key"])][:1]
                rows = [(r["id"],) for r in rows]
            if rows:
                row = rows[0]
                request_id = int(list(row.values())[0] if hasattr(row, "values") else row[0])
                cur.execute(
                    f"UPDATE use_case_requests SET asked_count = asked_count + 1, outcome = {p}, last_asked_at = {now}, "
                    f"material_brief = CASE WHEN {p} <> '' THEN {p} ELSE material_brief END, "
                    f"material_names = CASE WHEN {p} <> '' THEN {p} ELSE material_names END "
                    f"WHERE id = {p}", (outcome, brief, brief, names, names, request_id))
            else:
                cur.execute(
                    f"INSERT INTO use_case_requests (user_id, user_email, user_name, request, request_key, outcome, material_brief, material_names) "
                    f"VALUES ({p},{p},{p},{p},{p},{p},{p},{p})",
                    (user_id, user_email or "", user_name or "", text, key, outcome, brief, names))
                cur.execute(f"SELECT id FROM use_case_requests WHERE user_id = {p} AND request_key = {p} ORDER BY id DESC LIMIT 1", (user_id, key))
                row = cur.fetchone()
                request_id = int(list(row.values())[0] if hasattr(row, "values") else row[0])
            conn.commit()
            return request_id
        finally:
            conn.close()
    except Exception as exc:
        print(f"[request_store] request not recorded ({type(exc).__name__}: {exc})")
        return None


def get_request(request_id: int) -> Optional[Dict[str, Any]]:
    """One request's owner, wording and how often it was asked (to tell the right people). None when it cannot be read."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute(f"SELECT user_email, user_name, request, asked_count, status FROM use_case_requests WHERE id = {_ph(conn)}", (int(request_id),))
            rows = _rows(cur)
        finally:
            conn.close()
    except Exception as exc:
        print(f"[request_store] request not read ({type(exc).__name__}: {exc})")
        return None
    if not rows:
        return None
    r = rows[0]
    return {"user_email": r["user_email"], "user_name": r["user_name"], "request": r["request"], "asked_count": int(r["asked_count"]), "status": r["status"]}


def update_brief(request_id: int, subject: str, brief: str) -> None:
    """Replace the quick fallback brief with the model's (written a moment later, off the user's path). Never raises."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p = _ph(conn)
            conn.cursor().execute(f"UPDATE use_case_requests SET request = CASE WHEN outcome <> 'proposed' THEN {p} ELSE request END, "
                                  f"request_key = CASE WHEN outcome <> 'proposed' THEN {p} ELSE request_key END, material_brief = {p} WHERE id = {p}",
                                  (" ".join((subject or "").split())[:MAX_REQUEST_CHARS], request_key(subject), " ".join((brief or "").split())[:MAX_BRIEF_CHARS], int(request_id)))
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        print(f"[request_store] brief not updated ({type(exc).__name__}: {exc})")


def submit_material(user_id: str, user_email: str, user_name: str, subject: str, brief: str, names: str, text: str) -> Optional[int]:
    """
    The person chose to send their attached material to the team as a proposed new case. The text is kept RETENTION_DAYS (whether or not the
    use case is added) and then deleted; the brief stays. Joins that person's open request on the same topic when there is one.
    Returns the request id, or None when nothing could be kept. Never raises.
    """
    text = (text or "").strip()[:MAX_MATERIAL_CHARS]
    subject = " ".join((subject or "").split())[:MAX_REQUEST_CHARS] or (names or "Material shared")[:MAX_REQUEST_CHARS]
    key = request_key(subject)
    if not text or not key:
        return None
    expires = (_now_utc() + timedelta(days=RETENTION_DAYS)).isoformat()
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p, cur = _ph(conn), conn.cursor()
            now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
            cur.execute(f"SELECT id, request_key FROM use_case_requests WHERE user_id = {p} AND status = 'open' ORDER BY id DESC LIMIT 50", (user_id,))
            match = [r for r in _rows(cur) if r["request_key"] == key or same_topic(key, r["request_key"])][:1]
            if match:
                request_id = int(match[0]["id"])
                cur.execute(f"UPDATE use_case_requests SET outcome = 'proposed', last_asked_at = {now}, material_text = {p}, material_expires_at = {p}, "
                            f"material_brief = CASE WHEN {p} <> '' THEN {p} ELSE material_brief END, material_names = {p} WHERE id = {p}",
                            (text, expires, brief or "", (brief or "")[:MAX_BRIEF_CHARS], (names or "")[:300], request_id))
            else:
                cur.execute(f"INSERT INTO use_case_requests (user_id, user_email, user_name, request, request_key, outcome, material_brief, "
                            f"material_names, material_text, material_expires_at) VALUES ({p},{p},{p},{p},{p},'proposed',{p},{p},{p},{p})",
                            (user_id, user_email or "", user_name or "", subject, key, (brief or "")[:MAX_BRIEF_CHARS], (names or "")[:300], text, expires))
                cur.execute(f"SELECT id FROM use_case_requests WHERE user_id = {p} AND request_key = {p} ORDER BY id DESC LIMIT 1", (user_id, key))
                row = cur.fetchone()
                request_id = int(list(row.values())[0] if hasattr(row, "values") else row[0])
            conn.commit()
            return request_id
        finally:
            conn.close()
    except Exception as exc:
        print(f"[request_store] material not kept ({type(exc).__name__}: {exc})")
        return None


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _rows(cur: Any) -> List[Dict[str, Any]]:
    return [dict(r) if hasattr(r, "keys") else r for r in cur.fetchall()]


def list_requests(status: str = "open", limit: int = 100) -> Dict[str, Any]:
    """Most recently asked first, with open / handled counts. `also_asked_by` counts the OTHER people who asked."""
    purge_expired()                                # material kept past RETENTION_DAYS is deleted whenever the list is read
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        limit = max(1, min(int(limit), 500))
        columns = ("id, user_id, user_email, user_name, request, request_key, outcome, asked_count, status, "
                   "admin_note, handled_by, created_at, last_asked_at, handled_at, material_brief, material_names, material_text, "
                   "material_expires_at")
        if status in STATUSES:
            cur.execute(f"SELECT {columns} FROM use_case_requests WHERE status = {p} ORDER BY last_asked_at DESC, id DESC LIMIT {limit}", (status,))
        else:
            cur.execute(f"SELECT {columns} FROM use_case_requests ORDER BY last_asked_at DESC, id DESC LIMIT {limit}")
        rows = _rows(cur)

        askers: Dict[str, set] = {}
        if rows:
            cur.execute("SELECT request_key, user_id FROM use_case_requests WHERE status = 'open'")
            for r in _rows(cur):
                askers.setdefault(r["request_key"], set()).add(r["user_id"])

        cur.execute("SELECT status, COUNT(*) AS n FROM use_case_requests GROUP BY status")
        counts = {s: 0 for s in STATUSES}
        for r in _rows(cur):
            counts[r["status"]] = int(r["n"])

        out = []
        for r in rows:
            others = len(askers.get(r["request_key"], set()) - {r["user_id"]})
            out.append({
                "id": int(r["id"]), "user_email": r["user_email"], "user_name": r["user_name"], "request": r["request"],
                "outcome": r["outcome"], "asked_count": int(r["asked_count"]), "also_asked_by": others,
                "status": r["status"], "admin_note": r["admin_note"], "handled_by": r["handled_by"],
                "created_at": _text(r["created_at"]), "last_asked_at": _text(r["last_asked_at"]),
                "handled_at": _text(r["handled_at"]),
                "material_brief": r["material_brief"] or "", "material_names": r["material_names"] or "",
                "material_text": r["material_text"] or "", "material_expires_at": _text(r["material_expires_at"]),
            })
        return {"requests": out, "counts": counts}
    finally:
        conn.close()


def my_requests(user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
    """
    The person's OWN requests, newest first, with what the team did about each one: waiting, or handled with the note the administrator left.
    Never includes anyone else's request, the administrator's address, or any material text. Empty when the table cannot be read.
    """
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            p = _ph(conn)
            cur = conn.cursor()
            cur.execute(
                f"SELECT id, request, outcome, status, admin_note, created_at, last_asked_at, handled_at FROM use_case_requests "
                f"WHERE user_id = {p} ORDER BY COALESCE(handled_at, last_asked_at) DESC, id DESC LIMIT {max(1, min(int(limit), 50))}", (user_id,))
            return [{
                "id": int(r["id"]), "request": r["request"], "status": r["status"],
                # how it got here: the person sent it, rated an answer, or the assistant logged it because the library had nothing
                "source": {"proposed": "sent", "feedback": "rating"}.get(r["outcome"], "automatic"),
                "note": (r["admin_note"] or "") if r["status"] == "handled" else "",
                "asked_at": _text(r["last_asked_at"] or r["created_at"]), "handled_at": _text(r["handled_at"]),
            } for r in _rows(cur)]
        finally:
            conn.close()
    except Exception:
        return []


def open_count() -> int:
    """How many requests are waiting. 0 when the table cannot be read (this feeds a badge, so it must not fail)."""
    try:
        conn = get_db_connection()
        try:
            _ensure_tables(conn)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) AS n FROM use_case_requests WHERE status = 'open'")
            row = cur.fetchone()
            return int(list(row.values())[0] if hasattr(row, "values") else row[0])
        finally:
            conn.close()
    except Exception:
        return 0


def set_status(request_id: int, status: str, note: str, admin_email: str) -> bool:
    """Mark a request handled or open again. Returns False when there is no such request."""
    if status not in STATUSES:
        raise RequestError("Status must be 'open' or 'handled'.")
    conn = get_db_connection()
    try:
        _ensure_tables(conn)
        p = _ph(conn)
        cur = conn.cursor()
        now = "datetime('now')" if _is_sqlite(conn) else "NOW()"
        if status == "handled":
            cur.execute(
                f"UPDATE use_case_requests SET status = {p}, admin_note = {p}, handled_by = {p}, handled_at = {now} WHERE id = {p}",
                (status, (note or "")[:MAX_NOTE_CHARS], admin_email or "", int(request_id)))
        else:
            cur.execute(
                f"UPDATE use_case_requests SET status = {p}, admin_note = {p}, handled_by = '', handled_at = NULL WHERE id = {p}",
                (status, (note or "")[:MAX_NOTE_CHARS], int(request_id)))
        changed = cur.rowcount
        conn.commit()
        return bool(changed)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
