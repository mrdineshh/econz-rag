"""
src/health/monitor.py

Recording what goes wrong, and telling the administrators about the serious things.

Recording happens on one background thread, so a request never waits for it, and it never raises. If the database is down, the problems are
held in memory (the newest 100) and written when it answers again.
"""
from __future__ import annotations

import collections
import hashlib
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterable, List, Optional

from src.config import cfg
from src.health import store
from src.health.redact import normalise, redact
from src.storage import notification_store, user_store

# how serious each kind of problem is the first time it happens (it rises with the number of people and hits)
BASE_SEVERITY = {
    "db_down": "critical", "server_error": "high", "crash": "high", "job_failed": "high", "web_crash": "high", "assistant_error": "high",
    "check_failed": "high", "web_error": "medium", "request_failed": "medium", "slow_request": "low", "web_slow": "low",
}
SLOW_ANSWER_MS = 45_000

_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="health")
_held: "collections.deque[Callable[[], None]]" = collections.deque(maxlen=100)
_requests: "collections.deque[tuple]" = collections.deque(maxlen=5000)     # (time, failed): the error rate check
_lock = threading.Lock()


def enabled() -> bool:
    """On Cloud Run, or where HEALTH_CHECKS=true: tests and a developer's shell record nothing and call nothing."""
    return os.environ.get("HEALTH_CHECKS", "true" if os.environ.get("K_SERVICE") else "false").lower() in ("1", "true", "yes")


def admins() -> List[str]:
    return user_store.admin_emails(cfg.ADMIN_EMAILS)


def submit(work: Callable[[], None]) -> None:
    def safely() -> None:
        try:
            while _held:                            # earlier ones first, now the database answers
                _held[0]()
                _held.popleft()
            work()
        except Exception as exc:
            print(f"[health] not recorded ({type(exc).__name__}: {exc})")
            if work not in _held:
                _held.append(work)
    try:
        _POOL.submit(safely)
    except RuntimeError:                            # shutting down
        pass


def drain() -> None:
    """Wait for everything submitted so far (tests)."""
    _POOL.submit(lambda: None).result(timeout=30)


def record(source: str, kind: str, title: str, detail: str = "", user: str = "", clicks: Optional[Iterable[str]] = None,
           key: str = "", severity: str = "") -> None:
    """Note one occurrence of a problem. Returns at once."""
    if not enabled():
        return
    title = redact(title, 200) or kind
    detail = redact(detail, 3000)
    clean_clicks = [redact(c, 80) for c in list(clicks or [])[-8:]]
    fingerprint = hashlib.sha256(f"{source}|{kind}|{key or normalise(title)}".encode("utf-8")).hexdigest()[:24]
    base = severity or BASE_SEVERITY.get(kind, "medium")
    submit(lambda: _write(fingerprint, source, kind, title, detail, clean_clicks, base, user))


def _write(fingerprint: str, source: str, kind: str, title: str, detail: str, clicks: List[str], base: str, user: str) -> None:
    result = store.upsert_issue(fingerprint, source, kind, title, detail, clicks, base, user)
    tell, issue = result["tell"], result["issue"]
    if tell:
        words = {"new": "New problem", "returned": "A fixed problem is back", "worse": "A problem is getting worse"}[tell]
        notification_store.create(admins(), "health", f"{words}: {issue['title']}"[:160],
                                  f"{issue['severity'].title()} severity, {issue['hits']} time(s). Open System health for details.",
                                  link="console:health", ref=f"health:{fingerprint}")


def record_exception(source: str, kind: str, where: str, exc: BaseException, user: str = "", trace: str = "") -> None:
    record(source, kind, f"{type(exc).__name__} in {where}", f"{type(exc).__name__}: {exc}\n{trace}", user=user,
           key=f"{where}|{type(exc).__name__}|{normalise(str(exc))}")


def count_request(failed: bool) -> None:
    _requests.append((time.time(), failed))


def error_rate(minutes: int = 15) -> Dict[str, Any]:
    cutoff = time.time() - minutes * 60
    recent = [failed for at, failed in list(_requests) if at >= cutoff]
    return {"requests": len(recent), "failed": sum(recent)}


# ── The assistant ──

def classify_answer(*, clarification: bool, out_of_scope: bool, proposal: bool, intent: str, evidence_count: int, error: str,
                    latency_ms: float) -> str:
    """How a question went: ok, or why it was weak."""
    if error:
        return "error"
    if clarification:
        return "unclear"
    if out_of_scope:
        return "refused"
    if proposal or (intent not in ("CHAT", "") and evidence_count == 0):
        return "not_found"
    if latency_ms >= SLOW_ANSWER_MS:
        return "slow"
    return "ok"


def record_question(user_email: str, session_id: str, question: str, outcome: str, latency_ms: float, detail: str = "") -> None:
    text = redact(question, 500)
    if not enabled() or not text.strip():
        return
    submit(lambda: store.add_question(user_email, session_id, text, outcome, outcome != "ok", int(latency_ms)))
    if outcome == "error":
        record("assistant", "assistant_error", "The assistant failed to answer a question", detail or text, user=user_email,
               key=f"answer|{normalise(detail or 'error')}")


def record_dislike(user_email: str, session_id: str, question: str) -> None:
    text = redact(question, 500)
    if enabled() and text.strip():
        submit(lambda: store.flag_disliked(user_email, session_id, text))
