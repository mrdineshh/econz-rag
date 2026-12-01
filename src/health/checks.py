"""
src/health/checks.py

The self-checks, and when they run. As the owner chose, there is no scheduler of its own: a due run starts when the app is being used (any
request), about every INTERVAL_MIN minutes, and once after a new version starts. Checks that call a model run at most hourly. A failed
check is tried once more before it counts. A failing check is an issue (the administrators are told); a recovered one closes itself.

Off unless monitoring is enabled (see monitor.enabled).
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from typing import Callable, List, Optional, Tuple

from src.config import cfg
from src.health import analyst, monitor, store
from src.health.redact import redact
from src.storage import notification_store, user_store

INTERVAL_MIN = 15
COSTLY_INTERVAL_MIN = 60
RETRY_WAIT_S = 2.0
JOB_STUCK_MIN = 45

_lock = threading.Lock()
_next_due = 0.0


def enabled() -> bool:
    return monitor.enabled()


# ── The checks. Each returns a short "all is well" line, or raises with what is wrong. ──

def database() -> str:
    from src.utils.db import get_db_connection
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT 1")
        cur.fetchall()
    finally:
        conn.close()
    return "Answering"


def documents() -> str:
    from src.utils.db import get_db_connection
    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) AS n FROM chunks")
        row = cur.fetchone()
        count = int(list(row.values())[0] if hasattr(row, "values") else row[0])
    finally:
        conn.close()
    if count == 0:
        raise RuntimeError("The library has no text to answer from.")
    return f"{count} passages"


def search_index() -> str:
    from src.ingestion.live_index import live_status
    points = live_status().get("points")
    if not points:
        raise RuntimeError("The search index could not be read or is empty.")
    return f"{points} entries"


def storage() -> str:
    from src.storage import gcs_storage
    names = [b.name for b in gcs_storage._get_client().list_blobs(gcs_storage.GCS_BUCKET, prefix="templates/", max_results=100)]
    if not names:
        raise RuntimeError("The file storage has no templates folder.")
    return "Reachable"


def templates() -> str:
    from src.storage import gcs_storage
    names = [b.name.lower() for b in gcs_storage._get_client().list_blobs(gcs_storage.GCS_BUCKET, prefix="templates/", max_results=200)]
    missing = [label for label, ending in (("presentation", ".pptx"), ("document", ".docx")) if not any(n.endswith(ending) for n in names)]
    if missing:
        raise RuntimeError(f"No {' or '.join(missing)} template in storage.")
    return "Deck and document templates present"


def assistant_model() -> str:
    from google.genai import types

    from src.utils.gemini_client import get_gemini_client
    response = get_gemini_client().models.generate_content(
        model=cfg.UTILITY_MODEL, contents="Reply with the single word OK.", config=types.GenerateContentConfig(max_output_tokens=20, temperature=0))
    if response is None:
        raise RuntimeError("The model returned nothing.")
    return "Answering"


def embeddings() -> str:
    from src.ingestion.embedder import embed_texts
    vectors = embed_texts(["health check"])
    if not vectors or len(vectors[0]) < 100:
        raise RuntimeError("No embedding was returned.")
    return "Answering"


def reranker() -> str:
    from src.retrieval.reranker import VertexReranker, default_reranker
    ranker = default_reranker()
    if not isinstance(ranker, VertexReranker):
        return f"Not used (setting: {cfg.RERANKER or 'none'})"
    client = ranker._get_client()
    if client is None:
        raise RuntimeError("The ranking service client could not be created.")
    ranker._scores(client, "health check", [{"content": "health"}, {"content": "check"}])
    return "Answering"


def library_jobs() -> str:
    from src.storage import ingestion_store
    runs = ingestion_store.list_runs(5)
    for run in runs[:1]:
        if run.get("status") == "failed":
            raise RuntimeError(f"The last library update failed: {str(run.get('result') or '')[:200]}")
    for run in runs:
        started = store.parse_time(str(run.get("created_at") or run.get("started_at") or ""))
        if run.get("status") == "running" and started and started < store.minutes_ago(JOB_STUCK_MIN):
            raise RuntimeError(f"A library update has been running for more than {JOB_STUCK_MIN} minutes.")
    return "No failed or stuck update"


def sign_in() -> str:
    if not os.environ.get("FIREBASE_API_KEY"):
        raise RuntimeError("The sign-in settings are missing.")
    if not user_store.admin_emails(cfg.ADMIN_EMAILS):
        raise RuntimeError("There is no administrator.")
    domains = sorted(cfg.ALLOWED_EMAIL_DOMAINS)
    return f"Limited to {', '.join(domains)}" if domains else "Open to any Google account"


def error_rate() -> str:
    seen = monitor.error_rate(15)
    if seen["requests"] >= 20 and seen["failed"] / seen["requests"] >= 0.05:
        raise RuntimeError(f"{seen['failed']} of the last {seen['requests']} requests failed.")
    return f"{seen['failed']} failed of {seen['requests']} recent requests"


def answer_quality() -> str:
    counts = store.question_counts(24)
    if counts["questions"] >= 10 and counts["weak"] / counts["questions"] >= 0.4:
        raise RuntimeError(f"{counts['weak']} of {counts['questions']} questions in the last day were answered poorly.")
    return f"{counts['weak']} weak of {counts['questions']} questions today"


# (name, label, check, calls a paid model)
CHECKS: Tuple[Tuple[str, str, Callable[[], str], bool], ...] = (
    ("database", "Database", database, False),
    ("documents", "Document library", documents, False),
    ("search_index", "Search index", search_index, False),
    ("storage", "File storage", storage, False),
    ("templates", "Templates", templates, False),
    ("assistant_model", "Assistant model", assistant_model, True),
    ("embeddings", "Search embeddings", embeddings, True),
    ("reranker", "Result ranking", reranker, True),
    ("library_jobs", "Library updates", library_jobs, False),
    ("sign_in", "Sign-in settings", sign_in, False),
    ("error_rate", "Error rate", error_rate, False),
    ("answer_quality", "Answer quality", answer_quality, False),
)


def _one(check: Callable[[], str]) -> Tuple[bool, str]:
    """A failure counts only when it happens twice."""
    for attempt in (1, 2):
        try:
            return True, redact(check(), 200)
        except Exception as exc:
            if attempt == 2:
                return False, redact(f"{type(exc).__name__}: {exc}" if type(exc) is not RuntimeError else str(exc), 400)
            time.sleep(RETRY_WAIT_S)
    return False, ""


def _costly_due() -> bool:
    last = store.parse_time(_safe_meta("costly_run"))
    return last is None or last < store.minutes_ago(COSTLY_INTERVAL_MIN)


def _safe_meta(name: str) -> str:
    try:
        return store.get_meta(name)
    except Exception:
        return ""


def run_all(force: bool = False, analyse: bool = True) -> List[dict]:
    """Run the checks now (`force` includes the costly ones). One run at a time."""
    from datetime import datetime, timezone
    with _lock:
        costly = force or _costly_due()
        results = []
        for name, label, check, paid in CHECKS:
            if paid and not costly:
                continue
            ok, detail = _one(check)
            results.append({"name": name, "label": label, "ok": ok, "detail": detail})
            title = f"Check failing: {label}"
            if ok:
                _quietly(lambda: store.resolve_by_fingerprint(_fingerprint(name), "self-check"))
            else:
                monitor.record("check", "db_down" if name == "database" else "check_failed", title, detail, key=f"check|{name}")
            _quietly(lambda: store.save_check(name, label, ok, detail))
        now = datetime.now(timezone.utc).isoformat()
        _quietly(lambda: store.set_meta("last_run", now))
        if costly:
            _quietly(lambda: store.set_meta("costly_run", now))
        monitor.drain()
        _quietly(daily_summary)
        if analyse:
            _quietly(analyst.explain_pending)
        return results


def _fingerprint(name: str) -> str:
    return hashlib.sha256(f"check|{'db_down' if name == 'database' else 'check_failed'}|check|{name}".encode("utf-8")).hexdigest()[:24]


def _quietly(work: Callable[[], object]) -> None:
    try:
        work()
    except Exception as exc:
        print(f"[health] {type(exc).__name__}: {exc}")


def daily_summary() -> bool:
    """Once a day, when there is something to report."""
    today = store.today()
    if store.get_meta("summary_sent") == today:
        return False
    open_issues = [i for i in store.list_issues() if i["status"] == "open"]
    counts = store.question_counts(24)
    if not open_issues and not counts["weak"]:
        return False
    serious = sum(1 for i in open_issues if i["severity"] in store.SERIOUS)
    notification_store.create(
        monitor.admins(), "summary", "Daily health summary",
        f"{len(open_issues)} open issue(s), {serious} serious. {counts['weak']} of {counts['questions']} questions in the last day were answered poorly.",
        link="console:health", ref=f"summary:{today}")
    store.set_meta("summary_sent", today)
    return True


def run_if_due() -> Optional[threading.Thread]:
    """Called on requests: start a run in the background when one is due. Returns the thread, or None."""
    global _next_due
    if not enabled() or time.time() < _next_due:
        return None
    _next_due = time.time() + INTERVAL_MIN * 60          # set first, so only one request starts it
    thread = threading.Thread(target=lambda: _quietly(run_all), name="health-checks", daemon=True)
    thread.start()
    return thread
