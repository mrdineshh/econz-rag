"""
src/utils/resilience.py

One place that decides what to do when a model or search call fails: which failures are worth retrying, how long to wait, how long one
attempt may take, and what plain message the person sees. Limits are in src/config.py (env-overridable).

Retried: timeouts, rate limits (429), and server-side failures (5xx / unavailable). Not retried: bad requests, auth failures, and
malformed model output (the caller has its own single correction retry for that), because repeating them cannot help and costs money.
"""
from __future__ import annotations

import contextvars
import logging
import random
import time
import uuid
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")

log = logging.getLogger("rag.request")

# The id of the request being served, so every log line of one request can be found together (and concurrent requests never mix).
_request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="")


def new_request_id() -> str:
    rid = uuid.uuid4().hex[:12]
    _request_id.set(rid)
    return rid


def set_request_id(rid: str) -> None:
    _request_id.set(rid)


def request_id() -> str:
    return _request_id.get()


# Kinds of failure, in the words the rest of the code uses.
TIMEOUT, RATE_LIMIT, UNAVAILABLE, BAD_OUTPUT, BAD_REQUEST, AUTH, UNKNOWN = (
    "timeout", "rate_limit", "unavailable", "bad_output", "bad_request", "auth", "unknown")

RETRYABLE = {TIMEOUT, RATE_LIMIT, UNAVAILABLE}

# What the person is told, by kind. Never the raw error: it can hold keys, project names or internals.
USER_MESSAGES = {
    TIMEOUT: "This is taking longer than expected. Please try again in a moment.",
    RATE_LIMIT: "The assistant is busy right now. Please try again in a moment.",
    UNAVAILABLE: "The assistant is temporarily unavailable. Please try again in a moment.",
    BAD_OUTPUT: "I could not put a reliable answer together this time. Please try again or rephrase the question.",
    BAD_REQUEST: "I could not process that request. Please rephrase it and try again.",
    AUTH: "The assistant is not available right now. The team has been notified.",
    UNKNOWN: "Something went wrong while answering. Please try again.",
}


def classify(exc: BaseException) -> str:
    """The kind of failure, from the exception type, its status code, or its text."""
    kind = getattr(exc, "failure_kind", "")
    if kind:
        return kind
    cause = getattr(exc, "__cause__", None)
    if cause is not None and not isinstance(exc, (TimeoutError, ValueError)):
        inner = classify(cause)
        if inner != UNKNOWN:
            return inner
    if isinstance(exc, str):                      # an error recorded as text (e.g. ConversationResponse.error)
        exc = RuntimeError(exc)
    name = type(exc).__name__.lower()
    code =getattr(exc, "code", None) or getattr(exc, "status_code", None)
    text = str(exc).lower()
    if isinstance(exc, TimeoutError) or "timeout" in name or "timed out" in text or "deadline" in text:
        return TIMEOUT
    if code == 429 or "resource_exhausted" in text or "rate limit" in text or "quota" in text:
        return RATE_LIMIT
    if code in (500, 502, 503, 504) or "unavailable" in text or "overloaded" in text or "internal" in name and code is None and "503" in text:
        return UNAVAILABLE
    if code in (401, 403) or "permission_denied" in text or "api key" in text:
        return AUTH
    if code == 400 or "invalid_argument" in text:
        return BAD_REQUEST
    if isinstance(exc, ValueError) or "json" in name or "validation" in name or "structure" in name:
        return BAD_OUTPUT
    return UNKNOWN


def user_message(exc_or_kind: Any) -> str:
    kind = exc_or_kind if isinstance(exc_or_kind, str) else classify(exc_or_kind)
    return USER_MESSAGES.get(kind, USER_MESSAGES[UNKNOWN])


def backoff_seconds(attempt: int, base: float, cap: float) -> float:
    """Exponential wait with jitter, so many requests failing together do not all retry at the same instant."""
    return min(cap, base * (2 ** attempt)) * (0.5 + random.random() / 2)


def call_with_retry(fn: Callable[[], T], *, stage: str, retries: Optional[int] = None, base: Optional[float] = None,
                    cap: Optional[float] = None, sleep: Callable[[float], None] = time.sleep) -> T:
    """
    Run fn(); on a retryable failure wait and run it again, up to `retries` more times. Other failures are raised at once.
    Every attempt is logged with the request id, the stage and how long it took.
    """
    from src.config import cfg
    retries = cfg.MODEL_RETRIES if retries is None else retries
    base = cfg.RETRY_BASE_SECONDS if base is None else base
    cap = cfg.RETRY_MAX_SECONDS if cap is None else cap
    attempt = 0
    while True:
        t0 = time.perf_counter()
        try:
            out = fn()
            log_stage(stage, t0, attempt=attempt + 1, ok=True)
            return out
        except Exception as exc:  # noqa: BLE001
            kind = classify(exc)
            log_stage(stage, t0, attempt=attempt + 1, ok=False, error=kind)
            if kind not in RETRYABLE or attempt >= retries:
                setattr(exc, "failure_kind", kind)
                raise
            sleep(backoff_seconds(attempt, base, cap))
            attempt += 1


def log_stage(stage: str, started: float, **fields: Any) -> None:
    """One structured line: request id, stage, milliseconds, and the extra fields."""
    ms = (time.perf_counter() - started) * 1000.0
    extra = " ".join(f"{k}={v}" for k, v in fields.items())
    log.info("[request] id=%s stage=%s ms=%.0f %s", request_id() or "-", stage, ms, extra)
    print(f"[request] id={request_id() or '-'} stage={stage} ms={ms:.0f} {extra}")
