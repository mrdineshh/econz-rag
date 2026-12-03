"""
src/utils/stage_timing.py

Per-turn timing that only observes. For one conversational turn it records
  * how long the turn spent in each pipeline stage (the stages the UI shows: understanding, retrieving, checking,
    searching, generating, drafting), and
  * every model call: what kind (generate / stream / embed), how long, and which function made it.

Nothing here changes what the pipeline does. With no trace running every function is a cheap no-op, so code that is
used outside a turn (scripts, tests, ingestion) is unaffected. No prompt or answer text is ever recorded.

It also keeps the turn's DECISIONS: the short facts about which route and which gates the turn took (the route, the scope verdict, whether an
answer was retried or replaced, whether a follow-up question was added). They are how the whole request lifecycle is read afterwards, and how a
gate that silently overrode the new behaviour is found: see `note`.
"""
from __future__ import annotations

import contextvars
import threading
import time
from typing import Any, Callable, Dict, List, Optional

_CURRENT: contextvars.ContextVar[Optional["TurnTrace"]] = contextvars.ContextVar("turn_trace", default=None)


class TurnTrace:
    def __init__(self) -> None:
        self.started = time.perf_counter()
        self._lock = threading.Lock()
        self._stage: Optional[str] = None
        self._stage_started = self.started
        self.stages_ms: Dict[str, float] = {}
        self.calls: List[Dict[str, Any]] = []
        self.decisions: Dict[str, Any] = {}

    def _close_stage(self, now: float) -> None:
        if self._stage is not None:
            self.stages_ms[self._stage] = self.stages_ms.get(self._stage, 0.0) + (now - self._stage_started) * 1000.0

    def mark_stage(self, name: str) -> None:
        with self._lock:
            now = time.perf_counter()
            self._close_stage(now)
            self._stage, self._stage_started = name, now

    def record_call(self, kind: str, ms: float, model: str, caller: str, ok: bool, first_ms: Optional[float] = None,
                    tokens: Optional[Dict[str, int]] = None) -> None:
        entry = {"kind": kind, "ms": round(ms, 1), "model": model, "caller": caller, "ok": ok}
        if first_ms is not None:
            entry["first_chunk_ms"] = round(first_ms, 1)
        if tokens:
            entry["tokens"] = dict(tokens)
        with self._lock:
            self.calls.append(entry)

    def note(self, key: str, value: Any) -> None:
        with self._lock:
            self.decisions[key] = value

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            now = time.perf_counter()
            self._close_stage(now)
            self._stage = None
            by_caller: Dict[str, Dict[str, Any]] = {}
            for c in self.calls:
                agg = by_caller.setdefault(c["caller"], {"n": 0, "ms": 0.0, "failed": 0, "tokens_in": 0, "tokens_out": 0, "tokens_cached": 0})
                agg["n"] += 1
                agg["ms"] = round(agg["ms"] + c["ms"], 1)
                agg["failed"] += 0 if c["ok"] else 1
                agg["tokens_in"] += (c.get("tokens") or {}).get("in", 0)
                agg["tokens_out"] += (c.get("tokens") or {}).get("out", 0)
                agg["tokens_cached"] += (c.get("tokens") or {}).get("cached", 0)
            by_model: Dict[str, Dict[str, int]] = {}
            for c in self.calls:
                if c["kind"] == "embed":
                    continue
                agg = by_model.setdefault(c["model"], {"n": 0, "tokens_in": 0, "tokens_out": 0, "tokens_cached": 0})
                agg["n"] += 1
                agg["tokens_in"] += (c.get("tokens") or {}).get("in", 0)
                agg["tokens_out"] += (c.get("tokens") or {}).get("out", 0)
                agg["tokens_cached"] += (c.get("tokens") or {}).get("cached", 0)
            generate = [c for c in self.calls if c["kind"] != "embed"]
            embed = [c for c in self.calls if c["kind"] == "embed"]
            tokens_in = sum((c.get("tokens") or {}).get("in", 0) for c in generate)
            tokens_out = sum((c.get("tokens") or {}).get("out", 0) for c in generate)   # includes any hidden "thinking" tokens
            tokens_cached = sum((c.get("tokens") or {}).get("cached", 0) for c in generate)
            return {
                "total_ms": round((now - self.started) * 1000.0, 1),
                "stages_ms": {k: round(v, 1) for k, v in self.stages_ms.items()},
                "llm_calls": len(generate),
                "llm_ms": round(sum(c["ms"] for c in generate), 1),
                "tokens_in": tokens_in,
                "tokens_in_cached": tokens_cached,
                "tokens_out": tokens_out,
                "estimated_cost_usd": _estimate_cost(tokens_in, tokens_out, tokens_cached),
                "embed_calls": len(embed),
                "embed_ms": round(sum(c["ms"] for c in embed), 1),
                "failed_calls": sum(1 for c in self.calls if not c["ok"]),
                "by_caller": by_caller,
                "by_model": by_model,
                "decisions": dict(self.decisions),
            }


def _estimate_cost(tokens_in: int, tokens_out: int, tokens_cached: int = 0) -> Optional[float]:
    """
    Dollars for the turn, ONLY when the prices are configured (GEMINI_PRICE_INPUT_PER_MTOK and
    GEMINI_PRICE_OUTPUT_PER_MTOK, dollars per million tokens). No price is built in: they change, and a stale number
    is worse than none. Without them the report shows tokens, which is the real unit of cost.

    Input tokens the provider served from its cache are billed lower. If GEMINI_PRICE_CACHED_INPUT_PER_MTOK is set they use
    it; if not, they are counted at the full input price, so the estimate is an upper bound, never an understatement.
    """
    import os
    try:
        price_in = float(os.environ["GEMINI_PRICE_INPUT_PER_MTOK"])
        price_out = float(os.environ["GEMINI_PRICE_OUTPUT_PER_MTOK"])
    except (KeyError, ValueError):
        return None
    try:
        price_cached = float(os.environ["GEMINI_PRICE_CACHED_INPUT_PER_MTOK"])
    except (KeyError, ValueError):
        price_cached = price_in
    cached = max(0, min(tokens_cached, tokens_in))
    return round(((tokens_in - cached) * price_in + cached * price_cached + tokens_out * price_out) / 1_000_000.0, 6)


def start_trace() -> TurnTrace:
    trace = TurnTrace()
    _CURRENT.set(trace)
    return trace


def finish_trace() -> Dict[str, Any]:
    """The summary of the running trace (and stop it); {} when none was running."""
    trace = _CURRENT.get()
    _CURRENT.set(None)
    return trace.summary() if trace is not None else {}


def current() -> Optional[TurnTrace]:
    return _CURRENT.get()


def mark_stage(name: str) -> None:
    trace = _CURRENT.get()
    if trace is not None:
        trace.mark_stage(name)


def note(key: str, value: Any) -> None:
    """Record a decision the turn took (a route, a gate's verdict, a retry): short, no prompt or answer text. A no-op outside a turn."""
    trace = _CURRENT.get()
    if trace is not None:
        trace.note(key, value)


def record_call(kind: str, ms: float, model: str, caller: str, ok: bool = True, first_ms: Optional[float] = None,
                tokens: Optional[Dict[str, int]] = None) -> None:
    trace = _CURRENT.get()
    if trace is not None:
        trace.record_call(kind, ms, model, caller, ok, first_ms, tokens)


def tokens_of(response: Any) -> Optional[Dict[str, int]]:
    """Token counts the API reports on a response (input, output including hidden thinking), or None when it reports none."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    try:
        tokens_in = int(getattr(usage, "prompt_token_count", 0) or 0)
        out = int(getattr(usage, "candidates_token_count", 0) or 0) + int(getattr(usage, "thoughts_token_count", 0) or 0)
        cached = int(getattr(usage, "cached_content_token_count", 0) or 0)     # part of `in` served from the provider's cache
    except (TypeError, ValueError):
        return None
    return {"in": tokens_in, "out": out, "cached": cached} if (tokens_in or out) else None


def in_context(fn: Callable[..., Any]) -> Callable[..., Any]:
    """
    `fn` wrapped so it runs in a copy of the CURRENT context. Worker threads do not inherit it, so work handed to a thread
    pool should be wrapped with this for its model calls to count towards the turn.
    """
    ctx = contextvars.copy_context()
    return lambda *a, **kw: ctx.copy().run(fn, *a, **kw)
