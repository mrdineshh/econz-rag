"""
src/utils/stage_timing.py

Per-turn timing that only observes. For one conversational turn it records
  * how long the turn spent in each pipeline stage (the stages the UI shows: understanding, retrieving, checking,
    searching, generating, drafting), and
  * every model call: what kind (generate / stream / embed), how long, and which function made it.

Nothing here changes what the pipeline does. With no trace running every function is a cheap no-op, so code that is
used outside a turn (scripts, tests, ingestion) is unaffected. No prompt or answer text is ever recorded.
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

    def _close_stage(self, now: float) -> None:
        if self._stage is not None:
            self.stages_ms[self._stage] = self.stages_ms.get(self._stage, 0.0) + (now - self._stage_started) * 1000.0

    def mark_stage(self, name: str) -> None:
        with self._lock:
            now = time.perf_counter()
            self._close_stage(now)
            self._stage, self._stage_started = name, now

    def record_call(self, kind: str, ms: float, model: str, caller: str, ok: bool, first_ms: Optional[float] = None) -> None:
        entry = {"kind": kind, "ms": round(ms, 1), "model": model, "caller": caller, "ok": ok}
        if first_ms is not None:
            entry["first_chunk_ms"] = round(first_ms, 1)
        with self._lock:
            self.calls.append(entry)

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            now = time.perf_counter()
            self._close_stage(now)
            self._stage = None
            by_caller: Dict[str, Dict[str, Any]] = {}
            for c in self.calls:
                agg = by_caller.setdefault(c["caller"], {"n": 0, "ms": 0.0, "failed": 0})
                agg["n"] += 1
                agg["ms"] = round(agg["ms"] + c["ms"], 1)
                agg["failed"] += 0 if c["ok"] else 1
            generate = [c for c in self.calls if c["kind"] != "embed"]
            embed = [c for c in self.calls if c["kind"] == "embed"]
            return {
                "total_ms": round((now - self.started) * 1000.0, 1),
                "stages_ms": {k: round(v, 1) for k, v in self.stages_ms.items()},
                "llm_calls": len(generate),
                "llm_ms": round(sum(c["ms"] for c in generate), 1),
                "embed_calls": len(embed),
                "embed_ms": round(sum(c["ms"] for c in embed), 1),
                "failed_calls": sum(1 for c in self.calls if not c["ok"]),
                "by_caller": by_caller,
            }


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


def record_call(kind: str, ms: float, model: str, caller: str, ok: bool = True, first_ms: Optional[float] = None) -> None:
    trace = _CURRENT.get()
    if trace is not None:
        trace.record_call(kind, ms, model, caller, ok, first_ms)


def in_context(fn: Callable[..., Any]) -> Callable[..., Any]:
    """
    `fn` wrapped so it runs in a copy of the CURRENT context. Worker threads do not inherit it, so work handed to a thread
    pool should be wrapped with this for its model calls to count towards the turn.
    """
    ctx = contextvars.copy_context()
    return lambda *a, **kw: ctx.copy().run(fn, *a, **kw)
