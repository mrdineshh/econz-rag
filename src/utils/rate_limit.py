"""
src/utils/rate_limit.py

Per-user request limits for the endpoints that call the language model. One chat message costs
several Gemini calls, so without a limit a single user (or a stuck client in a retry loop) can burn
the quota and the budget for everybody.

Two limits per bucket: a short sliding window (bursts) and a rolling 24 hours (total spend). Both
are env-tunable; set a limit to 0 to switch it off.

  RATE_LIMIT_CHAT_PER_MIN      chat / generate / stream       default 12
  RATE_LIMIT_CHAT_PER_DAY      chat / generate / stream       default 400
  RATE_LIMIT_REVISE_PER_MIN    revising a deliverable         default 20
  RATE_LIMIT_REVISE_PER_DAY    revising a deliverable         default 400
  RATE_LIMIT_ATTACH_PER_MIN    reading an attached file       default 20
  RATE_LIMIT_ATTACH_PER_DAY    reading an attached file       default 400
  RATE_LIMIT_BUG_PER_MIN       submitting a bug report        default 5
  RATE_LIMIT_BUG_PER_DAY       submitting a bug report        default 40

Counts are kept in this process. On Cloud Run each instance counts separately, so the effective
limit is (limit x instances); the bound is still finite, which is what protects the budget.
"""
from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict, deque
from typing import Deque, Tuple

_MINUTE = 60.0
_DAY = 86400.0
_MAX_TRACKED_USERS = 5000


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


class RateLimitExceeded(Exception):
    def __init__(self, retry_after: int, scope: str):
        super().__init__(scope)
        self.retry_after = max(1, int(retry_after))
        self.scope = scope          # "minute" | "day"


class RateLimiter:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._hits: "OrderedDict[Tuple[str, str], Deque[float]]" = OrderedDict()

    @staticmethod
    def limits(bucket: str) -> Tuple[int, int]:
        prefix = {"revise": "RATE_LIMIT_REVISE", "attach": "RATE_LIMIT_ATTACH", "bug": "RATE_LIMIT_BUG"}.get(
            bucket, "RATE_LIMIT_CHAT")
        per_min, per_day = {"revise": (20, 400), "attach": (20, 400), "bug": (5, 40)}.get(bucket, (12, 400))
        return (_env_int(f"{prefix}_PER_MIN", per_min), _env_int(f"{prefix}_PER_DAY", per_day))

    def check(self, uid: str, bucket: str) -> None:
        """Count one request for `uid`; raise RateLimitExceeded when over either limit."""
        per_min, per_day = self.limits(bucket)
        now = self._clock()
        key = (uid, bucket)
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                hits = self._hits[key] = deque()
                while len(self._hits) > _MAX_TRACKED_USERS:
                    self._hits.popitem(last=False)
            self._hits.move_to_end(key)
            while hits and now - hits[0] > _DAY:
                hits.popleft()
            if per_day and len(hits) >= per_day:
                raise RateLimitExceeded(_DAY - (now - hits[0]), "day")
            if per_min:
                recent = [t for t in hits if now - t <= _MINUTE]
                if len(recent) >= per_min:
                    raise RateLimitExceeded(_MINUTE - (now - recent[0]), "minute")
            hits.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


_LIMITER = RateLimiter()


def get_rate_limiter() -> RateLimiter:
    return _LIMITER


MESSAGES = {
    "minute": "You're sending requests too quickly. Please wait a moment and try again.",
    "day": "You've reached today's usage limit. Please try again tomorrow.",
}


def message_for(exc: RateLimitExceeded) -> str:
    return MESSAGES.get(exc.scope, MESSAGES["minute"])
