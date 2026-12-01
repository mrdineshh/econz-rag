"""
src/health/redact.py

Takes passwords, tokens, keys and email addresses out of anything kept for system health.
"""
from __future__ import annotations

import re

_RULES = (
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S), "[private key]"),
    (re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp|https?)(?:\+\w+)?://[^\s/:@]+:[^\s/@]+@", re.I), "[address with password]@"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.I), "Bearer [token]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\b"), "[token]"),
    (re.compile(r"\b(?:AIza[0-9A-Za-z_-]{30,}|ya29\.[0-9A-Za-z_-]{20,}|GOCSPX-[0-9A-Za-z_-]{16,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[0-9A-Za-z]{30,})"), "[key]"),
    (re.compile(r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|authorization|cookie)(\s*[=:]\s*|\"\s*:\s*\")([^\s\"',;&]{3,})"), r"\1\2[removed]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[email]"),
    (re.compile(r"([?&](?:token|key|sig|signature|code|X-Goog-Signature)=)[^&\s]+", re.I), r"\1[removed]"),
)


def redact(text: object, limit: int = 2000) -> str:
    value = str(text or "")[: limit * 3]
    for pattern, replacement in _RULES:
        value = pattern.sub(replacement, value)
    return value[:limit]


_IDS = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b|\b[0-9a-f]{16,}\b|\b[sS]_[A-Za-z0-9_-]{8,}\b", re.I)


def normalise(text: str) -> str:
    """The same problem must group however its numbers and ids differ."""
    value = _IDS.sub("ID", redact(text, 400))
    return re.sub(r"\d+", "N", " ".join(value.split())).lower()[:240]
