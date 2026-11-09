"""
api/links.py

Short-lived, user-bound signed tokens for file links.

Browsers open downloads / source documents with plain links (window.open, <a href>) that cannot
carry an Authorization header. Instead of leaving those routes public, the authenticated API
issues a link containing a token that is bound to the user, the kind of resource and the exact
filename, and expires after a few minutes.

Secret: LINK_SIGNING_SECRET (preferred) or DRIVE_TOKEN_ENCRYPTION_KEY. With neither set a random
per-process secret is used, which is safe but means links stop working after a restart and do not
work across multiple instances — a warning is logged so deployments configure the env var.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import time
from typing import Optional

_PROCESS_SECRET = secrets.token_bytes(32)
_warned = False


def _secret() -> bytes:
    global _warned
    configured = os.environ.get("LINK_SIGNING_SECRET") or os.environ.get("DRIVE_TOKEN_ENCRYPTION_KEY")
    if configured:
        return hashlib.sha256(f"econz-link|{configured}".encode()).digest()
    if not _warned:
        print("[links] LINK_SIGNING_SECRET is not set: using a per-process secret "
              "(download links will not survive a restart or work across instances).")
        _warned = True
    return _PROCESS_SECRET


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(payload: bytes) -> bytes:
    return hmac.new(_secret(), payload, hashlib.sha256).digest()


def make_link_token(uid: str, kind: str, filename: str, ttl_seconds: int = 300) -> str:
    payload = f"{uid}\n{kind}\n{filename}\n{int(time.time()) + ttl_seconds}".encode()
    return f"{_b64(payload)}.{_b64(_sign(payload))}"


def verify_link_token(token: Optional[str], kind: str, filename: str) -> Optional[str]:
    """Return the uid the token was issued to, or None if it is invalid, expired, or for another file."""
    if not token or "." not in token:
        return None
    try:
        payload_b64, sig_b64 = token.split(".", 1)
        payload = _unb64(payload_b64)
        if not hmac.compare_digest(_sign(payload), _unb64(sig_b64)):
            return None
        uid, tok_kind, tok_name, exp = payload.decode().split("\n")
        if tok_kind != kind or tok_name != filename or int(exp) < time.time():
            return None
        return uid
    except Exception:
        return None
