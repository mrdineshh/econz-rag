"""
src/health/analyst.py

An AI explanation of a problem, and a fix prompt ready to paste into a coding assistant. At most DAILY_LIMIT automatic analyses a day.
Only the redacted record is sent to the model. Nothing is changed by it.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from src.config import cfg
from src.health import store
from src.health.redact import redact

DAILY_LIMIT = 10

_PROMPT = """You help an administrator of "Repository AI", an internal sales assistant: a React (Vite) web app, a Python FastAPI server on Google
Cloud Run, Cloud SQL (PostgreSQL), an embedded Qdrant search index, a Google Cloud Storage bucket and Gemini models.
A problem was recorded by the app's own monitoring. Explain it briefly and plainly, and write a prompt a developer can paste into a coding
assistant to investigate and fix it. Use only what the record says: do not invent file names, causes or facts. Say when the cause is uncertain.

Reply with JSON only: {{"explanation": "2 to 4 short sentences: what happened, the likely cause, who is affected", "fix_prompt": "the prompt"}}

The record (private details already removed):
source: {source}
kind: {kind}
severity: {severity}
title: {title}
times: {hits}, people affected: {users}, came back after being fixed: {reopened}
last clicks: {clicks}
details:
{detail}
"""


def used_today() -> int:
    day, _, count = store.get_meta("ai_used").partition(":")
    return int(count or 0) if day == store.today() else 0


def _ask(prompt: str) -> str:
    from google.genai import types

    from src.utils.gemini_client import get_gemini_client
    response = get_gemini_client().models.generate_content(
        model=cfg.UTILITY_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2, max_output_tokens=1200),
    )
    return response.text or ""


def explain(issue: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Write and store the explanation. Returns it, or None when the model gave nothing usable."""
    prompt = _PROMPT.format(source=issue["source"], kind=issue["kind"], severity=issue["severity"], title=redact(issue["title"], 200),
                            hits=issue["hits"], users=issue["users"], reopened=issue["reopened"],
                            clicks=" > ".join(issue.get("clicks") or []) or "none", detail=redact(issue["detail"], 2500) or "(none)")
    try:
        data = json.loads(_ask(prompt))
        text, fix = redact(data.get("explanation"), 1200).strip(), redact(data.get("fix_prompt"), 3000).strip()
    except Exception as exc:
        print(f"[health] no explanation ({type(exc).__name__}: {exc})")
        return None
    if not text or not fix:
        return None
    store.save_analysis(issue["id"], text, fix)
    return {"ai_text": text, "ai_fix": fix}


def explain_pending() -> int:
    """Automatic analyses for serious open problems, within today's limit."""
    used = used_today()
    done = 0
    for issue in store.issues_without_analysis(max(0, DAILY_LIMIT - used)):
        used += 1
        store.set_meta("ai_used", f"{store.today()}:{used}")
        if explain(issue):
            done += 1
    return done
