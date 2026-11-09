"""
src/utils/gemini_client.py

Provides a shared thread-safe singleton for the Google GenAI client.
Maintains persistent HTTP keep-alive connections to eliminate TLS/handshake latency
on repeated embedding and generation calls.
"""

import os
import threading
from google import genai

# Load .env in case this module is imported before the server/app loads it
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv()
except ImportError:
    pass

def thinking_kwargs() -> dict:
    """
    Generation-config fragment that switches off the model's hidden "thinking" phase.

    Gemini 2.5 Flash thinks by default, which made a one-slide JSON call take ~11 s instead of ~3.5 s
    (a full deck ~22 s). Our prompts are fully specified and every output is validated afterwards, so
    the extra reasoning buys nothing. LLM_THINKING_BUDGET=-1 restores the model default; a positive
    number sets a token budget. Only applied to Flash models (Pro cannot disable thinking).
    """
    from src.config import cfg
    budget = cfg.LLM_THINKING_BUDGET
    if budget < 0 or "flash" not in str(cfg.GENERATION_MODEL).lower():
        return {}
    return {"thinking_config": {"thinking_budget": budget}}


_client_lock = threading.Lock()
_cached_client = None


def get_gemini_client() -> genai.Client:
    """
    Returns a thread-safe cached genai.Client instance.
    Initializes once per process lifecycle.
    """
    global _cached_client
    if _cached_client is not None:
        return _cached_client

    with _client_lock:
            raw_key = os.environ.get("GEMINI_API_KEY", "")
            api_key = raw_key.strip().lstrip("\ufeff")
            if not api_key:
                raise EnvironmentError("GEMINI_API_KEY environment variable is not set.")
            _cached_client = genai.Client(api_key=api_key)

    return _cached_client
