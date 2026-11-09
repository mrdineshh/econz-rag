"""
src/utils/gemini_client.py

Provides a shared thread-safe singleton for the Google GenAI client.
Maintains persistent HTTP keep-alive connections to eliminate TLS/handshake latency
on repeated embedding and generation calls.
"""

import os
import sys
import threading
import time
from google import genai

from src.utils import stage_timing

# Load .env in case this module is imported before the server/app loads it
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv()
except ImportError:
    pass

def thinking_kwargs(model: "str | None" = None) -> dict:
    """
    Generation-config fragment that switches off the model's hidden "thinking" phase.

    Gemini 2.5 Flash thinks by default, which made a one-slide JSON call take ~11 s instead of ~3.5 s
    (a full deck ~22 s). Our prompts are fully specified and every output is validated afterwards, so
    the extra reasoning buys nothing. LLM_THINKING_BUDGET=-1 restores the model default; a positive
    number sets a token budget. Only applied to Gemini 2.5 Flash models: Pro cannot disable thinking, and the newer
    3.x models reject a thinking budget (HTTP 400: found when trying gemini-3.5-flash-lite), so they get no setting.

    `model` is the model the call is for (default: the generation model), so a call that uses another model, such as the
    utility model for the small classification calls, gets the setting that suits THAT model.
    """
    from src.config import cfg
    budget = cfg.LLM_THINKING_BUDGET
    name = str(model or cfg.GENERATION_MODEL).lower().removeprefix("models/")
    if budget < 0 or "flash" not in name or not name.startswith("gemini-2.5"):
        return {}
    return {"thinking_config": {"thinking_budget": budget}}


def _caller_name(depth: int = 2) -> str:
    """module.function of whoever called the model (for the per-turn timing report; never any prompt text)."""
    try:
        frame = sys._getframe(depth)
        return f"{frame.f_globals.get('__name__', '?')}.{frame.f_code.co_name}"
    except Exception:
        return "?"


class _TimedModels:
    """The client's `models` with every call timed for the per-turn trace. Behaviour is otherwise untouched."""

    def __init__(self, models) -> None:
        self._models = models

    def __getattr__(self, name):          # anything else is passed straight through
        return getattr(self._models, name)

    def _run(self, kind: str, fn, args, kwargs, caller: str):
        started = time.perf_counter()
        try:
            result = fn(*args, **kwargs)
        except Exception:
            stage_timing.record_call(kind, (time.perf_counter() - started) * 1000.0, str(kwargs.get("model", "")), caller, ok=False)
            raise
        stage_timing.record_call(kind, (time.perf_counter() - started) * 1000.0, str(kwargs.get("model", "")), caller,
                                 tokens=stage_timing.tokens_of(result))
        return result

    def generate_content(self, *args, **kwargs):
        return self._run("generate", self._models.generate_content, args, kwargs, _caller_name())

    def embed_content(self, *args, **kwargs):
        return self._run("embed", self._models.embed_content, args, kwargs, _caller_name())

    def generate_content_stream(self, *args, **kwargs):
        caller, model = _caller_name(), str(kwargs.get("model", ""))
        started = time.perf_counter()
        inner = self._models.generate_content_stream(*args, **kwargs)

        def _timed():
            first, ok, last = None, True, None
            try:
                for chunk in inner:
                    if first is None:
                        first = (time.perf_counter() - started) * 1000.0
                    last = chunk                    # the final chunk carries the usage
                    yield chunk
            except Exception:
                ok = False
                raise
            finally:
                stage_timing.record_call("stream", (time.perf_counter() - started) * 1000.0, model, caller, ok, first,
                                         tokens=stage_timing.tokens_of(last))

        return _timed()


class _TimedClient:
    """The shared genai client, with its model calls timed. `client.models.generate_content(...)` is unchanged."""

    def __init__(self, client) -> None:
        self._client = client
        self.models = _TimedModels(client.models)

    def __getattr__(self, name):
        return getattr(self._client, name)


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
            _cached_client = _TimedClient(genai.Client(api_key=api_key))

    return _cached_client
