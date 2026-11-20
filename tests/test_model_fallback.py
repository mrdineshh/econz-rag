"""
tests/test_model_fallback.py

The fallback model is for FAILED calls only: rate limit, server error, timeout, connection error, a retired model.
It is never used because an answer looks weak, and never for a request that would fail on any model.
"""
import pytest

from src.utils.gemini_client import _TimedModels, fallback_kwargs, is_service_failure


class ApiError(Exception):
    def __init__(self, code, message="boom"):
        super().__init__(message)
        self.code = code


class FakeModels:
    """Records every call; `plan` says what each successive call does: an exception to raise or a value to return."""

    def __init__(self, plan):
        self.plan, self.calls = list(plan), []

    def _next(self, kwargs):
        self.calls.append(kwargs)
        step = self.plan.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    def generate_content(self, *args, **kwargs):
        return self._next(kwargs)

    def embed_content(self, *args, **kwargs):
        return self._next(kwargs)

    def generate_content_stream(self, *args, **kwargs):
        self.calls.append(kwargs)
        step = self.plan.pop(0)

        def gen():
            for item in step:
                if isinstance(item, BaseException):
                    raise item
                yield item
        return gen()


@pytest.fixture(autouse=True)
def _models(monkeypatch):
    monkeypatch.setenv("GEMINI_GENERATION_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_UTILITY_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash")
    monkeypatch.delenv("MODEL_FALLBACK", raising=False)


def _call(models, model="gemini-2.5-flash-lite", **kw):
    return _TimedModels(models).generate_content(model=model, contents="hi", config={"temperature": 0.0}, **kw)


# ── what counts as a failure ──────────────────────────────────────────────────

@pytest.mark.parametrize("exc", [ApiError(429), ApiError(500), ApiError(503), ApiError(504), ApiError(404), TimeoutError("t"), ConnectionError("c")])
def test_a_service_failure_is_a_failure(exc):
    assert is_service_failure(exc)


@pytest.mark.parametrize("exc", [ApiError(400), ApiError(401), ApiError(403), ValueError("bad json"), KeyError("x"), RuntimeError("empty answer")])
def test_a_bad_request_or_a_code_error_is_not(exc):
    assert not is_service_failure(exc)


# ── a call that works never touches the fallback ──────────────────────────────

def test_a_successful_call_is_not_repeated_and_not_switched():
    models = FakeModels(["answer"])
    assert _call(models) == "answer"
    assert [c["model"] for c in models.calls] == ["gemini-2.5-flash-lite"]


def test_a_weak_or_empty_answer_never_triggers_the_fallback():
    models = FakeModels([""])
    assert _call(models) == "" and len(models.calls) == 1


# ── a failed call is retried once, on the fallback model ──────────────────────

def test_a_rate_limited_call_is_retried_once_on_the_fallback_model():
    models = FakeModels([ApiError(429), "from fallback"])
    assert _call(models) == "from fallback"
    assert [c["model"] for c in models.calls] == ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
    assert models.calls[1]["contents"] == "hi"                                      # the same request


def test_when_the_fallback_fails_too_the_caller_sees_the_original_failure():
    first = ApiError(503, "first")
    models = FakeModels([first, ApiError(503, "second")])
    with pytest.raises(ApiError) as caught:
        _call(models)
    assert caught.value is first and len(models.calls) == 2                          # one retry, no more


def test_a_bad_request_is_raised_without_trying_another_model():
    models = FakeModels([ApiError(400), "never"])
    with pytest.raises(ApiError):
        _call(models)
    assert len(models.calls) == 1


def test_a_call_already_on_the_fallback_model_is_not_retried_on_itself():
    models = FakeModels([ApiError(503), "never"])
    with pytest.raises(ApiError):
        _call(models, model="gemini-2.5-flash")
    assert len(models.calls) == 1


def test_models_prefix_is_ignored_when_comparing():
    models = FakeModels([ApiError(503), "never"])
    with pytest.raises(ApiError):
        _call(models, model="models/gemini-2.5-flash")
    assert len(models.calls) == 1


def test_the_kill_switch_turns_it_off(monkeypatch):
    monkeypatch.setenv("MODEL_FALLBACK", "false")
    models = FakeModels([ApiError(503), "never"])
    with pytest.raises(ApiError):
        _call(models)
    assert len(models.calls) == 1


def test_embeddings_are_never_switched_to_another_model():
    assert fallback_kwargs({"model": "models/gemini-embedding-001"}, ApiError(503)) is None
    models = FakeModels([ApiError(503), "never"])
    with pytest.raises(ApiError):
        _TimedModels(models).embed_content(model="models/gemini-embedding-001", contents="x")
    assert len(models.calls) == 1


def test_the_thinking_setting_follows_the_model_it_is_sent_to(monkeypatch):
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")           # a 3.x model rejects a thinking budget
    kwargs = {"model": "gemini-2.5-flash", "config": {"temperature": 0.0, "thinking_config": {"thinking_budget": 0}}}
    alt = fallback_kwargs(kwargs, ApiError(429))
    assert alt["model"] == "gemini-3.5-flash-lite" and "thinking_config" not in alt["config"] and alt["config"]["temperature"] == 0.0
    assert kwargs["config"]["thinking_config"] == {"thinking_budget": 0}            # the original request is untouched


# ── streaming ─────────────────────────────────────────────────────────────────

def test_a_stream_that_fails_before_any_text_moves_to_the_fallback():
    models = FakeModels([[ApiError(503)], ["a", "b"]])
    out = list(_TimedModels(models).generate_content_stream(model="gemini-2.5-flash-lite", contents="hi"))
    assert out == ["a", "b"] and [c["model"] for c in models.calls] == ["gemini-2.5-flash-lite", "gemini-2.5-flash"]


def test_a_stream_that_fails_after_text_was_sent_is_not_restarted():
    models = FakeModels([["a", ApiError(503)], ["never"]])
    got = []
    with pytest.raises(ApiError):
        for chunk in _TimedModels(models).generate_content_stream(model="gemini-2.5-flash-lite", contents="hi"):
            got.append(chunk)
    assert got == ["a"] and len(models.calls) == 1                                  # no duplicated or mixed text
