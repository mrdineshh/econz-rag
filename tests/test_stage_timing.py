"""
tests/test_stage_timing.py

Per-turn timing only observes: it must record where a turn spent its time and every model call, never change what the
pipeline does, never record prompt or answer text, and do nothing when no turn is running.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from src.conversation import conversational_pipeline as cp
from src.conversation.conversation_models import ConversationResponse, ResolvedQuery, TurnIntent
from src.utils import stage_timing
from src.utils.gemini_client import _TimedClient


class _FakeModels:
    def __init__(self):
        self.calls = []

    def generate_content(self, **kw):
        self.calls.append(("generate", kw))
        if kw.get("contents") == "boom":
            raise RuntimeError("model down")
        return SimpleNamespace(text="the answer")

    def embed_content(self, **kw):
        self.calls.append(("embed", kw))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1])])

    def generate_content_stream(self, **kw):
        yield SimpleNamespace(text="a")
        yield SimpleNamespace(text="b")

    def list_models(self):                          # something the wrapper does not know about
        return ["m1"]


def _client():
    raw = SimpleNamespace(models=_FakeModels(), other="kept")
    return _TimedClient(raw), raw


@pytest.fixture(autouse=True)
def _no_leftover_trace():
    stage_timing.finish_trace()
    yield
    stage_timing.finish_trace()


# ── the trace ────────────────────────────────────────────────────────────────

def test_time_is_split_between_the_stages_that_were_entered():
    stage_timing.start_trace()
    stage_timing.mark_stage("understanding"); time.sleep(0.03)
    stage_timing.mark_stage("retrieving"); time.sleep(0.03)
    stage_timing.mark_stage("understanding"); time.sleep(0.02)      # a stage entered twice adds up
    summary = stage_timing.finish_trace()
    assert set(summary["stages_ms"]) == {"understanding", "retrieving"}
    assert summary["stages_ms"]["understanding"] >= 45 and summary["stages_ms"]["retrieving"] >= 25
    assert summary["total_ms"] >= sum(summary["stages_ms"].values()) - 1


def test_nothing_happens_and_nothing_breaks_when_no_turn_is_running():
    stage_timing.mark_stage("x")
    stage_timing.record_call("generate", 5, "m", "a.b")
    assert stage_timing.finish_trace() == {}


# ── model calls ──────────────────────────────────────────────────────────────

def test_model_calls_are_counted_with_their_caller_and_the_result_is_untouched():
    client, raw = _client()
    stage_timing.start_trace()

    def my_stage():
        return client.models.generate_content(model="gemini-x", contents="secret prompt text")

    out = my_stage()
    client.models.embed_content(model="emb", contents=["q"])
    summary = stage_timing.finish_trace()
    assert out.text == "the answer" and raw.models.calls[0][1]["contents"] == "secret prompt text"     # passed through unchanged
    assert summary["llm_calls"] == 1 and summary["embed_calls"] == 1
    assert any(name.endswith(".my_stage") for name in summary["by_caller"])
    assert "secret prompt text" not in str(summary) and "the answer" not in str(summary)               # no content is recorded


def test_tokens_are_counted_per_call_and_cost_appears_only_when_prices_are_configured(monkeypatch):
    class Models(_FakeModels):
        def generate_content(self, **kw):
            return SimpleNamespace(text="x", usage_metadata=SimpleNamespace(prompt_token_count=1000, candidates_token_count=200,
                                                                            thoughts_token_count=50))
    client = _TimedClient(SimpleNamespace(models=Models()))
    monkeypatch.delenv("GEMINI_PRICE_INPUT_PER_MTOK", raising=False)
    monkeypatch.delenv("GEMINI_PRICE_OUTPUT_PER_MTOK", raising=False)
    stage_timing.start_trace()
    client.models.generate_content(model="m", contents="x")
    client.models.generate_content(model="m", contents="y")
    summary = stage_timing.finish_trace()
    assert summary["tokens_in"] == 2000 and summary["tokens_out"] == 500             # hidden thinking tokens count as output
    assert summary["estimated_cost_usd"] is None                                      # no price is built in
    (caller,) = summary["by_caller"].values()
    assert caller["tokens_in"] == 2000 and caller["n"] == 2

    monkeypatch.setenv("GEMINI_PRICE_INPUT_PER_MTOK", "0.30")
    monkeypatch.setenv("GEMINI_PRICE_OUTPUT_PER_MTOK", "2.50")
    stage_timing.start_trace()
    client.models.generate_content(model="m", contents="x")
    assert stage_timing.finish_trace()["estimated_cost_usd"] == round((1000 * 0.30 + 250 * 2.50) / 1_000_000, 6)


def test_cached_input_tokens_are_counted_and_billed_at_the_cached_price_only_when_it_is_set(monkeypatch):
    class Models(_FakeModels):
        def generate_content(self, **kw):
            return SimpleNamespace(text="x", usage_metadata=SimpleNamespace(prompt_token_count=3000, candidates_token_count=100,
                                                                            thoughts_token_count=0, cached_content_token_count=2500))
    client = _TimedClient(SimpleNamespace(models=Models()))
    monkeypatch.setenv("GEMINI_PRICE_INPUT_PER_MTOK", "1.00")
    monkeypatch.setenv("GEMINI_PRICE_OUTPUT_PER_MTOK", "4.00")
    monkeypatch.delenv("GEMINI_PRICE_CACHED_INPUT_PER_MTOK", raising=False)
    stage_timing.start_trace()
    client.models.generate_content(model="m", contents="x")
    summary = stage_timing.finish_trace()
    assert summary["tokens_in"] == 3000 and summary["tokens_in_cached"] == 2500
    assert summary["estimated_cost_usd"] == round((3000 * 1.00 + 100 * 4.00) / 1_000_000, 6)      # no cached price: upper bound
    monkeypatch.setenv("GEMINI_PRICE_CACHED_INPUT_PER_MTOK", "0.10")
    stage_timing.start_trace()
    client.models.generate_content(model="m", contents="x")
    assert stage_timing.finish_trace()["estimated_cost_usd"] == round((500 * 1.00 + 2500 * 0.10 + 100 * 4.00) / 1_000_000, 6)


def test_a_response_without_usage_counts_no_tokens():
    client, _ = _client()
    stage_timing.start_trace()
    client.models.generate_content(model="m", contents="x")
    summary = stage_timing.finish_trace()
    assert summary["tokens_in"] == 0 and summary["tokens_out"] == 0 and summary["llm_calls"] == 1


def test_a_failing_call_is_recorded_and_still_raises():
    client, _ = _client()
    stage_timing.start_trace()
    with pytest.raises(RuntimeError):
        client.models.generate_content(model="m", contents="boom")
    summary = stage_timing.finish_trace()
    assert summary["failed_calls"] == 1 and summary["llm_calls"] == 1


def test_a_streamed_call_is_recorded_once_it_has_been_read_and_keeps_its_chunks():
    client, _ = _client()
    stage_timing.start_trace()
    assert [c.text for c in client.models.generate_content_stream(model="m", contents="x")] == ["a", "b"]
    summary = stage_timing.finish_trace()
    assert summary["llm_calls"] == 1


def test_everything_else_on_the_client_passes_straight_through():
    client, _ = _client()
    assert client.other == "kept" and client.models.list_models() == ["m1"]


def test_calls_made_in_worker_threads_count_towards_the_turn_when_wrapped():
    client, _ = _client()
    stage_timing.start_trace()
    task = stage_timing.in_context(lambda: client.models.generate_content(model="m", contents="x"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda _: task(), range(3)))
    assert stage_timing.finish_trace()["llm_calls"] == 3


# ── the turn ─────────────────────────────────────────────────────────────────

def _response():
    resolved = ResolvedQuery(original_user_query="q", standalone_query="q", turn_intent=TurnIntent.NEW_QUERY)
    return ConversationResponse(conversation_id="c", turn_id=1, user_query="q", resolved_query=resolved, grounded_response=None)


def test_a_turn_carries_its_timing_and_logs_one_line(monkeypatch, capsys):
    def fake_unlocked(**kw):
        stage_timing.mark_stage("retrieving")
        time.sleep(0.01)
        stage_timing.record_call("generate", 12.0, "m", "x.y")
        return _response()

    monkeypatch.setattr(cp, "_process_conversation_turn_unlocked", fake_unlocked)
    monkeypatch.setattr(cp, "get_conversation_store", lambda: __import__("src.conversation.conversation_store", fromlist=["x"]).InMemoryConversationStore())
    resp = cp.process_conversation_turn("hello there", "conv-t")
    assert resp.trace["llm_calls"] == 1 and "retrieving" in resp.trace["stages_ms"] and "queued" in resp.trace["stages_ms"]
    line = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[turn_trace]")]
    assert len(line) == 1 and "hello there" not in line[0]


def test_a_failing_turn_still_closes_its_trace(monkeypatch):
    def boom(**kw):
        raise RuntimeError("pipeline broke")

    monkeypatch.setattr(cp, "_process_conversation_turn_unlocked", boom)
    monkeypatch.setattr(cp, "get_conversation_store", lambda: __import__("src.conversation.conversation_store", fromlist=["x"]).InMemoryConversationStore())
    with pytest.raises(RuntimeError):
        cp.process_conversation_turn("hello", "conv-t2")
    assert stage_timing.current() is None            # nothing is left running for the next turn
