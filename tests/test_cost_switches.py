"""
tests/test_cost_switches.py

Cost and speed changes, each behind a switch whose DEFAULT leaves behaviour as it was:
  * SMALL_TALK_SHORTCUT   a bare greeting / thanks / goodbye is answered with no model call
  * DIRECTOR_LLM          off: the rule-based retrieval plan is used instead of a model call
  * CAPABILITY_CONFIRM_LOOKS   how many sceptical reviews an idea gets (3 by default; 1 = one review, temperature 0)
  * GEMINI_UTILITY_MODEL  a model for the small classification / judging calls (default: the generation model)
  * embeddings            the batch path shares the cache and its calls appear in the turn's timing
Real model calls are errors in tests (tests/conftest.py), so a test that passes here proves no model was used.
"""
import json
from types import SimpleNamespace

import pytest

from src.config import cfg
from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_models import ConversationResponse
from src.conversation.conversation_store import InMemoryConversationStore
from src.conversation.conversational_pipeline import process_conversation_turn
from src.generation import capability_ideas as ci
from src.generation.scope_gate import check_scope
from src.retrieval import query_director as qd
from src.retrieval import query_embedder as qe
from tests.test_capability_ideas import PLAN, REQUEST, _fake_model, _search


# ── small talk ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["model", "rules"])
def test_a_bare_greeting_is_understood_without_the_model(monkeypatch, mode):
    monkeypatch.setenv("UNDERSTANDING_MODE", mode)
    result = qua.understand_query("hi there")
    assert result.category == qua.QueryCategory.CHAT and result.source == "small_talk" and "Econz Intelligence" in result.chat_response


def test_a_whole_turn_of_small_talk_makes_no_model_call(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "model")
    response = process_conversation_turn("thanks, that helps", "conv-st", store=InMemoryConversationStore())
    assert isinstance(response, ConversationResponse) and response.grounded_response.intent == "CHAT"
    assert "welcome" in response.grounded_response.sections[0].claims[0].text.lower()
    assert response.trace["llm_calls"] == 0 and response.trace["embed_calls"] == 0


def test_a_request_after_the_greeting_still_reaches_the_understanding_step(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "rules")
    result = qua.understand_query("hi, give me the use cases for banking")
    assert result.source != "small_talk" and result.category != qua.QueryCategory.CHAT


def test_with_the_shortcut_off_a_greeting_takes_the_old_path(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "rules")
    monkeypatch.setenv("SMALL_TALK_SHORTCUT", "false")
    result = qua.understand_query("hi")
    assert result.source == "fast_path" and result.chat_response == ""          # the reply is written by the model afterwards


# ── retrieval planner ────────────────────────────────────────────────────────

def test_the_model_planner_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(qd, "plan_retrieval_rules", lambda q: None)             # no rule plan: this is where the model was used
    monkeypatch.setattr(qd, "_call_director_llm", lambda q: pytest.fail("the model planner was called"))
    monkeypatch.setenv("DIRECTOR_LLM", "false")
    plan = qd.direct_query("an unusual question the rules do not recognise")
    assert plan.retrieval_mode and plan.search_queries or plan.semantic_query       # a usable rule-based plan came back


def test_the_model_planner_is_still_used_by_default(monkeypatch, capsys):
    monkeypatch.setattr(qd, "plan_retrieval_rules", lambda q: None)
    called = []
    monkeypatch.setattr(qd, "_call_director_llm", lambda q: (called.append(q), (_ for _ in ()).throw(RuntimeError("x")))[1])
    qd.direct_query("an unusual question the rules do not recognise")
    assert called                                                                  # default: the model planner is asked first


# ── ideas reviewers ──────────────────────────────────────────────────────────

def _confirm_calls(calls):
    return sum(1 for c in calls if c.startswith("You are a sceptical reviewer"))


JUDGE = {"verdict": "IDEAS", "relevant_doc_ids": ["RET-004"], "reasoning": "x"}


def test_one_review_by_default(monkeypatch):
    # (the default was 3 until the measured run showed one review keeps every ideas / refusal case clean)
    monkeypatch.delenv("CAPABILITY_CONFIRM_LOOKS", raising=False)
    calls = _fake_model(monkeypatch, PLAN, JUDGE)
    pkg, match = ci.find_capability_evidence(REQUEST, _search)
    assert _confirm_calls(calls) == 1 and cfg.CAPABILITY_CONFIRM_LOOKS == 1 and match.found and pkg is not None


def test_three_independent_reviews_when_set_to_three(monkeypatch):
    monkeypatch.setenv("CAPABILITY_CONFIRM_LOOKS", "3")
    calls = _fake_model(monkeypatch, PLAN, JUDGE)
    ci.find_capability_evidence(REQUEST, _search)
    assert _confirm_calls(calls) == 3


def test_a_single_review_still_blocks_what_it_does_not_confirm(monkeypatch):
    monkeypatch.setenv("CAPABILITY_CONFIRM_LOOKS", "1")
    _fake_model(monkeypatch, PLAN, JUDGE, confirm=[])
    assert ci.find_capability_evidence(REQUEST, _search)[0] is None


def test_a_nonsense_number_of_reviews_falls_back_to_the_safe_minimum(monkeypatch):
    monkeypatch.setenv("CAPABILITY_CONFIRM_LOOKS", "0")
    assert cfg.CAPABILITY_CONFIRM_LOOKS == 1
    monkeypatch.setenv("CAPABILITY_CONFIRM_LOOKS", "lots")
    assert cfg.CAPABILITY_CONFIRM_LOOKS == 1


# ── the utility model ────────────────────────────────────────────────────────

def _capture_models(monkeypatch):
    seen = []

    class Models:
        def generate_content(self, **kw):
            seen.append(kw["model"])
            return SimpleNamespace(text=json.dumps({"verdict": "NONE", "relevant_doc_ids": [], "reasoning": "x",
                                                    "request_subject": "x"}))

    import src.utils.gemini_client as gc
    monkeypatch.setattr(gc, "get_gemini_client", lambda: SimpleNamespace(models=Models()))
    return seen


def test_by_default_the_small_calls_use_the_generation_model(monkeypatch):
    monkeypatch.delenv("GEMINI_UTILITY_MODEL", raising=False)
    seen = _capture_models(monkeypatch)
    check_scope("a request", _search("forecasting").items)
    assert seen == [cfg.GENERATION_MODEL] and cfg.UTILITY_MODEL == cfg.GENERATION_MODEL


def test_a_utility_model_is_used_for_the_small_calls_only(monkeypatch):
    monkeypatch.setenv("GEMINI_UTILITY_MODEL", "gemini-2.5-flash-lite")
    seen = _capture_models(monkeypatch)
    check_scope("a request", _search("forecasting").items)
    ci._json_call("system", "contents")
    assert seen == ["gemini-2.5-flash-lite", "gemini-2.5-flash-lite"]
    assert cfg.GENERATION_MODEL != "gemini-2.5-flash-lite"                 # the answer writer is untouched


def test_the_thinking_setting_suits_the_model_the_call_is_for(monkeypatch):
    # found by trying gemini-3.5-flash-lite: a thinking budget is rejected with HTTP 400, so 3.x models get no setting
    from src.utils.gemini_client import thinking_kwargs
    monkeypatch.delenv("LLM_THINKING_BUDGET", raising=False)
    assert thinking_kwargs("gemini-2.5-flash") == {"thinking_config": {"thinking_budget": 0}}
    assert thinking_kwargs("models/gemini-2.5-flash-lite") == {"thinking_config": {"thinking_budget": 0}}
    assert thinking_kwargs("gemini-3.5-flash-lite") == {} and thinking_kwargs("gemini-3.1-flash-lite") == {}
    assert thinking_kwargs("gemini-2.5-pro") == {}                                  # Pro cannot switch thinking off
    assert thinking_kwargs() == thinking_kwargs(cfg.GENERATION_MODEL)               # default: the generation model, as before
    monkeypatch.setenv("LLM_THINKING_BUDGET", "-1")
    assert thinking_kwargs("gemini-2.5-flash") == {}                                # -1 = the model's own default


def test_the_small_calls_pass_their_own_model_to_the_thinking_setting(monkeypatch):
    monkeypatch.setenv("GEMINI_UTILITY_MODEL", "gemini-3.5-flash-lite")
    sent = []

    class Models:
        def generate_content(self, **kw):
            sent.append(kw)
            return SimpleNamespace(text=json.dumps({"verdict": "NONE", "relevant_doc_ids": [], "reasoning": "x", "request_subject": "x"}))

    import src.utils.gemini_client as gc
    monkeypatch.setattr(gc, "get_gemini_client", lambda: SimpleNamespace(models=Models()))
    check_scope("a request", _search("forecasting").items)
    ci._json_call("system", "contents")
    assert [k["model"] for k in sent] == ["gemini-3.5-flash-lite"] * 2
    assert all("thinking_config" not in k["config"] for k in sent)                  # would have been a 400 from the service


# ── evidence sent for a list ─────────────────────────────────────────────────

def _long_chunk_package(length=2000):
    from dataclasses import replace
    from tests.test_attachments_pipeline import _item, _package
    return _package([replace(_item("L1", "FIN-001"), content="A" * length)])


def test_a_list_uses_the_measured_shorter_chunks_by_default():
    from src.generation import prompt_builder_v2 as pb
    from src.generation.intent_classifier import IntentType
    assert pb._MAX_CHARS_PER_CHUNK_LIST == 900 and pb._MAX_EVIDENCE_CHARS_LIST == 36000 and pb._MAX_CHARS_PER_CHUNK == 1500
    _, user, _ = pb.build_prompt("list use cases", _long_chunk_package(), IntentType.USE_CASE_DISCOVERY)
    assert "A" * 900 in user and "A" * 901 not in user and "[truncated]" in user


def test_a_list_can_use_shorter_chunks_without_touching_detailed_answers(monkeypatch):
    from src.generation import prompt_builder_v2 as pb
    from src.generation.intent_classifier import IntentType
    monkeypatch.setattr(pb, "_MAX_CHARS_PER_CHUNK_LIST", 300)
    _, list_prompt, _ = pb.build_prompt("list use cases", _long_chunk_package(), IntentType.USE_CASE_DISCOVERY)
    _, detail_prompt, _ = pb.build_prompt("tell me about fraud detection", _long_chunk_package(), IntentType.FACTUAL_LOOKUP)
    assert "A" * 300 in list_prompt and "A" * 301 not in list_prompt
    assert "A" * pb._MAX_CHARS_PER_CHUNK in detail_prompt                         # a detailed answer still sees the full chunk


# ── embeddings ───────────────────────────────────────────────────────────────

class _FakeEmbedClient:
    def __init__(self):
        self.batches = []
        self.models = self

    def embed_content(self, model, contents, config):
        self.batches.append(list(contents))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[float(len(t) % 7 + 1)] * 768) for t in contents])


@pytest.fixture()
def embed_client(monkeypatch):
    client = _FakeEmbedClient()
    monkeypatch.setattr(qe, "get_genai_client", lambda: client)
    qe._CACHE.clear()
    yield client
    qe._CACHE.clear()


def test_a_batch_of_queries_shares_the_cache_and_sends_only_new_texts(embed_client):
    first = qe.embed_query_texts(["forecasting demand", "fraud detection"])
    assert embed_client.batches == [["forecasting demand", "fraud detection"]]
    again = qe.embed_query_texts(["forecasting demand", "fraud detection"])
    assert embed_client.batches == [["forecasting demand", "fraud detection"]] and again == first   # nothing was sent
    mixed = qe.embed_query_texts(["fraud detection", "brand new query", "forecasting demand"])
    assert embed_client.batches[-1] == ["brand new query"] and len(mixed) == 3 and mixed[0] == first[1] and mixed[2] == first[0]


def test_a_repeated_text_in_one_batch_is_sent_once_and_order_is_kept(embed_client):
    out = qe.embed_query_texts(["alpha text", "beta text long", "alpha text"])
    assert embed_client.batches == [["alpha text", "beta text long"]] and out[0] == out[2] and out[0] != out[1]


def test_cached_vectors_cannot_be_changed_by_the_caller(embed_client):
    first = qe.embed_query_texts(["one query", "two query"])
    first[0][0] = -999.0
    assert qe.embed_query_texts(["one query", "two query"])[0][0] != -999.0


def test_an_explicit_client_bypasses_the_cache(embed_client):
    other = _FakeEmbedClient()
    qe.embed_query_texts(["x query", "y query"], client=other)
    qe.embed_query_texts(["x query", "y query"], client=other)
    assert len(other.batches) == 2 and embed_client.batches == []


def test_embedding_calls_on_the_shared_client_are_timed(monkeypatch):
    import src.ingestion.qdrant_indexer as qi
    from src.utils.gemini_client import _TimedClient
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(qi, "_genai_clients", {})
    monkeypatch.setattr("google.genai.Client", lambda api_key: SimpleNamespace(models=_FakeEmbedClient()))
    assert isinstance(qi.get_genai_client(), _TimedClient)
