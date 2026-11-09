"""The language model decides what a message means; the keyword rules are only a fallback."""
import pytest

import src.conversation.query_understanding_agent as qua
from src.conversation.query_understanding_agent import (
    QueryCategory, QueryUnderstandingResult, understand_query,
)

HOSPITALITY = ("give me the use case where i can pitch it a hospitality,food and beverage company. "
               "where there should be realted to ai")


def _result(category, source="adk_agent", types=(), standalone="topic"):
    return QueryUnderstandingResult(
        category=category, standalone_query=standalone,
        deliverable_type=types[0] if types else "", deliverable_types=list(types),
        chat_response="", active_industries=[], resolved_reference="", confidence=0.95,
        source=source, rationale="test",
    )


@pytest.fixture()
def model_mode(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "model")


def test_the_model_decision_is_used_and_no_keyword_rule_can_override_it(model_mode, monkeypatch):
    seen = {}

    def fake_model(raw, normalized, history, prior):
        seen["raw"] = raw
        return _result(QueryCategory.RAG_QUERY, standalone="AI use cases for hospitality, food and beverage")

    def rules_must_not_run(*a, **k):
        raise AssertionError("a keyword rule ran before the model")

    monkeypatch.setattr(qua, "_call_adk_agent", fake_model)
    monkeypatch.setattr(qua, "_fast_path", rules_must_not_run)
    result = understand_query(HOSPITALITY, [], "")
    assert result.category == QueryCategory.RAG_QUERY and not result.deliverable_types
    assert seen["raw"] == HOSPITALITY          # the model reads the user's own words, unaltered


def test_the_model_can_ask_for_a_deliverable(model_mode, monkeypatch):
    monkeypatch.setattr(qua, "_call_adk_agent",
                        lambda *a: _result(QueryCategory.DELIVERABLE, types=("PITCH",)))
    result = understand_query("give me a pitch for a hospitality company", [], "")
    assert result.category == QueryCategory.DELIVERABLE and result.deliverable_types == ["PITCH"]


def test_when_the_model_is_unavailable_the_rules_take_over(model_mode, monkeypatch):
    monkeypatch.setattr(qua, "_call_adk_agent",
                        lambda raw, *a: _result(QueryCategory.RAG_QUERY, source="fallback", standalone=raw))
    result = understand_query("generate a sales pitch for hospitality", [], "")
    assert result.category == QueryCategory.DELIVERABLE and "PITCH" in result.deliverable_types
    assert result.source.startswith("fast_path")


def test_rules_mode_does_not_call_the_model_for_what_rules_can_answer(monkeypatch):
    monkeypatch.setenv("UNDERSTANDING_MODE", "rules")

    def model_must_not_run(*a):
        raise AssertionError("the model was called in rules mode")

    monkeypatch.setattr(qua, "_call_adk_agent", model_must_not_run)
    assert understand_query("generate a sales pitch for hospitality", [], "").category == QueryCategory.DELIVERABLE


def test_the_mode_defaults_to_model_outside_tests(monkeypatch):
    from src.config import cfg
    monkeypatch.delenv("UNDERSTANDING_MODE", raising=False)
    assert cfg.UNDERSTANDING_MODE == "model"
    monkeypatch.setenv("UNDERSTANDING_MODE", "RULES")
    assert cfg.UNDERSTANDING_MODE == "rules"
    monkeypatch.setenv("UNDERSTANDING_MODE", "anything-else")
    assert cfg.UNDERSTANDING_MODE == "model"


# ── Asking before acting ────────────────────────────────────────────────────────

def test_it_never_asks_twice_in_a_row(model_mode, monkeypatch):
    calls = []

    def fake_model(raw, normalized, history, prior, must_act=False):
        calls.append(must_act)
        if must_act:
            return _result(QueryCategory.DELIVERABLE, types=("PRESENTATION",), standalone="Econz overview")
        return _result(QueryCategory.CLARIFICATION)

    monkeypatch.setattr(qua, "_call_adk_agent", fake_model)
    asked = [{"user_query": "make me a deck", "standalone_query": "", "assistant_text": "",
              "assistant_asked": "Which industry should it cover?"}]
    result = understand_query("whatever works", asked, "")
    assert calls == [False, True]                    # the second call is told it must act
    assert result.category == QueryCategory.DELIVERABLE


def test_a_first_question_is_allowed_through(model_mode, monkeypatch):
    calls = []
    monkeypatch.setattr(qua, "_call_adk_agent",
                        lambda raw, n, h, p, must_act=False: calls.append(must_act) or _result(QueryCategory.CLARIFICATION))
    assert understand_query("make me a deck", [], "").category == QueryCategory.CLARIFICATION
    assert calls == [False]


def test_the_model_is_shown_its_own_question(monkeypatch):
    """The prompt must say the assistant ASKED something, so the next message reads as the answer."""
    import types as _types
    captured = {}

    class _Models:
        def generate_content(self, model, contents, config):
            captured["prompt"] = contents
            raise RuntimeError("stop here")

    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: _types.SimpleNamespace(models=_Models()))
    qua._call_adk_agent("for retail banking", "for retail banking",
                        [{"user_query": "make me a deck", "standalone_query": "", "assistant_text": "",
                          "assistant_asked": "Which industry should it cover?"}], "")
    assert "Assistant asked the user: Which industry should it cover?" in captured["prompt"]
    assert "Assistant answered" not in captured["prompt"]


def test_a_clarification_turn_is_not_taken_as_the_previous_topic(monkeypatch):
    import src.conversation.conversational_pipeline as pipe
    seen = []

    def fake_understand(query, history, prior):
        seen.append({"history": history, "prior": prior})
        return _result(QueryCategory.CLARIFICATION).__class__(
            category=QueryCategory.CLARIFICATION, standalone_query="", deliverable_type="", deliverable_types=[],
            chat_response="Which industry should it cover?", active_industries=[], resolved_reference="",
            confidence=0.9, source="adk_agent", rationale="test")

    monkeypatch.setattr(pipe, "understand_query", fake_understand)
    first = pipe.process_conversation_turn("make me a deck", "clarify-conv-1")
    assert first.clarification_needed and first.clarification_message == "Which industry should it cover?"
    pipe.process_conversation_turn("whatever", "clarify-conv-1")
    second = seen[1]
    assert second["prior"] == ""                                  # "make me a deck" is not a topic
    assert second["history"][-1]["assistant_asked"] == "Which industry should it cover?"
