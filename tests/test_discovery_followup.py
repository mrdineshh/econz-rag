"""
tests/test_discovery_followup.py

The follow-up finds out what the user is really after, the way a good consultant would: never "Would you like to know more?",
one short question at a time, a different one each turn, never repeated, and only after a real library answer.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.conversation import discovery
from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_store import InMemoryConversationStore
from src.generation.grounded_generation_pipeline import clean_follow_up
from src.generation.prompt_builder_v2 import build_prompt
from src.generation.intent_classifier import IntentType
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection
from src.generation.scope_gate import ScopeVerdict
from tests.test_capability_ideas import _item, _package

ASK = "which agent helps with fraud alert investigation in banks"


def _answer(labels=("Banking Fraud Investigation",), intent="FACTUAL_LOOKUP", follow_up="", **kw):
    sections = [GroundedSection(label=l, claims=[CitedClaim(text="Solution: helps analysts.", level=EvidenceLevel.FACT, chunk_ids=["c1"])]) for l in labels]
    fields = dict(query=ASK, intent=intent, sections=sections, is_grounded=True, out_of_scope=False, chunk_ids_used=["c1"],
                  evidence_summary={"FACT": 1, "DERIVED": 0, "UNSUPPORTED": 0, "total": 1}, generation_model="fake",
                  generation_latency_ms=1.0, follow_up=follow_up)
    fields.update(kw)
    return GroundedResponse(**fields)


# ── the filler is rejected ────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "Would you like to know more about how Econz approaches fraud detection?",
    "Would you like to learn more about this?", "Do you want to know more about it?", "Let me know if you want more detail.",
    "Is there anything else you would like to explore?", "Feel free to ask about other use cases.",
    "Would you like more information about Workforce Intelligence?"])
def test_a_filler_follow_up_is_dropped(text):
    assert discovery.is_generic(text) and clean_follow_up(text) == ""


@pytest.mark.parametrize("text", [
    "Which matters most to you: lower fraud losses, faster loan approval, or better customer service?",
    "How does your team investigate fraud alerts today?", "Which team would use this first?"])
def test_a_real_discovery_question_is_kept(text):
    assert not discovery.is_generic(text) and clean_follow_up(text) == text


def test_the_old_limits_still_apply():
    assert clean_follow_up("Do you have 500 analysts today?") == "" and clean_follow_up("See https://x.com for what you need?") == ""


# ── which answers get a question ──────────────────────────────────────────────

def test_a_library_answer_or_ideas_is_followed_by_a_question():
    for intent in ("FACTUAL_LOOKUP", "USE_CASE_DISCOVERY", "COMPARISON", "RECOMMENDATION", "CAPABILITY_IDEAS"):
        assert discovery.eligible(_answer(intent=intent))


def test_nothing_else_is_followed_by_one():
    assert not discovery.eligible(_answer(intent="CHAT"))
    assert not discovery.eligible(_answer(), has_deliverables=True) and not discovery.eligible(_answer(), has_attachments=True)
    assert not discovery.eligible(_answer(), source="capability_question_library")
    assert not discovery.eligible(_answer(out_of_scope=True)) and not discovery.eligible(_answer(error="boom"))
    assert not discovery.eligible(_answer(labels=())) and not discovery.eligible(None)


# ── a different question each time, never repeated ────────────────────────────

def _state(**ctx):
    return SimpleNamespace(metadata={"context": dict(ctx)} if ctx else {})


def test_the_questions_go_goal_then_situation_then_scope_then_stop():
    state = _state(topic="fraud")
    got = []
    for _ in range(4):
        dim, q = discovery.next_question(state, _answer())
        got.append((dim, q))
        discovery.remember_asked(state, dim)
    assert [d for d, _ in got] == ["goal", "situation", "scope", ""] and got[3][1] == ""
    assert len({q for _, q in got[:3]}) == 3                                       # three different questions
    assert "handle this today" in got[1][1] and "team or department" in got[2][1]


def test_the_goal_question_offers_choices_taken_from_the_answer():
    q = discovery.question("goal", ["Banking Fraud Investigation - overview", "Transaction Fraud Flagging", "AML Monitoring", "Fourth item"])
    assert q.startswith("Which of these is closest to what your customer needs: Banking Fraud Investigation, Transaction Fraud Flagging or AML Monitoring?")
    assert "Fourth" not in q                                                       # at most three choices
    assert discovery.question("goal", ["Only one"]) == "What is your customer trying to achieve? Tell me, and I will point you to the closest fit."


def test_a_question_never_carries_a_figure_or_a_link():
    q = discovery.question("goal", ["Top 10 Use Cases", "Plan 2026", "Real item"])
    assert clean_follow_up(q) == q and not any(ch.isdigit() for ch in q)


# ── in the conversation ───────────────────────────────────────────────────────

def _run(store, message, answer, conv="conv-discovery"):
    def understand(q, history=None, prior=""):
        return qua.QueryUnderstandingResult(
            category=qua.QueryCategory.RAG_QUERY, standalone_query=q, deliverable_type="", deliverable_types=[],
            chat_response="", active_industries=[], resolved_reference="", confidence=0.5, source="test", rationale="")

    library = _package([_item("CLD-1", "CLD-002", "Cloud migration")])
    with (
        patch("src.conversation.conversational_pipeline.understand_query", understand),
        patch("src.conversation.conversational_pipeline.retrieve_evidence", return_value=library),
        patch("src.conversation.conversational_pipeline.retrieve_evidence_multi_query", return_value=library),
        patch("src.conversation.conversational_pipeline.generate_grounded_response", return_value=answer),
        patch("src.conversation.conversational_pipeline.check_scope", return_value=ScopeVerdict("COVERED", relevant_doc_ids=["CLD-002"])),
    ):
        from src.conversation.conversational_pipeline import process_conversation_turn
        return process_conversation_turn(message, conv, store=store)


def test_a_filler_in_the_answer_becomes_a_discovery_question_and_the_next_turn_asks_something_new(legacy_style):
    store = InMemoryConversationStore()
    first = _run(store, ASK, _answer(follow_up=""))
    assert "what is your customer trying to achieve" in first.grounded_response.follow_up.lower()
    second = _run(store, "tell me more about that", _answer(follow_up=""))
    assert "handle this today" in second.grounded_response.follow_up
    third = _run(store, "and the next point", _answer(follow_up=""))
    assert "team or department" in third.grounded_response.follow_up


def test_a_good_follow_up_from_the_writer_is_left_alone():
    store = InMemoryConversationStore()
    mine = "Which matters most to you: fewer false alerts, faster investigations, or clearer reasons?"
    resp = _run(store, ASK, _answer(follow_up=mine))
    assert resp.grounded_response.follow_up == mine


def test_the_question_just_asked_is_in_the_context_so_it_is_not_asked_again():
    from src.conversation.followup import asked_line, build_conversation_context
    store = InMemoryConversationStore()
    _run(store, ASK, _answer(follow_up="How does your team investigate fraud alerts today?"), conv="conv-asked")
    state = store.get_state("conv-asked")
    assert asked_line(state.turns[-1]) == "Assistant asked: How does your team investigate fraud alerts today?"
    assert "Assistant asked: How does your team investigate fraud alerts today?" in build_conversation_context(state)


def test_the_memory_text_carries_it_too(monkeypatch):
    from src.conversation.memory import conversation_memory
    store = InMemoryConversationStore()
    _run(store, ASK, _answer(follow_up="Which team would use this first?"), conv="conv-asked2")
    assert "Assistant asked: Which team would use this first?" in conversation_memory(store.get_state("conv-asked2"))


# ── the writer is told how ────────────────────────────────────────────────────

def test_the_prompt_forbids_repeating_a_question(legacy_style):
    pkg = _package([_item("FIN-1", "FIN-001", "Real-time fraud detection")])
    system, _, _ = build_prompt(ASK, pkg, IntentType.FACTUAL_LOOKUP)
    assert 'never repeat or rephrase a question you already asked (lines beginning "Assistant asked:"' in system

def test_the_prompt_asks_for_a_consultant_style_question_and_bans_the_filler(legacy_style):
    pkg = _package([_item("FIN-1", "FIN-001", "Real-time fraud detection")])
    system, _, _ = build_prompt(ASK, pkg, IntentType.FACTUAL_LOOKUP)
    assert "the way a good consultant would" in system and "how they handle it today" in system
    assert "Never ask for something the user already told you" in system
    assert 'Never use "Would you like to know more...' in system
