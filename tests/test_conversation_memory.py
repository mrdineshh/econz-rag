"""
tests/test_conversation_memory.py

One shared conversation memory: pinned facts, one-line older turns, recent turns, all inside a size budget, so a long chat
keeps its start, a long answer cannot crowd out the rest, and every stage reads the same thing.
"""
import pytest

from src.config import cfg
from src.conversation.conversation_models import ConversationState, ConversationTurn, ResolvedQuery, TurnIntent
from src.conversation.followup import build_conversation_context
from src.conversation.memory import conversation_memory, cut_at_boundary, pinned_facts
from src.conversation.turn_reader import conversation_digest
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection


def _answer(*texts, intent="USE_CASE_DISCOVERY"):
    claims = [CitedClaim(text=t, level=EvidenceLevel.FACT, chunk_ids=["c1"]) for t in texts]
    return GroundedResponse(query="q", intent=intent, sections=[GroundedSection(label="Item", claims=claims)], is_grounded=True,
                            out_of_scope=False, chunk_ids_used=["c1"], evidence_summary={"FACT": len(claims), "DERIVED": 0, "UNSUPPORTED": 0, "total": len(claims)},
                            generation_model="fake", generation_latency_ms=1.0)


def _turn(i, query, *answer, intent="USE_CASE_DISCOVERY"):
    resolved = ResolvedQuery(original_user_query=query, standalone_query=query, turn_intent=TurnIntent.NEW_QUERY)
    return ConversationTurn(turn_id=i, user_query=query, resolved_query=resolved, grounded_response=_answer(*answer, intent=intent) if answer else None)


def _state(turns, **ctx):
    state = ConversationState(conversation_id="c", turns=turns)
    if ctx:
        state.metadata = {"context": ctx}
    return state


@pytest.fixture()
def memory_on(monkeypatch):
    monkeypatch.setenv("CONVERSATION_MEMORY", "true")


# ── cutting ───────────────────────────────────────────────────────────────────

def test_a_cut_ends_at_a_sentence_or_a_word_never_mid_word():
    text = "Forecasting models predict demand. They use sales history and seasonality to plan stock across every store in the region."
    assert cut_at_boundary(text, 60) == "Forecasting models predict demand. …"
    cut = cut_at_boundary("one two three four five six seven eight nine ten", 25)
    assert cut.endswith("…") and cut[:-1].split()[-1] in "one two three four five six seven eight nine ten".split() and len(cut) <= 26
    assert cut_at_boundary("short", 50) == "short" and cut_at_boundary("anything", 0) == ""


# ── pinned facts ──────────────────────────────────────────────────────────────

def test_the_start_of_a_long_chat_is_pinned_once_it_has_left_the_recent_turns():
    turns = [_turn(1, "use cases for retail demand forecasting", "Forecast demand.")] + [_turn(i, f"question {i}", f"answer {i}.") for i in range(2, 7)]
    facts = pinned_facts(_state(turns, topic="question 6", industry="Retail", use_case="Demand Forecasting"))
    assert any(f.startswith("First request: use cases for retail demand forecasting") for f in facts)
    assert "Industry: Retail" in facts and "Use case in focus: Demand Forecasting" in facts
    assert not any(f.startswith("First request") for f in pinned_facts(_state(turns[:3])))      # still visible in the recent turns


def test_the_pinned_facts_carry_what_was_made_asked_and_given():
    state = _state([_turn(1, "q", "a.")], topic="telecom sales assistant", deliverable={"types": ["EMAIL"], "topic": "telecom sales assistant"},
                   last_instruction="make it shorter", selected_item={"index": 2, "label": "Churn Prediction"})
    state.pending_email = {"request": "write an email", "details": {"recipient_name": "Anil", "company": ""}}
    text = "\n".join(pinned_facts(state))
    assert "Item the user picked: Churn Prediction" in text and "Already made: email" in text and "Last thing asked: make it shorter" in text
    assert "Anil" in text and "waiting for details" in text


# ── the memory text ───────────────────────────────────────────────────────────

def test_no_history_is_no_memory():
    assert conversation_memory(_state([])) == ""


def test_a_long_chat_stays_inside_the_budget_and_keeps_its_start_and_its_latest_turn():
    long = "Predictive models forecast demand using sales history and seasonality. " * 30
    turns = [_turn(1, "use cases for retail demand forecasting", long)] + [_turn(i, f"follow-up number {i}", long) for i in range(2, 14)]
    text = conversation_memory(_state(turns, topic="follow-up number 13", industry="Retail"), budget_chars=1800)
    assert len(text) <= 1800 + 200                                        # a small allowance for the headings
    assert "First request: use cases for retail demand forecasting" in text
    assert "follow-up number 13" in text and "follow-up number 12" in text
    # the older turns shrink to one line each instead of vanishing behind the three long recent answers
    assert "Earlier in the conversation:" in text and "- follow-up number 10" in text and "- follow-up number 9" in text
    assert text.count("Predictive models forecast demand") < 40


def test_one_long_answer_cannot_crowd_out_the_other_recent_turns():
    huge = "A very long answer sentence about forecasting. " * 200
    turns = [_turn(1, "first question", "Short answer one."), _turn(2, "second question", huge), _turn(3, "the third one please", "Short answer three.")]
    text = conversation_memory(_state(turns), budget_chars=1500)
    assert "first question" in text and "second question" in text and "the third one please" in text
    assert len(text) <= 1500 + 200


def test_chat_pleasantries_are_left_out_and_a_refusal_is_still_a_turn():
    turns = [_turn(1, "hello there", "Hi! How can I help?", intent="CHAT"), _turn(2, "use cases for banks", "Fraud scoring.")]
    text = conversation_memory(_state(turns))
    assert "hello there" not in text and "use cases for banks" in text


# ── the stages share it, behind the setting ───────────────────────────────────

def _long_state():
    turns = [_turn(1, "use cases for retail demand forecasting", "Forecast demand.")] + [_turn(i, f"question {i}", f"answer {i}.") for i in range(2, 8)]
    return _state(turns, topic="question 7", industry="Retail", use_case="Demand Forecasting")


def test_off_by_default_so_nothing_changes(monkeypatch):
    monkeypatch.delenv("CONVERSATION_MEMORY", raising=False)
    assert cfg.CONVERSATION_MEMORY is False
    text = build_conversation_context(_long_state())
    assert "use cases for retail demand forecasting" not in text and "What this conversation is about" not in text
    assert "PINNED" not in conversation_digest(_long_state())


def test_on_the_follow_up_and_drafting_text_keeps_the_start_of_the_chat(memory_on):
    for text in (build_conversation_context(_long_state()), build_conversation_context(_long_state(), max_turns=4, answer_chars=700)):
        assert "First request: use cases for retail demand forecasting" in text and "question 7" in text


def test_on_the_turn_reader_sees_the_same_pinned_facts(memory_on):
    digest = conversation_digest(_long_state())
    assert digest.startswith("PINNED:") and "First request: use cases for retail demand forecasting" in digest and "Use case in focus: Demand Forecasting" in digest


def test_on_with_no_history_nothing_is_added(memory_on):
    assert build_conversation_context(_state([])) == "" and conversation_digest(_state([])) == ""
