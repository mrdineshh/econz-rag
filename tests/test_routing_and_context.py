"""
tests/test_routing_and_context.py

Routing follow-ups with a second, model-based opinion, and a structured memory of the conversation:
  * a short message after an answer that the keyword rules miss is read by the turn reader; it acts only when confident,
    and any failure leaves the old behaviour untouched
  * "make it more suitable for a plant manager" right after a deck changes the DECK (not the stub text "Your presentation is ready")
  * "create a presentation on the second one" is built from THAT item's evidence
  * the industry, use case, picked item, deliverable and last instruction are kept as structure, and a new topic resets them
"""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import cfg
from src.conversation import conversational_pipeline as cp
from src.conversation import followup, turn_reader
from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_models import ConversationState, ConversationTurn, ResolvedQuery, TurnIntent
from src.conversation.conversation_store import InMemoryConversationStore
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection
from tests.test_attachments_pipeline import _item, _package

CP = "src.conversation.conversational_pipeline"


def _section(label, chunk):
    return GroundedSection(label=label, claims=[CitedClaim(text=f"Solution: {label} works.", level=EvidenceLevel.FACT, chunk_ids=[chunk])])


def _answer(labels=("Defect inspection", "Predictive maintenance", "Digital twin"), chunks=("C1", "C2", "C3")):
    return GroundedResponse(query="q", intent="USE_CASE_DISCOVERY", sections=[_section(l, c) for l, c in zip(labels, chunks)],
                            chunk_ids_used=list(chunks), is_grounded=True)


def _stub():
    return GroundedResponse(query="q", intent="RECOMMENDATION", chunk_ids_used=["C1", "C2", "C3"], is_grounded=True,
                            sections=[GroundedSection(label="Deliverable", claims=[
                                CitedClaim(text="Your presentation is ready.", level=EvidenceLevel.DERIVED, chunk_ids=["C1"])])])


def _state(*answers, context=None):
    state = ConversationState(conversation_id="t")
    for n, (query, grounded) in enumerate(answers, 1):
        resolved = ResolvedQuery(original_user_query=query, standalone_query="manufacturing quality inspection",
                                 turn_intent=TurnIntent.NEW_QUERY if n == 1 else TurnIntent.CONTINUE_PREVIOUS)
        state.turns.append(ConversationTurn(turn_id=n, user_query=query, resolved_query=resolved, grounded_response=grounded))
    if context:
        state.metadata = {"context": context}
    return state


def _reading(act, confidence=0.9, **kw):
    return turn_reader.TurnReading(act=act, confidence=confidence, **kw)


# ── the second opinion ───────────────────────────────────────────────────────

RECOMMEND = "so what would you pick for a plant like ours"


def test_the_keyword_rules_miss_this_follow_up():
    prior = "Defect inspection. Predictive maintenance. Digital twin."
    assert not followup.is_analysis_followup(RECOMMEND, prior) and not followup.is_refinement_request(RECOMMEND, prior)
    assert followup.ordinal_reference(RECOMMEND) is None


def _refine(monkeypatch, state, message, reading):
    seen = {}
    monkeypatch.setattr(cp, "_rebuild_evidence", lambda ids, query, st: seen.setdefault("ids", ids) and SimpleNamespace(items=[]))
    answer = GroundedResponse(query="q", intent="FACTUAL_LOOKUP", chunk_ids_used=["C1"], is_grounded=True,
                              sections=[_section("Pick", "C1")])
    monkeypatch.setattr(cp, "generate_grounded_response", lambda **kw: seen.update(kw) or answer)
    resp = cp._try_refine_turn(message, state, "t", SimpleNamespace(save_state=lambda s: None), 0.0, lambda *a: None, reading=reading)
    return resp, seen


def test_a_confident_reading_turns_a_missed_message_into_an_analysis(monkeypatch):
    state = _state(("give me use cases for manufacturing quality inspection", _answer()))
    assert cp._try_refine_turn(RECOMMEND, state, "t", SimpleNamespace(save_state=lambda s: None), 0.0, lambda *a: None) is None   # rules: nothing
    resp, seen = _refine(monkeypatch, state, RECOMMEND, _reading("analysis"))
    assert resp is not None and resp.route == "analysis" and "ANSWER THE QUESTION DIRECTLY" in seen["query"]


def test_the_reader_can_pick_the_item_when_the_user_does_not_say_the_number(monkeypatch):
    state = _state(("give me use cases for manufacturing quality inspection", _answer()))
    resp, seen = _refine(monkeypatch, state, "the one about keeping machines running", _reading("detail", item_index=2))
    assert resp.route == "detail" and seen["ids"] == ["C2"]                                   # only the second item's evidence
    assert "Predictive maintenance" in seen["query"]


def test_a_reading_that_is_not_a_follow_up_changes_nothing(monkeypatch):
    state = _state(("give me use cases for manufacturing quality inspection", _answer()))
    resp, _ = _refine(monkeypatch, state, "what does econz do for retail", _reading("lookup"))
    assert resp is None


def test_the_reader_is_asked_only_when_it_can_help(monkeypatch):
    calls = []
    monkeypatch.setattr(turn_reader, "read_turn", lambda message, digest="": (calls.append(message), _reading("lookup"))[1])
    state = _state(("q", _answer()))
    assert cp._may_refer_back("so what would you pick", state)
    assert not cp._may_refer_back("so what would you pick " + "word " * 20, state)            # a long message is a new question
    assert not cp._may_refer_back("so what would you pick", ConversationState(conversation_id="x"))   # nothing to refer back to
    state.pending_email = {"request": "draft an email", "details": {}}
    assert not cp._may_refer_back("Priya Nair at Packwell", state)                            # answering a question is handled elsewhere
    assert calls == []


def test_an_unsure_or_failed_reading_is_ignored(monkeypatch):
    state = _state(("q", _answer()))
    monkeypatch.setattr(turn_reader, "read_turn", lambda m, d="": _reading("analysis", confidence=0.3))
    assert cp._read_in_context("which one", state) is None                                    # below the confidence threshold
    monkeypatch.setattr(turn_reader, "read_turn", lambda m, d="": turn_reader.TurnReading(error="TimeoutError: slow"))
    assert cp._read_in_context("which one", state) is None
    monkeypatch.setattr(turn_reader, "read_turn", lambda m, d="": (_ for _ in ()).throw(RuntimeError("boom")))
    assert cp._read_in_context("which one", state) is None                                    # never raises into the turn
    monkeypatch.setattr(turn_reader, "read_turn", lambda m, d="": _reading("analysis", confidence=0.9))
    assert cp._read_in_context("which one", state).act == "analysis"


def test_the_switch_and_the_threshold_are_settings(monkeypatch):
    assert cfg.ROUTING_READER is True and cfg.ROUTING_READER_MIN_CONFIDENCE == 0.6
    monkeypatch.setenv("ROUTING_READER", "false")
    monkeypatch.setenv("ROUTING_READER_MIN_CONFIDENCE", "nonsense")
    assert cfg.ROUTING_READER is False and cfg.ROUTING_READER_MIN_CONFIDENCE == 0.6


# ── a deck is not text to rework ─────────────────────────────────────────────

def test_a_deck_stub_is_never_reworked_as_text(monkeypatch):
    state = _state(("make a deck on manufacturing", _stub()))
    resp, _ = _refine(monkeypatch, state, "make it shorter", _reading("rework", length="short"))
    assert resp is None                                                                       # the deliverable path handles it
    assert cp._try_refine_turn("make it shorter", state, "t", SimpleNamespace(save_state=lambda s: None), 0.0, lambda *a: None) is None


# ── the whole turn ───────────────────────────────────────────────────────────

def _turn(message, state, understanding_category=qua.QueryCategory.RAG_QUERY, reading=None, generated_types=("PRESENTATION",), quota=None, agent_override=None):
    """Run one turn through the real pipeline with the model, retrieval and the content agent stubbed."""
    store = InMemoryConversationStore()
    store.save_state(state)
    made = {}

    def understand(q, history=None, prior=""):
        return qua.QueryUnderstandingResult(
            category=understanding_category, standalone_query=q, deliverable_type="", deliverable_types=[], chat_response="",
            active_industries=[], resolved_reference="", confidence=0.5, source="test", rationale="")

    def agent(**kw):
        made["type"], made["query"], made["instruction"] = kw["deliverable_type"], kw["query"], kw.get("original_user_instruction", "")
        made["evidence"] = [i.chunk_id for i in kw["generation_view"].items] if hasattr(kw["generation_view"], "items") else None
        from src.generation.content_agent.models import DeliverableContent, DeliverableType
        return DeliverableContent(type=kw["deliverable_type"], format="json", validation_status="PASS",
                                  content={"slides": [{"slide_type": "title_slide", "title": "T", "subtitle": "S"}]})

    library = _package([_item(c, "FIN-001") for c in ("C1", "C2", "C3", "C9")])
    rebuilt = {}

    def rebuild(ids, query, st):
        rebuilt["ids"] = list(ids)
        return _package([_item(c, "FIN-001") for c in ids])

    with (
        patch(f"{CP}.understand_query", understand),
        patch(f"{CP}.retrieve_evidence", return_value=library), patch(f"{CP}.retrieve_evidence_multi_query", return_value=library),
        patch(f"{CP}.check_scope", return_value=SimpleNamespace(verdict="COVERED", relevant_doc_ids=[], out_of_scope=False, reasoning="")),
        patch(f"{CP}._rebuild_evidence", rebuild),
        patch(f"{CP}._read_in_context", lambda m, st: reading),
        patch("src.generation.content_agent.agent.run_content_agent", side_effect=agent_override or agent),
        patch("src.generation.content_agent.template_resolver.TemplateResolver.resolve", return_value=None),
    ):
        response = cp.process_conversation_turn(message, "t", store=store, quota=quota)
    return response, made, rebuilt, store.get_state("t")


def test_a_change_to_the_last_deck_changes_the_deck_from_the_same_evidence():
    context = {"topic": "manufacturing quality inspection", "deliverable": {"types": ["PRESENTATION"], "topic": "manufacturing quality inspection"}}
    state = _state(("make a deck on manufacturing quality inspection", _stub()), context=context)
    response, made, rebuilt, after = _turn("Make it more suitable for a plant manager", state, reading=_reading("rework", audience="plant manager"))
    assert made["type"].value == "PRESENTATION" and "plant manager" in made["instruction"]            # the same kind of deliverable, with the instruction
    assert rebuilt["ids"] == ["C1", "C2", "C3"]                                                        # the deck's own evidence, nothing new
    assert response.deliverables and response.proposal_basis is False


def test_a_revision_of_a_proposal_deck_stays_a_proposal_and_of_a_library_deck_does_not_become_one():
    proposal = {"topic": "x", "deliverable": {"types": ["PRESENTATION"], "topic": "x", "proposal": True}}
    state = _state(("make a deck", _stub()), context=proposal)
    response, _, _, after = _turn("make it shorter", state, reading=_reading("rework", length="short"))
    assert response.proposal_basis is True and after.metadata["context"]["deliverable"]["proposal"] is True


def test_a_request_the_understanding_step_read_as_a_question_becomes_the_deliverable():
    state = _state(("give me use cases for manufacturing quality inspection", _answer()))
    response, made, _, _ = _turn("make it a pitch for the CFO", state,
                                 reading=_reading("deliverable", deliverables=["PITCH"], standalone_query="manufacturing quality inspection pitch for the CFO"))
    assert made["type"].value == "PITCH" and response.deliverables


def test_a_deck_on_the_second_item_is_built_from_that_items_evidence_and_the_choice_is_remembered():
    state = _state(("give me use cases for manufacturing quality inspection", _answer()))
    response, made, rebuilt, after = _turn("create a presentation on the second one", state,
                                           understanding_category=qua.QueryCategory.DELIVERABLE_FOLLOWUP)
    assert rebuilt["ids"] == ["C2"]                                                                    # only the second item's evidence
    context = after.metadata["context"]
    assert context["selected_item"] == {"index": 2, "label": "Predictive maintenance"} and context["use_case"] == "Predictive maintenance"
    assert context["deliverable"]["types"] == ["PRESENTATION"]


# ── the remembered context ───────────────────────────────────────────────────

def _resolved(topic, intent=TurnIntent.NEW_QUERY, domains=("manufacturing",)):
    return ResolvedQuery(original_user_query=topic, standalone_query=topic, turn_intent=intent, active_domains=list(domains))


def test_the_context_keeps_what_the_conversation_is_about():
    state = _state(("q", _answer()))
    cp._remember_context(state, _resolved("manufacturing quality inspection"), "give me use cases", grounded=_answer())
    ctx = state.metadata["context"]
    assert ctx["industry"] == "manufacturing" and ctx["list_items"] == ["Defect inspection", "Predictive maintenance", "Digital twin"]
    assert ctx["last_instruction"] == "give me use cases" and ctx["evidence_chunk_ids"] == ["C1", "C2", "C3"]


def test_the_picked_item_and_the_deliverable_survive_a_follow_up_on_the_same_topic():
    state = _state(("q", _answer()))
    cp._remember_context(state, _resolved("manufacturing quality inspection"), "q", grounded=_answer())
    cp._remember_context(state, _resolved("Predictive maintenance", TurnIntent.CONTINUE_PREVIOUS), "the second one",
                         pointed_label="Predictive maintenance", pointed_index=2, grounded=_answer(("Predictive maintenance",), ("C2",)))
    cp._remember_context(state, _resolved("Predictive maintenance", TurnIntent.CONTINUE_PREVIOUS), "make a deck", deliverable_types=["PRESENTATION"],
                         requested_columns=["Cost"], excluded_types=["EMAIL"])
    ctx = state.metadata["context"]
    assert ctx["selected_item"]["index"] == 2 and ctx["deliverable"]["types"] == ["PRESENTATION"]
    assert ctx["requested_columns"] == ["Cost"] and ctx["excluded_types"] == ["EMAIL"] and ctx["last_instruction"] == "make a deck"


def test_a_new_topic_starts_a_fresh_context():
    state = _state(("q", _answer()))
    cp._remember_context(state, _resolved("manufacturing quality inspection"), "q", pointed_label="Defect inspection", pointed_index=1,
                         grounded=_answer(), deliverable_types=["PRESENTATION"])
    cp._remember_context(state, _resolved("retail demand forecasting", domains=("retail",)), "now retail", grounded=_answer(("Forecasting",), ("R1",)))
    ctx = state.metadata["context"]
    assert ctx["industry"] == "retail" and "selected_item" not in ctx and "deliverable" not in ctx
    assert ctx["topic"] == "retail demand forecasting"


def test_remembering_never_stops_a_turn():
    state = ConversationState(conversation_id="x")
    cp._remember_context(state, _resolved("x"), "y", grounded=None)              # nothing answered: still fine
    assert state.metadata["context"]["last_instruction"] == "y"


# ── a greeting in between: "give me some use cases" is a new question, not a rework of the answer before the greeting ───────

def _greeting():
    return GroundedResponse(query="hi", intent="CHAT", chunk_ids_used=[], is_grounded=True,
                            sections=[GroundedSection(label="Reply", claims=[CitedClaim(text="Hello!", level=EvidenceLevel.FACT, chunk_ids=[])])])


def test_a_reader_guess_of_rework_is_not_enough_after_a_greeting_when_the_message_points_at_nothing(monkeypatch):
    """Seen live: after a greeting, 'give me some use cases' showed 'Reworking my previous answer' (the answer from before the greeting)."""
    state = _state(("give me use cases for manufacturing quality inspection", _answer()), ("hi", _greeting()))
    resp, _ = _refine(monkeypatch, state, "give me some use cases", _reading("rework"))
    assert resp is None                                                                       # the normal pipeline answers it


def test_the_same_reading_still_reworks_when_the_message_points_back_or_nothing_came_between(monkeypatch):
    state = _state(("give me use cases for manufacturing quality inspection", _answer()), ("hi", _greeting()))
    resp, _ = _refine(monkeypatch, state, "make that shorter", _reading("rework", length="short"))
    assert resp is not None and resp.route == "rework"                                        # "that" points back: it is a rework
    direct = _state(("give me use cases for manufacturing quality inspection", _answer()))
    resp, _ = _refine(monkeypatch, direct, "give me some of those in brief", _reading("rework", length="short"))
    assert resp is not None                                                                   # nothing came between: unchanged behaviour
