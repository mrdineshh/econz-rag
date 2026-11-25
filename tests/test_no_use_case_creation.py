"""
tests/test_no_use_case_creation.py

The system finds use cases and capabilities; it does not create use cases. The order is: the exact use case in the library, else ideas from
capabilities the library really has, else out of scope. A "generated use case" (a use case composed beyond what the library holds) would
show something that is not in the library as if it were, so it is no longer produced:

  * a question read as synthesis / combination is answered only from what the library says;
  * a fresh answer that still composed a use case (synthesis, or mostly reasoned) becomes the out-of-scope message;
  * "create a use case around this" with the user's own material is not carried out: the library is searched for what relates to it.

Emails, decks, documents and pitches are untouched (they are built from library or ideas evidence, with their own checks).
"""
from unittest.mock import patch

import pytest

from src.config import cfg
from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_store import InMemoryConversationStore
from src.generation.capability_ideas import CapabilityMatch, IDEAS_INTENT
from src.generation.grounded_generation_pipeline import without_creation
from src.generation.intent_classifier import IntentClassification, IntentType
from src.generation.scope_gate import ScopeVerdict
from tests.test_capability_ideas import REQUEST, _found, _ideas_answer, _library_answer, _turn
from tests.test_attachments_pipeline import ATTACHMENTS, _item, _package


# ── 1. a synthesis question is answered from what the library says ─────────────────────────────────────

def _intent(intent):
    return IntentClassification(intent=intent, confidence=0.82, source="rules", reasoning="x")


@pytest.mark.parametrize("composed", [IntentType.CROSS_DOMAIN_SYNTHESIS, IntentType.CAPABILITY_COMBINATION])
def test_a_synthesis_or_combination_question_becomes_an_ordinary_library_answer(composed):
    assert without_creation(_intent(composed), "create a workflow that combines fraud and onboarding").intent == IntentType.FACTUAL_LOOKUP
    assert without_creation(_intent(composed), "create a new use case for hospitals").intent == IntentType.USE_CASE_DISCOVERY
    result = without_creation(_intent(composed), "design a pipeline")
    assert result.confidence == 0.82 and "not composed" in result.reasoning


@pytest.mark.parametrize("kept", [IntentType.USE_CASE_DISCOVERY, IntentType.FACTUAL_LOOKUP, IntentType.COMPARISON, IntentType.RECOMMENDATION,
                                  IntentType.OUT_OF_SCOPE])
def test_every_other_intent_is_left_alone(kept):
    original = _intent(kept)
    assert without_creation(original, "create a use case") is original


@pytest.mark.parametrize("mode", ["ideas", "refine"])
def test_the_ideas_route_and_a_rework_keep_their_intent(mode):
    original = _intent(IntentType.CROSS_DOMAIN_SYNTHESIS)
    assert without_creation(original, "ideas", mode) is original        # ideas pick REAL capabilities first; a rework reuses an answer


# ── 2. a fresh answer that composed a use case is not shown ──────────────────────────────────────────────

def test_a_composed_use_case_is_replaced_by_the_out_of_scope_message(monkeypatch):
    resp, _, _ = _turn(monkeypatch, ScopeVerdict("COVERED", relevant_doc_ids=["CLD-002"]), None, answer=_ideas_answer(["CLD-1"]))   # synthesis intent
    g = resp.grounded_response
    assert g.out_of_scope and "administrator" in g.sections[0].claims[0].text


def test_a_mostly_reasoned_answer_is_replaced_too(monkeypatch):
    reasoned = _library_answer(["CLD-1"], levels=("DERIVED", "DERIVED", "DERIVED", "FACT"))
    resp, _, _ = _turn(monkeypatch, ScopeVerdict("COVERED", relevant_doc_ids=["CLD-002"]), None, answer=reasoned)
    assert resp.grounded_response.out_of_scope


def test_a_library_answer_is_kept_even_with_some_explanation_in_it(monkeypatch):
    mostly_stated = _library_answer(["CLD-1"], levels=("FACT", "FACT", "DERIVED"))
    resp, _, _ = _turn(monkeypatch, ScopeVerdict("COVERED", relevant_doc_ids=["CLD-002"]), None, answer=mostly_stated)
    g = resp.grounded_response
    assert not g.out_of_scope and g.intent == "USE_CASE_DISCOVERY"


def test_ideas_from_existing_capabilities_are_untouched_by_the_guard(monkeypatch):
    resp, _, _ = _turn(monkeypatch, ScopeVerdict("NONE"), _found("FIN-1", "RET-1"))
    assert not resp.grounded_response.out_of_scope and resp.grounded_response.intent == IDEAS_INTENT


def test_a_deck_built_on_a_library_answer_is_not_mistaken_for_a_composed_use_case():
    """The deck's stub text is all 'reasoned'; it must not be refused as a created use case."""
    from tests.test_routing_and_context import _reading, _state, _stub, _turn as deck_turn
    context = {"topic": "manufacturing quality inspection", "deliverable": {"types": ["PRESENTATION"], "topic": "manufacturing quality inspection"}}
    response, made, _, _ = deck_turn("Make it more suitable for a plant manager", _state(("make a deck", _stub()), context=context),
                                     reading=_reading("rework", audience="plant manager"))
    assert response.deliverables and not response.grounded_response.out_of_scope


# ── 3. "create a use case around this" with the user's own material ──────────────────────────────────────

CREATE = "Can you create a use case around this?"


def _attached_turn(scope, found=None, ideas_enabled=True, query=CREATE):
    """One turn with an attachment. Returns (response, generate was called)."""
    answers = {"called": False, "evidence": None}

    def understand(q, history=None, prior=""):
        return qua.QueryUnderstandingResult(category=qua.QueryCategory.RAG_QUERY, standalone_query=q, deliverable_type="", deliverable_types=[],
                                            chat_response="", active_industries=[], resolved_reference="", confidence=0.5, source="test", rationale="")

    def generate(query, evidence_package, **kw):
        answers["called"], answers["evidence"], answers["mode"] = True, [i.chunk_id for i in evidence_package.items], kw.get("answer_mode")
        return _ideas_answer([evidence_package.items[0].chunk_id])

    library = _package([_item("L1", "CLD-002"), _item("L2", "CLD-010")])
    searches = []
    with (
        patch("src.conversation.conversational_pipeline.understand_query", understand),
        patch("src.conversation.conversational_pipeline.retrieve_evidence", return_value=library),
        patch("src.conversation.conversational_pipeline.retrieve_evidence_multi_query", return_value=library),
        patch("src.conversation.conversational_pipeline.generate_grounded_response", side_effect=generate),
        patch("src.conversation.conversational_pipeline.check_scope", return_value=scope),
        patch("src.conversation.conversational_pipeline.find_capability_evidence", side_effect=lambda r, search: (searches.append(r), found)[1]),
        patch.object(type(cfg), "CAPABILITY_IDEAS", ideas_enabled, create=True),
    ):
        from src.conversation.conversational_pipeline import process_conversation_turn
        resp = process_conversation_turn(query, "conv-create", store=InMemoryConversationStore(), attachments=ATTACHMENTS)
    return resp, answers, searches


def test_creating_a_use_case_from_material_looks_for_related_capabilities_instead_of_writing_one():
    resp, answers, searches = _attached_turn(ScopeVerdict("NONE", reasoning="nothing covers it"), _found("FIN-1", "RET-1"))
    assert len(searches) == 1 and "Digital Campus" in searches[0]                  # the material was related to the library's capabilities
    assert "find me existing use cases and capabilities that are relevant to this material" in searches[0]
    assert "create" not in searches[0].lower()                                     # "create" must not make the check stricter
    assert answers["mode"] == "ideas" and resp.grounded_response.intent == IDEAS_INTENT      # ideas, labelled as such: never a created use case


def test_with_nothing_to_relate_it_to_the_answer_is_the_out_of_scope_message_and_nothing_is_written():
    resp, answers, searches = _attached_turn(ScopeVerdict("NONE"), (None, CapabilityMatch(reasoning="nothing transfers")))
    assert resp.grounded_response.out_of_scope and not answers["called"]
    assert cfg.MATERIAL_NO_RELATED_MESSAGE.split(".")[0] in resp.grounded_response.sections[0].claims[0].text


def test_library_use_cases_that_cover_the_material_are_shown_as_ideas_not_as_a_new_use_case():
    resp, answers, searches = _attached_turn(ScopeVerdict("COVERED", relevant_doc_ids=["CLD-010"], reasoning="governance is the subject"))
    assert answers["mode"] == "ideas" and resp.grounded_response.intent == IDEAS_INTENT and searches == []


def test_with_the_capability_search_switched_off_nothing_is_written_from_the_material():
    resp, answers, searches = _attached_turn(ScopeVerdict("NONE"), None, ideas_enabled=False)
    assert resp.grounded_response.out_of_scope and not answers["called"] and searches == []


def test_an_ordinary_question_about_the_material_is_still_answered_from_it():
    resp, answers, searches = _attached_turn(ScopeVerdict("NONE"), None, query="Can you explain what this is about and who it is for?")
    assert answers["called"] and answers["evidence"] == ["ATT-1-1"] and searches == []       # unchanged: no creation was asked for
    assert not resp.grounded_response.out_of_scope


# ── any way of asking for "a use case" with a file attached means "what does the library have", never "write one from the file" ──

@pytest.mark.parametrize("query", [
    "can i get a use case for this", "can i get a use case for the digital campus guide", "is there a use case for this",
    "do you have a use case for this", "any use cases for this?", "what use cases fit this", "find use cases for this customer",
    "use case for this please", "which of your use cases apply here",
])
def test_every_way_of_asking_for_a_use_case_from_material_is_looked_up_never_written(query):
    """Seen live: 'can i get a use case for this' (the verb 'get' was unknown) wrote seven 'Econz solutions' from the customer's own chapters."""
    from src.generation.scope_gate import asks_for_use_case_from_material
    assert asks_for_use_case_from_material(query)
    resp, answers, searches = _attached_turn(ScopeVerdict("NONE"), (None, CapabilityMatch(reasoning="nothing transfers")), query=query)
    assert resp.grounded_response.out_of_scope and not answers["called"]                 # nothing is written from the file alone
    assert len(searches) == 1                                                            # the library's capabilities were looked at first


@pytest.mark.parametrize("query", [
    "summarise this and list the use cases it describes", "what use cases does this document mention", "list the use cases in this file",
    "what are the use cases described in the attached brief", "extract the use cases from this pdf", "which industry is this",
])
def test_a_question_about_what_the_file_says_is_not_a_request_for_the_librarys_use_cases(query):
    from src.generation.scope_gate import asks_for_use_case_from_material
    assert not asks_for_use_case_from_material(query)
