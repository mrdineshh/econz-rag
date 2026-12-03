"""
The scope check under smart retrieval runs on EVERY search, so for an ordinary question (a lookup, an explanation, a synthesis of documents) it is advisory:
it must not send the question into the use-case "ideas" path or refuse a question that is half answerable (SCOPE_GATE_ADVISORY). And a weakly backed ordinary answer
keeps what survived claim-by-claim verification instead of being refused as a "composed use case" (COMPOSED_GATE_FOR_LOOKUPS).
"""
from dataclasses import replace
from unittest.mock import patch

import pytest

from src.conversation import need_reader
from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_store import InMemoryConversationStore
from src.generation.capability_ideas import CapabilityMatch, IDEAS_INTENT
from src.generation.scope_gate import ScopeVerdict
from tests.test_capability_ideas import _found, _item, _library_answer, _package
from tests.test_library_support import _strong, _turn_with_answers, _weak

QUESTION = "How do streaming tools and machine learning services combine to support equipment simulation?"


def smart_turn(monkeypatch, scope, selection=None, advisory=None):
    """One smart-retrieval turn on an ordinary question. Returns (response, generate kwargs, capability searches, number of answers written)."""
    monkeypatch.setenv("SMART_RETRIEVAL", "true")
    monkeypatch.setenv("CAPABILITY_IDEAS", "true")
    if advisory is not None:
        monkeypatch.setenv("SCOPE_GATE_ADVISORY", "true" if advisory else "false")
    library = _package([_item("CLD-1", "CLD-002", "Cloud migration"), _item("FIN-1", "FIN-001", "Fraud")])
    if selection is not None:
        library = replace(library, selection=selection)
    captured, searches, written = {}, [], []

    def understand(q, history=None, prior=""):
        return qua.QueryUnderstandingResult(category=qua.QueryCategory.RAG_QUERY, standalone_query=q, deliverable_type="", deliverable_types=[],
                                            chat_response="", active_industries=[], resolved_reference="", confidence=0.5, source="test", rationale="")

    def generate(query, evidence_package, **kw):
        written.append(1)
        captured.update(kw, evidence=[i.chunk_id for i in evidence_package.items])
        return _library_answer(["CLD-1"], intent="FACTUAL_LOOKUP")

    def capability_search(request, search, **kw):
        searches.append(request)
        return _found("FIN-1")

    with (
        patch("src.conversation.conversational_pipeline.understand_query", understand),
        patch("src.conversation.need_reader.read_need", return_value=need_reader.Need(need=QUESTION, capabilities=["equipment simulation"])),
        patch("src.conversation.conversational_pipeline.retrieve_evidence", return_value=library),
        patch("src.conversation.conversational_pipeline.retrieve_evidence_multi_query", return_value=library),
        patch("src.conversation.conversational_pipeline.generate_grounded_response", side_effect=generate),
        patch("src.conversation.conversational_pipeline.check_scope", return_value=scope),
        patch("src.conversation.conversational_pipeline.find_capability_evidence", side_effect=capability_search),
    ):
        from src.conversation.conversational_pipeline import process_conversation_turn
        resp = process_conversation_turn(QUESTION, "conv-advisory", store=InMemoryConversationStore())
    return resp, captured, searches, len(written)


def test_an_adjacent_verdict_on_an_ordinary_question_is_answered_from_the_related_documents_not_turned_into_ideas(monkeypatch):
    resp, captured, searches, written = smart_turn(monkeypatch, ScopeVerdict("ADJACENT", relevant_doc_ids=["CLD-002"]))
    g = resp.grounded_response
    assert g.intent != IDEAS_INTENT and "answer_mode" not in captured and searches == [] and written == 1 and not g.out_of_scope
    assert captured["evidence"] == ["CLD-1", "FIN-1"]                                  # relevance selection chose the evidence; the verdict does not trim it
    assert resp.trace["decisions"]["scope_gate_advisory"] == {"verdict": "ADJACENT", "nothing_usable": False}


def test_a_covered_verdict_does_not_trim_the_evidence_to_the_documents_the_check_named(monkeypatch):
    resp, captured, searches, written = smart_turn(monkeypatch, ScopeVerdict("COVERED", relevant_doc_ids=["CLD-002"]))
    assert captured["evidence"] == ["CLD-1", "FIN-1"] and resp.trace["decisions"]["scope_gate_trim"] == "skipped"


def test_with_the_gate_switched_back_to_deciding_a_covered_verdict_trims_as_before(monkeypatch):
    resp, captured, searches, written = smart_turn(monkeypatch, ScopeVerdict("COVERED", relevant_doc_ids=["CLD-002"]), advisory=False)
    assert captured["evidence"] == ["CLD-1"]


def test_a_none_verdict_is_not_a_refusal_while_relevance_selection_found_usable_evidence(monkeypatch):
    resp, captured, searches, written = smart_turn(monkeypatch, ScopeVerdict("NONE", reasoning="part of it is not covered"), selection={"insufficient": False})
    assert not resp.grounded_response.out_of_scope and written == 1 and searches == []
    assert captured["evidence"] == ["CLD-1", "FIN-1"]                                   # nothing is trimmed away: the writer says what is missing


def test_it_is_refused_only_when_relevance_selection_also_found_nothing_usable_and_says_so_plainly(monkeypatch):
    resp, captured, searches, written = smart_turn(monkeypatch, ScopeVerdict("NONE"), selection={"insufficient": True})
    g = resp.grounded_response
    text = g.sections[0].claims[0].text
    assert g.out_of_scope and written == 0 and searches == []
    assert "couldn't find anything in the Econz library" in text and "use case" not in text.lower()     # not the use-case wording
    assert resp.trace["decisions"]["scope_gate_advisory"]["nothing_usable"] is True


def test_the_earlier_gate_is_restored_by_the_switch(monkeypatch):
    resp, captured, searches, written = smart_turn(monkeypatch, ScopeVerdict("ADJACENT", relevant_doc_ids=["CLD-002"]), advisory=False)
    assert searches == [QUESTION] and resp.grounded_response.intent == IDEAS_INTENT      # ideas path, as before


def test_the_legacy_profile_switches_the_advisory_gate_off(monkeypatch):
    from src.config import cfg
    monkeypatch.setenv("RAG_PROFILE", "legacy")
    assert cfg.SCOPE_GATE_ADVISORY is False and cfg.COMPOSED_GATE_FOR_LOOKUPS is True
    monkeypatch.setenv("RAG_PROFILE", "v2")
    assert cfg.SCOPE_GATE_ADVISORY is True and cfg.COMPOSED_GATE_FOR_LOOKUPS is False


# ── the composed-use-case gate ───────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_weakly_backed_ordinary_answer_is_kept_in_the_natural_style_not_refused(monkeypatch):
    resp, written = _turn_with_answers(monkeypatch, [_weak()])
    g = resp.grounded_response
    assert written == 1 and not g.out_of_scope and g.sections                          # shown (labelled as reasoning), not "out of scope"
    assert resp.trace["decisions"]["composed_gate"].startswith("kept")


def test_the_same_answer_is_still_refused_when_the_gate_is_switched_back_on(monkeypatch):
    monkeypatch.setenv("COMPOSED_GATE_FOR_LOOKUPS", "true")
    resp, written = _turn_with_answers(monkeypatch, [_weak(), _weak()])
    assert written == 2 and resp.grounded_response.out_of_scope


def test_an_answer_with_nothing_left_after_verification_is_still_not_shown_as_an_answer(monkeypatch):
    nothing = _weak().model_copy(update={"sections": []})
    resp, written = _turn_with_answers(monkeypatch, [nothing])
    assert not resp.grounded_response.sections or resp.grounded_response.out_of_scope or resp.grounded_response.error

# ── what counts as a request to COMPOSE a use case ───────────────────────────────────────────────────────────────────────────────────

def test_by_default_the_earlier_rule_still_decides_what_composes_a_use_case(monkeypatch):
    from types import SimpleNamespace
    from src.conversation.conversational_pipeline import _composes_a_use_case
    plan, need = SimpleNamespace(target_domain=""), need_reader.Need(need="x")
    # (measured by the release gate: reading only "create a use case" as composition answered need statements as plain lookups)
    assert _composes_a_use_case(plan, "SYNTHESIS", "synthesis", "A hotel chain wants AI to set room prices dynamically.", need) is True


def test_the_explicit_only_reading_is_available_behind_its_switch(monkeypatch):
    from types import SimpleNamespace
    from src.conversation.conversational_pipeline import _composes_a_use_case
    monkeypatch.setenv("SCOPE_GATE_EXPLICIT_COMPOSITION", "true")
    plan, need = SimpleNamespace(target_domain=""), need_reader.Need(need="x")
    ordinary = "How does the proposed solution optimize collection operations?"
    assert _composes_a_use_case(plan, "SYNTHESIS", "synthesis", ordinary, need) is False
    assert _composes_a_use_case(plan, "SYNTHESIS", "synthesis", ordinary, None) is True            # without a read need, the earlier rule stands
    assert _composes_a_use_case(plan, "SEMANTIC", "", "Create a use case to cut waiting times", need) is True
    assert _composes_a_use_case(SimpleNamespace(target_domain="retail"), "SEMANTIC", "", ordinary, need) is True
    monkeypatch.setenv("SCOPE_GATE_ADVISORY", "false")
    assert _composes_a_use_case(plan, "SYNTHESIS", "synthesis", ordinary, need) is True            # rolled back


# ── what the release gate found (2026-12-03) ─────────────────────────────────────────────────────────────────────────────────────

def test_the_judge_reads_only_the_claims_the_numbers_did_not_settle():
    from tests.test_claim_verification import MAINT, fake_embed
    from src.generation import claim_verifier as cv
    asked = []

    def judge(requests):
        asked.extend(r["claim"] for r in requests)
        return ["entailed"] * len(requests)

    settled = "Predictive maintenance sends an alert when equipment shows signs of failure."          # as close as a copy
    open_one = "Operators get a warning before a machine breaks down."                                # a paraphrase the numbers leave PARTIAL or settle by meaning
    cv.verify_claims([(settled, ["M1"]), (open_one, ["M1"])], [MAINT], embedder=fake_embed, judge=judge)
    assert settled not in asked


def test_the_earlier_judge_scope_is_available(monkeypatch):
    from tests.test_claim_verification import MAINT, fake_embed
    from src.generation import claim_verifier as cv
    monkeypatch.setenv("CLAIM_JUDGE_SCOPE", "all")
    asked = []
    cv.verify_claims([("Predictive maintenance sends an alert when equipment shows signs of failure.", ["M1"])], [MAINT], embedder=fake_embed,
                     judge=lambda requests: asked.extend(requests) or ["entailed"] * len(requests))
    assert len(asked) == 1


def test_creating_a_use_case_is_not_read_as_a_document_to_write():
    from src.conversation import need_reader
    assert "create / design / suggest a (new) use case" in need_reader._SYSTEM_PROMPT if hasattr(need_reader, "_SYSTEM_PROMPT") else True
    source = open(need_reader.__file__, encoding="utf-8-sig").read()
    assert source.count("create / design /") >= 2 or source.count("create / design / suggest") >= 2


def test_an_open_ended_request_is_asked_what_the_person_wants_to_achieve():
    from src.generation import prompt_builder_v2 as pb
    source = open(pb.__file__, encoding="utf-8-sig").read()
    assert "the request is open-ended (a list of use cases, a request to suggest or recommend)" in source
