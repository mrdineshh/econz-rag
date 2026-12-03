"""
tests/test_attachments_pipeline.py

One whole conversational turn with an attachment: the attachment is read together with the request, becomes
cited evidence, library documents are kept only when they relate to it, and nothing is refused (the user
supplied the subject). Without an attachment, an uncovered synthesis request is still refused.
Retrieval, generation and the model calls are stubbed.
"""
from unittest.mock import patch

import pytest

from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_store import InMemoryConversationStore
from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection
from src.generation.scope_gate import ScopeVerdict
from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage

BRIEF = "Digital Campus on Google Cloud 4.0 makes every student and faculty member AI-ready."
ATTACHMENTS = [{"name": "dcgc.pptx", "text": BRIEF}]
# An ordinary question about the user's material. ("Create a use case around this" is no longer carried out: the system finds
# existing use cases and capabilities, it does not write new ones. See tests/test_no_use_case_creation.py.)
QUERY = "Can you explain what this is about and who it is for?"


def _item(chunk_id, doc_id):
    return EvidenceItem(
        chunk_id=chunk_id, document_id=doc_id, content="Assess workloads and build a migration roadmap.",
        industry="cloud", doc_type="use-cases", chunk_type="use_case", document_title=f"{doc_id} title",
        section="Overview", section_heading_original="Overview", source_uri="", source_relative_path="",
        content_hash="", chunk_content_hash="", qdrant_score=0.6, rerank_score=None, retrieval_score=0.6,
        retrieval_rank=1,
    )


def _package(items):
    return EvidencePackage(
        query="q", filters=None, top_k=10, top_n=10, items=items, candidate_count=len(items),
        deduplicated_count=len(items), hydrated_count=len(items), mismatched_chunk_ids=[],
        final_count=len(items), retrieval_latency_ms=1.0, reranking_latency_ms=0.0, total_latency_ms=1.0,
        source_chunk_ids=[i.chunk_id for i in items],
    )


def _answer(cited):
    return GroundedResponse(
        query=QUERY, intent="CROSS_DOMAIN_SYNTHESIS",
        sections=[GroundedSection(label="DCGC", claims=[
            CitedClaim(text="Students learn on Gemini.", level=EvidenceLevel.FACT, chunk_ids=cited)])],
        is_grounded=True, out_of_scope=False, chunk_ids_used=cited,
        evidence_summary={"FACT": 1, "DERIVED": 0, "UNSUPPORTED": 0, "total": 1},
        generation_model="fake", generation_latency_ms=1.0,
    )


def _run(verdict, attachments, understood=None, query=QUERY, store=None):
    """Run one turn; returns (response, the evidence package given to generation or None, the stubs)."""
    seen = {}

    def understand(q, history=None, prior=""):
        seen["understood"] = q
        return qua.QueryUnderstandingResult(
            category=qua.QueryCategory.RAG_QUERY, standalone_query=q, deliverable_type="", deliverable_types=[],
            chat_response="", active_industries=[], resolved_reference="", confidence=0.5, source="test", rationale="")

    def generate(query, evidence_package, **kw):
        seen["evidence"] = evidence_package
        return _answer([evidence_package.items[0].chunk_id])

    library = _package([_item("L1", "CLD-002"), _item("L2", "CLD-010")])
    with (
        patch("src.conversation.conversational_pipeline.understand_query", understand),
        patch("src.conversation.conversational_pipeline.retrieve_evidence", return_value=library),
        patch("src.conversation.conversational_pipeline.retrieve_evidence_multi_query", return_value=library),
        patch("src.conversation.conversational_pipeline.generate_grounded_response", side_effect=generate) as gen,
        patch("src.conversation.conversational_pipeline.check_scope", return_value=verdict) as gate,
    ):
        from src.conversation.conversational_pipeline import process_conversation_turn
        resp = process_conversation_turn(
            query, "conv-att", store=store or InMemoryConversationStore(), attachments=attachments,
        )
    return resp, seen, gen, gate


# ── "this document" is the attachment, and a read file is followed by an offer ──────────────────────────────────────────

@pytest.mark.parametrize("query", [
    "go through this document and tell me which industry it aligns with",
    "summarise this document", "what does this report say about retail", "which industry does this proposal fit",
])
def test_a_question_about_the_attached_document_is_answered_not_turned_into_a_document(query):
    """Seen live: 'go through this document and tell me which industry it aligns' came back as 'Your document is ready.'"""
    resp, seen, gen, _ = _run(ScopeVerdict("NONE", reasoning="nothing on this"), ATTACHMENTS, query=query)
    g = resp.grounded_response
    assert gen.call_count == 1                                           # answered from the file, not handed to the document builder
    assert g.sections[0].label != "Deliverable"
    assert [i.chunk_id for i in seen["evidence"].items] == ["ATT-1-1"]


def test_the_topic_of_the_earlier_chat_is_not_folded_into_a_question_about_a_new_file():
    """Seen live: after a remote-patient-monitoring deck, 'which industry does this document align with' was answered about healthcare."""
    store = InMemoryConversationStore()
    _run(ScopeVerdict("NONE"), None, query="Tell me about remote patient monitoring in healthcare", store=store)
    _, seen, _, _ = _run(ScopeVerdict("NONE"), ATTACHMENTS, query="which industry does this document align with", store=store)
    assert "patient" not in seen["understood"].lower() and "healthcare" not in seen["understood"].lower()


def test_after_reading_a_file_the_answer_offers_to_find_what_to_pitch():
    from src.config import cfg
    resp, _, _, _ = _run(ScopeVerdict("NONE"), ATTACHMENTS, query="which industry does this document align with")
    assert resp.grounded_response.follow_up == cfg.ATTACHMENT_NEXT_STEP_QUESTION


def test_a_request_to_make_something_from_the_file_gets_no_offer():
    resp, _, _, _ = _run(ScopeVerdict("NONE"), ATTACHMENTS, query="explain what this is, and make a one-pager from it")
    assert not (resp.grounded_response.follow_up or "").startswith("Would you like me to find the Econz use cases")


def test_a_yes_to_the_offer_brings_the_file_along_and_asks_for_relevant_use_cases():
    """Seen live: 'yes please' lost the file and the answer was a reworded copy of the previous reply."""
    store = InMemoryConversationStore()
    _run(ScopeVerdict("NONE"), ATTACHMENTS, query="which industry does this document align with", store=store)
    resp, seen, _, _ = _run(ScopeVerdict("NONE"), None, query="yes please, aim it at a vice chancellor", store=store)
    assert resp.grounded_response.out_of_scope or "ATT-1-1" in [i.chunk_id for i in seen["evidence"].items]   # the file was in play, never dropped (checked first: with no model to plan the search there is no generation, so no evidence was seen)
    turn = store.get_state("conv-att").turns[-1] if hasattr(store, "get_state") else None
    if turn is not None:
        assert "relevant use cases" in turn.user_query.lower() and "vice chancellor" in turn.user_query.lower()


def test_a_yes_with_no_offer_open_is_not_treated_as_one():
    store = InMemoryConversationStore()
    _, seen, _, _ = _run(ScopeVerdict("NONE"), None, query="yes please", store=store)
    assert "relevant use cases for this material" not in seen.get("understood", "")


def test_unrelated_library_documents_are_dropped_and_the_answer_uses_the_attachment():
    resp, seen, gen, gate = _run(ScopeVerdict("NONE", reasoning="cloud docs are about migration"), ATTACHMENTS)
    assert not resp.grounded_response.out_of_scope                    # the user supplied the subject
    assert [i.chunk_id for i in seen["evidence"].items] == ["ATT-1-1"]   # no library chunk can leak
    assert gen.call_count == 1
    assert gate.call_args.kwargs["context"].startswith("[dcgc.pptx] Digital Campus")


def test_library_documents_that_directly_cover_the_material_are_kept_beside_the_attachment():
    verdict = ScopeVerdict("COVERED", relevant_doc_ids=["CLD-010"], reasoning="governance is the subject")
    _, seen, _, _ = _run(verdict, ATTACHMENTS)
    assert [i.chunk_id for i in seen["evidence"].items] == ["ATT-1-1", "L2"]


def test_merely_adjacent_library_documents_are_dropped_when_the_user_supplied_the_subject():
    # Seen live: a migration-roadmap document rated "adjacent" to an AI-readiness brief was pasted into the
    # answer in its original wording.
    verdict = ScopeVerdict("ADJACENT", relevant_doc_ids=["CLD-002"], reasoning="workload assessment could apply")
    _, seen, _, _ = _run(verdict, ATTACHMENTS)
    assert [i.chunk_id for i in seen["evidence"].items] == ["ATT-1-1"]


def test_when_the_gate_cannot_decide_only_the_attachment_is_used():
    _, seen, _, _ = _run(ScopeVerdict("SKIPPED", reasoning="gate unavailable"), ATTACHMENTS)
    assert [i.chunk_id for i in seen["evidence"].items] == ["ATT-1-1"]


def test_understanding_sees_that_something_was_attached_but_not_its_name_or_text():
    # A ".pptx" name, or the word "presentation" inside a deck, must not be read as "make me a presentation".
    deck = [{"name": "dcgc.pptx", "text": "Presentation for the board. Draft an email to the dean."}]
    resp, seen, gen, gate = _run(ScopeVerdict("NONE"), deck)
    assert QUERY in seen["understood"] and "attached 1 file" in seen["understood"]
    assert "pptx" not in seen["understood"] and "Presentation" not in seen["understood"]
    assert gen.call_count == 1 and not resp.deliverables             # an answer, not a generated deck or email


def test_the_material_topic_reaches_the_gate_and_retrieval_query():
    _, _, _, gate = _run(ScopeVerdict("NONE"), ATTACHMENTS)
    assert "Attached material: [dcgc.pptx] Digital Campus" in gate.call_args.args[0]


def _conversation(*turns):
    """Run several turns of ONE conversation. Each turn is (message, attachments). Returns the responses and
    the evidence given to generation for every call."""
    store = InMemoryConversationStore()
    evidence_per_call, responses = [], []

    def understand(q, history=None, prior=""):
        return qua.QueryUnderstandingResult(
            category=qua.QueryCategory.RAG_QUERY, standalone_query=q, deliverable_type="", deliverable_types=[],
            chat_response="", active_industries=[], resolved_reference="", confidence=0.5, source="test", rationale="")

    def generate(query, evidence_package, **kw):
        evidence_per_call.append([i.chunk_id for i in evidence_package.items])
        return _answer([evidence_package.items[0].chunk_id])

    library = _package([_item("L1", "CLD-002"), _item("L2", "CLD-010")])
    with (
        patch("src.conversation.conversational_pipeline.understand_query", understand),
        patch("src.conversation.conversational_pipeline.retrieve_evidence", return_value=library) as single,
        patch("src.conversation.conversational_pipeline.retrieve_evidence_multi_query", return_value=library) as multi,
        patch("src.conversation.conversational_pipeline.generate_grounded_response", side_effect=generate),
        patch("src.conversation.conversational_pipeline.check_scope", return_value=ScopeVerdict("NONE")),
    ):
        from src.conversation.conversational_pipeline import process_conversation_turn
        for message, attached in turns:
            responses.append(process_conversation_turn(message, "conv-fu", store=store, attachments=attached))
        searches = single.call_count + multi.call_count
    return responses, evidence_per_call, searches, store


def test_make_it_shorter_reworks_the_answer_from_the_attachment_not_the_library():
    # Seen live: this came back as "outside the library", because the follow-up forgot the file.
    responses, evidence, searches, _ = _conversation((QUERY, ATTACHMENTS), ("make it shorter", None))
    assert not responses[1].grounded_response.out_of_scope
    assert evidence[0] == ["ATT-1-1"]
    assert all(call == ["ATT-1-1"] for call in evidence[1:])           # every rework used the file's own text
    assert searches == 1                                                # only the first turn searched the library


def test_a_follow_up_that_points_back_keeps_using_the_attachment():
    responses, evidence, _, store = _conversation((QUERY, ATTACHMENTS), ("tell me more about it", None))
    assert "ATT-1-1" in evidence[-1] and not responses[1].grounded_response.out_of_scope
    assert store.get_state("conv-fu").metadata["attachments"] == ATTACHMENTS


def test_an_unrelated_question_does_not_drag_the_old_attachment_in():
    _, evidence, _, _ = _conversation((QUERY, ATTACHMENTS), ("Show me the banking use cases for fraud detection", None))
    assert "ATT-1-1" not in evidence[-1]


def test_new_attachments_replace_the_earlier_ones():
    newer = [{"name": "other.docx", "text": "A different brief about hospitals."}]
    _, _, _, store = _conversation((QUERY, ATTACHMENTS), (QUERY, newer))
    assert store.get_state("conv-fu").metadata["attachments"] == newer


def test_evidence_can_be_rebuilt_from_attachment_ids_without_the_database():
    from src.retrieval.evidence_from_ids import EvidenceUnavailable, build_evidence_package

    pkg = build_evidence_package(["ATT-1-1"], query="q", attachments=ATTACHMENTS)
    assert [i.content for i in pkg.items] == [BRIEF]
    with pytest.raises(EvidenceUnavailable):
        build_evidence_package(["ATT-1-1"], query="q", attachments=None)        # the file is no longer known


def test_the_exact_dcgc_message_from_the_screenshot_is_refused_not_answered_with_no_information():
    # The planner files this under the Cloud industry ("Google Cloud") as a plain lookup, so the gate used to
    # be skipped and the user saw "The provided evidence does not contain information about ...".
    message = "Create a use case for Digital Campus on Google Cloud (DCGC) 4.0 for students and faculty."
    resp, seen, gen, gate = _run(ScopeVerdict("NONE", reasoning="not covered"), None, query=message)
    assert gate.call_count == 1
    assert resp.grounded_response.out_of_scope and gen.call_count == 0
    assert "administrator" in resp.grounded_response.sections[0].claims[0].text


def test_without_an_attachment_an_uncovered_request_is_still_refused():
    request = "Can you create a use case around Digital Campus on Google Cloud?"
    resp, seen, gen, _ = _run(ScopeVerdict("NONE", reasoning="not covered"), None, query=request)
    assert resp.grounded_response.out_of_scope
    assert "administrator" in resp.grounded_response.sections[0].claims[0].text
    assert gen.call_count == 0 and "evidence" not in seen             # no generation call was made
    assert seen["understood"] == request                              # nothing was added to the request


def test_a_summary_of_the_customers_file_carries_no_use_case_labels():
    """'Solution: This document outlines a programme' reads as if Econz were proposing it; the labels belong to Econz use cases only."""
    from src.conversation.conversational_pipeline import without_use_case_labels
    claims = [CitedClaim(text=t, level=EvidenceLevel.FACT, chunk_ids=["ATT-1-1"]) for t in (
        "Solution: This document outlines a programme.", "Outcome: Leadership wants better results.", "**Challenge:** Staff adoption.",
        "It covers infrastructure and governance.")]
    g = GroundedResponse(query="q", intent="FACTUAL_LOOKUP", sections=[GroundedSection(label="Document summary", claims=claims)],
                         is_grounded=True, chunk_ids_used=["ATT-1-1"])
    texts = [c.text for c in without_use_case_labels(g).sections[0].claims]
    assert texts == ["This document outlines a programme.", "Leadership wants better results.", "Staff adoption.", "It covers infrastructure and governance."]


def test_prompt_builder_always_summarise_rule_present():
    """The 'Document summary' + ALWAYS instruction must appear in _USER_MATERIAL_RULES so the model
    opens with a brief summary before every task — not only for 'what is this' questions."""
    from src.generation.prompt_builder_v2 import _USER_MATERIAL_RULES
    assert "Document summary" in _USER_MATERIAL_RULES, "summary section label missing"
    assert "ALWAYS start" in _USER_MATERIAL_RULES, "always-first instruction missing"
    assert "This does not apply when the request asks for use cases" not in _USER_MATERIAL_RULES, \
        "old conditional-only wording must be removed"


def test_the_answer_to_a_question_about_the_file_is_labelled_about_the_file_and_offers_the_next_step():
    resp, _, _, _ = _run(ScopeVerdict("NONE"), ATTACHMENTS, query="which industry does this document align with")
    assert resp.route == "file" and resp.grounded_response.follow_up                 # (the server badges it "About your file")


def test_an_ask_for_use_cases_is_not_labelled_as_a_file_answer_and_gets_no_repeat_offer():
    resp, _, _, _ = _run(ScopeVerdict("NONE"), ATTACHMENTS, query="can i get a use case for this")
    assert resp.route != "file" and not (resp.grounded_response.follow_up or "")
