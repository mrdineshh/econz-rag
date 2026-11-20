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


def _run(verdict, attachments, understood=None, query=QUERY):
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
            query, "conv-att", store=InMemoryConversationStore(), attachments=attachments,
        )
    return resp, seen, gen, gate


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
