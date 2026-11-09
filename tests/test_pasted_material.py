"""
tests/test_pasted_material.py

A real conversation that went wrong:
  1. "I have insights on a program, can you help me find a relevant use case?"       -> asked which industry
  2. (the DCGC 4.0 programme description for students and faculty pasted into the message)
       -> "Out of scope ... doesn't say what you want to achieve", although the library has university use cases.

A long pasted block is the user's own material, exactly like an attached file: never refused as "outside the library",
never fact-checked as if the assistant had claimed it. And when the user asked for RELEVANT use cases, the library's use
cases for the same kind of setting are what they get, as clearly labelled related ideas.
"""
from unittest.mock import patch

from src.attachments.evidence import PASTED_NAME, condensed_request, is_pasted_material
from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_store import InMemoryConversationStore
from src.generation.scope_gate import ScopeVerdict, wants_related_use_cases
from tests.test_attachments_pipeline import _answer, _item, _package

PROGRAM = (
    "THE PROGRAM What is DCGC 4.0? Google Cloud's program to make every student and faculty member AI-ready. Digital Campus on "
    "Google Cloud (DCGC) 4.0 brings Gemini Enterprise for Education, Google Workspace for Education and hands-on Google Cloud labs "
    "to the whole campus, backed by certifications, hackathons and industry exposure. Hands-on AI at scale: every student learns on "
    "Google tools and labs, building low-code and no-code agents, not just theory. Collaborative degree option with Google Cloud, "
    "skill badges and global certification vouchers. On-campus hackathons and a Centre of Excellence where students build agents on "
    "Google Cloud. Expert sessions, Google Developer community and partner-led career fairs. so here is the information about the program."
)
ASK = "i need a help i have insights on one of the program can you help me to find a relavent use case"


# ── what counts as pasted material ───────────────────────────────────────────

def test_a_long_block_of_text_is_material_and_a_question_is_not():
    assert is_pasted_material(PROGRAM)
    assert not is_pasted_material(ASK)
    assert not is_pasted_material("x" * 700)                    # long but only one "word"
    assert not is_pasted_material("")


def test_only_the_start_and_end_of_a_long_message_go_to_understanding():
    text = condensed_request(PROGRAM + " Please find a relevant use case.")
    assert text.startswith("THE PROGRAM") and text.endswith("Please find a relevant use case.") and "[...]" in text
    assert len(text) < 520
    assert condensed_request("short question") == "short question"


# ── "find me a relevant use case" ─────────────────────────────────────────────

def test_a_request_for_relevant_use_cases_is_recognised_even_with_typos():
    for phrase in (ASK, "find a relevant use case for this", "show me related use cases", "suggest similar use cases",
                   "which of your use cases fit this", "any relevant use-cases?"):
        assert wants_related_use_cases(phrase), phrase


def test_other_requests_are_not_mistaken_for_it():
    for phrase in ("create a use case for DCGC 4.0", "write a use case for this", "make a presentation", "what is DCGC",
                   "explain the use case"):
        assert not wants_related_use_cases(phrase), phrase


# ── the pipeline ──────────────────────────────────────────────────────────────

def _conversation(*messages, verdict):
    store = InMemoryConversationStore()
    seen = {"understood": [], "evidence": [], "extra": []}

    def understand(q, history=None, prior=""):
        seen["understood"].append(q)
        return qua.QueryUnderstandingResult(
            category=qua.QueryCategory.RAG_QUERY, standalone_query=q, deliverable_type="", deliverable_types=[],
            chat_response="", active_industries=[], resolved_reference="", confidence=0.5, source="test", rationale="")

    def generate(query, evidence_package, **kw):
        seen["evidence"].append([i.chunk_id for i in evidence_package.items])
        seen["extra"].append(kw)
        return _answer([evidence_package.items[0].chunk_id])

    library = _package([_item("E1", "EDU-002"), _item("L2", "CLD-010")])
    responses = []
    with (
        patch("src.conversation.conversational_pipeline.understand_query", understand),
        patch("src.conversation.conversational_pipeline.retrieve_evidence", return_value=library),
        patch("src.conversation.conversational_pipeline.retrieve_evidence_multi_query", return_value=library),
        patch("src.conversation.conversational_pipeline.generate_grounded_response", side_effect=generate),
        patch("src.conversation.conversational_pipeline.check_scope", return_value=verdict),
    ):
        from src.conversation.conversational_pipeline import process_conversation_turn
        for message in messages:
            responses.append(process_conversation_turn(message, "conv-paste", store=store))
    return responses, seen, store


EDU_ADJACENT = ScopeVerdict("ADJACENT", relevant_doc_ids=["EDU-002"], reasoning="a learning assistant for students and faculty")


def test_the_pasted_programme_is_used_as_material_and_never_refused():
    (resp,), seen, store = _conversation(PROGRAM, verdict=ScopeVerdict("NONE", reasoning="not covered"))
    assert not resp.grounded_response.out_of_scope and seen["evidence"] == [["ATT-1-1"]]
    assert store.get_state("conv-paste").metadata["attachments"][0]["name"] == PASTED_NAME   # follow-ups keep using it


def test_understanding_gets_the_edges_of_the_paste_not_the_whole_text():
    _, seen, _ = _conversation(PROGRAM, verdict=ScopeVerdict("NONE"))
    assert "[...]" in seen["understood"][0] and "attached 1 file" in seen["understood"][0]
    assert len(seen["understood"][0]) < 700


def test_after_a_request_for_relevant_use_cases_the_library_use_cases_for_the_same_setting_are_offered():
    # the exact flow: ask first, then paste. The library's university use case is kept beside the pasted programme.
    (_, resp), seen, _ = _conversation(ASK, PROGRAM, verdict=EDU_ADJACENT)
    assert not resp.grounded_response.out_of_scope
    assert seen["evidence"][-1] == ["ATT-1-1", "E1"]                  # the programme + the university use case, nothing else
    assert seen["extra"][-1].get("answer_mode") == "ideas"            # offered as related ideas, not as a use case for DCGC
    assert resp.grounded_response.intent == "CAPABILITY_IDEAS"


def test_without_that_request_adjacent_library_text_is_still_not_mixed_into_the_users_material():
    (resp,), seen, _ = _conversation(PROGRAM, verdict=EDU_ADJACENT)
    assert seen["evidence"] == [["ATT-1-1"]] and "answer_mode" not in seen["extra"][0]


def test_a_short_message_is_not_taken_for_material():
    (resp,), seen, _ = _conversation("Can you create a use case around this?", verdict=ScopeVerdict("NONE"))
    assert resp.grounded_response.out_of_scope and seen["evidence"] == []
