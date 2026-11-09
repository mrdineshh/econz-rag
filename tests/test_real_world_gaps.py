"""
tests/test_real_world_gaps.py

Gaps found by running real conversations on the real library (eval/conversation_gold.json), each pinned here:
  * a deck / email / document on a topic the library does not cover was built from unrelated documents
  * words like "brief" inside pasted text were read as a request to write a document
  * a pasted programme with no library match came back as a summary of the user's own text
  * ideas were confirmed for a need nobody stated
  * a message with two requests was answered for one of them, silently
  * a refusal said "the retrieved evidence mentions ..."
"""
import json
from types import SimpleNamespace
from unittest.mock import patch

from src.attachments.evidence import asks_for_deliverable, is_pasted_material
from src.config import cfg
from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_store import InMemoryConversationStore
from src.generation.capability_ideas import CapabilityMatch
from src.generation.grounded_generation_pipeline import _out_of_scope_response
from src.generation.scope_gate import ScopeVerdict
from src.generation.topic_coverage import coverage_note, may_ask_several, not_addressed
from tests.test_attachments_pipeline import _answer, _item, _package

CP = "src.conversation.conversational_pipeline"
BRIEF = (
    "Here is a brief from a customer. Company: Northwind Logistics runs 40 warehouses and wants faster dispatch decisions. "
    "They currently track dispatch in spreadsheets, have no central dashboard, and lose roughly two hours per shift to "
    "manual reconciliation of delivery status across depots, drivers and customer calls, which also causes late deliveries "
    "and complaints that the operations head wants to reduce this quarter. Please find relevant use cases for this."
)


# -- words in pasted text are not requests --

def test_a_deliverable_is_asked_for_only_with_a_verb_and_the_thing():
    for ask in ("make a presentation on this", "can you draft an email to the CEO", "create a one-pager", "I need a deck for the board",
                "turn this into a document"):
        assert asks_for_deliverable(ask), ask
    for text in (BRIEF, "Here is a brief from a customer.", "The proposal below describes a presentation layer and an email gateway.",
                 "find relevant use cases for this"):
        assert not asks_for_deliverable(text), text


def test_a_brief_pasted_into_the_message_counts_as_material_even_when_short():
    assert is_pasted_material(BRIEF)


def _run(messages, verdict, understanding_category=qua.QueryCategory.RAG_QUERY, capabilities=None, deliver_types=()):
    store = InMemoryConversationStore()
    seen = {"agent_calls": 0, "evidence": [], "extra": []}

    def understand(q, history=None, prior=""):
        return qua.QueryUnderstandingResult(
            category=understanding_category, standalone_query=q[:120], deliverable_type=deliver_types[0] if deliver_types else "",
            deliverable_types=list(deliver_types), chat_response="", active_industries=[], resolved_reference="", confidence=0.5,
            source="test", rationale="")

    def generate(query, evidence_package, **kw):
        seen["evidence"].append([i.chunk_id for i in evidence_package.items])
        seen["extra"].append(kw)
        return _answer([evidence_package.items[0].chunk_id])

    def agent(**kw):
        seen["agent_calls"] += 1
        raise AssertionError("no deliverable should be generated here")

    library = _package([_item("L1", "CLD-002"), _item("L2", "CLD-010")])
    caps = capabilities or (None, CapabilityMatch(reasoning="nothing fits"))
    with (
        patch(f"{CP}.understand_query", understand),
        patch(f"{CP}.retrieve_evidence", return_value=library),
        patch(f"{CP}.retrieve_evidence_multi_query", return_value=library),
        patch(f"{CP}.generate_grounded_response", side_effect=generate),
        patch(f"{CP}.check_scope", return_value=verdict),
        patch(f"{CP}.find_capability_evidence", return_value=caps) as capability_search,
        patch("src.generation.content_agent.agent.run_content_agent", side_effect=agent),
    ):
        from src.conversation.conversational_pipeline import process_conversation_turn
        responses = [process_conversation_turn(m, "conv-gaps", store=store) for m in messages]
    return responses, seen, capability_search


def test_the_word_brief_in_a_pasted_customer_brief_does_not_produce_a_document():
    # seen live: a Word document with "Econz will implement an Agentic AI solution ..." was produced
    (resp,), seen, _ = _run([BRIEF], ScopeVerdict("ADJACENT", relevant_doc_ids=["CLD-002"], reasoning="adjacent"),
                            understanding_category=qua.QueryCategory.DELIVERABLE, deliver_types=("DOCUMENT",))
    assert seen["agent_calls"] == 0 and not resp.deliverables


# -- a deck on a topic the library does not hold --

def test_a_deck_on_a_topic_the_library_lacks_is_refused_not_built_from_unrelated_documents():
    (resp,), seen, _ = _run(["make a presentation for a space tourism company on planning orbital launch schedules with AI"],
                            ScopeVerdict("NONE", reasoning="not covered"),
                            understanding_category=qua.QueryCategory.DELIVERABLE, deliver_types=("PRESENTATION",))
    assert seen["agent_calls"] == 0 and not resp.deliverables and resp.grounded_response.out_of_scope
    text = resp.grounded_response.sections[0].claims[0].text
    assert "ideas" in text and "administrator" in text


def test_a_deck_on_a_merely_adjacent_topic_needs_the_ideas_first():
    # seen live: a deck for space tourism was built from "Workforce Intelligence", a stretch nobody had seen or approved
    (resp,), seen, _ = _run(["make a presentation for a space tourism company on planning orbital launch schedules with AI"],
                            ScopeVerdict("ADJACENT", relevant_doc_ids=["CLD-002"], reasoning="somewhat related"),
                            understanding_category=qua.QueryCategory.DELIVERABLE, deliver_types=("PRESENTATION",))
    assert seen["agent_calls"] == 0 and not resp.deliverables and resp.grounded_response.out_of_scope


# -- pasted material and "find relevant use cases" --

def test_with_no_related_document_the_answer_is_never_a_summary_of_the_users_own_text(monkeypatch):
    monkeypatch.setenv("CAPABILITY_IDEAS", "true")
    (_, resp), seen, search = _run(["find me a relevant use case", BRIEF], ScopeVerdict("NONE", reasoning="nothing"))
    assert search.called
    assert resp.grounded_response.out_of_scope and len(seen["evidence"]) == 1       # only the first message was answered
    assert resp.grounded_response.error == "LIMITATION: outside the use-case library."       # the administrator is told
    assert "won't just repeat your text back" in resp.grounded_response.sections[0].claims[0].text


def test_with_a_fitting_capability_the_material_gets_ideas_from_it(monkeypatch):
    monkeypatch.setenv("CAPABILITY_IDEAS", "true")
    pkg = _package([_item("G1", "GW-003")])
    caps = (pkg, CapabilityMatch("IDEAS", need="make students AI ready", relevant_doc_ids=["GW-003"], transfers={"GW-003": "Gemini enablement"}))
    (_, resp), seen, _ = _run(["find me a relevant use case", BRIEF], ScopeVerdict("NONE", reasoning="nothing"), capabilities=caps)
    assert not resp.grounded_response.out_of_scope
    assert seen["evidence"][-1] == ["ATT-1-1", "G1"] and seen["extra"][-1].get("answer_mode") == "ideas"


def test_without_asking_for_related_use_cases_the_material_is_just_worked_from():
    (resp,), seen, search = _run([BRIEF.replace("Please find relevant use cases for this.", "Please summarise this.")],
                                 ScopeVerdict("NONE", reasoning="nothing"))
    assert not search.called and seen["evidence"] == [["ATT-1-1"]]


# -- several requests in one message --

def _model(monkeypatch, reply):
    import src.utils.gemini_client as gc

    class _Models:
        def generate_content(self, **kw):
            if isinstance(reply, Exception):
                raise reply
            return SimpleNamespace(text=json.dumps(reply))

    monkeypatch.setattr(gc, "get_gemini_client", lambda: SimpleNamespace(models=_Models()))


def test_only_messages_that_look_like_several_requests_are_checked():
    assert may_ask_several("give me fraud detection use cases for banks and also something for hospitals")
    assert not may_ask_several("give me fraud detection use cases for banks")
    assert not may_ask_several("fraud and also")                                  # too short to be two requests


def test_a_dropped_topic_is_named(monkeypatch):
    _model(monkeypatch, {"asked": ["fraud detection for banks", "something for hospitals"], "not_addressed": ["something for hospitals"]})
    missing = not_addressed("give me fraud detection use cases for banks and also something for hospitals", "### Fraud ...")
    assert missing == ["something for hospitals"]
    assert "does not cover: something for hospitals" in coverage_note(missing)


def test_a_single_request_or_a_failing_model_gives_no_note(monkeypatch):
    _model(monkeypatch, {"asked": ["fraud"], "not_addressed": ["fraud"]})
    assert not_addressed("give me fraud detection use cases for banks and also for insurers", "x") == []
    _model(monkeypatch, RuntimeError("down"))
    assert not_addressed("give me fraud detection use cases for banks and also something for hospitals", "x") == []
    assert coverage_note([]) == ""


# -- plain words in a refusal --

def test_a_refusal_does_not_talk_about_the_retrieved_evidence():
    for model_words in ("The retrieved evidence mentions compliance but gives no cost.", "The provided evidence has no pricing."):
        text = _out_of_scope_response("q", "m", model_words).sections[0].claims[0].text
        assert "evidence" not in text.lower() and "administrator" in text
    plain = "There is no pricing for this in the library."
    assert _out_of_scope_response("q", "m", plain).sections[0].claims[0].text == plain


def test_the_messages_for_a_deck_and_for_shared_material_say_what_to_do_next():
    assert "ideas" in cfg.DELIVERABLE_OUT_OF_SCOPE_MESSAGE and "administrator" in cfg.DELIVERABLE_OUT_OF_SCOPE_MESSAGE
    assert "problem you want to solve" in cfg.MATERIAL_NO_RELATED_MESSAGE
