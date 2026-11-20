"""
tests/test_capability_and_slide_edit.py

Two real-use failures:
  1. "what are the different types of mail that can be written" was read as "draft an email": the user got a form asking for
     a recipient, and "skip" was then refused. A question about what the assistant CAN make gets an answer about that.
  2. "change slide 3 to ..." rewrote the whole deck from scratch, so the slides the user did not mention changed too. A change
     to a deliverable just made now edits THAT draft.
"""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.conversation import capability_question as cq
from src.conversation import conversational_pipeline as cp
from src.conversation import query_understanding_agent as qua
from tests.test_routing_and_context import _reading, _state, _stub, _turn

QUESTIONS = [
    "what are the different types of mail that can be written.",
    "what kinds of emails can you write?",
    "which documents can you make",
    "what types of presentations can you create",
    "what can you write for me?",
    "what are you able to do",
    "what can be created from a use case?",
    "what formats can i get",
]

REQUESTS = [
    "draft an email to Priya Nair at Packwell about defect inspection",
    "write me a deck on fraud detection for banks",
    "create a presentation for a retail client",
    "give me an email for the CFO of Acme",
    "what are the fraud detection use cases for banks",
    "what is the contact email for econz",
    "what does Econz do for manufacturing",
    "what do you offer",                      # about Econz's offerings: answered from the library, not from this fixed text
    "what services does econz provide",
    "make the email shorter",
]


@pytest.mark.parametrize("message", QUESTIONS)
def test_a_question_about_what_can_be_made_is_a_capability_question(message):
    assert cq.is_capability_question(message), message


@pytest.mark.parametrize("message", REQUESTS)
def test_a_real_request_or_a_library_question_is_never_a_capability_question(message):
    assert not cq.is_capability_question(message), message


def test_a_general_question_gets_the_overview_and_asks_what_to_start_with():
    for message in ("what can you write for me?", "what are you able to do", "what formats can i get"):
        route = cq.route_for(message)
        assert route == ("reply", cq.REPLY), message
        assert "use case" in cq.REPLY.lower() and "slide" in cq.REPLY.lower() and "recipient" not in cq.REPLY.lower()
    assert cq.reply_for("draft an email to Priya") is None


def _library_rows(doc_type):
    parts = {"email-templates": ["Template A: Cold Outreach / Prospecting", "Template B: Follow-Up After Discovery Call or Demo",
                                 "Template C: Event/Webinar Invite or Re-Engagement Nudge", "Template D: Executive-Level Nurture Email"],
             "call-pitch-script": ["15-Second Opener", "One-Line Positioning Statement", "Discovery Questions", "Value Proposition Talk Track",
                                   "Objection Handling", "Competitive Differentiation Talking Points", "Closing / Next-Step Ask"],
             "one-pager": ["Headline Value Proposition", "Key Pillars", "Top Use Cases", "Why Econz", "Call to Action"]}[doc_type]
    return [{"document_id": f"{doc_type}-{ind}", "document_title": ind, "industry": ind, "section": h, "order": n}
            for ind in ("BFSI", "Retail") for n, h in enumerate(parts, start=1)]


@pytest.fixture(autouse=True)
def fake_library(monkeypatch):
    """The library's headings, without opening the real vector store."""
    from src.retrieval import library_catalog as lc
    lc.reset_cache()
    monkeypatch.setattr(lc, "sections_of", _library_rows)
    yield lc
    lc.reset_cache()


def _unreadable_library(monkeypatch):
    from src.retrieval import library_catalog as lc
    monkeypatch.setattr(lc, "sections_of", lambda doc_type: (_ for _ in ()).throw(RuntimeError("index locked")))


def test_a_question_about_a_kind_the_library_holds_is_answered_from_the_library_headings_not_a_generic_list():
    email = cq.route_for("what are types of emails can be written")
    assert email and email[0] == "reply" and email[1] != cq.REPLY
    for template in ("Template A: Cold Outreach / Prospecting", "Template B: Follow-Up After Discovery Call or Demo",
                     "Template C: Event/Webinar Invite or Re-Engagement Nudge", "Template D: Executive-Level Nurture Email"):
        assert template in email[1]                          # the library's own email types, every time
    assert "recipient" not in email[1].lower() and cq.reply_for("what are types of emails can be written") == email[1]
    pitch = cq.route_for("what kinds of pitch scripts can you write")
    assert pitch[0] == "reply" and "15-Second Opener" in pitch[1] and "Objection Handling" in pitch[1]
    for message in ("what types of one pagers can you make", "what kind of one-pager can i get"):      # plural and singular
        one_pager = cq.route_for(message)
        assert one_pager[0] == "reply" and "Key Pillars" in one_pager[1], message


def test_when_the_library_cannot_be_read_the_question_is_looked_up_instead(monkeypatch):
    _unreadable_library(monkeypatch)
    email = cq.route_for("what are types of emails can be written")
    assert email[0] == "library" and cq.reply_for("what are types of emails can be written") is None
    for template in ("Template A", "Template B", "Template C", "Template D", "persona-based"):
        assert template in email[1]
    assert "recipient" not in email[1].lower()
    assert cq.route_for("what kinds of pitch scripts can you write")[0] == "library"


def test_a_kind_that_is_only_generated_gets_an_answer_specific_to_it():
    deck = cq.route_for("what types of presentations can you create")
    assert deck[0] == "reply" and "5 to 10 slides" in deck[1] and "change slide 3" in deck[1] and deck[1] != cq.REPLY
    document = cq.route_for("which documents can you make")
    assert document[0] == "reply" and "multi-section" in document[1] and document[1] != cq.REPLY
    assert cq.route_for("what can be created, an email or a deck?") == ("reply", cq.REPLY)          # two kinds: the overview


def test_understanding_decides_without_any_model_call(monkeypatch):
    monkeypatch.setattr(qua, "_call_adk_agent", lambda *a, **k: pytest.fail("the model must not be called"))
    general = qua.understand_query("what can you write for me?", [], "")
    assert general.category == qua.QueryCategory.CHAT and general.source == "capability_question" and general.chat_response == cq.REPLY
    email = qua.understand_query("what are the different types of mail that can be written.", [], "")
    assert email.category == qua.QueryCategory.CHAT and email.source == "capability_question" and email.deliverable_types == []
    assert "Template A: Cold Outreach / Prospecting" in email.chat_response
    _unreadable_library(monkeypatch)                                    # no catalog: an ordinary library lookup
    lookup = qua.understand_query("what are the different types of mail that can be written.", [], "")
    assert lookup.category == qua.QueryCategory.RAG_QUERY and lookup.source == "capability_question_library"
    assert lookup.standalone_query == cq.LIBRARY_LOOKUPS["EMAIL"] and lookup.deliverable_types == []


def test_the_whole_turn_for_a_general_question_does_not_ask_for_a_recipient():
    from src.conversation.conversation_store import InMemoryConversationStore
    store = InMemoryConversationStore()
    response = cp.process_conversation_turn("what can you write for me?", "cap", store=store)
    assert not response.clarification_needed
    text = response.grounded_response.sections[0].claims[0].text if response.grounded_response.sections else ""
    assert "use case" in text.lower() and "recipient" not in text.lower()
    assert store.get_state("cap").pending_email is None


def test_the_whole_turn_for_the_email_types_question_lists_the_librarys_types_without_a_model():
    from src.conversation.conversation_store import InMemoryConversationStore
    store = InMemoryConversationStore()
    response = cp.process_conversation_turn("what are types of emails can be written", "email-types-catalog", store=store)
    assert not response.clarification_needed and not response.deliverables
    text = response.grounded_response.sections[0].claims[0].text
    assert "Template A: Cold Outreach / Prospecting" in text and "Template D: Executive-Level Nurture Email" in text
    assert "recipient" not in text.lower() and store.get_state("email-types-catalog").pending_email is None
    assert response.trace is None or response.trace.get("llm_calls", 0) == 0


def test_the_email_types_question_is_never_turned_into_the_recipient_form_or_a_draft(monkeypatch):
    """The words 'email' / 'pitch' in a library lookup must not make the rewriter or the director read a request to draft one."""
    _unreadable_library(monkeypatch)                                    # the lookup route is the one that carries the word 'email'
    from types import SimpleNamespace
    from src.conversation.conversation_models import ConversationState
    from src.conversation.conversation_store import InMemoryConversationStore
    from tests.test_attachments_pipeline import _item, _package
    library = _package([_item(c, "FIN-001") for c in ("C1", "C2")])
    agent_calls = []
    store = InMemoryConversationStore()
    with (
        patch(f"{cp.__name__}.retrieve_evidence", return_value=library), patch(f"{cp.__name__}.retrieve_evidence_multi_query", return_value=library),
        patch(f"{cp.__name__}.check_scope", return_value=SimpleNamespace(verdict="COVERED", relevant_doc_ids=[], out_of_scope=False, reasoning="")),
        patch("src.generation.content_agent.agent.run_content_agent", side_effect=lambda **kw: agent_calls.append(kw)),
        patch(f"{cp.__name__}.generate_grounded_response", return_value=_stub_answer()),
    ):
        response = cp.process_conversation_turn("what are types of emails can be written", "email-types", store=store)
    assert not response.clarification_needed and not response.deliverables and agent_calls == []
    assert store.get_state("email-types").pending_email is None


def _stub_answer():
    from tests.test_routing_and_context import _answer
    return _answer(("Template A: Cold Outreach", "Template B: Follow-Up"), ("C1", "C2"))


# ── "Prepare a sales pitch" right after a use-case answer is about that use case ──────────────────────────────

from src.conversation.followup import is_subjectless_deliverable_request as subjectless

SUBJECTLESS = ["Prepare a sales pitch use cases", "Prepare a sales pitch", "prepare a sales pitch.", "write an email", "make me a deck",
               "Create a presentation", "draft a one pager please", "I need a proposal", "a pitch script"]
HAS_A_SUBJECT = ["Prepare a sales pitch for a retail bank", "write an email about fraud detection", "make a deck on manufacturing",
                 "Prepare a sales pitch for this use case", "write a pitch for it", "make it a pitch for the CFO",
                 "what are the pitch use cases for retail", "give me use cases", "tell me about fraud detection", "hello",
                 "create a presentation for a plant manager", ""]


@pytest.mark.parametrize("message", SUBJECTLESS)
def test_a_request_that_names_no_topic_is_subjectless(message):
    assert subjectless(message), message


@pytest.mark.parametrize("message", HAS_A_SUBJECT)
def test_a_request_with_a_topic_or_a_pointer_is_not_subjectless(message):
    assert not subjectless(message), message


def test_a_pitch_with_no_topic_after_a_use_case_answer_is_built_on_that_use_case():
    from tests.test_routing_and_context import _answer
    state = _state(("give me more info about manufacturing quality inspection", _answer()))
    for message in ("Prepare a sales pitch use cases", "Prepare a sales pitch"):
        response, made, rebuilt, _ = _turn(message, _state(("give me more info about manufacturing quality inspection", _answer())),
                                           understanding_category=qua.QueryCategory.DELIVERABLE)
        assert response.user_query.endswith("for this use case") and "use cases for this" not in response.user_query, message
        assert made["type"].value == "PITCH" and "this use case" in made["instruction"]
        assert set(rebuilt["ids"]) >= {"C1", "C2", "C3"}                # the answer's own evidence is kept, not a search for "sales pitch"


def test_a_request_that_names_a_topic_or_has_nothing_to_refer_to_is_left_alone():
    from tests.test_routing_and_context import _answer
    response, made, _, _ = _turn("Prepare a sales pitch for a retail bank", _state(("q", _answer())), understanding_category=qua.QueryCategory.DELIVERABLE)
    assert response.user_query == "Prepare a sales pitch for a retail bank"
    from src.conversation.conversation_models import ConversationState
    response, _, _, _ = _turn("Prepare a sales pitch", ConversationState(conversation_id="t"), understanding_category=qua.QueryCategory.DELIVERABLE)
    assert response.user_query == "Prepare a sales pitch"              # nothing was said before: nothing to inherit


# ── a change to one slide edits the deck that was made ───────────────────────

DECK = {"slides": [
    {"slide_type": "title_slide", "title": "Quality inspection", "subtitle": "Proposal"},
    {"slide_type": "problem", "title": "The problem", "bullets": ["Manual checks miss defects"]},
    {"slide_type": "recommended_next_steps", "title": "Next steps", "bullets": ["Run a pilot"]},
]}


def _revised_turn(message, context):
    state = _state(("make a deck on manufacturing quality inspection", _stub()), context=context)
    seen = {}

    def revise(**kw):
        seen.update(kw)
        from src.generation.content_agent.models import DeliverableContent
        return DeliverableContent(type=kw["deliverable_type"], format="json", validation_status="PASS",
                                  content={"slides": DECK["slides"][:1] + [{"slide_type": "problem", "title": "Changed", "bullets": ["x"]}] + DECK["slides"][2:]})

    with patch("src.generation.content_agent.agent.ContentAgent.revise_deliverable", side_effect=revise):
        response, made, rebuilt, after = _turn(message, state, reading=_reading("rework"))
    return response, made, seen, after


CONTEXT = {"topic": "manufacturing quality inspection",
           "deliverable": {"types": ["PRESENTATION"], "topic": "manufacturing quality inspection", "contents": {"PRESENTATION": DECK}}}


def test_a_change_to_one_slide_revises_the_saved_deck_instead_of_writing_a_new_one():
    response, made, seen, after = _revised_turn("change slide 2 to talk about cost of rework", CONTEXT)
    assert made == {}                                                    # run_content_agent (a fresh deck) was NOT used
    assert seen["current_content"] == DECK and seen["instruction"] == "change slide 2 to talk about cost of rework"
    assert seen["deliverable_type"].value == "PRESENTATION"
    assert response.deliverables and response.deliverables[0].content["slides"][1]["title"] == "Changed"
    # and the new version is what the next change will edit
    assert after.metadata["context"]["deliverable"]["contents"]["PRESENTATION"]["slides"][1]["title"] == "Changed"


def test_without_a_saved_draft_the_deck_is_written_afresh_as_before():
    old = {"topic": "manufacturing quality inspection", "deliverable": {"types": ["PRESENTATION"], "topic": "manufacturing quality inspection"}}
    response, made, seen, _ = _revised_turn("make it shorter", old)
    assert seen == {} and made["type"].value == "PRESENTATION"


def test_a_finished_deliverable_is_kept_for_the_next_change_and_a_huge_one_is_not():
    from src.conversation.conversation_models import ResolvedQuery, TurnIntent
    state = _state(("q", _stub()))
    resolved = ResolvedQuery(original_user_query="q", standalone_query="topic", turn_intent=TurnIntent.NEW_QUERY)
    cp._remember_context(state, resolved, "q", deliverable_types=["PRESENTATION"], deliverable_contents={"PRESENTATION": DECK})
    assert cp._remembered(state)["deliverable"]["contents"] == {"PRESENTATION": DECK}
    huge = {"slides": [{"title": "x" * 70_000}]}
    cp._remember_context(state, resolved, "q", deliverable_types=["PRESENTATION"], deliverable_contents={"PRESENTATION": huge})
    assert "contents" not in cp._remembered(state)["deliverable"]       # too big to keep: the next change writes afresh


def test_the_revision_prompt_tells_the_model_to_leave_the_other_slides_alone():
    from src.generation.content_agent.agent import _REVISE_TYPE_RULES
    rule = _REVISE_TYPE_RULES["PRESENTATION"]
    assert "ONE slide" in rule and "every other slide exactly as it is" in rule
