"""
tests/test_request_filtering.py

The administrator's "Use case requests" list is for NEW use cases the library lacks, that need a decision. Measured on the live list, it held:
"skip" (a reply to the email-details form), a test prompt (space tourism), the whole text of a pasted programme (about 1,000 characters), the
same campus request twice in different words, and "what do you want to achieve?" questions nobody had answered. None of those needs the
administrator. Only a real topic the library has no use case for is recorded (declined, or given ideas), once per topic and person.
"""
import pytest

from src.conversation.conversation_models import ConversationResponse, ResolvedQuery, TurnIntent
from src.storage import request_store
from src.storage.request_store import same_topic, topic_for
from tests.test_use_case_requests import (ASK, _ask, _client, _declined, _ideas, _inbox, _needs_goal,  # noqa: F401  (fixtures)
                                          server_module)

LEGAL = "legal industry. then have different by laws and ammendments. want easy management"
PASTE = ("THE PROGRAM What is DCGC 4.0? Google Cloud's program to make every student and faculty member AI-ready. " * 12).strip()


# ── what counts as a request ─────────────────────────────────────────────────

@pytest.mark.parametrize("message", ["skip", "Skip.", "no", "ok", "yes please"[:3], "just draft it", "thanks", "go ahead", "you decide", "",
                                     "[QA] A space tourism company wants to plan orbital launch schedules", "[qa] tell me about fraud", "[Test] x y z",
                                     "ai", "do it"])
def test_a_reply_a_test_message_or_a_message_with_no_topic_is_never_a_request(message):
    assert topic_for(message) == ""


@pytest.mark.parametrize("message", [LEGAL, ASK, "give me few of the use cases where it is for ai based campus.",
                                     "i have a industry call tele company where they are look for some ai assistance to track there sales ."])
def test_a_real_topic_is_kept_as_the_user_said_it(message):
    assert topic_for(message) == " ".join(message.split())


def test_a_follow_up_is_about_the_topic_it_follows():
    assert topic_for("ok just give me a use case anyway", "A space tourism company wants AI to plan launch schedules", follow_up=True) == \
        "A space tourism company wants AI to plan launch schedules"
    assert topic_for("skip", "write an email about fraud detection", follow_up=True) == ""      # a form reply stays a reply
    assert topic_for("[QA] more", "[QA] topic here", follow_up=True) == ""                       # a test stays a test


def test_a_pasted_document_is_shortened_to_its_start_and_marked():
    topic = topic_for(PASTE)
    assert topic.startswith("THE PROGRAM What is DCGC 4.0?") and topic.endswith("[pasted material]") and len(topic) <= 200


@pytest.mark.parametrize("a,b,same", [
    ("give me few of the use cases where it is for ai based campus.", "use cases for an AI based campus", True),
    ("legal industry bylaws and amendments easy management", "a use case for the legal industry to manage bylaws and amendments easily", True),
    ("AI assistant to track sales for a telecom company", "telecom company wants ai assistance to track their sales", True),
    ("legal industry bylaws and amendments", "AI assistant to track sales for a telecom company", False),
    ("a hotel chain wants AI to set room prices", "a space tourism company wants to plan launch schedules", False),
])
def test_the_same_request_in_other_words_is_recognised_and_different_ones_are_not(a, b, same):
    assert same_topic(a, b) is same


# ── what reaches the administrator ───────────────────────────────────────────

def test_skip_after_a_declined_turn_is_not_recorded(server_module, monkeypatch):
    # Seen live: the reply "skip" to the email-details form was refused and saved as "is waiting for a use case on: skip".
    _ask(server_module, monkeypatch, "user-1", _declined("skip"), query="skip")
    assert _inbox(server_module, "all")["requests"] == []


def test_a_test_message_is_not_recorded_even_when_it_was_declined(server_module, monkeypatch):
    query = "[QA] A space tourism company wants to plan orbital launch schedules with AI."
    _ask(server_module, monkeypatch, "user-1", _declined(query), query=query)
    _ask(server_module, monkeypatch, "user-1", _ideas(query), query=query)
    assert _inbox(server_module, "all")["requests"] == []


def test_a_new_topic_the_library_lacks_is_recorded_whether_it_was_declined_or_given_ideas(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _declined(LEGAL), query=LEGAL)
    _ask(server_module, monkeypatch, "user-2", _ideas("a hotel chain wants ai to set room prices"), query="a hotel chain wants ai to set room prices")
    outcomes = {r["request"]: r["outcome"] for r in _inbox(server_module)["requests"]}
    assert outcomes == {LEGAL: "declined", "a hotel chain wants ai to set room prices": "ideas"}


def test_a_pasted_document_reaches_the_administrator_as_a_short_topic(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _ideas(PASTE), query=PASTE)
    [req] = _inbox(server_module)["requests"]
    assert req["request"].endswith("[pasted material]") and len(req["request"]) <= 200


def test_the_same_request_in_other_words_is_one_entry_that_counts_up(server_module, monkeypatch):
    first = "give me few of the use cases where it is for ai based campus."
    second = "use cases for an AI based campus"
    _ask(server_module, monkeypatch, "user-1", _ideas(first), query=first)
    _ask(server_module, monkeypatch, "user-1", _ideas(second), query=second)
    [req] = _inbox(server_module)["requests"]
    assert req["asked_count"] == 2 and req["request"] == first                      # the first wording stays; the count goes up


def test_different_topics_from_the_same_person_stay_separate(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _declined(LEGAL), query=LEGAL)
    _ask(server_module, monkeypatch, "user-1", _declined("hotel room pricing with ai"), query="hotel room pricing with ai")
    assert len(_inbox(server_module)["requests"]) == 2


def test_a_follow_up_after_a_refusal_is_recorded_as_the_topic_it_follows_and_merges_with_it(server_module, monkeypatch):
    topic = "A space tourism company wants to plan orbital launch schedules with AI."
    _ask(server_module, monkeypatch, "user-1", _declined(topic), query=topic)

    def follow_up(**kw):
        resolved = ResolvedQuery(original_user_query="ok just give me a use case anyway", standalone_query=topic,
                                 turn_intent=TurnIntent.CONTINUE_PREVIOUS)
        return ConversationResponse(conversation_id="c", turn_id=2, user_query="ok just give me a use case anyway", resolved_query=resolved,
                                    grounded_response=_ideas(topic), evidence_package=None)
    monkeypatch.setattr(server_module, "process_conversation_turn", follow_up)
    res = _client(server_module, "user-1").post("/api/generate", json={"query": "ok just give me a use case anyway", "session_id": "s-user-1"})
    assert res.status_code == 200
    [req] = _inbox(server_module)["requests"]
    assert req["request"] == topic and req["asked_count"] == 2 and req["outcome"] == "ideas"      # one entry, never "ok just give me..."


def test_a_question_back_to_the_user_is_recorded_only_once_they_answer(server_module, monkeypatch):
    _ask(server_module, monkeypatch, "user-1", _needs_goal(), query=ASK)
    assert _inbox(server_module, "all")["requests"] == []                                           # asked what they want: not a request yet
    answer = "to cut emergency department waiting times at a hospital by forecasting patient arrivals"
    _ask(server_module, monkeypatch, "user-1", _ideas(answer), query=answer)
    assert [r["request"] for r in _inbox(server_module)["requests"]] == [answer]                    # the answer is the request


def test_the_store_itself_ignores_replies_tests_and_questions_back(server_module):
    for text, outcome in (("skip", "declined"), ("[QA] something real about legal bylaws", "declined"),
                          ("a real topic about legal bylaws", "needs_goal"), ("   ", "ideas")):
        request_store.record_request("u1", "e@x.net", "N", text, outcome)
    assert request_store.list_requests("all")["requests"] == []
    request_store.record_request("u1", "e@x.net", "N", LEGAL, "declined")
    assert [r["request"] for r in request_store.list_requests("all")["requests"]] == [LEGAL]


# ── a request to MAKE something from an earlier answer names nothing the library lacks ─────────────────────────────────────

@pytest.mark.parametrize("message", [
    "create sales pitch for 3rd topic", "make a presentation on the second one", "draft an email about that",
    "Can you prepare a pitch for the previous topic", "write a one-pager for this",
])
def test_a_request_to_make_something_from_an_earlier_answer_is_not_a_use_case_request(message):
    assert topic_for(message) == ""


@pytest.mark.parametrize("message", [
    "Create a presentation on underwater basket weaving", "make a sales pitch for a university digital campus programme",
    "Create a use case to cut emergency department waiting times",
])
def test_a_request_to_make_something_about_a_real_subject_is_still_a_request(message):
    assert topic_for(message) == " ".join(message.split())


# ── a general question is never "someone wants a use case the library lacks" ───────────────────────────────────────────────

@pytest.mark.parametrize("message", [
    "What use cases does Econz have, by industry?", "give me some use cases", "what use cases do you have", "show me all use cases by industry",
    "what can Econz do", "list the use cases", "show me the healthcare use cases", "tell me about the retail use cases",
])
def test_a_general_or_library_industry_question_is_not_a_missing_use_case(message):
    """Seen live: the welcome card 'What use cases does Econz have, by industry?' was refused once by the guard and landed in the inbox."""
    assert topic_for(message) == ""


@pytest.mark.parametrize("message", [
    "Show me use cases for aviation", "Is there a use case for tracking tea leaf weights", "use cases for hotel housekeeping",
    "Create a use case to cut emergency department waiting times at a hospital",
])
def test_a_request_for_something_specific_is_still_reported(message):
    assert topic_for(message) == " ".join(message.split())
