"""
tests/test_small_talk.py

Only a bare greeting, thanks or goodbye is answered without the model. Everything else must still reach it.
"""
import pytest

from src.conversation import small_talk as st


@pytest.mark.parametrize("message, kind", [
    ("hi", "greeting"), ("Hi!", "greeting"), ("hello", "greeting"), ("hey there", "greeting"), ("hi team.", "greeting"),
    ("good morning", "greeting"), ("Good Evening!", "greeting"), ("hiii", "greeting"), ("hello econz", "greeting"),
    ("thanks", "thanks"), ("thank you", "thanks"), ("thank you so much", "thanks"), ("thanks!", "thanks"),
    ("thanks, that helps", "thanks"), ("Thx", "thanks"), ("thanks a lot team", "thanks"), ("thank you, this was helpful", "thanks"),
    ("bye", "goodbye"), ("goodbye", "goodbye"), ("see you later", "goodbye"), ("take care!", "goodbye"),
])
def test_bare_small_talk_is_recognised(message, kind):
    assert st.kind_of(message) == kind and st.reply_for(message) == st.REPLIES[kind]


@pytest.mark.parametrize("message", [
    "hi, tell me about banking",                      # a request after the greeting
    "hello can you help me find a use case",
    "thanks, now give me retail use cases",           # thanks plus a new request
    "thanks for the fraud use cases, make it shorter",
    "hello?",                                         # a question mark: not just a greeting
    "hey, what can you do",
    "what can you do", "who are you", "how can you help me",       # about the assistant: the model answers these
    "ok", "yes", "sure", "got it", "no", "go on",     # may be the answer to a question the assistant just asked
    "bye bye bye bye bye bye bye bye",                # too long to be a plain goodbye
    "", "   ", "hi " * 9,
    "namaste", "hola",                                # other languages go to the model
    "thanks but that is wrong",                       # thanks with a complaint
])
def test_anything_else_still_reaches_the_model(message):
    assert st.kind_of(message) is None and st.reply_for(message) is None


def test_the_replies_are_plain_and_promise_nothing_untrue():
    for reply in st.REPLIES.values():
        assert reply.strip() and len(reply.split()) < 40
        for word in ("guarantee", "100%", "always"):
            assert word not in reply.lower()
