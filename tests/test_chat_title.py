"""
tests/test_chat_title.py

The sidebar shows a short name for each conversation, not the whole first message. The browser uses the same rule
(frontend/src/lib/chatTitle.js; frontend/tests/chatTitle.test.js has the same examples), so the name does not change on reload.
"""
import pytest

from src.storage.chat_title import MAX_CHARS, MAX_WORDS, short_title

EXAMPLES = [
    ("Can you give me some use cases for HRM?", "Use cases for HRM"),
    ("make a presentation on remote patient monitoring", "Presentation on remote patient monitoring"),
    ("go through this document and tell me which industry it aligns with", "Which industry it aligns with"),
    ("What use cases does Econz have, by industry?", "Use cases by industry"),
    ("hi", "Hi"),
    ("hi team.", "Hi team"),
    ("give me some use cases", "Use cases"),
    ("is there any use case for HR recruitment", "Use case for HR recruitment"),
    ("Draft an email to a plant manager about predictive maintenance", "Email to a plant manager about predictive..."),
    ("tell me about fraud detection in banks", "Fraud detection in banks"),
    ("what are the different types of mail templates", "Different types of mail templates"),
    ("I would like to know new use cases for retail", "New use cases for retail"),
    ("can i get a use case for the digital campus guide", "Use case for the digital campus guide"),
    ("[QA] show me the retail use cases", "Retail use cases"),
]


@pytest.mark.parametrize("query, title", EXAMPLES)
def test_a_conversation_is_named_by_what_it_is_about(query, title):
    assert short_title(query) == title


def test_a_name_is_short_whatever_the_message_and_never_empty():
    long_message = "Please prepare a detailed comprehensive presentation covering every single capability that Econz offers to hospitals " * 3
    title = short_title(long_message)
    assert len(title.rstrip(".").split()) <= MAX_WORDS and len(title) <= MAX_CHARS + 3 and title.endswith("...")
    assert short_title("") == "New Conversation" and short_title("   ") == "New Conversation" and short_title(None) == "New Conversation"
    assert short_title("give me some", fallback="x") != ""                           # nothing but lead-in: the message itself is used


def test_an_article_is_not_eaten_from_the_middle_of_a_word():
    """'an email' lost its 'a' and 'about' became 'Bout' before the lead-ins required a whole word."""
    assert short_title("Draft an email for a CFO").startswith("Email for a CFO")
    assert short_title("tell me about fraud").startswith("Fraud")


def test_a_new_conversation_is_named_with_this_rule_when_its_first_turn_is_saved():
    import inspect
    from src.storage import chat_store
    source = inspect.getsource(chat_store.save_turn) if hasattr(chat_store, "save_turn") else open(chat_store.__file__, encoding="utf-8").read()
    assert "short_title(" in source and "user_query[:28]" not in source
