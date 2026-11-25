"""
tests/test_chat_title_model.py

A new conversation is first named by the rule (instant), then renamed in the background with a topic title from the small model. The model's
reply is cleaned before use, a name the person typed is never replaced, and any failure leaves the rule's name in place.
"""
import pytest

from src.storage import chat_store, chat_title
from src.storage.chat_store import create_or_get_conversation, list_conversations, save_message_turn, update_conversation_title, upgrade_title

USER = "user-1"
QUERY = "Can you give me some use cases for healthcare in rural areas?"
RULE = "Use cases for healthcare in rural areas"


@pytest.fixture()
def db(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'chats.db'}")
    chat_store.init_chat_tables()


def _chat(session):
    create_or_get_conversation(session, USER)
    save_message_turn(session_id=session, user_id=USER, user_query=QUERY, output_type="chat", response={"chat_response": "ok"})


def _title(session):
    return {c["session_id"]: c["title"] for c in list_conversations(USER)}[session]


def test_the_models_reply_is_cleaned_into_a_short_title():
    assert chat_title.clean_ai_title('"Rural healthcare use cases"') == "Rural healthcare use cases"
    assert chat_title.clean_ai_title("Title: **Fraud detection pitch**.") == "Fraud detection pitch"
    assert chat_title.clean_ai_title("first line only\nsecond line") == "First line only"
    assert chat_title.clean_ai_title("one two three four five six seven") == "One two three four five six"[:48]


def test_titles_come_out_in_one_style_sentence_case_with_acronyms_kept():
    assert chat_title.clean_ai_title("Rural Healthcare Use Cases") == "Rural healthcare use cases"
    assert chat_title.clean_ai_title("HRM automation ideas for SAP") == "HRM automation ideas for SAP"


def test_unusable_replies_are_rejected():
    for bad in ("", "   ", "New Conversation", "Chat about healthcare", "Untitled", "ok",
                "this is far too long to be a title for a chat in a sidebar at all"):
        assert chat_title.clean_ai_title(bad) == "", bad


def test_the_model_title_replaces_the_rule_title(db, monkeypatch):
    _chat("s1")
    assert _title("s1") == RULE
    monkeypatch.setattr("src.storage.chat_title.ai_title", lambda q, a="": "Rural healthcare access ideas")
    assert upgrade_title("s1", USER, QUERY, "answer") is True
    assert _title("s1") == "Rural healthcare access ideas"


def test_a_name_the_person_typed_is_never_replaced(db, monkeypatch):
    _chat("s1")
    update_conversation_title("s1", USER, "My own name")
    monkeypatch.setattr("src.storage.chat_title.ai_title", lambda q, a="": "Something else")
    assert upgrade_title("s1", USER, QUERY) is False
    assert _title("s1") == "My own name"


def test_a_model_failure_keeps_the_rule_title(db, monkeypatch):
    _chat("s1")
    monkeypatch.setattr("src.storage.chat_title.ai_title", lambda q, a="": "")
    assert upgrade_title("s1", USER, QUERY) is False
    assert _title("s1") == RULE


def test_another_users_conversation_is_not_touched(db, monkeypatch):
    _chat("s1")
    monkeypatch.setattr("src.storage.chat_title.ai_title", lambda q, a="": "Hijacked")
    assert upgrade_title("s1", "someone-else", QUERY) is False
    assert _title("s1") == RULE


def test_the_model_is_never_called_under_test_or_when_switched_off(monkeypatch):
    assert chat_title.ai_title(QUERY) == ""                       # PYTEST_CURRENT_TEST is set
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("AI_CHAT_TITLES", "off")
    assert chat_title.ai_title(QUERY) == ""
