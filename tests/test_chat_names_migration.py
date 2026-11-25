"""
tests/test_chat_names_migration.py

Older conversations carried the first 28 characters of the first question as their name ("Can you give me some use cas..."). Listing a user's
conversations now gives those the short name new ones get, and leaves every other name alone.
"""
import pytest

from src.storage import chat_store
from src.storage.chat_store import (
    _old_auto_title, create_or_get_conversation, list_conversations, retitle_auto_titles, save_message_turn, update_conversation_title,
)

USER, OTHER = "user-1", "user-2"
LONG = "Can you give me some use cases for healthcare in rural areas?"
SHORT = "Use cases for healthcare in rural areas"


@pytest.fixture()
def db(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'chats.db'}")
    chat_store.init_chat_tables()


def _chat(session, user, query, title=None):
    create_or_get_conversation(session, user)
    save_message_turn(session_id=session, user_id=user, user_query=query, output_type="chat", response={"chat_response": "ok"})
    if title is not None:
        update_conversation_title(session, user, title)


def _titles(user):
    return {c["session_id"]: c["title"] for c in list_conversations(user)}


def test_an_older_conversation_gets_the_short_name(db):
    _chat("s1", USER, LONG, title=_old_auto_title(LONG))                           # the name the old rule made
    assert _old_auto_title(LONG) == LONG[:28] + "…"
    assert _titles(USER)["s1"] == SHORT


def test_a_name_the_person_typed_is_never_touched(db):
    edited = _old_auto_title(LONG)[:-1] + " (edited)"
    _chat("s1", USER, LONG, title="Rural health pitch for Dr Rao")
    _chat("s2", USER, LONG, title=edited)
    assert _titles(USER) == {"s1": "Rural health pitch for Dr Rao", "s2": edited}


def test_a_short_first_question_that_was_its_own_name_is_tidied_too(db):
    _chat("s1", USER, "give me some use cases", title="give me some use cases")      # under 28 characters: the whole question was the name
    assert _titles(USER)["s1"] == "Use cases"


def test_only_the_owners_conversations_are_renamed_and_the_order_does_not_change(db):
    _chat("a", USER, LONG, title=_old_auto_title(LONG))
    _chat("b", OTHER, LONG, title=_old_auto_title(LONG))
    order_before = [c["session_id"] for c in list_conversations(OTHER)]
    assert _titles(OTHER) == {"b": SHORT}                                              # reading OTHER's list renamed OTHER's chat...
    assert chat_store.get_conversation_history  # (imported)
    assert retitle_auto_titles(USER) == 1                                              # ...and left USER's alone until USER's list is read
    assert [c["session_id"] for c in list_conversations(OTHER)] == order_before


def test_renaming_twice_does_nothing_more(db):
    _chat("s1", USER, LONG, title=_old_auto_title(LONG))
    assert retitle_auto_titles(USER) == 1 and retitle_auto_titles(USER) == 0


def test_a_failure_in_naming_never_breaks_saving_or_listing(db, monkeypatch):
    def boom(query, fallback="New Conversation"):
        raise RuntimeError("boom")
    monkeypatch.setattr("src.storage.chat_title.short_title", boom)
    _chat("s1", USER, LONG)                                                            # the turn is still saved, with the old style of name
    assert _titles(USER)["s1"] == _old_auto_title(LONG)
    assert retitle_auto_titles(USER) == 0 and len(list_conversations(USER)) == 1       # and listing still works
