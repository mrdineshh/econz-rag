"""
src/conversation/conversation_store.py

Phase 7: Pluggable Conversation Store Interface & In-Memory Store

Provides an abstract interface for conversation state management with a default
thread-safe in-memory implementation. Can be swapped for PostgreSQL, Redis, or
other backing stores without modifying the conversational pipeline.
"""

from __future__ import annotations

import contextlib
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Dict, Optional

from src.conversation.conversation_models import ConversationState


class BaseConversationStore(ABC):
    """Abstract interface for managing conversation state across turns."""

    @abstractmethod
    def get_state(self, conversation_id: str) -> Optional[ConversationState]:
        """Retrieve the state for a given conversation_id, or None if not found."""
        pass

    @abstractmethod
    def save_state(self, state: ConversationState) -> None:
        """Persist or update the conversation state."""
        pass

    @abstractmethod
    def delete_state(self, conversation_id: str) -> None:
        """Delete conversation state for a given conversation_id."""
        pass

    @abstractmethod
    def clear_all(self) -> None:
        """Clear all conversation states (useful for test resets)."""
        pass

    def lock(self, conversation_id: str):
        """
        Context manager serialising turns of ONE conversation (read-modify-write of its state).
        Stores that cannot offer this return a no-op context.
        """
        return contextlib.nullcontext()


class InMemoryConversationStore(BaseConversationStore):
    """
    Thread-safe in-memory store for multi-turn conversation states.

    - LRU eviction: reading or saving a conversation marks it most-recently-used, so an active
      chat is never the first one dropped.
    - Each conversation keeps at most `max_turns` turns (oldest dropped) so memory and the
      per-call deep copy stay bounded.
    - `lock()` gives per-conversation mutual exclusion for the get -> mutate -> save sequence.
    """

    def __init__(self, max_conversations: int = 1000, max_turns: int = 100):
        self._store: "OrderedDict[str, ConversationState]" = OrderedDict()
        self._lock = threading.RLock()
        self._max_conversations = max_conversations
        self._max_turns = max_turns
        self._conv_locks: Dict[str, threading.RLock] = {}

    def get_state(self, conversation_id: str) -> Optional[ConversationState]:
        with self._lock:
            state = self._store.get(conversation_id)
            if state is None:
                return None
            self._store.move_to_end(conversation_id)
            # Return deep copy / pydantic copy to prevent side effects
            return state.model_copy(deep=True)

    def save_state(self, state: ConversationState) -> None:
        with self._lock:
            if state.conversation_id not in self._store:
                while len(self._store) >= self._max_conversations:
                    oldest_key, _ = self._store.popitem(last=False)
                    self._conv_locks.pop(oldest_key, None)
            stored = state.model_copy(deep=True)
            if len(stored.turns) > self._max_turns:
                stored.turns = stored.turns[-self._max_turns:]
            self._store[state.conversation_id] = stored
            self._store.move_to_end(state.conversation_id)

    def delete_state(self, conversation_id: str) -> None:
        with self._lock:
            self._store.pop(conversation_id, None)
            self._conv_locks.pop(conversation_id, None)

    def clear_all(self) -> None:
        with self._lock:
            self._store.clear()
            self._conv_locks.clear()

    def lock(self, conversation_id: str):
        with self._lock:
            return self._conv_locks.setdefault(conversation_id, threading.RLock())


# ── Global Singleton Factory ──────────────────────────────────────────────────

_DEFAULT_STORE: Optional[BaseConversationStore] = None
_STORE_LOCK = threading.Lock()


def _build_default_store() -> BaseConversationStore:
    """
    CONVERSATION_STORE=db keeps state in the application database (survives restarts, shared by
    every Cloud Run instance); anything else keeps it in process memory. The database is used by
    default on Cloud Run (K_SERVICE is set) and in-memory everywhere else, so tests and local
    runs behave as before.
    """
    import os
    choice = os.environ.get("CONVERSATION_STORE", "").strip().lower()
    if choice == "db" or (not choice and os.environ.get("K_SERVICE")):
        from src.conversation.db_conversation_store import DbConversationStore
        return DbConversationStore()
    return InMemoryConversationStore()


def get_conversation_store() -> BaseConversationStore:
    """Return the global conversation store instance."""
    global _DEFAULT_STORE
    with _STORE_LOCK:
        if _DEFAULT_STORE is None:
            _DEFAULT_STORE = _build_default_store()
        return _DEFAULT_STORE


def set_conversation_store(store: BaseConversationStore) -> None:
    """Set or override the global conversation store instance (e.g. for testing)."""
    global _DEFAULT_STORE
    with _STORE_LOCK:
        _DEFAULT_STORE = store
