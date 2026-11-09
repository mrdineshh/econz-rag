"""
src/conversation/db_conversation_store.py

Conversation state kept in the application database (Cloud SQL in production, SQLite locally), so
"the second one", a half-finished email or the list of deliverables already made survive a Cloud Run
restart and work when a later turn lands on another instance.

The database is the source of truth: every get_state reads it, every save_state writes it. A small
in-process copy is kept only as a fallback for a database outage, so a blip degrades to the old
single-instance behaviour instead of failing the chat.
"""
from __future__ import annotations

import dataclasses
import enum
import json
import threading
from typing import Any, Dict, Optional

from src.conversation.conversation_models import ConversationState
from src.conversation.conversation_store import BaseConversationStore, InMemoryConversationStore

_TABLE = "conversation_state"


def _is_sqlite() -> bool:
    import os
    return os.environ.get("DATABASE_URL", "").lower().startswith("sqlite")


def _encode(obj: Any) -> Any:
    """json.dumps fallback for the dataclasses and enums that ride along inside a state."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    return str(obj)


def dump_state(state: ConversationState) -> str:
    return json.dumps(state.model_dump(), default=_encode)


def _rebuild_intent(raw: Any) -> Any:
    from src.generation.content_agent.models import DeliverableIntent, DeliverableType
    if not isinstance(raw, dict):
        return raw

    def _types(values):
        out = []
        for v in values or []:
            try:
                out.append(DeliverableType(v))
            except ValueError:
                continue
        return out

    try:
        dtype = DeliverableType(raw.get("deliverable_type", "NONE"))
    except ValueError:
        dtype = DeliverableType.NONE
    return DeliverableIntent(
        deliverable_type=dtype,
        deliverable_types=_types(raw.get("deliverable_types")),
        deliverable_confidence=float(raw.get("deliverable_confidence") or 0.0),
        clarification_needed=bool(raw.get("clarification_needed")),
        excluded_types=_types(raw.get("excluded_types")),
        original_user_instruction=raw.get("original_user_instruction") or "",
        requested_columns=list(raw.get("requested_columns") or []),
    )


def _rebuild_plan(raw: Any) -> Any:
    """Turn the stored dict back into the RetrievalPlan the pipeline reads attributes from."""
    from src.retrieval.query_director import RetrievalPlan
    if not isinstance(raw, dict):
        return raw
    names = {f.name for f in dataclasses.fields(RetrievalPlan) if f.init}
    kwargs = {k: v for k, v in raw.items() if k in names}
    kwargs["deliverable_intent"] = _rebuild_intent(raw.get("deliverable_intent"))
    try:
        return RetrievalPlan(**kwargs)
    except TypeError:
        return None


def load_state(payload: str) -> ConversationState:
    state = ConversationState.model_validate(json.loads(payload))
    for turn in state.turns:
        turn.resolved_query.retrieval_plan = _rebuild_plan(turn.resolved_query.retrieval_plan)
    return state


class DbConversationStore(BaseConversationStore):
    """Database-backed store with an in-process fallback copy (see module docstring)."""

    def __init__(self, max_turns: int = 100, fallback: Optional[InMemoryConversationStore] = None):
        self._max_turns = max_turns
        self._fallback = fallback or InMemoryConversationStore(max_turns=max_turns)
        self._ready = False
        self._init_lock = threading.Lock()

    # -- plumbing -------------------------------------------------------------------------------
    def _connect(self):
        from src.utils.db import get_db_connection
        conn = get_db_connection()
        if not self._ready:
            with self._init_lock:
                if not self._ready:
                    self._create_table(conn)
                    self._ready = True
        return conn

    @staticmethod
    def _create_table(conn) -> None:
        if _is_sqlite():
            ddl = (f"CREATE TABLE IF NOT EXISTS {_TABLE} (conversation_key TEXT PRIMARY KEY, "
                   "state_json TEXT NOT NULL, updated_at TEXT NOT NULL DEFAULT (datetime('now')))")
        else:
            ddl = (f"CREATE TABLE IF NOT EXISTS {_TABLE} (conversation_key TEXT PRIMARY KEY, "
                   "state_json TEXT NOT NULL, updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW())")
        cur = conn.cursor()
        cur.execute(ddl)
        conn.commit()

    @staticmethod
    def _ph() -> str:
        return "?" if _is_sqlite() else "%s"

    # -- BaseConversationStore ------------------------------------------------------------------
    def get_state(self, conversation_id: str) -> Optional[ConversationState]:
        try:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(f"SELECT state_json FROM {_TABLE} WHERE conversation_key = {self._ph()}",
                            (conversation_id,))
                row = cur.fetchone()
            finally:
                conn.close()
            if row is None:
                return None
            return load_state(row["state_json"])
        except Exception as exc:
            print(f"[conversation-store] read failed, using in-process copy: {type(exc).__name__}: {exc}")
            return self._fallback.get_state(conversation_id)

    def save_state(self, state: ConversationState) -> None:
        if len(state.turns) > self._max_turns:
            state = state.model_copy(deep=True)
            state.turns = state.turns[-self._max_turns:]
        self._fallback.save_state(state)
        try:
            payload = dump_state(state)
            ph = self._ph()
            conn = self._connect()
            try:
                cur = conn.cursor()
                now = "datetime('now')" if _is_sqlite() else "NOW()"
                cur.execute(
                    f"INSERT INTO {_TABLE} (conversation_key, state_json, updated_at) "
                    f"VALUES ({ph}, {ph}, {now}) "
                    f"ON CONFLICT (conversation_key) DO UPDATE SET "
                    f"state_json = EXCLUDED.state_json, updated_at = {now}",
                    (state.conversation_id, payload),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception as exc:
            print(f"[conversation-store] write failed, kept in-process copy only: {type(exc).__name__}: {exc}")

    def delete_state(self, conversation_id: str) -> None:
        self._fallback.delete_state(conversation_id)
        try:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(f"DELETE FROM {_TABLE} WHERE conversation_key = {self._ph()}", (conversation_id,))
                conn.commit()
            finally:
                conn.close()
        except Exception as exc:
            print(f"[conversation-store] delete failed: {type(exc).__name__}: {exc}")

    def clear_all(self) -> None:
        self._fallback.clear_all()
        try:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(f"DELETE FROM {_TABLE}")
                conn.commit()
            finally:
                conn.close()
        except Exception as exc:
            print(f"[conversation-store] clear failed: {type(exc).__name__}: {exc}")

    def lock(self, conversation_id: str):
        # Serialises turns of one chat within this process; a second instance is not covered, but a
        # user only sends the next message after the previous answer, so overlap is rare.
        return self._fallback.lock(conversation_id)
