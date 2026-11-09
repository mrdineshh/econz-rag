"""Per-user rate limits, and conversation state that survives a restart (database-backed store)."""
import pytest
from fastapi.testclient import TestClient

from src.conversation.conversation_models import (
    ConversationState, ConversationTurn, ResolvedQuery, TurnIntent,
)
from src.conversation.conversation_store import InMemoryConversationStore
from src.conversation.db_conversation_store import DbConversationStore
from src.generation.content_agent.models import DeliverableIntent, DeliverableType
from src.retrieval.query_director import RetrievalPlan, plan_retrieval_rules
from src.utils.rate_limit import RateLimiter, RateLimitExceeded


# ── Rate limiter ────────────────────────────────────────────────────────────────

class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture()
def limits(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_CHAT_PER_MIN", "3")
    monkeypatch.setenv("RATE_LIMIT_CHAT_PER_DAY", "5")


def test_burst_over_the_per_minute_limit_is_refused(limits):
    clock, rl = _Clock(), None
    rl = RateLimiter(clock=clock)
    for _ in range(3):
        rl.check("u1", "chat")
    with pytest.raises(RateLimitExceeded) as exc:
        rl.check("u1", "chat")
    assert exc.value.scope == "minute" and 1 <= exc.value.retry_after <= 60


def test_the_window_slides_and_other_users_are_unaffected(limits):
    clock = _Clock()
    rl = RateLimiter(clock=clock)
    for _ in range(3):
        rl.check("u1", "chat")
    rl.check("u2", "chat")                      # another user is not limited by u1
    clock.now += 61
    rl.check("u1", "chat")                      # a minute later u1 may continue


def test_the_daily_cap_applies_across_minutes(limits):
    clock = _Clock()
    rl = RateLimiter(clock=clock)
    for _ in range(5):
        rl.check("u1", "chat")
        clock.now += 61
    with pytest.raises(RateLimitExceeded) as exc:
        rl.check("u1", "chat")
    assert exc.value.scope == "day"
    clock.now += 86400
    rl.check("u1", "chat")


def test_buckets_are_counted_separately(limits):
    rl = RateLimiter(clock=_Clock())
    for _ in range(3):
        rl.check("u1", "chat")
    rl.check("u1", "revise")                    # revising has its own allowance


def test_a_limit_of_zero_switches_it_off(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_CHAT_PER_MIN", "0")
    monkeypatch.setenv("RATE_LIMIT_CHAT_PER_DAY", "0")
    rl = RateLimiter(clock=_Clock())
    for _ in range(100):
        rl.check("u1", "chat")


@pytest.fixture()
def server_module(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'rl.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    import api.server as server
    from src.utils.rate_limit import get_rate_limiter

    get_rate_limiter().reset()
    server.app.dependency_overrides[server.get_current_uid] = lambda: "u1"
    yield server
    server.app.dependency_overrides.clear()
    get_rate_limiter().reset()


def test_the_api_answers_429_with_retry_after(server_module, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_CHAT_PER_MIN", "2")
    monkeypatch.setattr(server_module, "_open_turn_session", lambda req, uid: (_ for _ in ()).throw(
        server_module.HTTPException(status_code=400, detail="stop here")))
    client = TestClient(server_module.app)
    body = {"query": "hello", "session_id": "s1"}
    assert client.post("/api/generate", json=body).status_code == 400      # got past the limiter
    assert client.post("/api/generate", json=body).status_code == 400
    res = client.post("/api/generate", json=body)
    assert res.status_code == 429
    assert int(res.headers["Retry-After"]) >= 1
    assert "too quickly" in res.json()["detail"]
    # The streaming route shares the same allowance.
    assert client.post("/api/generate/stream", json=body).status_code == 429


# ── Database-backed conversation state ──────────────────────────────────────────

@pytest.fixture()
def db_store(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'state.db'}")
    return DbConversationStore()


def _state(key="u1:s1"):
    plan = plan_retrieval_rules("List the retail use cases")
    plan.deliverable_intent = DeliverableIntent(
        deliverable_type=DeliverableType.PRESENTATION,
        deliverable_types=[DeliverableType.PRESENTATION, DeliverableType.EMAIL],
        deliverable_confidence=0.9,
        excluded_types=[DeliverableType.DOCUMENT],
        original_user_instruction="make me a deck and an email",
    )
    resolved = ResolvedQuery(
        original_user_query="List the retail use cases", standalone_query="List the retail use cases",
        turn_intent=TurnIntent.NEW_QUERY, retrieval_plan=plan,
    )
    return ConversationState(
        conversation_id=key,
        turns=[ConversationTurn(turn_id=1, user_query="List the retail use cases", resolved_query=resolved)],
        last_standalone_query="List the retail use cases",
        last_chunk_ids=["c1", "c2"],
        generated_types=["PRESENTATION"],
        pending_email={"stage": "details"},
    )


def test_state_survives_a_new_store_instance(db_store, monkeypatch, tmp_path):
    db_store.save_state(_state())
    fresh = DbConversationStore()               # what a restarted / second instance sees
    got = fresh.get_state("u1:s1")
    assert got is not None
    assert got.last_chunk_ids == ["c1", "c2"]
    assert got.generated_types == ["PRESENTATION"]
    assert got.pending_email == {"stage": "details"}
    assert got.last_standalone_query == "List the retail use cases"


def test_the_retrieval_plan_comes_back_as_a_real_plan(db_store):
    db_store.save_state(_state())
    plan = DbConversationStore().get_state("u1:s1").turns[0].resolved_query.retrieval_plan
    assert isinstance(plan, RetrievalPlan)
    assert plan.retrieval_mode and plan.intent
    intent = plan.deliverable_intent
    assert intent.deliverable_type == DeliverableType.PRESENTATION
    assert intent.all_types == [DeliverableType.PRESENTATION, DeliverableType.EMAIL]
    assert intent.excluded_types == [DeliverableType.DOCUMENT]


def test_saving_again_replaces_and_delete_removes(db_store):
    state = _state()
    db_store.save_state(state)
    state.last_chunk_ids = ["c9"]
    db_store.save_state(state)
    assert DbConversationStore().get_state("u1:s1").last_chunk_ids == ["c9"]
    db_store.delete_state("u1:s1")
    assert DbConversationStore().get_state("u1:s1") is None


def test_unknown_conversation_is_none(db_store):
    assert db_store.get_state("nobody:none") is None


def test_a_database_outage_falls_back_to_the_in_process_copy(db_store, monkeypatch):
    db_store.save_state(_state())

    def boom():
        raise RuntimeError("database unreachable")

    monkeypatch.setattr("src.utils.db.get_db_connection", boom)
    got = db_store.get_state("u1:s1")
    assert got is not None and got.last_chunk_ids == ["c1", "c2"]
    db_store.save_state(_state("u1:s2"))        # a write during the outage must not raise


def test_turns_are_capped(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'cap.db'}")
    store = DbConversationStore(max_turns=2)
    state = _state()
    base = state.turns[0]
    state.turns = [base.model_copy(update={"turn_id": i}) for i in range(1, 6)]
    store.save_state(state)
    assert [t.turn_id for t in DbConversationStore().get_state("u1:s1").turns] == [4, 5]


def test_default_store_choice(monkeypatch):
    from src.conversation.conversation_store import _build_default_store
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.delenv("CONVERSATION_STORE", raising=False)
    assert isinstance(_build_default_store(), InMemoryConversationStore)
    monkeypatch.setenv("K_SERVICE", "econz")
    assert isinstance(_build_default_store(), DbConversationStore)
    monkeypatch.setenv("CONVERSATION_STORE", "memory")
    assert isinstance(_build_default_store(), InMemoryConversationStore)
    monkeypatch.setenv("CONVERSATION_STORE", "db")
    assert isinstance(_build_default_store(), DbConversationStore)
