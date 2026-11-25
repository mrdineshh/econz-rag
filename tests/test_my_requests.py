"""
tests/test_my_requests.py

A person can see what became of the use cases they asked for: still waiting, or handled with the note the team left. They only ever see their
own, and nothing about the administrator who handled it.
"""
import pytest
from fastapi.testclient import TestClient

from src.storage import request_store
from src.storage.chat_store import init_chat_tables


@pytest.fixture()
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'mine.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    init_chat_tables()
    import api.server as srv
    from fastapi import Request

    async def who(request: Request) -> str:
        return request.headers.get("X-User", "user-1")

    srv.app.dependency_overrides[srv.get_current_uid] = who
    yield srv
    srv.app.dependency_overrides.clear()


def _ask(user, text, email="x@econz.net"):
    return request_store.record_request(user, email, "Name", text, "declined")


def test_a_person_sees_their_waiting_and_handled_requests(server):
    waiting = _ask("user-1", "Use case for hospital waiting times")
    done = _ask("user-1", "Use case for warehouse picking routes")
    assert request_store.set_status(done, "handled", "Added to the library under Logistics.", "vaishnavi.n@econz.net")
    got = request_store.my_requests("user-1")
    by_id = {r["id"]: r for r in got}
    assert by_id[waiting]["status"] == "open" and by_id[waiting]["note"] == ""
    assert by_id[done]["status"] == "handled" and by_id[done]["note"] == "Added to the library under Logistics." and by_id[done]["handled_at"]
    assert got[0]["id"] == done                                           # what just changed comes first


def test_only_their_own_requests_and_never_who_handled_them(server):
    mine = _ask("user-1", "Mine: use case for hospital waiting times")
    _ask("user-2", "Theirs: use case for airline baggage tracking")
    request_store.set_status(mine, "handled", "Done", "dinesh.h@econz.net")
    got = request_store.my_requests("user-1")
    assert [r["request"] for r in got] == ["Mine: use case for hospital waiting times"]
    assert "dinesh" not in repr(got) and "handled_by" not in got[0]


def test_reopening_a_request_hides_the_old_note(server):
    rid = _ask("user-1", "Use case for hospital waiting times")
    request_store.set_status(rid, "handled", "Done", "a@econz.net")
    request_store.set_status(rid, "open", "internal: not yet", "a@econz.net")
    assert request_store.my_requests("user-1")[0]["note"] == ""


def test_the_endpoint_returns_only_the_callers_requests(server):
    _ask("user-1", "Use case for hospital waiting times")
    _ask("user-2", "Use case for airline baggage tracking")
    body = TestClient(server.app, headers={"X-User": "user-2"}).get("/api/requests/mine").json()
    assert [r["request"] for r in body["requests"]] == ["Use case for airline baggage tracking"]
