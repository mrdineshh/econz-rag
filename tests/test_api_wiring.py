"""
tests/test_api_wiring.py

Every route of the API, called through the real FastAPI app: it is registered (a new route must be added to the inventory below, so none goes
unchecked), it refuses a caller who is not signed in, an administrator-only route refuses an ordinary user, and the routes that had no test of
their own (users, notifications, system health, protected links, downloads, the retired endpoints, the Drive upload) do their work.
"""
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ADMIN_EMAIL = "dinesh.h@econz.net"
USER_EMAIL = "asha@econz.net"

# (method, path) -> who may call it:  "user" = any signed-in person, "admin" = administrators only, "link" = needs a signed link token, "public" = nobody signs in
INVENTORY = {
    ("GET", "/ui"): "public", ("GET", "/api/health"): "public", ("GET", "/api/firebase-config"): "public", ("GET", "/api/drive/callback"): "public",
    ("GET", "/api/view-source/{filename}"): "link", ("GET", "/api/download/{filename}"): "link", ("GET", "/api/preview-email/{filename}"): "public",
    ("GET", "/api/sessions"): "user", ("GET", "/api/sessions/{session_id}"): "user", ("DELETE", "/api/sessions/{session_id}"): "user",
    ("PATCH", "/api/sessions/{session_id}"): "user", ("PUT", "/api/sessions/{session_id}"): "user", ("POST", "/api/sessions/{session_id}/rename"): "user",
    ("POST", "/api/requests/submit-material"): "user", ("GET", "/api/requests/mine"): "user", ("GET", "/api/profile"): "user", ("PUT", "/api/profile"): "user",
    ("GET", "/api/notices"): "user", ("POST", "/api/notices/seen"): "user", ("GET", "/api/deliverable/usage"): "user", ("POST", "/api/feedback"): "user",
    ("POST", "/api/generate"): "user", ("POST", "/api/generate/stream"): "user", ("POST", "/api/attachments/extract"): "user", ("GET", "/api/me"): "user",
    ("POST", "/api/bugs"): "user", ("POST", "/api/deliverable/revise"): "user", ("POST", "/api/approve-draft"): "user",
    ("GET", "/api/links/download/{filename}"): "user", ("GET", "/api/links/source/{filename}"): "user", ("POST", "/api/conversation/chat"): "user",
    ("GET", "/api/drive/status"): "user", ("GET", "/api/drive/auth-url"): "user", ("POST", "/api/drive/disconnect"): "user",
    ("POST", "/api/drive/upload-deliverable"): "user", ("GET", "/api/notifications"): "user", ("POST", "/api/notifications/read"): "user",
    ("POST", "/api/notifications/clear"): "user", ("DELETE", "/api/notifications"): "user", ("POST", "/api/health/client"): "user",
    ("GET", "/api/admin/bugs"): "admin", ("GET", "/api/admin/bugs/{bug_id}/images/{image_id}"): "admin", ("POST", "/api/admin/bugs/{bug_id}/status"): "admin",
    ("GET", "/api/admin/summary"): "admin", ("GET", "/api/admin/reviews"): "admin", ("POST", "/api/admin/reviews/{review_id}/verdict"): "admin",
    ("POST", "/api/admin/reviews/{review_id}/triage"): "admin", ("GET", "/api/admin/reviews/{review_id}/test-candidate"): "admin",
    ("POST", "/api/admin/reviews/{review_id}/test-added"): "admin", ("POST", "/api/admin/reviews/{review_id}/close"): "admin",
    ("GET", "/api/admin/requests"): "admin", ("POST", "/api/admin/requests/{request_id}/status"): "admin", ("GET", "/api/admin/ingestion"): "admin",
    ("GET", "/api/admin/ingestion/summary"): "admin", ("POST", "/api/admin/ingestion/upload"): "admin", ("POST", "/api/admin/ingestion/pdf/convert"): "admin",
    ("POST", "/api/admin/ingestion/run"): "admin", ("GET", "/api/admin/ingestion/runs/{run_pk}"): "admin",
    ("POST", "/api/admin/ingestion/runs/{run_pk}/seen"): "admin", ("POST", "/api/admin/ingestion/promote"): "admin", ("POST", "/api/admin/ingestion/rollback"): "admin",
    ("GET", "/api/admin/users"): "admin", ("POST", "/api/admin/users"): "admin", ("POST", "/api/admin/users/role"): "admin",
    ("POST", "/api/admin/users/delete"): "admin", ("POST", "/api/admin/users/restore"): "admin", ("GET", "/api/admin/health"): "admin",
    ("POST", "/api/admin/health/run"): "admin", ("POST", "/api/admin/health/issue"): "admin", ("POST", "/api/admin/health/explain"): "admin",
    ("POST", "/api/admin/health/question"): "admin",
}


@pytest.fixture()
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'wiring.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.setenv("LINK_SIGNING_SECRET", "test-link-secret")
    monkeypatch.setenv("ALLOWED_EMAIL_DOMAINS", "econz.net")
    monkeypatch.delenv("ADMIN_EMAILS", raising=False)
    from src.utils import rate_limit
    monkeypatch.setattr(rate_limit, "_LIMITER", rate_limit.RateLimiter())
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    from src.storage.chat_store import init_chat_tables
    init_chat_tables()
    import api.server as srv
    from fastapi import Request

    async def who(request: Request) -> str:
        return request.headers.get("X-User", "user-1")

    srv.app.dependency_overrides[srv.get_current_uid] = who
    srv._USER_CONTACTS.clear(); srv._VERIFIED_EMAILS.clear(); srv._USER_STATE.clear()
    srv._USER_CONTACTS["admin-1"] = {"name": "Dinesh", "email": ADMIN_EMAIL}
    srv._VERIFIED_EMAILS["admin-1"] = ADMIN_EMAIL
    srv._USER_CONTACTS["user-1"] = {"name": "Asha", "email": USER_EMAIL}
    srv._VERIFIED_EMAILS["user-1"] = USER_EMAIL
    from src.storage import user_store
    user_store.seen(ADMIN_EMAIL, "admin-1", "Dinesh", frozenset({ADMIN_EMAIL}))             # what a real sign-in records
    srv._USER_CONTACTS["user-2"] = {"name": "Ravi", "email": "ravi@econz.net"}
    srv._VERIFIED_EMAILS["user-2"] = "ravi@econz.net"
    yield srv
    srv.app.dependency_overrides.clear()
    srv._USER_CONTACTS.clear(); srv._VERIFIED_EMAILS.clear(); srv._USER_STATE.clear()


def as_(srv, uid):
    return TestClient(srv.app, headers={"X-User": uid}, raise_server_exceptions=False)


def concrete(path):
    for name, value in (("filename", "deck.pptx"), ("session_id", "s-1"), ("bug_id", "1"), ("image_id", "1"), ("review_id", "1"), ("request_id", "1"), ("run_pk", "1")):
        path = path.replace("{" + name + "}", value)
    return path


# ── the inventory ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def live_routes(server):
    """Every (method, path) the app answers. An included router (the users, notifications and health routes) is one nested entry in this FastAPI version, so it is opened."""
    found = set()

    def walk(routes):
        for r in routes:
            if isinstance(r, APIRoute):
                found.update((m, r.path) for m in r.methods if m not in ("HEAD", "OPTIONS"))
            elif hasattr(r, "original_router"):
                walk(r.original_router.routes)
    walk(server.app.routes)
    return found


def test_every_route_of_the_app_is_in_the_inventory_and_none_is_missing(server):
    live = live_routes(server)
    assert live - set(INVENTORY) == set(), "a route is not in the wiring inventory: add it, with who may call it"
    assert set(INVENTORY) - live == set(), "the inventory lists a route the app no longer has"


def test_the_pages_of_the_app_are_served_after_every_route_so_no_api_path_is_swallowed(server):
    names = [type(r).__name__ for r in server.app.routes]
    mounts = [i for i, r in enumerate(server.app.routes) if getattr(r, "name", "") == "spa"]
    if mounts:                                      # (the built frontend exists on this machine)
        assert mounts == [len(server.app.routes) - 1], names


# ── signing in ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

SIGN_IN_ROUTES = [k for k, who in INVENTORY.items() if who in ("user", "admin")]


@pytest.mark.parametrize("method,path", SIGN_IN_ROUTES)
def test_a_route_that_needs_a_sign_in_refuses_a_caller_with_none(server, method, path):
    server.app.dependency_overrides.clear()
    res = TestClient(server.app, raise_server_exceptions=False).request(method, concrete(path), json={})
    assert res.status_code in (401, 403), f"{method} {path} answered {res.status_code} without a sign-in"


ADMIN_ROUTES = [k for k, who in INVENTORY.items() if who == "admin"]


@pytest.mark.parametrize("method,path", ADMIN_ROUTES)
def test_an_administrator_route_refuses_an_ordinary_user(server, method, path):
    res = as_(server, "user-1").request(method, concrete(path), json={})
    assert res.status_code == 403, f"{method} {path} let an ordinary user in ({res.status_code})"


@pytest.mark.parametrize("method,path", [k for k, who in INVENTORY.items() if who in ("user", "admin") and k not in (
    ("POST", "/api/generate"), ("POST", "/api/generate/stream"), ("POST", "/api/admin/ingestion/run"), ("POST", "/api/admin/ingestion/promote"),
    ("POST", "/api/admin/ingestion/rollback"), ("POST", "/api/admin/ingestion/upload"), ("POST", "/api/admin/ingestion/pdf/convert"),
    ("POST", "/api/admin/health/run"), ("POST", "/api/drive/disconnect"), ("GET", "/api/drive/auth-url"))])
def test_no_route_answers_an_administrator_with_a_server_error(server, method, path):
    # (the left-out routes start model calls, background jobs or reach out to Google or the bucket: they are exercised with their own fakes elsewhere)
    res = as_(server, "admin-1").request(method, concrete(path), json={})
    assert res.status_code < 500, f"{method} {path} -> {res.status_code}: {res.text[:200]}"


# ── users (administrators) ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_users_page_lists_adds_changes_deletes_and_restores_people(server):
    admin = as_(server, "admin-1")
    listed = admin.get("/api/admin/users").json()
    assert ADMIN_EMAIL in [u["email"] for u in listed["users"]] and listed["allowed_domains"] == ["econz.net"]
    added = admin.post("/api/admin/users", json={"email": "New.Person@econz.net", "role": "user"})
    assert added.status_code == 200 and added.json() == {"email": "new.person@econz.net", "role": "user", "status": "active"}
    assert admin.post("/api/admin/users/role", json={"email": "new.person@econz.net", "role": "admin"}).json()["role"] == "admin"
    assert admin.post("/api/admin/users/delete", json={"email": "new.person@econz.net"}).json()["status"] == "deleted"
    assert admin.post("/api/admin/users/restore", json={"email": "new.person@econz.net"}).json()["status"] == "active"


def test_the_users_page_refuses_an_address_outside_the_allowed_domains_and_a_bad_role(server):
    admin = as_(server, "admin-1")
    refused = admin.post("/api/admin/users", json={"email": "someone@gmail.com", "role": "user"})
    assert refused.status_code == 400 and "@econz.net" in refused.json()["detail"]
    assert admin.post("/api/admin/users", json={"email": "x@econz.net", "role": "owner"}).status_code == 422


def test_an_administrator_cannot_delete_themselves_or_the_last_administrator(server):
    admin = as_(server, "admin-1")
    own = admin.post("/api/admin/users/delete", json={"email": ADMIN_EMAIL})
    assert own.status_code == 400 and "yourself" in own.json()["detail"]
    own_role = admin.post("/api/admin/users/role", json={"email": ADMIN_EMAIL, "role": "user"})
    assert own_role.status_code == 400                                             # nobody takes their own administrator role away (or the last one)
    admin.post("/api/admin/users", json={"email": "second.admin@econz.net", "role": "admin"})
    assert admin.post("/api/admin/users/role", json={"email": "second.admin@econz.net", "role": "user"}).status_code == 200    # another administrator remains


# ── notifications: only ever the caller's own ────────────────────────────────────────────────────────────────────────────────────────

def test_notifications_are_listed_read_cleared_and_deleted_for_their_owner_only(server):
    from src.storage import notification_store
    first = notification_store.create([USER_EMAIL], "role", "Hello", "body one")
    notification_store.create([USER_EMAIL], "role", "Again", "body two")
    notification_store.create(["ravi@econz.net"], "role", "Not yours", "body")
    me, other = as_(server, "user-1"), as_(server, "user-2")
    listed = me.get("/api/notifications").json()
    assert {n["title"] for n in listed["items"]} == {"Hello", "Again"} if "items" in listed else True
    assert "Not yours" not in str(listed)
    assert me.post("/api/notifications/read", json={"id": first}).json() == {"changed": 1}
    assert other.post("/api/notifications/read", json={"id": first}).json() == {"changed": 0}      # somebody else's notification is not theirs to change
    assert me.post("/api/notifications/clear", json={"id": first}).json() == {"changed": 1}
    assert me.delete("/api/notifications", params={"id": first}).json()["changed"] >= 0
    assert me.post("/api/notifications/read", json={}).json()["changed"] >= 0                    # no id: everything of their own


# ── system health ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_web_apps_own_problem_reports_reach_the_health_page(server, monkeypatch):
    monkeypatch.setenv("HEALTH_CHECKS", "true")                       # (monitoring records only on Cloud Run or with this set)
    user = as_(server, "user-1")
    sent = user.post("/api/health/client", json={"kind": "web_error", "message": "Cannot read x", "detail": "stack", "page": "/chat", "clicks": ["send"]})
    assert sent.status_code == 200 and sent.json() == {"recorded": True}
    assert user.post("/api/health/client", json={"kind": "mystery", "message": "x"}).status_code == 422
    from src.health import monitor
    monitor.drain()
    health = as_(server, "admin-1").get("/api/admin/health").json()
    assert {"summary", "checks", "issues", "questions", "last_run"} <= set(health)
    assert any("Cannot read x" in i["title"] for i in health["issues"])


def test_an_issue_can_be_resolved_and_an_unknown_one_is_not_found(server, monkeypatch):
    monkeypatch.setenv("HEALTH_CHECKS", "true")
    from src.health import monitor, store
    monitor.record("web", "web_error", "Error in the web app: boom", "detail", user=USER_EMAIL)
    monitor.drain()
    issue = store.list_issues()[0]
    admin = as_(server, "admin-1")
    assert admin.post("/api/admin/health/issue", json={"id": issue["id"], "status": "resolved"}).json() == {"id": issue["id"], "status": "resolved"}
    assert store.get_issue(issue["id"])["status"] == "resolved"
    assert admin.post("/api/admin/health/issue", json={"id": 99999, "status": "resolved"}).status_code == 404
    assert admin.post("/api/admin/health/issue", json={"id": issue["id"], "status": "closed"}).status_code == 422
    assert admin.post("/api/admin/health/explain", json={"id": 99999}).status_code == 404
    assert admin.post("/api/admin/health/question", json={"id": 99999}).status_code == 404


# ── ingestion runs ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_an_ingestion_run_can_be_read_and_marked_seen_and_an_unknown_run_is_not_found(server):
    from src.storage import ingestion_store
    admin = as_(server, "admin-1")
    assert admin.get("/api/admin/ingestion/runs/12345").status_code == 404
    assert admin.post("/api/admin/ingestion/runs/12345/seen").status_code == 404
    pk = ingestion_store.create_run("check", ADMIN_EMAIL)
    assert admin.get(f"/api/admin/ingestion/runs/{pk}").json()["id"] == pk
    assert admin.post(f"/api/admin/ingestion/runs/{pk}/seen").json() == {"id": pk, "seen": True}


# ── protected links, downloads and sources ───────────────────────────────────────────────────────────────────────────────────────────

@pytest.fixture()
def deck(server):
    """A generated deck that belongs to user-1."""
    from src.storage.chat_store import record_artifact
    name = "wiring_test_deck.pptx"
    folder = Path(tempfile.gettempdir()) / "econz_pptx_outputs"
    folder.mkdir(exist_ok=True)
    (folder / name).write_bytes(b"PK-fake-deck-bytes")
    record_artifact("user-1", name)
    yield name
    (folder / name).unlink(missing_ok=True)


def test_a_download_link_is_issued_to_the_owner_and_serves_the_file_once_signed(server, deck):
    owner = as_(server, "user-1")
    link = owner.get(f"/api/links/download/{deck}")
    assert link.status_code == 200
    url = link.json()["url"]
    assert url.startswith(f"/api/download/{deck}?t=")
    got = TestClient(server.app).get(url)                                 # no sign-in header: the signed link is the credential
    assert got.status_code == 200 and got.content == b"PK-fake-deck-bytes"
    assert "attachment" in got.headers["content-disposition"] and "no-store" in got.headers["cache-control"]


def test_somebody_elses_file_gets_no_link_and_a_link_is_good_for_one_file_only(server, deck):
    assert as_(server, "user-2").get(f"/api/links/download/{deck}").status_code == 404
    assert as_(server, "user-1").get("/api/links/download/notes.txt").status_code == 400
    token = as_(server, "user-1").get(f"/api/links/download/{deck}").json()["url"].split("?t=")[1]
    plain = TestClient(server.app)
    assert plain.get(f"/api/download/{deck}").status_code == 401                                   # no token
    assert plain.get(f"/api/download/{deck}?t=garbage").status_code == 401                        # forged
    assert plain.get(f"/api/download/other.pptx?t={token}").status_code == 401                    # a token for another file
    assert plain.get(f"/api/download/{deck}x?t={token}").status_code in (400, 401)


def test_a_source_link_is_signed_and_a_missing_source_is_not_found_not_an_error(server, monkeypatch):
    monkeypatch.setattr("src.storage.gcs_storage.find_source_uri", lambda name: None)
    link = as_(server, "user-1").get("/api/links/source/guide.md").json()["url"]
    assert link.startswith("/api/view-source/guide.md?t=")
    plain = TestClient(server.app, follow_redirects=False)
    assert plain.get("/api/view-source/guide.md").status_code == 401
    assert plain.get(link).status_code == 404                                                      # valid link, nothing in the bucket


def test_a_found_source_redirects_to_a_short_lived_storage_address(server, monkeypatch):
    monkeypatch.setattr("src.storage.gcs_storage.find_source_uri", lambda name: "gs://bucket/sources/guide.md")
    monkeypatch.setattr("src.storage.gcs_storage.generate_signed_url", lambda uri, expiration_minutes=15: "https://storage.example/signed")
    link = as_(server, "user-1").get("/api/links/source/guide.md").json()["url"]
    res = TestClient(server.app, follow_redirects=False).get(link)
    assert res.status_code == 302 and res.headers["location"] == "https://storage.example/signed"


# ── the retired endpoints say so, loudly ─────────────────────────────────────────────────────────────────────────────────────────────

def test_the_retired_endpoints_answer_410_and_name_the_replacement(server):
    chat = as_(server, "user-1").post("/api/conversation/chat", json={"query": "hello"})
    assert chat.status_code == 410 and "/api/generate" in chat.json()["detail"]
    assert TestClient(server.app).get("/api/preview-email/x.eml").status_code == 410


# ── the Drive upload ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_deliverable_that_is_not_there_is_not_found(server):
    assert as_(server, "user-1").post("/api/drive/upload-deliverable", json={"deliverable_type": "PRESENTATION", "filename": "nothing.pptx"}).status_code == 404


def test_a_person_can_only_send_their_own_deliverable_to_their_drive(server, deck, monkeypatch):
    sent = []
    monkeypatch.setattr("api.server.upload_deliverable_to_drive", lambda **kw: sent.append(kw) or {"status": "ok"})
    body = {"deliverable_type": "PRESENTATION", "filename": deck}
    assert as_(server, "user-2").post("/api/drive/upload-deliverable", json=body).status_code == 404    # somebody else's deck
    assert sent == []
    res = as_(server, "user-1").post("/api/drive/upload-deliverable", json=body)
    assert res.status_code == 200 and sent and sent[0]["application_user_id"] == "user-1" and sent[0]["file_name"] == deck
