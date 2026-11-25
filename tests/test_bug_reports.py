"""
tests/test_bug_reports.py

Two roles: the administrator (a VERIFIED sign-in whose email is in ADMIN_EMAILS) and everyone else. Any user
can report a bug with screenshots; only the administrator can read the reports, see the images and resolve them.
"""
import base64
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.storage import bug_store
from src.storage.chat_store import init_chat_tables

ADMIN_EMAIL = "dinesh.h@econz.net"
PNG = b"\x89PNG\r\n\x1a\n" + b"fake-png-body" * 10
JPEG = b"\xff\xd8\xff\xe0" + b"fake-jpeg-body" * 10


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


@pytest.fixture()
def server_module(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'bugs.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.delenv("ADMIN_EMAILS", raising=False)
    from src.utils import rate_limit
    monkeypatch.setattr(rate_limit, "_LIMITER", rate_limit.RateLimiter())    # every test starts with a clean count
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    init_chat_tables()
    import api.server as server
    from fastapi import Request

    async def who(request: Request) -> str:           # the test says who is calling in the X-User header
        return request.headers.get("X-User", "user-1")

    server.app.dependency_overrides[server.get_current_uid] = who
    server._USER_CONTACTS.clear()
    server._VERIFIED_EMAILS.clear()
    server._USER_CONTACTS["admin-1"] = {"name": "Dinesh", "email": ADMIN_EMAIL}
    server._VERIFIED_EMAILS["admin-1"] = ADMIN_EMAIL
    server._USER_CONTACTS["user-1"] = {"name": "Asha", "email": "asha@econz.net"}
    server._VERIFIED_EMAILS["user-1"] = "asha@econz.net"
    yield server
    server.app.dependency_overrides.clear()
    server._USER_CONTACTS.clear()
    server._VERIFIED_EMAILS.clear()


def _client(server, who):
    return TestClient(server.app, headers={"X-User": who})


def _report(client, **kw):
    body = {"description": "The send button does nothing after I attach a file", **kw}
    return client.post("/api/bugs", json=body)


# ── Roles ─────────────────────────────────────────────────────────────────────

def test_me_tells_the_admin_from_everyone_else(server_module):
    assert _client(server_module, "admin-1").get("/api/me").json() == {
        "uid": "admin-1", "email": ADMIN_EMAIL, "is_admin": True}
    me = _client(server_module, "user-1").get("/api/me").json()
    assert me["is_admin"] is False and me["email"] == "asha@econz.net"


def test_the_default_administrators(server_module):
    from src.config import cfg
    assert cfg.ADMIN_EMAILS == {"vaishnavi.n@econz.net", "dinesh.h@econz.net"}
    for former in ("jithin@demo.econz.net", "ratnesh@demo.econz.net"):               # not administrators (nobody is one by default beyond these two)
        server_module._remember_contact("x", {"email": former, "email_verified": True})
        assert server_module._is_admin("x") is False
    server_module._remember_contact("v", {"email": "Vaishnavi.N@econz.net", "email_verified": True})
    assert server_module._is_admin("v") is True                   # signed in with a verified Google account
    server_module._remember_contact("v", {"email": "vaishnavi.n@econz.net", "email_verified": False})
    assert server_module._is_admin("v") is False                  # the right address, but not verified
    server_module._remember_contact("w", {"email": "someone.else@econz.net", "email_verified": True})
    assert server_module._is_admin("w") is False


def test_an_unverified_email_never_makes_an_admin(server_module):
    # anyone can type any email when signing up with a password; only a verified one counts
    server_module._USER_CONTACTS["imposter"] = {"name": "X", "email": ADMIN_EMAIL}
    assert _client(server_module, "imposter").get("/api/me").json()["is_admin"] is False
    assert _client(server_module, "imposter").get("/api/admin/bugs").status_code == 403


def test_the_verified_flag_is_taken_from_the_sign_in_token(server_module):
    server_module._remember_contact("u-token", {"email": ADMIN_EMAIL, "email_verified": False})
    assert server_module._is_admin("u-token") is False
    server_module._remember_contact("u-token", {"email": ADMIN_EMAIL, "email_verified": True})
    assert server_module._is_admin("u-token") is True
    server_module._remember_contact("u-token", {"email": ADMIN_EMAIL.upper(), "email_verified": True})
    assert server_module._is_admin("u-token") is True            # the comparison ignores case
    server_module._remember_contact("u-token", {"email": "other@econz.net", "email_verified": True})
    assert server_module._is_admin("u-token") is False


def test_admins_are_configurable(server_module, monkeypatch):
    monkeypatch.setenv("ADMIN_EMAILS", "lead@econz.net, Second@Econz.net")
    server_module._VERIFIED_EMAILS["l"] = "lead@econz.net"
    server_module._VERIFIED_EMAILS["s"] = "second@econz.net"
    assert server_module._is_admin("l") and server_module._is_admin("s")
    assert not server_module._is_admin("admin-1")                # the default is replaced, not added to


def test_admin_routes_need_a_sign_in(server_module):
    server_module.app.dependency_overrides.clear()               # the real sign-in check: no token
    client = TestClient(server_module.app)
    assert client.get("/api/admin/bugs").status_code == 401
    assert client.post("/api/bugs", json={"description": "something broke"}).status_code == 401


# ── Reporting ─────────────────────────────────────────────────────────────────

def test_a_user_can_report_a_bug_with_screenshots_and_the_admin_sees_it(server_module):
    user, admin = _client(server_module, "user-1"), _client(server_module, "admin-1")
    res = _report(user, images=[{"name": "error.png", "data_b64": _b64(PNG)}, {"name": "page.jpg", "data_b64": _b64(JPEG)}],
                  context={"session_id": "s_1", "last_query": "make it shorter", "badge": "Generated use case"})
    assert res.status_code == 200, res.text
    bug_id = res.json()["id"]

    listing = admin.get("/api/admin/bugs").json()
    assert listing["counts"] == {"open": 1, "resolved": 0}
    [bug] = listing["reports"]
    assert bug["id"] == bug_id and bug["status"] == "open"
    assert bug["description"] == "The send button does nothing after I attach a file"
    assert bug["user_email"] == "asha@econz.net"                  # from the sign-in, not from the request
    assert bug["context"] == {"session_id": "s_1", "last_query": "make it shorter", "badge": "Generated use case"}
    assert [(i["filename"], i["content_type"], i["size"]) for i in bug["images"]] == [
        ("error.png", "image/png", len(PNG)), ("page.jpg", "image/jpeg", len(JPEG))]

    image = admin.get(f"/api/admin/bugs/{bug_id}/images/{bug['images'][0]['id']}")
    assert image.status_code == 200 and image.content == PNG
    assert image.headers["content-type"] == "image/png" and image.headers["x-content-type-options"] == "nosniff"


def test_a_bug_can_be_reported_without_a_screenshot(server_module):
    assert _report(_client(server_module, "user-1")).status_code == 200
    [bug] = _client(server_module, "admin-1").get("/api/admin/bugs").json()["reports"]
    assert bug["images"] == []


def test_the_reporter_cannot_be_chosen_by_the_request(server_module):
    res = _report(_client(server_module, "user-1"), user_email=ADMIN_EMAIL, user_id="admin-1")
    assert res.status_code == 200
    [bug] = _client(server_module, "admin-1").get("/api/admin/bugs").json()["reports"]
    assert bug["user_email"] == "asha@econz.net"


def test_context_keeps_only_known_short_fields(server_module):
    _report(_client(server_module, "user-1"), context={
        "session_id": "s_9", "last_query": "q" * 2000, "password": "hunter2", "nested": {"a": 1}})
    [bug] = _client(server_module, "admin-1").get("/api/admin/bugs").json()["reports"]
    assert set(bug["context"]) == {"session_id", "last_query"} and len(bug["context"]["last_query"]) == 500


@pytest.mark.parametrize("name,data,fragment", [
    ("fake.png", b"this is plain text, not an image", "not a PNG, JPEG, GIF or WebP"),
    ("drawing.svg", b"<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>", "not a PNG, JPEG, GIF or WebP"),
    ("empty.png", b"", None),
])
def test_only_real_raster_images_are_accepted(server_module, name, data, fragment):
    res = _report(_client(server_module, "user-1"), images=[{"name": name, "data_b64": _b64(data) or "AA=="}])
    assert res.status_code == 400
    if fragment:
        assert fragment in res.json()["detail"]
    assert _client(server_module, "admin-1").get("/api/admin/bugs").json()["reports"] == []   # nothing half-saved


def test_the_image_type_comes_from_the_content_not_the_file_name(server_module):
    _report(_client(server_module, "user-1"), images=[{"name": "photo.exe", "data_b64": _b64(PNG)}])
    [bug] = _client(server_module, "admin-1").get("/api/admin/bugs").json()["reports"]
    assert bug["images"][0]["content_type"] == "image/png"


def test_limits_on_images_and_text(server_module, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_BUG_PER_MIN", "0")             # this test is about validation, not the rate limit
    user = _client(server_module, "user-1")
    four = [{"name": f"{n}.png", "data_b64": _b64(PNG)} for n in range(4)]
    assert _report(user, images=four).status_code == 422
    big = PNG + b"x" * (bug_store.MAX_IMAGE_BYTES + 1)
    res = _report(user, images=[{"name": "big.png", "data_b64": _b64(big)}])
    assert res.status_code in (400, 422)
    assert user.post("/api/bugs", json={"description": "bad"}).status_code == 400            # too short to act on
    assert user.post("/api/bugs", json={"description": "x" * 4001}).status_code == 422
    assert user.post("/api/bugs", json={}).status_code == 422
    assert user.post("/api/bugs", json={"description": "a real problem", "images": [{"name": "a.png", "data_b64": "***"}]}).status_code == 400


def test_a_burst_of_reports_is_rate_limited(server_module):
    user = _client(server_module, "spammer")
    codes = [_report(user).status_code for _ in range(7)]
    assert codes[:5] == [200] * 5 and codes[5] == 429


# ── The administrator's view ──────────────────────────────────────────────────

def test_users_cannot_read_reports_or_images_or_resolve_them(server_module):
    bug_id = _report(_client(server_module, "user-1"), images=[{"name": "a.png", "data_b64": _b64(PNG)}]).json()["id"]
    other = _client(server_module, "user-2")                      # a different user, and the reporter too
    for who in (other, _client(server_module, "user-1")):
        assert who.get("/api/admin/bugs").status_code == 403
        assert who.get(f"/api/admin/bugs/{bug_id}/images/1").status_code == 403
        assert who.post(f"/api/admin/bugs/{bug_id}/status", json={"status": "resolved"}).status_code == 403
    assert _client(server_module, "admin-1").get("/api/admin/bugs").json()["counts"]["open"] == 1   # still open


def test_the_admin_can_resolve_and_reopen_with_a_note(server_module):
    admin = _client(server_module, "admin-1")
    bug_id = _report(_client(server_module, "user-1")).json()["id"]

    assert admin.post(f"/api/admin/bugs/{bug_id}/status", json={"status": "resolved", "note": "Fixed in revision 78"}).status_code == 200
    assert admin.get("/api/admin/bugs").json()["reports"] == []                       # the default view is open ones
    [done] = admin.get("/api/admin/bugs?status=resolved").json()["reports"]
    assert done["status"] == "resolved" and done["admin_note"] == "Fixed in revision 78"
    assert done["resolved_by"] == ADMIN_EMAIL and done["resolved_at"]
    assert admin.get("/api/admin/bugs").json()["counts"] == {"open": 0, "resolved": 1}

    assert admin.post(f"/api/admin/bugs/{bug_id}/status", json={"status": "open"}).status_code == 200
    [again] = admin.get("/api/admin/bugs?status=all").json()["reports"]
    assert again["status"] == "open" and again["resolved_by"] == "" and again["resolved_at"] == ""


def test_admin_requests_for_things_that_do_not_exist(server_module):
    admin = _client(server_module, "admin-1")
    assert admin.post("/api/admin/bugs/999/status", json={"status": "resolved"}).status_code == 404
    assert admin.get("/api/admin/bugs/999/images/1").status_code == 404
    assert admin.post("/api/admin/bugs/1/status", json={"status": "deleted"}).status_code == 422
    assert admin.get("/api/admin/bugs?status=nonsense").status_code == 400


def test_an_image_is_only_served_under_its_own_report(server_module):
    user = _client(server_module, "user-1")
    first = _report(user, images=[{"name": "a.png", "data_b64": _b64(PNG)}]).json()["id"]
    second = _report(user, images=[{"name": "b.jpg", "data_b64": _b64(JPEG)}]).json()["id"]
    admin = _client(server_module, "admin-1")
    reports = {r["id"]: r for r in admin.get("/api/admin/bugs").json()["reports"]}
    image_of_second = reports[second]["images"][0]["id"]
    assert admin.get(f"/api/admin/bugs/{first}/images/{image_of_second}").status_code == 404
    assert admin.get(f"/api/admin/bugs/{second}/images/{image_of_second}").content == JPEG


def test_the_newest_report_comes_first(server_module):
    user = _client(server_module, "user-1")
    for text in ("first problem here", "second problem here", "third problem here"):
        user.post("/api/bugs", json={"description": text})
    got = [r["description"] for r in _client(server_module, "admin-1").get("/api/admin/bugs").json()["reports"]]
    assert got == ["third problem here", "second problem here", "first problem here"]
