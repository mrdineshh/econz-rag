"""
tests/test_security_hardening.py

Access control, secrets handling and state hygiene added in the repo-wide gap fixes.
All deterministic; no network, no live services.
"""
from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from src.conversation.conversation_models import ConversationState
from src.conversation.conversation_store import InMemoryConversationStore
from src.storage import chat_store

UID, OTHER = "user_a", "user_b"


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'sec.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-drive-encryption-key")
    monkeypatch.setenv("LINK_SIGNING_SECRET", "test-link-secret")
    chat_store.init_chat_tables()


@pytest.fixture()
def server(monkeypatch):
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    import api.server as srv

    state = {"uid": UID}
    srv.app.dependency_overrides[srv.get_current_uid] = lambda: state["uid"]
    srv._state = state          # tests switch user with server._state["uid"] = ...
    yield srv
    srv.app.dependency_overrides.clear()


# ── Signed file links ─────────────────────────────────────────────────────────

def test_link_token_is_bound_to_kind_filename_and_expiry(monkeypatch):
    from api.links import make_link_token, verify_link_token

    tok = make_link_token(UID, "download", "deck.pptx", ttl_seconds=60)
    assert verify_link_token(tok, "download", "deck.pptx") == UID
    assert verify_link_token(tok, "source", "deck.pptx") is None          # other resource kind
    assert verify_link_token(tok, "download", "other.pptx") is None       # other file
    assert verify_link_token(tok + "x", "download", "deck.pptx") is None  # tampered signature
    assert verify_link_token("", "download", "deck.pptx") is None
    assert verify_link_token(None, "download", "deck.pptx") is None

    expired = make_link_token(UID, "download", "deck.pptx", ttl_seconds=-1)
    assert verify_link_token(expired, "download", "deck.pptx") is None


def test_link_token_from_another_secret_is_rejected(monkeypatch):
    from api.links import make_link_token, verify_link_token

    tok = make_link_token(UID, "download", "deck.pptx")
    monkeypatch.setenv("LINK_SIGNING_SECRET", "a-different-secret")
    assert verify_link_token(tok, "download", "deck.pptx") is None


def test_download_and_view_source_require_a_valid_link(server):
    client = TestClient(server.app)
    assert client.get("/api/download/deck.pptx").status_code == 401
    assert client.get("/api/download/deck.pptx?t=garbage").status_code == 401
    assert client.get("/api/view-source/report.pdf").status_code == 401
    assert client.get("/api/view-source/report.pdf?t=garbage").status_code == 401


def test_download_link_only_for_files_from_your_own_conversations(server):
    client = TestClient(server.app)
    chat_store.create_or_get_conversation("s1", UID)
    chat_store.save_message_turn("s1", UID, "q", "chat", {"chat_response": "x"}, pptx_filename="econz_presentation_abc.pptx")

    ok = client.get("/api/links/download/econz_presentation_abc.pptx")
    assert ok.status_code == 200
    url = ok.json()["url"]
    assert url.startswith("/api/download/econz_presentation_abc.pptx?t=")

    server._state["uid"] = OTHER                                   # another signed-in user
    assert client.get("/api/links/download/econz_presentation_abc.pptx").status_code == 404

    server._state["uid"] = UID
    assert client.get("/api/links/download/not_mine.pptx").status_code == 404
    assert client.get("/api/links/download/notes.txt").status_code == 400


def test_issued_download_link_sends_the_file_itself_not_a_redirect(server, monkeypatch):
    from src.storage import gcs_storage
    client = TestClient(server.app)
    chat_store.create_or_get_conversation("s1", UID)
    chat_store.save_message_turn("s1", UID, "q", "chat", {}, pptx_filename="deck_only_in_bucket.pptx")
    asked = []
    monkeypatch.setattr(gcs_storage, "download_pdf_bytes", lambda uri: asked.append(uri) or b"PK-deck")
    url = client.get("/api/links/download/deck_only_in_bucket.pptx").json()["url"]
    res = client.get(url, follow_redirects=False)
    assert res.status_code == 200 and res.content == b"PK-deck"
    assert res.headers["content-disposition"] == 'attachment; filename="deck_only_in_bucket.pptx"'
    assert asked[0].endswith("outputs/pptx/deck_only_in_bucket.pptx")

    def gone(uri):
        raise FileNotFoundError(uri)
    monkeypatch.setattr(gcs_storage, "download_pdf_bytes", gone)
    missing = client.get(url)
    assert missing.status_code == 404 and "no longer available" in missing.json()["detail"]


def test_debug_sources_endpoint_is_gone(server):
    assert TestClient(server.app).get("/api/debug-sources").status_code == 404


def test_generated_file_names_have_96_bits_of_randomness():
    import re
    from pathlib import Path
    for f in ("src/output/pptx_builder.py", "src/output/docx_builder.py"):
        src = Path(f).read_text(encoding="utf-8")
        assert "secrets.token_hex(12)" in src and "os.urandom(4)" not in src


# ── Firebase config / CORS / auth ─────────────────────────────────────────────

def test_firebase_config_has_no_built_in_defaults(server, monkeypatch):
    # (the developer's .env may define any of these; start from a clean slate)
    for k in ("FIREBASE_CONFIG", "FIREBASE_API_KEY", "FIREBASE_AUTH_DOMAIN", "FIREBASE_PROJECT_ID",
              "FIREBASE_APP_ID", "FIREBASE_STORAGE_BUCKET", "FIREBASE_MESSAGING_SENDER_ID"):
        monkeypatch.delenv(k, raising=False)
    assert TestClient(server.app).get("/api/firebase-config").status_code == 503

    monkeypatch.setenv("FIREBASE_API_KEY", "k")
    monkeypatch.setenv("FIREBASE_AUTH_DOMAIN", "d")
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "p")
    monkeypatch.setenv("FIREBASE_APP_ID", "a")
    cfg = TestClient(server.app).get("/api/firebase-config").json()
    assert cfg == {"apiKey": "k", "authDomain": "d", "projectId": "p", "appId": "a"}


def test_cors_is_not_wildcard(server):
    client = TestClient(server.app)
    res = client.options("/api/sessions", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
    assert res.headers.get("access-control-allow-origin") != "*"
    assert "access-control-allow-origin" not in res.headers
    ok = client.options("/api/sessions", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert "access-control-allow-credentials" not in ok.headers


def test_auth_errors_do_not_leak_internal_details(monkeypatch):
    import asyncio
    import api.server as srv
    from fastapi import HTTPException

    def boom(token):
        raise ValueError("secret internal detail: key id abc123")

    monkeypatch.setattr(srv.firebase_auth, "verify_id_token", boom)

    class Req:
        headers = {"Authorization": "Bearer abc"}

    with pytest.raises(HTTPException) as exc:
        asyncio.run(srv.get_current_uid(Req()))
    assert exc.value.status_code == 401
    assert "secret internal detail" not in exc.value.detail


def test_request_filters_are_restricted_to_known_keys(server):
    assert server._sanitize_filters({"industry": "BFSI", "$where": "x", "doc_type": {"nested": 1}}) == {"industry": "BFSI"}
    assert server._sanitize_filters({"bogus": 1}) is None
    assert server._sanitize_filters(None) is None


def test_approve_draft_is_restricted_to_listed_approvers(server, monkeypatch):
    client = TestClient(server.app)
    body = {"session_id": "s1", "draft_title": "t", "draft_body": {}, "retrieval_verdict": "NO_MATCH"}
    monkeypatch.delenv("KB_APPROVER_UIDS", raising=False)
    assert client.post("/api/approve-draft", json=body).status_code == 403
    monkeypatch.setenv("KB_APPROVER_UIDS", "someone_else")
    assert client.post("/api/approve-draft", json=body).status_code == 403


# ── Conversation ownership and state hygiene ──────────────────────────────────

def test_unowned_legacy_conversations_cannot_be_adopted_or_read():
    conn = chat_store.get_db_connection()
    conn.execute("INSERT INTO conversations (session_id, user_id, title) VALUES ('legacy', '', 't')")
    conn.commit()
    conn.close()
    with pytest.raises(PermissionError):
        chat_store.create_or_get_conversation("legacy", UID)
    with pytest.raises(PermissionError):
        chat_store.get_conversation_history("legacy", UID)


def test_deleting_a_session_also_deletes_its_conversational_state(server):
    from src.conversation.conversation_store import get_conversation_store

    client = TestClient(server.app)
    chat_store.create_or_get_conversation("s_del", UID)
    key = server._conv_key(UID, "s_del")
    get_conversation_store().save_state(ConversationState(conversation_id=key))
    assert get_conversation_store().get_state(key) is not None
    assert client.delete("/api/sessions/s_del").status_code == 200
    assert get_conversation_store().get_state(key) is None


def test_conversation_state_key_is_scoped_to_the_user(server):
    assert server._conv_key("a", "s1") != server._conv_key("b", "s1")


def test_store_is_lru_not_fifo():
    store = InMemoryConversationStore(max_conversations=2)
    store.save_state(ConversationState(conversation_id="a"))
    store.save_state(ConversationState(conversation_id="b"))
    store.get_state("a")                                           # 'a' is now the most recently used
    store.save_state(ConversationState(conversation_id="c"))       # evicts 'b', not 'a'
    assert store.get_state("a") is not None
    assert store.get_state("b") is None
    assert store.get_state("c") is not None


def test_store_caps_turns_per_conversation():
    from src.conversation.conversation_models import ConversationTurn, ResolvedQuery, TurnIntent

    store = InMemoryConversationStore(max_turns=3)
    state = ConversationState(conversation_id="x")
    for i in range(1, 8):
        rq = ResolvedQuery(original_user_query=f"q{i}", standalone_query=f"q{i}", turn_intent=TurnIntent.NEW_QUERY)
        state.turns.append(ConversationTurn(turn_id=i, user_query=f"q{i}", resolved_query=rq))
    store.save_state(state)
    kept = store.get_state("x").turns
    assert [t.turn_id for t in kept] == [5, 6, 7]


def test_turns_of_one_conversation_are_serialised():
    store = InMemoryConversationStore()
    order = []

    def turn(name):
        with store.lock("same"):
            order.append(f"{name}-start")
            time.sleep(0.05)
            order.append(f"{name}-end")

    threads = [threading.Thread(target=turn, args=(n,)) for n in ("a", "b")]
    for t in threads: t.start()
    for t in threads: t.join()
    # never interleaved: each start is immediately followed by its own end
    assert order[0].endswith("start") and order[1] == order[0].replace("start", "end")


def test_next_turn_id_survives_trimmed_history():
    from src.conversation.conversational_pipeline import _next_turn_id
    from src.conversation.conversation_models import ConversationTurn, ResolvedQuery, TurnIntent

    state = ConversationState(conversation_id="x")
    assert _next_turn_id(state) == 1
    rq = ResolvedQuery(original_user_query="q", standalone_query="q", turn_intent=TurnIntent.NEW_QUERY)
    state.turns = [ConversationTurn(turn_id=41, user_query="q", resolved_query=rq)]   # older turns were trimmed
    assert _next_turn_id(state) == 42


# ── Database layer ────────────────────────────────────────────────────────────

def test_table_setup_runs_once_per_database(monkeypatch):
    calls = []
    real = chat_store._create_chat_tables
    monkeypatch.setattr(chat_store, "_create_chat_tables", lambda: (calls.append(1), real())[1])
    chat_store._INITIALISED.clear()
    for _ in range(5):
        chat_store.init_chat_tables()
    assert len(calls) == 1


def test_turn_index_is_unique_per_session_and_gaps_do_not_collide():
    chat_store.create_or_get_conversation("s_turns", UID)
    for i in range(3):
        chat_store.save_message_turn("s_turns", UID, f"q{i}", "chat", {"chat_response": str(i)})
    conn = chat_store.get_db_connection()
    conn.execute("DELETE FROM messages WHERE turn_index = 2")      # create a gap
    conn.commit()
    conn.close()
    chat_store.save_message_turn("s_turns", UID, "q-next", "chat", {})
    idx = [t for t in range(1, 10)]
    turns = chat_store.get_conversation_history("s_turns", UID)
    seen = [t["user_query"] for t in turns]
    assert seen == ["q0", "q2", "q-next"]                          # MAX+1 -> 4, never colliding with 3

    conn = chat_store.get_db_connection()
    with pytest.raises(Exception):                                  # the DB itself refuses duplicates
        conn.execute("INSERT INTO messages (session_id, turn_index, user_query, output_type, response_json) VALUES ('s_turns', 1, 'dup', 'chat', '{}')")
        conn.commit()
    conn.close()


def test_postgres_failure_does_not_silently_fall_back_to_sqlite(monkeypatch):
    import src.utils.db as db

    class BoomConnector:
        def connect(self, *a, **k):
            raise RuntimeError("network down")

    db.pool_clear()   # other tests may have left a real pooled connection behind
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("CLOUD_SQL_CONNECTION_NAME", "p:r:i")
    monkeypatch.setenv("DB_USER", "u")
    monkeypatch.setenv("DB_PASS", "p")
    monkeypatch.setattr(db, "_get_connector", lambda cls: BoomConnector())
    monkeypatch.delenv("ALLOW_SQLITE_FALLBACK", raising=False)
    with pytest.raises(RuntimeError, match="Cloud SQL connection failed"):
        db._get_postgres_connection()


# ── Drive secrets ─────────────────────────────────────────────────────────────

def test_drive_token_key_is_required_and_not_derived_from_other_secrets(monkeypatch):
    from src.storage import drive_service as ds

    monkeypatch.delenv("DRIVE_TOKEN_ENCRYPTION_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "some-gemini-key")
    with pytest.raises(ds.DriveConfigError):
        ds.encrypt_token("refresh-token")


def test_tokens_saved_with_a_legacy_key_can_still_be_decrypted(monkeypatch):
    from cryptography.fernet import Fernet
    from src.storage import drive_service as ds

    monkeypatch.setenv("GEMINI_API_KEY", "legacy-secret")
    legacy_cipher = Fernet(ds._fernet_key_from("legacy-secret")).encrypt(b"old-refresh").decode()
    assert ds.decrypt_token(legacy_cipher) == "old-refresh"
    new_cipher = ds.encrypt_token("new-refresh")
    monkeypatch.delenv("GEMINI_API_KEY")                 # rotating the Gemini key no longer breaks new tokens
    assert ds.decrypt_token(new_cipher) == "new-refresh"


def test_oauth_state_uses_a_key_separate_from_token_encryption(monkeypatch):
    from src.storage import drive_service as ds

    assert ds._get_state_signing_key() != ds._get_encryption_key()
    state = ds.generate_oauth_state("uid1")
    assert ds.verify_oauth_state(state) == "uid1"
    monkeypatch.setenv("DRIVE_STATE_SIGNING_KEY", "another")
    with pytest.raises(ValueError):
        ds.verify_oauth_state(state)


def test_startup_check_requires_key_only_when_drive_oauth_is_configured(monkeypatch):
    from src.storage import drive_service as ds

    monkeypatch.delenv("DRIVE_TOKEN_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    ds.assert_drive_config_at_startup()                  # Drive not configured -> fine
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "client.apps.googleusercontent.com")
    with pytest.raises(ds.DriveConfigError):
        ds.assert_drive_config_at_startup()


def test_disconnect_revokes_the_grant_at_google(monkeypatch):
    from src.storage import drive_service as ds

    revoked = []
    monkeypatch.setattr(ds, "_revoke_token", lambda token: revoked.append(token) or True)
    ds.upsert_user_drive_connection("uid_r", "a@b.c", ds.encrypt_token("refresh-xyz"), "drive.file")
    assert ds.disconnect_user_drive("uid_r") is True
    assert revoked == ["refresh-xyz"]
    assert ds.get_user_drive_connection("uid_r") is None


def test_disconnect_still_succeeds_when_revoke_fails(monkeypatch):
    from src.storage import drive_service as ds

    def boom(token):
        raise RuntimeError("google unreachable")

    monkeypatch.setattr(ds, "_revoke_token", boom)
    ds.upsert_user_drive_connection("uid_r2", "a@b.c", ds.encrypt_token("t"), "drive.file")
    assert ds.disconnect_user_drive("uid_r2") is True

# ── Public surface: OAuth callback, health, docs, headers ─────────────────────

def test_oauth_callback_does_not_reflect_attacker_markup(server):
    client = TestClient(server.app)
    payload = "</script><script>alert(document.cookie)</script>'\"><img src=x onerror=alert(1)>"
    res = client.get("/api/drive/callback", params={"error": payload})
    assert res.status_code == 400
    body = res.text
    assert "<script>alert" not in body and "<img" not in body and "</script><script>" not in body
    assert "unknown_error" in body                                  # untrusted text is replaced, not echoed
    assert "default-src 'none'" in res.headers["content-security-policy"]


def test_oauth_callback_posts_only_to_its_own_origin_and_escapes_the_email(server, monkeypatch):
    evil_email = '"};alert(1);//</script><b>x</b>'
    monkeypatch.setattr(server, "handle_oauth_callback", lambda code, state: {"google_account_email": evil_email})
    res = TestClient(server.app).get("/api/drive/callback", params={"code": "c", "state": "s"})
    assert res.status_code == 200
    assert "window.location.origin" in res.text and ", '*'" not in res.text
    assert "<b>x</b>" not in res.text                              # HTML context escaped
    script = res.text.split("<script>")[1].split("</script>")[0]
    assert res.text.count("</script>") == 1                        # the payload cannot close the script tag
    assert "\\u003c" in script and "<b>" not in script             # '<' is escaped inside the JS string


def test_oauth_callback_failures_do_not_leak_internal_details(server, monkeypatch):
    def boom(code, state):
        raise ValueError("secret detail: client_secret=abc123 token endpoint said no")

    monkeypatch.setattr(server, "handle_oauth_callback", boom)
    res = TestClient(server.app).get("/api/drive/callback", params={"code": "c", "state": "s"})
    assert res.status_code == 500
    assert "abc123" not in res.text and "secret detail" not in res.text


def test_health_endpoint_reveals_no_configuration(server, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-value")
    monkeypatch.setenv("GCS_BUCKET", "my-private-bucket")
    body = TestClient(server.app).get("/api/health").json()
    assert body["status"] == "ok"
    flat = str(body).lower()
    for leaked in ("super-secret", "my-private-bucket", "gemini", "bucket", "db_configured"):
        assert leaked not in flat


def test_api_docs_are_off_on_cloud_run_and_on_locally(monkeypatch):
    import api.server as srv

    monkeypatch.delenv("ENABLE_API_DOCS", raising=False)
    monkeypatch.delenv("K_SERVICE", raising=False)
    assert srv._docs_enabled() is True                              # local development
    monkeypatch.setenv("K_SERVICE", "econz-rag-assistant")          # Cloud Run sets this
    assert srv._docs_enabled() is False
    monkeypatch.setenv("ENABLE_API_DOCS", "1")                      # explicit opt-in wins
    assert srv._docs_enabled() is True
    monkeypatch.setenv("ENABLE_API_DOCS", "0")
    monkeypatch.delenv("K_SERVICE")
    assert srv._docs_enabled() is False


def test_security_headers_on_every_response(server):
    client = TestClient(server.app)
    res = client.get("/api/health", headers={"X-Forwarded-Proto": "https"})
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "max-age=" in res.headers["strict-transport-security"]
    assert res.headers["cache-control"] == "no-store"               # per-user API data is never cached
    plain = client.get("/api/health")
    assert "strict-transport-security" not in plain.headers         # HSTS only over HTTPS


def test_every_data_route_requires_authentication():
    """Fail the build if a new route is added without auth and without being on the reviewed list."""
    import api.server as srv
    from fastapi.routing import APIRoute

    reviewed_public = {
        "/api/health", "/api/firebase-config",             # no secrets; needed before sign-in
        "/api/drive/callback",                              # Google redirect; state is HMAC-signed
        "/api/download/{filename}", "/api/view-source/{filename}",   # require a signed link token
        "/api/preview-email/{filename}",                    # 410 stub
        "/ui",                                              # static page
    }
    def authenticated(dependant) -> bool:
        # get_current_uid may be a direct dependency or sit under another one (the rate limiters)
        return any(d.call is srv.get_current_uid or authenticated(d) for d in dependant.dependencies)

    open_routes = {
        r.path for r in srv.app.routes
        if isinstance(r, APIRoute) and not authenticated(r.dependant)
    }
    assert open_routes <= reviewed_public, f"unreviewed unauthenticated routes: {open_routes - reviewed_public}"
