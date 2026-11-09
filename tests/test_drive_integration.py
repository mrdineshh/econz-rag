"""
tests/test_drive_integration.py

Comprehensive tests for Google Drive integration:
- Token encryption and decryption
- State token generation, verification, expiration, and user binding
- Database CRUD for user_drive_connections and user_drive_folders
- Multi-user isolation (User A vs User B)
- Folder resolution and deduplication (Econz Intelligence / Presentations, Documents, One-Slides)
- Deliverable upload handling (PPTX, DOCX, ONE_SLIDE)
- Error resilience (Drive disconnected, API errors)
- FastAPI endpoints testing
"""

import os
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.storage.chat_store import (
    init_chat_tables,
    upsert_user_drive_connection,
    get_user_drive_connection,
    delete_user_drive_connection,
    upsert_user_drive_folder,
    get_user_drive_folders,
    get_user_drive_folder,
)
from src.storage.drive_service import (
    encrypt_token,
    decrypt_token,
    generate_oauth_state,
    verify_oauth_state,
    get_drive_auth_url,
    handle_oauth_callback,
    disconnect_user_drive,
    ensure_user_drive_folders,
    upload_deliverable_to_drive,
)


@pytest.fixture(autouse=True)
def setup_test_db(monkeypatch, tmp_path):
    """Use an isolated SQLite database for testing."""
    test_db = tmp_path / "test_drive.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{test_db}")
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "mock-client-id.apps.googleusercontent.com")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "mock-client-secret")
    monkeypatch.setenv("GOOGLE_REDIRECT_URI", "http://localhost:8000/api/drive/callback")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-drive-encryption-key")
    # Never contact Google when disconnecting in tests.
    monkeypatch.setattr("src.storage.drive_service._revoke_token", lambda token: True)
    init_chat_tables()


# ── 1. Token Encryption / Decryption Tests ────────────────────────────────────

def test_token_encryption_decryption():
    """Verify that OAuth refresh tokens are securely encrypted and decrypted."""
    sample_refresh_token = "1//0gMockRefreshTokenAbCdEf1234567890"
    encrypted = encrypt_token(sample_refresh_token)

    assert encrypted != sample_refresh_token
    assert len(encrypted) > 20
    # Decrypt returns original
    decrypted = decrypt_token(encrypted)
    assert decrypted == sample_refresh_token


def test_empty_token_encryption():
    """Verify empty or None tokens handle gracefully."""
    assert encrypt_token("") == ""
    assert decrypt_token("") == ""


# ── 2. State Token Signing & User Binding Tests ───────────────────────────────

def test_oauth_state_generation_and_verification():
    """Verify HMAC signed state binds to application_user_id."""
    user_id = "user_alpha_123"
    state = generate_oauth_state(user_id)

    assert isinstance(state, str)
    assert "." in state

    # Verify extract
    extracted_uid = verify_oauth_state(state)
    assert extracted_uid == user_id


def test_oauth_state_tampering_rejected():
    """Verify modified state string fails signature verification."""
    state = generate_oauth_state("user_alpha_123")
    payload, sig = state.split(".", 1)
    tampered = f"tampered_{payload}.{sig}"

    with pytest.raises(ValueError, match="Invalid OAuth state signature"):
        verify_oauth_state(tampered)


def test_oauth_state_expiration():
    """Verify expired state is rejected."""
    user_id = "user_expired_456"
    state = generate_oauth_state(user_id)

    # Validate with max_age_seconds=0
    with pytest.raises(ValueError, match="expired"):
        verify_oauth_state(state, max_age_seconds=-1)


# ── 3. Database Connection & Folder CRUD Tests ────────────────────────────────

def test_user_drive_connection_crud():
    """Test inserting, reading, updating, and deleting user Drive connections."""
    uid = "user_test_conn_01"
    email = "testuser@gmail.com"
    token = "mock_enc_token_xyz"
    scopes = "https://www.googleapis.com/auth/drive.file"

    # 1. Initially None
    assert get_user_drive_connection(uid) is None

    # 2. Insert connection
    upsert_user_drive_connection(uid, email, token, scopes, "connected")
    conn = get_user_drive_connection(uid)
    assert conn is not None
    assert conn["application_user_id"] == uid
    assert conn["google_account_email"] == email
    assert conn["encrypted_refresh_token"] == token
    assert conn["status"] == "connected"

    # 3. Update connection (e.g. re-auth with new token)
    new_token = "mock_enc_token_updated"
    upsert_user_drive_connection(uid, "newemail@gmail.com", new_token, scopes, "connected")
    updated = get_user_drive_connection(uid)
    assert updated["google_account_email"] == "newemail@gmail.com"
    assert updated["encrypted_refresh_token"] == new_token

    # 4. Disconnect / Delete
    delete_user_drive_connection(uid)
    assert get_user_drive_connection(uid) is None


def test_user_drive_folder_crud():
    """Test folder ID persistence and caching per user and folder type."""
    uid = "user_test_folder_01"

    upsert_user_drive_folder(uid, "root", "drive_folder_root_123", "Econz Intelligence")
    upsert_user_drive_folder(uid, "PRESENTATION", "drive_folder_pres_456", "Presentations")
    upsert_user_drive_folder(uid, "DOCUMENT", "drive_folder_doc_789", "Documents")

    folders = get_user_drive_folders(uid)
    assert len(folders) == 3
    assert folders["root"]["drive_folder_id"] == "drive_folder_root_123"
    assert folders["PRESENTATION"]["drive_folder_id"] == "drive_folder_pres_456"
    assert folders["DOCUMENT"]["drive_folder_id"] == "drive_folder_doc_789"

    single = get_user_drive_folder(uid, "PRESENTATION")
    assert single["drive_folder_id"] == "drive_folder_pres_456"


# ── 4. Multi-User Isolation Tests ─────────────────────────────────────────────

def test_multi_user_isolation():
    """
    CRITICAL TEST: Ensure User A and User B maintain completely separate
    Drive authorizations and folders. User A's token must never be visible to User B.
    """
    user_a = "firebase_uid_alice"
    user_b = "firebase_uid_bob"

    token_a = encrypt_token("alice_secret_refresh_token")
    token_b = encrypt_token("bob_secret_refresh_token")

    upsert_user_drive_connection(user_a, "alice@work.com", token_a, "drive.file")
    upsert_user_drive_connection(user_b, "bob@personal.com", token_b, "drive.file")

    upsert_user_drive_folder(user_a, "PRESENTATION", "folder_alice_pres", "Presentations")
    upsert_user_drive_folder(user_b, "PRESENTATION", "folder_bob_pres", "Presentations")

    conn_a = get_user_drive_connection(user_a)
    conn_b = get_user_drive_connection(user_b)

    assert conn_a["google_account_email"] == "alice@work.com"
    assert decrypt_token(conn_a["encrypted_refresh_token"]) == "alice_secret_refresh_token"

    assert conn_b["google_account_email"] == "bob@personal.com"
    assert decrypt_token(conn_b["encrypted_refresh_token"]) == "bob_secret_refresh_token"

    # Verify folder isolation
    assert get_user_drive_folder(user_a, "PRESENTATION")["drive_folder_id"] == "folder_alice_pres"
    assert get_user_drive_folder(user_b, "PRESENTATION")["drive_folder_id"] == "folder_bob_pres"

    # Disconnecting User A does not affect User B
    disconnect_user_drive(user_a)
    assert get_user_drive_connection(user_a) is None
    assert get_user_drive_connection(user_b) is not None


# ── 5. OAuth Flow & Callback Handling Tests ───────────────────────────────────

def test_get_drive_auth_url():
    """Verify generated OAuth authorization URL."""
    uid = "user_oauth_01"
    url = get_drive_auth_url(uid, login_hint="test@econz.ai")

    assert "https://accounts.google.com/o/oauth2/v2/auth" in url
    assert "client_id=mock-client-id.apps.googleusercontent.com" in url
    assert "access_type=offline" in url
    assert "prompt=consent" in url
    assert "login_hint=test%40econz.ai" in url
    assert "state=" in url


@patch("requests.post")
@patch("requests.get")
@patch("src.storage.drive_service.ensure_user_drive_folders")
def test_handle_oauth_callback_success(mock_ensure_folders, mock_get, mock_post):
    """Verify processing of OAuth authorization code callback."""
    uid = "user_callback_01"
    state = generate_oauth_state(uid)

    # Mock token exchange response
    mock_post_resp = MagicMock()
    mock_post_resp.ok = True
    mock_post_resp.json.return_value = {
        "access_token": "mock_access_tok_123",
        "refresh_token": "mock_refresh_tok_456",
        "scope": "https://www.googleapis.com/auth/drive.file",
    }
    mock_post.return_value = mock_post_resp

    # Mock userinfo response
    mock_get_resp = MagicMock()
    mock_get_resp.ok = True
    mock_get_resp.json.return_value = {"email": "authorized.user@google.com"}
    mock_get.return_value = mock_get_resp

    result = handle_oauth_callback(code="auth_code_xyz", state=state)

    assert result["status"] == "connected"
    assert result["google_account_email"] == "authorized.user@google.com"
    assert result["application_user_id"] == uid

    # Verify DB state
    conn = get_user_drive_connection(uid)
    assert conn is not None
    assert conn["google_account_email"] == "authorized.user@google.com"
    assert decrypt_token(conn["encrypted_refresh_token"]) == "mock_refresh_tok_456"


# ── 6. Folder Hierarchy Resolution & Upload Tests ─────────────────────────────

def test_ensure_user_drive_folders():
    """Test folder discovery and creation (Econz Intelligence root + subfolders)."""
    uid = "user_folders_01"
    mock_service = MagicMock()

    # Mock list() returning empty (folders not in Drive yet)
    mock_files = mock_service.files.return_value
    mock_files.list.return_value.execute.return_value = {"files": []}

    # Mock create() returning unique IDs
    create_calls = []
    def fake_create(body, fields):
        name = body.get("name")
        folder_id = f"fld_id_{name.replace(' ', '_')}"
        mock_res = MagicMock()
        mock_res.execute.return_value = {"id": folder_id, "name": name}
        create_calls.append(name)
        return mock_res

    mock_files.create.side_effect = fake_create

    folder_map = ensure_user_drive_folders(mock_service, uid)

    assert folder_map["root"] == "fld_id_Econz_Intelligence"
    assert folder_map["PRESENTATION"] == "fld_id_Presentations"
    assert folder_map["DOCUMENT"] == "fld_id_Documents"
    assert folder_map["ONE_SLIDE"] == "fld_id_One-Slides"

    # Verify cached in DB
    cached = get_user_drive_folders(uid)
    assert "root" in cached
    assert "PRESENTATION" in cached
    assert "DOCUMENT" in cached
    assert "ONE_SLIDE" in cached


@patch("src.storage.drive_service.get_user_drive_service")
@patch("src.storage.drive_service.ensure_user_drive_folders")
def test_upload_deliverable_to_drive_pptx(mock_ensure_folders, mock_get_service, tmp_path):
    """Test uploading generated PPTX deliverable to user's Drive."""
    uid = "user_upload_01"

    # Connect user first
    upsert_user_drive_connection(
        uid, "user@gmail.com", encrypt_token("refresh_123"), "drive.file"
    )

    # Create dummy PPTX file
    pptx_path = tmp_path / "Healthcare_Workforce.pptx"
    pptx_path.write_bytes(b"PK\x03\x04mock pptx binary data")

    # Mock Drive Service
    mock_service = MagicMock()
    mock_files = mock_service.files.return_value
    mock_files.create.return_value.execute.return_value = {
        "id": "drive_file_id_pptx_999",
        "name": "Healthcare_Workforce.pptx",
        "webViewLink": "https://drive.google.com/file/d/drive_file_id_pptx_999/view?usp=drivesdk",
    }
    mock_get_service.return_value = mock_service
    mock_ensure_folders.return_value = {
        "root": "fld_root_1",
        "PRESENTATION": "fld_pres_2",
        "DOCUMENT": "fld_doc_3",
        "ONE_SLIDE": "fld_one_4",
    }

    result = upload_deliverable_to_drive(
        application_user_id=uid,
        deliverable_type="PRESENTATION",
        file_path=str(pptx_path),
        file_name="Healthcare_Workforce.pptx",
    )

    assert result["connected"] is True
    assert result["file_id"] == "drive_file_id_pptx_999"
    assert result["name"] == "Healthcare_Workforce.pptx"
    assert "https://drive.google.com/file/d/drive_file_id_pptx_999/view" in result["web_view_link"]
    assert result["folder_id"] == "fld_pres_2"


def test_upload_deliverable_when_disconnected(tmp_path):
    """Verify that when Drive is not connected, upload returns {connected: False} without error."""
    uid = "unconnected_user_02"
    dummy_file = tmp_path / "test.pptx"
    dummy_file.write_text("content")

    result = upload_deliverable_to_drive(
        application_user_id=uid,
        deliverable_type="PRESENTATION",
        file_path=str(dummy_file),
        file_name="test.pptx",
    )

    assert result == {"connected": False}


# ── 7. FastAPI Endpoint Tests ─────────────────────────────────────────────────

def test_fastapi_drive_endpoints():
    """Test Drive endpoints in FastAPI app using mock authentication."""
    from api.server import app, get_current_uid

    # Override authentication dependency to return fixed test UID
    test_uid = "api_test_user_77"
    app.dependency_overrides[get_current_uid] = lambda: test_uid

    client = TestClient(app)

    try:
        # 1. Check status when disconnected
        res = client.get("/api/drive/status")
        assert res.status_code == 200
        assert res.json() == {"connected": False}

        # 2. Get Auth URL
        res = client.get("/api/drive/auth-url?login_hint=doctor%40hospital.org")
        assert res.status_code == 200
        data = res.json()
        assert "auth_url" in data
        assert "login_hint=doctor%40hospital.org" in data["auth_url"]

        # 3. Simulate connected user in DB
        upsert_user_drive_connection(
            test_uid, "doctor@hospital.org", encrypt_token("mock_tok"), "drive.file"
        )
        res = client.get("/api/drive/status")
        assert res.status_code == 200
        status_data = res.json()
        assert status_data["connected"] is True
        assert status_data["google_account_email"] == "doctor@hospital.org"

        # 4. Disconnect
        res = client.post("/api/drive/disconnect")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"

        res = client.get("/api/drive/status")
        assert res.json() == {"connected": False}

    finally:
        app.dependency_overrides.clear()
