"""
src/storage/drive_service.py

Google Drive integration service for Econz RAG Intelligence.
Manages:
  - OAuth 2.0 Web Authorization flow (offline access with refresh tokens)
  - Token encryption at rest using Fernet
  - Dynamic discovery and creation of application folders in the user's My Drive:
      Repository AI/
        ├── Presentations/
        ├── Documents/
        └── One-Slides/
  - Automatic upload of generated PPTX / DOCX deliverables to the user's own Drive
  - Strict user-to-Drive credential binding (User A never accesses User B's Drive)
  - Safe diagnostic logging without exposing sensitive tokens
"""

import base64
import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlencode

import requests
from cryptography.fernet import Fernet, MultiFernet
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from src.storage.chat_store import (
    upsert_user_drive_connection,
    get_user_drive_connection,
    delete_user_drive_connection,
    upsert_user_drive_folder,
    get_user_drive_folders,
    get_user_drive_folder,
)

# ── Configuration & Environment ───────────────────────────────────────────────

DRIVE_SCOPES = [
    "https://www.googleapis.com/auth/drive.file",
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
]

DEFAULT_ROOT_FOLDER = "Repository AI"
FOLDER_TYPE_MAP = {
    "PRESENTATION": "Presentations",
    "DOCUMENT": "Documents",
    "ONE_SLIDE": "One-Slides",
}

MIME_TYPE_FOLDER = "application/vnd.google-apps.folder"
MIME_TYPE_PPTX = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
MIME_TYPE_DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _get_oauth_config() -> dict[str, str]:
    """Retrieve Google OAuth client credentials from environment."""
    client_id = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
    client_secret = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
    redirect_uri = os.environ.get(
        "GOOGLE_REDIRECT_URI", "http://localhost:8000/api/drive/callback"
    ).strip()
    return {
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
    }


class DriveConfigError(RuntimeError):
    """A required Drive-integration secret is not configured."""


def _fernet_key_from(raw_secret: str) -> bytes:
    return base64.urlsafe_b64encode(hashlib.sha256(raw_secret.encode("utf-8")).digest())


def _get_encryption_key() -> bytes:
    """
    Fernet key for refresh tokens, derived from DRIVE_TOKEN_ENCRYPTION_KEY.

    The key is REQUIRED. Earlier versions silently fell back to other secrets (the Gemini key,
    the database URL, even a hard-coded string); rotating any of those would have made every
    stored token undecryptable, and with none set the key was public. Fail loudly instead.
    """
    raw_secret = os.environ.get("DRIVE_TOKEN_ENCRYPTION_KEY", "").strip()
    if not raw_secret:
        raise DriveConfigError(
            "DRIVE_TOKEN_ENCRYPTION_KEY is not set. Set it to a long random secret "
            "(e.g. `python -c \"import secrets;print(secrets.token_urlsafe(48))\"`)."
        )
    return _fernet_key_from(raw_secret)


def _legacy_decryption_keys() -> list:
    """
    Keys older versions may have used. Used for DECRYPTION ONLY, so tokens saved before this
    change keep working; they are re-encrypted with the real key the next time they are saved.
    """
    keys = []
    for name in ("SECRET_KEY", "GEMINI_API_KEY", "DATABASE_URL"):
        value = os.environ.get(name)
        if value:
            keys.append(_fernet_key_from(value))
    return keys


def _get_fernet() -> MultiFernet:
    return MultiFernet([Fernet(_get_encryption_key())] + [Fernet(k) for k in _legacy_decryption_keys()])


def _get_state_signing_key() -> bytes:
    """
    Key for signing OAuth state. Separate from the token-encryption key (one key must not do two
    jobs): DRIVE_STATE_SIGNING_KEY if set, otherwise a domain-separated derivation of the
    encryption key.
    """
    explicit = os.environ.get("DRIVE_STATE_SIGNING_KEY", "").strip()
    if explicit:
        return hashlib.sha256(explicit.encode("utf-8")).digest()
    return hashlib.sha256(b"drive-oauth-state|" + _get_encryption_key()).digest()


def assert_drive_config_at_startup() -> None:
    """Called at application start: if Drive OAuth is configured, the token key must be too."""
    if os.environ.get("GOOGLE_CLIENT_ID", "").strip():
        _get_encryption_key()   # raises DriveConfigError when missing


def encrypt_token(token: str) -> str:
    """Encrypt sensitive OAuth token string before persisting to database."""
    if not token:
        return ""
    f = _get_fernet()
    return f.encrypt(token.encode("utf-8")).decode("utf-8")


def decrypt_token(cipher_text: str) -> str:
    """Decrypt encrypted OAuth token string from database."""
    if not cipher_text:
        return ""
    f = _get_fernet()
    return f.decrypt(cipher_text.encode("utf-8")).decode("utf-8")


# ── State Token Signing (CSRF & User Binding) ─────────────────────────────────

def generate_oauth_state(application_user_id: str) -> str:
    """
    Generate an HMAC-signed state parameter encoding application_user_id and timestamp.
    Guarantees that OAuth callbacks are bound strictly to the user who initiated them.
    """
    secret = _get_state_signing_key()
    payload = {
        "uid": application_user_id,
        "ts": int(time.time()),
        "nonce": os.urandom(8).hex(),
    }
    raw_json = json.dumps(payload, separators=(",", ":"))
    payload_b64 = base64.urlsafe_b64encode(raw_json.encode("utf-8")).decode("utf-8")
    sig = hmac.new(secret, payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def verify_oauth_state(state: str, max_age_seconds: int = 900) -> str:
    """
    Verify HMAC signature and freshness of OAuth state parameter.
    Returns the authenticated application_user_id if valid, otherwise raises ValueError.
    """
    if not state or "." not in state:
        raise ValueError("Malformed OAuth state parameter.")

    payload_b64, sig = state.split(".", 1)
    secret = _get_state_signing_key()
    expected_sig = hmac.new(secret, payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()

    if not hmac.compare_digest(sig, expected_sig):
        raise ValueError("Invalid OAuth state signature.")

    try:
        raw_json = base64.urlsafe_b64decode(payload_b64.encode("utf-8")).decode("utf-8")
        data = json.loads(raw_json)
    except Exception as e:
        raise ValueError(f"Failed to decode state payload: {e}")

    uid = data.get("uid")
    ts = data.get("ts", 0)

    if not uid:
        raise ValueError("Missing user id in state payload.")

    if time.time() - ts > max_age_seconds:
        raise ValueError("OAuth state has expired. Please try connecting again.")

    return uid


# ── OAuth 2.0 Flow ────────────────────────────────────────────────────────────

def get_drive_auth_url(
    application_user_id: str,
    login_hint: Optional[str] = None,
    redirect_uri: Optional[str] = None,
) -> str:
    """
    Build Google OAuth 2.0 authorization URL for Drive access.
    Requests offline access and prompt=consent to ensure a refresh token is returned.
    """
    cfg = _get_oauth_config()
    client_id = cfg["client_id"]
    if not client_id:
        raise ValueError("GOOGLE_CLIENT_ID is not configured in the server environment.")

    r_uri = redirect_uri or cfg["redirect_uri"]
    state = generate_oauth_state(application_user_id)

    params = {
        "client_id": client_id,
        "redirect_uri": r_uri,
        "response_type": "code",
        "scope": " ".join(DRIVE_SCOPES),
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
    }
    if login_hint:
        params["login_hint"] = login_hint

    return f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"


def handle_oauth_callback(
    code: str,
    state: str,
    redirect_uri: Optional[str] = None,
) -> dict[str, Any]:
    """
    Process Google OAuth callback:
    1. Verify state parameter and extract bound application_user_id.
    2. Exchange authorization code for tokens (access_token, refresh_token).
    3. Retrieve authorized Google user email.
    4. Encrypt refresh token and persist connection in database.
    5. Ensure application Drive folders exist and cache folder IDs.
    6. Return connection info (never exposing tokens).
    """
    application_user_id = verify_oauth_state(state)

    cfg = _get_oauth_config()
    client_id = cfg["client_id"]
    client_secret = cfg["client_secret"]
    r_uri = redirect_uri or cfg["redirect_uri"]

    if not client_id or not client_secret:
        raise ValueError("Google OAuth client credentials are not configured.")

    # Exchange code for tokens
    token_url = "https://oauth2.googleapis.com/token"
    token_data = {
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": r_uri,
        "grant_type": "authorization_code",
    }
    resp = requests.post(token_url, data=token_data, timeout=15)
    if not resp.ok:
        err_msg = resp.text
        try:
            err_json = resp.json()
            err_msg = err_json.get("error_description") or err_json.get("error") or err_msg
        except Exception:
            pass
        raise ValueError(f"Failed to exchange OAuth code for tokens: {err_msg}")

    tokens = resp.json()
    access_token = tokens.get("access_token")
    refresh_token = tokens.get("refresh_token")
    scopes = tokens.get("scope", " ".join(DRIVE_SCOPES))

    # Retrieve authenticated Google account email
    userinfo_resp = requests.get(
        "https://www.googleapis.com/oauth2/v2/userinfo",
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=10,
    )
    google_account_email = ""
    if userinfo_resp.ok:
        try:
            google_account_email = userinfo_resp.json().get("email", "")
        except Exception:
            pass

    if not google_account_email:
        raise ValueError("Could not verify which Google account was connected. Please try again.")

    # If no new refresh_token was returned (e.g. re-prompt without refresh), preserve existing if available
    if not refresh_token:
        existing = get_user_drive_connection(application_user_id)
        if existing and existing.get("encrypted_refresh_token"):
            encrypted_refresh = existing["encrypted_refresh_token"]
        else:
            raise ValueError(
                "No refresh token received from Google. Please reconnect and grant offline permissions."
            )
    else:
        encrypted_refresh = encrypt_token(refresh_token)

    # Save connection to database
    upsert_user_drive_connection(
        application_user_id=application_user_id,
        google_account_email=google_account_email,
        encrypted_refresh_token=encrypted_refresh,
        scopes=scopes,
        status="connected",
    )

    # Diagnostic safe log
    print(
        f"[DRIVE AUTH] application_user_id={application_user_id} "
        f"google_account_email={google_account_email} status=connected"
    )

    # Ensure application folders in user's Drive
    try:
        creds = Credentials(
            token=access_token,
            refresh_token=refresh_token or (decrypt_token(encrypted_refresh) if encrypted_refresh else None),
            token_uri="https://oauth2.googleapis.com/token",
            client_id=client_id,
            client_secret=client_secret,
            scopes=DRIVE_SCOPES,
        )
        service = build("drive", "v3", credentials=creds, cache_discovery=False)
        ensure_user_drive_folders(service, application_user_id)
    except Exception as fe:
        print(f"[DRIVE AUTH] Warning ensuring folders during connection: {fe}")

    return {
        "status": "connected",
        "google_account_email": google_account_email,
        "application_user_id": application_user_id,
    }


def _revoke_token(token: str) -> bool:
    """Ask Google to revoke a refresh/access token. Returns True on success."""
    if not token:
        return False
    resp = requests.post(
        "https://oauth2.googleapis.com/revoke",
        data={"token": token},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=5,
    )
    return resp.ok


def disconnect_user_drive(application_user_id: str) -> bool:
    """Revoke or delete the user's Drive connection record."""
    conn = get_user_drive_connection(application_user_id)
    email = conn.get("google_account_email") if conn else "unknown"
    # Revoke the grant at Google as well; deleting only our copy would leave the refresh token
    # valid. Best effort: a failure must not stop the user disconnecting.
    if conn and conn.get("encrypted_refresh_token"):
        try:
            _revoke_token(decrypt_token(conn["encrypted_refresh_token"]))
        except Exception as exc:
            print(f"[DRIVE AUTH] token revoke skipped for {application_user_id}: {type(exc).__name__}")
    res = delete_user_drive_connection(application_user_id)
    print(
        f"[DRIVE AUTH] application_user_id={application_user_id} "
        f"google_account_email={email} status=disconnected"
    )
    return res


# ── Google Drive API Client & Folder Management ───────────────────────────────

def get_user_drive_service(application_user_id: str):
    """
    Instantiate an authenticated Google Drive API v3 client for the given application user.
    Uses decrypted refresh token stored in PostgreSQL.
    Returns None if the user has not connected Google Drive.
    """
    conn = get_user_drive_connection(application_user_id)
    if not conn or conn.get("status") != "connected":
        return None

    encrypted_refresh = conn.get("encrypted_refresh_token")
    if not encrypted_refresh:
        return None

    try:
        refresh_token = decrypt_token(encrypted_refresh)
    except Exception as e:
        print(f"[DRIVE AUTH] Token decryption error for {application_user_id}: {e}")
        return None

    cfg = _get_oauth_config()
    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=cfg["client_id"],
        client_secret=cfg["client_secret"],
        scopes=DRIVE_SCOPES,
    )

    try:
        return build("drive", "v3", credentials=creds, cache_discovery=False)
    except Exception as e:
        print(f"[DRIVE API] Failed to build drive service for {application_user_id}: {e}")
        return None


def _find_or_create_folder(
    service,
    folder_name: str,
    parent_id: Optional[str] = None,
) -> str:
    """
    Search for a folder by name under the specified parent.
    If it exists and is not trashed, returns its ID. Otherwise creates it.
    """
    query_parts = [
        f"name = '{folder_name}'",
        f"mimeType = '{MIME_TYPE_FOLDER}'",
        "trashed = false",
    ]
    if parent_id:
        query_parts.append(f"'{parent_id}' in parents")

    q = " and ".join(query_parts)
    try:
        res = service.files().list(
            q=q,
            spaces="drive",
            fields="files(id, name, trashed)",
            pageSize=5,
        ).execute()
        files = res.get("files", [])
        if files:
            return files[0]["id"]
    except Exception as e:
        print(f"[DRIVE FOLDER] Search query warning for '{folder_name}': {e}")

    # Create folder
    file_metadata: dict[str, Any] = {
        "name": folder_name,
        "mimeType": MIME_TYPE_FOLDER,
    }
    if parent_id:
        file_metadata["parents"] = [parent_id]

    created = service.files().create(
        body=file_metadata,
        fields="id, name",
    ).execute()
    return created["id"]


def ensure_user_drive_folders(service, application_user_id: str) -> dict[str, str]:
    """
    Ensure the application folder hierarchy exists in the user's Google Drive:
      Repository AI/
        ├── Presentations/
        ├── Documents/
        └── One-Slides/

    Persists discovered or created folder IDs in the user_drive_folders table.
    Returns a dictionary mapping folder types ('root', 'PRESENTATION', 'DOCUMENT', 'ONE_SLIDE') to Drive folder IDs.
    """
    cached = get_user_drive_folders(application_user_id)
    folder_map: dict[str, str] = {}

    # 1. Root folder (a folder already stored for this person is kept, whatever it was first named)
    root_id = None
    if "root" in cached:
        cand_id = cached["root"]["drive_folder_id"]
        try:
            f = service.files().get(fileId=cand_id, fields="id, trashed").execute()
            if not f.get("trashed"):
                root_id = cand_id
        except Exception:
            root_id = None

    if not root_id:
        root_id = _find_or_create_folder(service, DEFAULT_ROOT_FOLDER, parent_id=None)
        upsert_user_drive_folder(
            application_user_id=application_user_id,
            folder_type="root",
            drive_folder_id=root_id,
            folder_name=DEFAULT_ROOT_FOLDER,
        )

    folder_map["root"] = root_id

    # 2. Subfolders
    for f_type, f_name in FOLDER_TYPE_MAP.items():
        sub_id = None
        if f_type in cached:
            cand_id = cached[f_type]["drive_folder_id"]
            try:
                f = service.files().get(fileId=cand_id, fields="id, trashed").execute()
                if not f.get("trashed"):
                    sub_id = cand_id
            except Exception:
                sub_id = None

        if not sub_id:
            sub_id = _find_or_create_folder(service, f_name, parent_id=root_id)
            upsert_user_drive_folder(
                application_user_id=application_user_id,
                folder_type=f_type,
                drive_folder_id=sub_id,
                folder_name=f_name,
            )

        folder_map[f_type] = sub_id

    return folder_map


# ── Deliverable Upload ────────────────────────────────────────────────────────

def _cached_destination_folder(service, application_user_id: str, norm_type: str) -> Optional[str]:
    """
    The stored folder id for this deliverable type, checked with ONE Drive call.

    ensure_user_drive_folders re-validates the root and every sub-folder (four or more sequential
    Drive requests) on every upload; the upload only needs its own destination. If that one folder is
    unknown, missing or trashed this returns None and the caller falls back to the full check.
    """
    try:
        cached = get_user_drive_folders(application_user_id)
        folder_id = (cached.get(norm_type) or {}).get("drive_folder_id")
        if not folder_id:
            return None
        meta = service.files().get(fileId=folder_id, fields="id, trashed").execute()
        return None if meta.get("trashed") else folder_id
    except Exception:
        return None


def upload_deliverable_to_drive(
    application_user_id: str,
    deliverable_type: str,
    file_path: str,
    file_name: str,
) -> dict[str, Any]:
    """
    Upload a generated deliverable (PPTX / DOCX) to the authenticated user's Google Drive.

    Args:
        application_user_id: The authenticated user's Firebase UID.
        deliverable_type: 'PRESENTATION' | 'DOCUMENT' | 'ONE_SLIDE'.
        file_path: Local filesystem path to the generated deliverable.
        file_name: Clean filename for the file in Google Drive.

    Returns:
        Dictionary indicating status:
        If connected & uploaded:
            {
                "connected": True,
                "file_id": "...",
                "web_view_link": "...",
                "name": "...",
                "folder_id": "..."
            }
        If connected but upload failed:
            {
                "connected": True,
                "error": "..."
            }
        If not connected:
            {
                "connected": False
            }
    """
    path_obj = Path(file_path)
    if not path_obj.exists():
        print(f"[DRIVE UPLOAD] File does not exist at {file_path}")
        return {"connected": False, "error": f"File not found: {file_path}"}

    # Verify connection
    conn = get_user_drive_connection(application_user_id)
    if not conn or conn.get("status") != "connected":
        return {"connected": False}

    service = get_user_drive_service(application_user_id)
    if not service:
        return {"connected": False}

    norm_type = deliverable_type.upper()
    dest_folder_id = ""

    try:
        dest_folder_id = _cached_destination_folder(service, application_user_id, norm_type)
        if not dest_folder_id:
            folders = ensure_user_drive_folders(service, application_user_id)
            dest_folder_id = folders.get(norm_type) or folders.get("root") or "root"

        # Determine MIME type
        if file_name.lower().endswith(".pptx"):
            mimetype = MIME_TYPE_PPTX
        elif file_name.lower().endswith(".docx"):
            mimetype = MIME_TYPE_DOCX
        else:
            mimetype = "application/octet-stream"

        file_metadata: dict[str, Any] = {
            "name": file_name,
            "parents": [dest_folder_id],
        }

        media = MediaFileUpload(
            str(path_obj),
            mimetype=mimetype,
            resumable=True,
        )

        uploaded = service.files().create(
            body=file_metadata,
            media_body=media,
            fields="id, name, webViewLink, webContentLink, parents",
        ).execute()

        file_id = uploaded.get("id")
        web_view_link = uploaded.get("webViewLink")

        print(
            f"[DRIVE UPLOAD] deliverable_type={norm_type} file_name={file_name} "
            f"folder_id={dest_folder_id} status=success drive_file_id={file_id}"
        )

        return {
            "connected": True,
            "file_id": file_id,
            "web_view_link": web_view_link,
            "name": uploaded.get("name") or file_name,
            "folder_id": dest_folder_id,
        }

    except Exception as e:
        print(
            f"[DRIVE UPLOAD] deliverable_type={norm_type} file_name={file_name} "
            f"folder_id={dest_folder_id} status=failure error={e}"
        )
        return {
            "connected": True,
            "error": f"Failed to save deliverable to Google Drive: {str(e)}",
        }
