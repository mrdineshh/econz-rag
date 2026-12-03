"""
api/server.py

FastAPI backend server for Econz RAG Grounded Pitch Assistant.
Bridges the chat UI to the full RAG pipeline, manages DB-backed conversation history,
and serves PPTX downloads and inline PDF source-file viewing via GCS signed URLs.

Security:
  - All /api/sessions/* endpoints require a valid Firebase ID token in the
    Authorization: Bearer <token> header.
  - The authenticated uid is extracted server-side from the verified token.
  - user_id is NEVER accepted from the frontend request body.
  - All DB operations are scoped to the authenticated uid.
"""

import asyncio
import base64
import binascii
import html
import json
import os
import queue
import re
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path
from urllib.parse import quote
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Literal, Optional

from src.config import cfg
from api.links import make_link_token, verify_link_token

import firebase_admin
from firebase_admin import auth as firebase_auth, credentials as firebase_creds
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

# Load environment
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
except ImportError:
    pass

from src.generation.scope_gate import NEEDS_GOAL_ERROR, OUTSIDE_LIBRARY_ERROR
from src.storage import bug_store, deliverable_quota, ingestion_store, library_updates, notification_store, profile_store, request_store, review_store, user_store
from src.health import checks as health_checks, monitor, store as health_store
from api.team_routes import build_router
from src.storage.deliverable_quota import DeliverableQuotaExceeded, UserQuota
from src.attachments.evidence import MAX_ATTACHMENTS, MAX_TOTAL_CHARS
from src.attachments.extract import MAX_CHARS_PER_FILE, MAX_FILE_BYTES, AttachmentError, extract_attachment
from src.conversation.conversational_pipeline import process_conversation_turn
from src.conversation.conversation_store import get_conversation_store
from src.generation.grounded_generation_pipeline import GenerationCancelled
from src.utils.rate_limit import RateLimitExceeded, get_rate_limiter, message_for as rate_limit_message
from src.generation.suggestions import build_suggestions, dead_end_message
from src.generation.content_agent.revision import RevisionError, execute_revision
from src.output.renderer import render
from src.utils.db import get_db_connection
from src.storage.chat_store import (
    init_chat_tables,
    list_conversations,
    get_conversation_history,
    get_conversation_context_for_prompt,
    save_message_turn,
    delete_conversation,
    create_or_get_conversation,
    update_conversation_title,
    get_user_drive_connection,
    get_turn_chunk_ids,
    record_artifact,
    user_owns_artifact,
)
from src.storage.drive_service import (
    get_drive_auth_url,
    handle_oauth_callback,
    disconnect_user_drive,
    upload_deliverable_to_drive,
)
from src.storage.gcs_storage import (
    generate_signed_url,
    generate_download_signed_url,
    GCS_BUCKET,
    SOURCES_PREFIX,
    OUTPUTS_PPTX,
    list_all_pdfs,
)

PROJECT_ROOT = Path(__file__).parent.parent

# Doc types that are outreach/persona templates (used in generate endpoint)
TEMPLATE_DOC_TYPES = {"email_template", "persona_template", "template"}

# Initialize database tables on startup
init_chat_tables()

# ── Firebase Admin SDK initialization ─────────────────────────────────────────
# Initializes once; tolerates already-initialized state from multi-worker envs.
def _init_firebase():
    if firebase_admin._apps:
        return
    # Prefer an explicit service account JSON path from env
    sa_path = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON")
    if sa_path and Path(sa_path).exists():
        cred = firebase_creds.Certificate(sa_path)
    else:
        # Fallback: Application Default Credentials (Cloud Run / GCE metadata)
        cred = firebase_creds.ApplicationDefault()
    firebase_admin.initialize_app(cred)

try:
    _init_firebase()
except Exception as _e:
    print(f"[server] Firebase Admin init warning: {_e}")


def _docs_enabled() -> bool:
    """/docs and /openapi.json describe every route, so they are off on Cloud Run (K_SERVICE is
    set there) unless ENABLE_API_DOCS=1. Locally they stay on."""
    flag = os.environ.get("ENABLE_API_DOCS", "").strip().lower()
    if flag in ("1", "true", "yes"):
        return True
    if flag in ("0", "false", "no"):
        return False
    return not os.environ.get("K_SERVICE")


_docs = _docs_enabled()
app = FastAPI(
    title="Repository AI API",
    description="Grounded Pitch & Email Assistant API with PPTX rendering, GCS storage, and Cloud SQL history",
    version="2.0.0",
    docs_url="/docs" if _docs else None,
    redoc_url="/redoc" if _docs else None,
    openapi_url="/openapi.json" if _docs else None,
)

# CORS. The production UI is served by this same app (same origin), so no cross-origin access is
# needed. Local development (Vite dev server) is allowed by default; set CORS_ALLOW_ORIGINS to a
# comma-separated list to allow others. Auth uses a Bearer header, never cookies, so credentials
# are not enabled.
_DEFAULT_DEV_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
_cors_origins = [
    o.strip()
    for o in os.environ.get("CORS_ALLOW_ORIGINS", _DEFAULT_DEV_ORIGINS).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
)


_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",          # never let a browser guess a different type
    "X-Frame-Options": "DENY",                    # the app and its pages cannot be framed (clickjacking)
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


@app.middleware("http")
async def add_security_and_cache_headers(request: Request, call_next):
    response = await call_next(request)
    for name, value in _SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    # Behind Cloud Run / a load balancer the original scheme is in X-Forwarded-Proto.
    if request.headers.get("x-forwarded-proto", request.url.scheme) == "https":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    if request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")   # API responses are per-user
    path = request.url.path
    if path in ("/", "/index.html", "/ui") or path.endswith(".html"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# ── System health: failed and slow requests ───────────────────────────────────

SLOW_REQUEST_SECONDS = 8.0
# Slow by nature: answers, file reading, ingestion and the checks. The assistant's own time is recorded with each question.
_SLOW_BY_NATURE = ("/api/generate", "/api/deliverable", "/api/attachments", "/api/admin/ingestion", "/api/admin/health",
                   "/api/conversation", "/api/requests/submit-material", "/api/drive")


def _route_name(request: Request) -> str:
    """The route as written ("/api/sessions/{session_id}"), so one problem groups across ids."""
    return getattr(request.scope.get("route"), "path", "") or re.sub(r"/[0-9A-Za-z_-]{12,}(?=/|$)|/\d+(?=/|$)", "/:id", request.url.path)


@app.middleware("http")
async def watch_requests(request: Request, call_next):
    path = request.url.path
    if not path.startswith("/api/") or path == "/api/health/client":
        return await call_next(request)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        monitor.count_request(True)
        monitor.record_exception("server", "server_error", f"{request.method} {_route_name(request)}", exc,
                                 user=getattr(request.state, "email", ""), trace=traceback.format_exc(limit=12))
        raise
    seconds = time.perf_counter() - started
    failed = response.status_code >= 500
    monitor.count_request(failed)
    if failed:
        title = f"{request.method} {_route_name(request)} answered {response.status_code}"
        monitor.record("server", "server_error", title, title, user=getattr(request.state, "email", ""), key=title)
    elif seconds > SLOW_REQUEST_SECONDS and not path.startswith(_SLOW_BY_NATURE):
        title = f"{request.method} {_route_name(request)} is slow"
        monitor.record("server", "slow_request", title, f"took {seconds:.1f} seconds", user=getattr(request.state, "email", ""), key=title)
    health_checks.run_if_due()
    return response


# ── Auth Dependency ────────────────────────────────────────────────────────────

# Name and email of recently authenticated users (from their verified ID token), used as the
# contact details on generated decks. Bounded; a miss just means no contact line.
_USER_CONTACTS: "OrderedDict[str, Dict[str, str]]" = OrderedDict()
_USER_CONTACTS_MAX = 512


# Emails Firebase has VERIFIED, by uid. Only a verified email can make someone an administrator: an
# unverified one is just text a user typed when signing up.
_VERIFIED_EMAILS: "OrderedDict[str, str]" = OrderedDict()


def _remember_contact(uid: str, decoded: Dict[str, Any]) -> None:
    email = str(decoded.get("email") or "").strip()
    name = str(decoded.get("name") or "").strip()
    if not name and email:
        name = email.split("@", 1)[0].replace(".", " ").replace("_", " ").title()
    _USER_CONTACTS[uid] = {"name": name, "email": email}
    _USER_CONTACTS.move_to_end(uid)
    while len(_USER_CONTACTS) > _USER_CONTACTS_MAX:
        _USER_CONTACTS.popitem(last=False)
    if email and decoded.get("email_verified") is True:
        _VERIFIED_EMAILS[uid] = email.lower()
        _VERIFIED_EMAILS.move_to_end(uid)
        while len(_VERIFIED_EMAILS) > _USER_CONTACTS_MAX:
            _VERIFIED_EMAILS.popitem(last=False)
    else:
        _VERIFIED_EMAILS.pop(uid, None)


def _user_contact(uid: str) -> Dict[str, str]:
    return dict(_USER_CONTACTS.get(uid) or {})


async def get_current_uid(request: Request) -> str:
    """
    FastAPI dependency: verifies Firebase ID token from Authorization header.
    Returns the authenticated uid.  Never trusts user_id from the request body.

    Raises HTTP 401 if no token or token is invalid.
    Raises HTTP 403 if Firebase Admin is not initialized.
    """
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization header. Expected: Bearer <firebase_id_token>",
        )
    id_token = auth_header[len("Bearer "):]
    try:
        # verify_id_token is blocking (it may fetch Google's public keys), so keep it off the
        # event loop.
        decoded = await asyncio.to_thread(firebase_auth.verify_id_token, id_token)
    except firebase_auth.ExpiredIdTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Firebase ID token has expired.")
    except Exception as exc:
        # Details go to the log, not to the caller.
        print(f"[auth] token verification failed: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid authentication token.")
    uid = decoded.get("uid")
    if not uid:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid authentication token.")
    # Optional: only accounts from the allowed email domains (ALLOWED_EMAIL_DOMAINS). The address must be
    # VERIFIED by Google/Firebase, so typing someone else's address when signing up proves nothing.
    allowed = cfg.ALLOWED_EMAIL_DOMAINS
    if allowed:
        email = str(decoded.get("email") or "").strip().lower()
        domain = email.rsplit("@", 1)[1] if "@" in email else ""
        if decoded.get("email_verified") is not True or domain not in allowed:
            print(f"[auth] sign-in refused: the account's email domain is not allowed (domain={domain or 'none'}).")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This workspace is only available to Econz accounts.",
            )
    _remember_contact(uid, decoded)
    email = _VERIFIED_EMAILS.get(uid, "")
    request.state.email = email
    if email and await asyncio.to_thread(_user_status, email, uid, _user_contact(uid).get("name", "")) == "deleted":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail="Your access to this workspace has been removed. Ask an administrator to restore it.")
    return uid


# email -> (status, when it was read, when the sign-in was last written down). Changes on the users page drop the entry at once.
_USER_STATE: Dict[str, tuple] = {}
_USER_STATE_SECONDS = 15
_USER_SEEN_SECONDS = 300


def _user_status(email: str, uid: str, name: str) -> str:
    """"active" or "deleted". Also keeps the person on the users page. If the database cannot be read, the last known answer stands."""
    now = time.monotonic()
    cached = _USER_STATE.get(email)
    if cached and now - cached[1] < _USER_STATE_SECONDS:
        return cached[0]
    try:
        if cached is None or now - cached[2] > _USER_SEEN_SECONDS:
            record, recorded = user_store.seen(email, uid, name, cfg.ADMIN_EMAILS), now
        else:
            record, recorded = user_store.get(email), cached[2]
    except Exception as exc:
        print(f"[auth] user record not read ({type(exc).__name__}: {exc})")
        return cached[0] if cached else "active"
    state = record["status"] if record else "active"
    _USER_STATE[email] = (state, now, recorded)
    return state


def _rate_limited(bucket: str):
    """Dependency: authenticate, then count the request against the user's `bucket` limits."""
    async def dependency(uid: str = Depends(get_current_uid)) -> str:
        try:
            get_rate_limiter().check(uid, bucket)
        except RateLimitExceeded as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=rate_limit_message(exc),
                headers={"Retry-After": str(exc.retry_after)},
            )
        return uid
    return dependency


chat_uid = _rate_limited("chat")        # every call that runs the retrieval + generation pipeline
revise_uid = _rate_limited("revise")    # revising / regenerating a deliverable
attach_uid = _rate_limited("attach")    # reading an attached file (may call the language model)
bug_uid = _rate_limited("bug")          # submitting a bug report


def _is_admin(uid: str) -> bool:
    """An administrator is a signed-in user whose VERIFIED email has the admin role (ADMIN_EMAILS gives it the first time)."""
    email = _VERIFIED_EMAILS.get(uid, "")
    return bool(email) and user_store.is_admin(email, cfg.ADMIN_EMAILS)


async def admin_uid(uid: str = Depends(get_current_uid)) -> str:
    """Dependency: authenticate, then require the administrator role (403 for everyone else)."""
    if not await asyncio.to_thread(_is_admin, uid):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Administrator access is required.")
    return uid


_DIRECTORY_CACHE: List[Any] = [0.0, []]


def _directory_accounts() -> List[Dict[str, Any]]:
    """Accounts that have signed in before (the sign-in service's own list), for the users page. [] when it cannot be read."""
    if _DIRECTORY_CACHE[1] and time.monotonic() - _DIRECTORY_CACHE[0] < 60:
        return _DIRECTORY_CACHE[1]
    found: List[Dict[str, Any]] = []
    try:
        from datetime import datetime, timezone
        for account in firebase_auth.list_users().iterate_all():
            email = (account.email or "").lower()
            if not email or not account.email_verified:
                continue
            if cfg.ALLOWED_EMAIL_DOMAINS and email.rsplit("@", 1)[1] not in cfg.ALLOWED_EMAIL_DOMAINS:
                continue
            stamp = account.user_metadata.last_sign_in_timestamp
            found.append({"email": email, "name": account.display_name or "",
                          "last_seen": datetime.fromtimestamp(stamp / 1000, timezone.utc).isoformat() if stamp else ""})
    except Exception as exc:
        print(f"[users] sign-in accounts not listed ({type(exc).__name__}: {exc})")
    _DIRECTORY_CACHE[0], _DIRECTORY_CACHE[1] = time.monotonic(), found
    return found


app.include_router(build_router(
    current_uid=get_current_uid, admin_uid=admin_uid, email_of=lambda uid: _VERIFIED_EMAILS.get(uid, ""),
    directory=lambda: _directory_accounts(), on_user_change=lambda email: _USER_STATE.pop(email, None),
))


# ── Telling people ────────────────────────────────────────────────────────────

def _tell_admins(kind: str, title: str, body: str, link: str, ref: str = "") -> None:
    try:
        notification_store.create(monitor.admins(), kind, title, body, link=link, ref=ref)
    except Exception as exc:
        print(f"[server] administrators not told ({type(exc).__name__}: {exc})")


def _tell(email: str, kind: str, title: str, body: str, link: str = "", ref: str = "") -> None:
    try:
        notification_store.create([email], kind, title, body, link=link, ref=ref)
    except Exception as exc:
        print(f"[server] user not told ({type(exc).__name__}: {exc})")


def _request_recorded(request_id: Optional[int]) -> None:
    """Tell the administrators about a NEW use case request (not a repeat of one that is already waiting)."""
    if not request_id:
        return
    row = request_store.get_request(request_id)
    if row and row["asked_count"] == 1:
        who = row["user_name"] or row["user_email"] or "A user"
        _tell_admins("request", "New use case request", f"{who} asked for: {row['request']}", "console:requests", ref=f"request:{request_id}")


@app.on_event("shutdown")
def shutdown_cleanup():
    """Release the shared Cloud SQL connector."""
    from src.utils.db import close_connector
    from src.ingestion.qdrant_indexer import release_shared_qdrant_clients
    close_connector()
    release_shared_qdrant_clients()


@app.on_event("startup")
def startup_ingestion_state():
    """
    Knowledge ingestion: a run still marked "running" died with the previous process (say so), and if the administrator made an ingested
    index live, serve that one instead of the index baked into the image, so a restart or a redeploy keeps the ingested content.
    Only on Cloud Run (K_SERVICE) unless RESTORE_LIVE_INDEX=true: a developer's machine should not need the bucket to start.
    """
    try:
        ingestion_store.fail_interrupted()
        if os.environ.get("RESTORE_LIVE_INDEX", "true" if os.environ.get("K_SERVICE") else "false").lower() in ("1", "true", "yes"):
            from src.ingestion import live_index
            from src.ingestion.web_state import StateStore
            live_index.restore_on_startup(StateStore())
    except Exception as exc:                                  # never stop the service from starting
        print(f"[server] ingestion state not restored ({type(exc).__name__}: {exc})")


@app.on_event("startup")
def startup_health():
    """Record crashes of background work. (Failed requests are recorded as they happen.)"""
    if not monitor.enabled():
        return
    previous = threading.excepthook

    def crashed(args) -> None:
        name = (args.thread.name if args.thread else "task").split("-")[0]
        if args.exc_value is not None:
            monitor.record_exception("server", "crash", f"background work ({name})", args.exc_value,
                                     trace="".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))[-3000:])
        previous(args)

    threading.excepthook = crashed


@app.on_event("startup")
def startup_prewarm():
    """Pre-warm local ML models and connection pools to eliminate first-request cold start latency."""
    # Fail fast on a misconfigured Drive integration instead of at the first user's connect click.
    from src.storage.drive_service import assert_drive_config_at_startup
    assert_drive_config_at_startup()

    try:
        from src.utils.gemini_client import get_gemini_client
        get_gemini_client()
    except Exception as e:
        print(f"[server] Client pre-warm warning: {e}")

    # (No reranker pre-warm: live retrieval uses the pass-through reranker, so loading torch and a
    # cross-encoder at start-up cost ~8 s and a gigabyte for nothing.)


MAX_QUERY_CHARS = 8000


class AttachmentIn(BaseModel):
    """A file the user attached, already read into text by POST /api/attachments/extract."""
    name: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1, max_length=MAX_CHARS_PER_FILE)


class GenerateRequest(BaseModel):
    query: str = Field(..., max_length=MAX_QUERY_CHARS)
    session_id: Optional[str] = Field(default=None, max_length=128)
    filters: Optional[dict] = None
    history: Optional[list[dict]] = Field(default=None, max_length=100)   # accepted for API compatibility; unused
    attachments: Optional[list[AttachmentIn]] = Field(default=None, max_length=MAX_ATTACHMENTS)

    @field_validator("attachments")
    @classmethod
    def _bounded_attachments(cls, value):
        if value and sum(len(a.text) for a in value) > MAX_TOTAL_CHARS:
            raise ValueError("The attachments are too large in total.")
        return value


def _attachment_dicts(req: "GenerateRequest") -> Optional[List[Dict[str, str]]]:
    return [{"name": a.name, "text": a.text} for a in req.attachments] if req.attachments else None


def _material_of_turn(req: "GenerateRequest", evidence_items: Any) -> Optional[List[Dict[str, str]]]:
    """The files this answer was written from: the ones sent with the message, or (when the message only points back at them, such as
    "yes, aim it at a vice chancellor") the file text the answer's own evidence carried."""
    sent = _attachment_dicts(req)
    if sent:
        return sent
    by_name: Dict[str, List[str]] = {}
    for item in evidence_items or []:
        if getattr(item, "doc_type", "") == "user-attachment":
            by_name.setdefault(getattr(item, "document_title", "") or "attachment", []).append(getattr(item, "content", "") or "")
    return [{"name": n, "text": "\n\n".join(parts)} for n, parts in by_name.items()] or None


class ExtractAttachmentRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    data_b64: str = Field(..., min_length=1, max_length=(MAX_FILE_BYTES * 4) // 3 + 16)


def _conv_key(uid: str, session_id: str) -> str:
    """Key of the in-memory conversational state: scoped to the user as well as the session."""
    return f"{uid}:{session_id}"


_ALLOWED_FILTER_KEYS = {"industry", "doc_type", "document_id", "chunk_type", "primary_audience"}


def _sanitize_filters(filters: Optional[dict]) -> Optional[dict]:
    """Only known metadata filters, with scalar values, may reach the vector store."""
    if not filters:
        return None
    clean = {
        k: v for k, v in filters.items()
        if k in _ALLOWED_FILTER_KEYS and isinstance(v, (str, int, float, bool))
    }
    return clean or None


DIST_DIR = PROJECT_ROOT / "frontend" / "dist"


@app.get("/ui", response_class=HTMLResponse)
def serve_ui_redirect():
    """Legacy /ui route: redirect to root."""
    dist_index = DIST_DIR / "index.html"
    if dist_index.exists():
        return HTMLResponse(content=dist_index.read_text(encoding="utf-8"))
    return HTMLResponse(content="<p>Run <code>npm run build</code> inside <code>frontend/</code> first.</p>", status_code=503)


@app.get("/api/health")
def health_check():
    """Liveness probe. Deliberately reveals nothing about configuration (bucket names, which
    credentials are set, ...): this route is public."""
    return {"status": "ok", "service": "Repository AI", "version": "2.0.0"}


@app.get("/api/firebase-config")
def get_firebase_config():
    """
    Return the Firebase *client* configuration (public web config, not a secret).
    Reads FIREBASE_CONFIG (JSON) or the individual FIREBASE_* variables. There are deliberately
    no built-in defaults: a missing setting must fail loudly rather than silently pointing a
    deployment at somebody else's Firebase project.
    """
    # The sign-in page uses this to steer people to the right account (the server enforces it regardless).
    allowed_domains = sorted(cfg.ALLOWED_EMAIL_DOMAINS)
    raw_json = os.environ.get("FIREBASE_CONFIG")
    if raw_json:
        try:
            data = json.loads(raw_json)
            if isinstance(data, dict) and allowed_domains:
                data["allowed_domains"] = allowed_domains
            return data
        except Exception:
            print("[firebase-config] FIREBASE_CONFIG is set but is not valid JSON.")

    config = {
        "apiKey": os.environ.get("FIREBASE_API_KEY"),
        "authDomain": os.environ.get("FIREBASE_AUTH_DOMAIN"),
        "projectId": os.environ.get("FIREBASE_PROJECT_ID"),
        "storageBucket": os.environ.get("FIREBASE_STORAGE_BUCKET"),
        "messagingSenderId": os.environ.get("FIREBASE_MESSAGING_SENDER_ID"),
        "appId": os.environ.get("FIREBASE_APP_ID"),
    }
    missing = [k for k in ("apiKey", "authDomain", "projectId", "appId") if not config[k]]
    if missing:
        print(f"[firebase-config] missing settings: {missing}")
        raise HTTPException(status_code=503, detail="Authentication is not configured on this server.")
    result = {k: v for k, v in config.items() if v}
    if allowed_domains:                       # only present when a restriction is on: otherwise the response is unchanged
        result["allowed_domains"] = allowed_domains
    return result


# ── Session Management Endpoints (all require auth) ───────────────────────────

@app.get("/api/sessions")
def get_sessions(uid: str = Depends(get_current_uid)):
    """List saved conversation sessions for the authenticated user only."""
    return list_conversations(uid)


@app.get("/api/sessions/{session_id}")
def get_session_history(session_id: str, uid: str = Depends(get_current_uid)):
    """Retrieve all turns for a specific conversation session (ownership enforced)."""
    try:
        turns = get_conversation_history(session_id, uid)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    return {"session_id": session_id, "turns": turns}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str, uid: str = Depends(get_current_uid)):
    """Delete a conversation session and its history (ownership enforced)."""
    try:
        delete_conversation(session_id, uid)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    # The in-memory conversational context must go with the history, otherwise whoever later
    # opens the same session id would inherit it.
    get_conversation_store().delete_state(_conv_key(uid, session_id))
    return {"status": "ok", "deleted_session_id": session_id}


class SubmitMaterialIn(BaseModel):
    attachments: list[AttachmentIn] = Field(..., min_length=1, max_length=MAX_ATTACHMENTS)
    question: str = Field(default="", max_length=1000)

    @field_validator("attachments")
    @classmethod
    def _bounded(cls, value):
        if sum(len(a.text) for a in value) > MAX_TOTAL_CHARS:
            raise ValueError("The attachments are too large in total.")
        return value


@app.post("/api/requests/submit-material")
def submit_material(req: SubmitMaterialIn, uid: str = Depends(attach_uid)):
    """
    The person chose "send this to the team as a proposed new case". The attached text is kept for RETENTION_DAYS days (whether or not the
    use case is added) for the administrator to read, then deleted; a short brief written from it stays. Nothing is kept unless this is called.
    """
    from src.attachments.brief import file_names, write_brief
    items = [{"name": a.name, "text": a.text} for a in req.attachments]
    written = write_brief(items, req.question)
    who = _user_contact(uid)
    request_id = request_store.submit_material(
        uid, who.get("email", ""), who.get("name", ""), written["subject"], written["brief"], file_names(items),
        "\n\n".join(f"[{i['name']}]\n{i['text']}" for i in items))
    if request_id is None:
        raise HTTPException(status_code=500, detail="Your material could not be sent right now. Please try again.")
    _tell_admins("request", "Material sent for review", f"{who.get('name') or who.get('email') or 'A user'} sent material: {written['subject']}",
                 "console:requests", ref=f"material:{request_id}")
    return {"id": request_id, "kept_days": request_store.RETENTION_DAYS}


@app.get("/api/requests/mine")
def my_requests(uid: str = Depends(get_current_uid)):
    """What became of the use cases this person asked for: waiting, or handled (with the team's note). Only their own."""
    return {"requests": request_store.my_requests(uid)}


class ProfileIn(BaseModel):
    job_role: str = Field(default="", max_length=200)


@app.get("/api/profile")
def read_profile(uid: str = Depends(get_current_uid)):
    """The signed-in person's own profile details."""
    return {"job_role": profile_store.get_role(uid)}


@app.put("/api/profile")
def write_profile(req: ProfileIn, uid: str = Depends(get_current_uid)):
    return {"job_role": profile_store.set_role(uid, req.job_role)}


@app.get("/api/notices")
def library_notices(uid: str = Depends(get_current_uid)):
    """Use cases added to the library: what is new since this person last looked, and the last 15 days. `asked_by_you` marks one that matches a request of theirs."""
    return library_updates.notices_for(uid, asked_for=request_store.requests_of(uid), same_topic=request_store.title_matches_request)


@app.post("/api/notices/seen")
def library_notices_seen(uid: str = Depends(get_current_uid)):
    library_updates.mark_seen(uid)
    return {"status": "ok"}


@app.get("/api/deliverable/usage")
def deliverable_usage(uid: str = Depends(get_current_uid)):
    """How many new presentations and documents the caller has used today, and how many are left."""
    return deliverable_quota.usage(uid)


class FeedbackRequest(BaseModel):
    session_id: str = Field(..., max_length=128)
    turn_number: int = Field(..., ge=1, le=10_000)
    rating: Literal["up", "down"]
    reason: str = Field("", max_length=500)


def _request_outcome(grounded: Any, route: str = "", has_material: bool = False) -> Optional[str]:
    """
    What the user was told when the library had nothing for them, so the administrator can be told someone wants it:
      declined    "outside the use-case library, contact the administrator" (the scope check said so)
      no_match    any other out-of-scope answer: nothing in the library matched, or no direct evidence for the topic
      ideas       given ideas built from existing capabilities (still no use case for it)
      needs_goal  asked what they want to achieve (a question back to the user, not recorded: their answer is the request)
    None for an ordinary answer, and for a rework of an earlier answer ("make it shorter" is not a request for anything).
    """
    if route in ("rework", "detail", "analysis"):
        return None
    if getattr(grounded, "out_of_scope", False):
        error = getattr(grounded, "error", "") or ""
        if error == NEEDS_GOAL_ERROR:
            return "needs_goal"
        return "declined" if error == OUTSIDE_LIBRARY_ERROR else "no_match"
    if getattr(grounded, "intent", "") == "CAPABILITY_IDEAS":
        return "ideas"
    if has_material:
        # A use case was drafted from the customer's own file because the library had nothing for it: that is a gap, even though the
        # answer was not a refusal. (A plain question about the file, which is answered from the file, is not.)
        from src.generation.render_markdown import is_generated_use_case
        if is_generated_use_case(grounded):
            return "declined"
    return None


def _run_in_background(fn: Callable, *args) -> None:
    """Run `fn(*args)` off the user's path. A function of its own so tests can run it inline."""
    threading.Thread(target=fn, args=args, daemon=True).start()


def _upgrade_brief(request_id: Optional[int], attachments: List[Dict[str, str]], question: str) -> None:
    """Replace the quick brief with the utility model's. Never raises."""
    try:
        if request_id is None:
            return
        from src.attachments.brief import write_brief
        written = write_brief(attachments, question)
        if written["subject"] and written["brief"]:
            request_store.update_brief(request_id, written["subject"], written["brief"])
    except Exception as exc:
        print(f"[server] brief not upgraded: {exc}")


def _record_material_request(uid: str, attachments: List[Dict[str, str]], question: str, outcome: str) -> None:
    """
    Tell the administrator about material the library has nothing close to. The request is saved at once with a plain fallback (file names and
    the start of the text); the utility model's brief replaces it a moment later in the background. Never raises.
    """
    try:
        from src.attachments.brief import fallback_brief, file_names
        quick = fallback_brief(attachments)
        who = _user_contact(uid)
        request_id = request_store.record_request(uid, who.get("email", ""), who.get("name", ""), quick["subject"], outcome,
                                                  material_brief=quick["brief"], material_names=file_names(attachments))
        _request_recorded(request_id)
        _run_in_background(_upgrade_brief, request_id, attachments, question)
    except Exception as exc:
        print(f"[server] material request not recorded: {exc}")


def _learn_from_expectation(uid: str, session_id: str, turn_index: int, question: str, answer: str, expectation: str) -> None:
    """
    Check what the user said they expected against the library (in the background, after their rating is saved).
    Supported: kept as guidance for similar questions. Not supported: reported to the administrator as a gap.
    Never raises.
    """
    try:
        from src.generation.expectation_check import check
        result = check(question, answer, expectation)
        if not review_store.save_expectation_check(uid, session_id, turn_index, expectation, result["verdict"], result["basis"]):
            return
        if result["verdict"] == "unsupported" and request_store.looks_like_use_case_request(expectation):
            who = _user_contact(uid)
            _request_recorded(request_store.record_request(uid, who.get("email", ""), who.get("name", ""), expectation, "feedback"))
    except Exception as exc:
        print(f"[server] feedback not checked: {exc}")


@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest, background: BackgroundTasks, uid: str = Depends(get_current_uid)):
    """Thumbs up/down on one of the caller's own answers (the quality signal for later review)."""
    from src.storage.chat_store import get_turn_at
    from src.storage.feedback_store import record_feedback
    try:
        turn = get_turn_at(req.session_id, uid, req.turn_number)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    if turn is None:
        raise HTTPException(status_code=404, detail="That answer was not found.")
    record_feedback(uid, req.session_id, turn[0], req.rating, req.reason, turn[1])
    if req.rating == "down":
        monitor.record_dislike(_user_contact(uid).get("email", ""), req.session_id, turn[1])

    # Keep a copy of the answer that was rated, so the administrator can see exactly what the user saw and say
    # whether it was right. (Best effort: the user's rating is already saved whatever happens here.)
    try:
        from src.storage.chat_store import get_turn_snapshot
        snap = get_turn_snapshot(req.session_id, uid, req.turn_number)
        if snap is not None:
            review_store.record_rating(
                uid, _user_contact(uid).get("email", ""), req.session_id, turn[0], snap["query"], snap["answer"],
                snap["badge"], snap["sources"], req.rating, req.reason,
                evidence_refs=snap.get("evidence_refs"), app_revision=os.environ.get("K_REVISION", ""),
            )
            if req.rating == "down" and req.reason.strip() and cfg.FEEDBACK_LEARNING:
                background.add_task(_learn_from_expectation, uid, req.session_id, turn[0], snap["query"],
                                    snap["answer"], req.reason.strip()[:500])
    except Exception as exc:
        print(f"[server] rated answer not kept for review: {exc}")
    return {"status": "ok"}


class RenameSessionRequest(BaseModel):
    title: str


@app.patch("/api/sessions/{session_id}")
@app.put("/api/sessions/{session_id}")
@app.post("/api/sessions/{session_id}/rename")
def rename_session(
    session_id: str,
    req: RenameSessionRequest,
    uid: str = Depends(get_current_uid),
):
    """Rename a conversation session (ownership enforced)."""
    clean_title = req.title.strip()
    if not clean_title:
        raise HTTPException(status_code=400, detail="Title cannot be empty.")
    try:
        update_conversation_title(session_id, uid, clean_title)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    return {"status": "ok", "session_id": session_id, "title": clean_title}


# ── Main Generation Endpoint ──────────────────────────────────────────────────

def _open_turn_session(req: GenerateRequest, uid: str) -> str:
    """Validate the request and resolve (creating if needed) the owned session id."""
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    session_id = req.session_id or f"s_{int(time.time() * 1000)}"
    try:
        create_or_get_conversation(session_id, uid)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    return session_id


@app.post("/api/generate")
def generate_pitch(req: GenerateRequest, uid: str = Depends(chat_uid)):
    """
    Main RAG pipeline entry point (blocking JSON response):
    1. Resolve session_id (generate new if missing)
    2. Run deterministic Phase 7 conversational turn (understanding + retrieval + grounding)
    3. Construct structured evidence drawer and UI payload
    4. Save turn to database (scoped to authenticated uid)
    5. Return grounded response

    The UI uses POST /api/generate/stream, which runs the same turn and returns the same
    payload as its final ``result`` event. This route is kept for API compatibility.
    """
    session_id = _open_turn_session(req, uid)

    # Execute deterministic Phase 7 conversational turn
    try:
        conv_resp = process_conversation_turn(
            user_query=req.query.strip(),
            conversation_id=_conv_key(uid, session_id),
            filters=_sanitize_filters(req.filters),
            top_k=cfg.DEFAULT_TOP_K,
            top_n=cfg.DEFAULT_TOP_N,
            sender=_user_contact(uid),
            attachments=_attachment_dicts(req),
            quota=UserQuota(uid, session_id),
        )
    except DeliverableQuotaExceeded as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=exc.message)
    return _assemble_turn_response(req, uid, session_id, conv_resp)


@app.post("/api/attachments/extract")
def extract_attachment_endpoint(req: ExtractAttachmentRequest, uid: str = Depends(attach_uid)):
    """
    Read one file the user attached in the chat box into text (documents, slides, PDFs, images, emails).
    Nothing is stored: the text goes back to the browser and is sent along with the next message.
    """
    try:
        data = base64.b64decode(req.data_b64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="The file data is not valid.")
    try:
        att = extract_attachment(req.name, data)
    except AttachmentError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"name": att.name, "kind": att.kind, "text": att.text, "chars": len(att.text), "truncated": att.truncated}


# ── Who am I, bug reports, and the administrator's view of them ────────────────────

@app.get("/api/me")
def whoami(uid: str = Depends(get_current_uid)):
    """The signed-in user and their role. The browser only displays this; every admin route re-checks it."""
    return {"uid": uid, "email": _user_contact(uid).get("email", ""), "is_admin": _is_admin(uid)}


class BugImageIn(BaseModel):
    name: str = Field(default="screenshot.png", max_length=200)
    data_b64: str = Field(..., min_length=1, max_length=(bug_store.MAX_IMAGE_BYTES * 4) // 3 + 16)


class BugReportIn(BaseModel):
    description: str = Field(..., max_length=bug_store.MAX_DESCRIPTION_CHARS)
    context: Optional[dict] = None
    images: Optional[list[BugImageIn]] = Field(default=None, max_length=bug_store.MAX_IMAGES)


@app.post("/api/bugs")
def report_bug(req: BugReportIn, uid: str = Depends(bug_uid)):
    """Any signed-in user can report a bug with up to three screenshots. The reporter is taken from the
    verified sign-in, never from the request body."""
    decoded_images = []
    for img in req.images or []:
        try:
            decoded_images.append((img.name, base64.b64decode(img.data_b64, validate=True)))
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=400, detail=f"{img.name or 'An image'} could not be read.")
    try:
        bug_id = bug_store.create_report(
            uid, _user_contact(uid).get("email", ""), req.description, req.context, decoded_images,
        )
    except bug_store.BugReportError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _tell_admins("bug", f"New bug report #{bug_id}", req.description.strip()[:300], "console:bugs", ref=f"bug:{bug_id}")
    return {"id": bug_id, "status": "open"}


@app.get("/api/admin/bugs")
def admin_list_bugs(status_filter: str = Query("open", alias="status"), admin: str = Depends(admin_uid)):
    """The administrator's list of bug reports (status=open | resolved | all) with open/resolved counts."""
    if status_filter not in ("open", "resolved", "all"):
        raise HTTPException(status_code=400, detail="status must be open, resolved or all.")
    return bug_store.list_reports(status_filter)


@app.get("/api/admin/bugs/{bug_id}/images/{image_id}")
def admin_bug_image(bug_id: int, image_id: int, admin: str = Depends(admin_uid)):
    found = bug_store.get_image(bug_id, image_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Image not found.")
    content_type, _filename, data = found
    return Response(
        content=data, media_type=content_type,
        headers={"X-Content-Type-Options": "nosniff", "Content-Disposition": "inline", "Cache-Control": "private, max-age=300"},
    )


@app.get("/api/admin/summary")
def admin_summary(admin: str = Depends(admin_uid)):
    """How many things are waiting for the administrator: the numbers behind the badges."""
    summary = {
        "open_bugs": bug_store.list_reports("open", 1)["counts"]["open"],
        "open_requests": request_store.open_count(),
        "open_reviews": review_store.pending_count(),
    }
    if monitor.enabled():
        try:
            summary["open_health"] = sum(1 for i in health_store.list_issues() if i["status"] == "open" and i["severity"] in health_store.SERIOUS)
        except Exception as exc:
            print(f"[server] health count not read ({type(exc).__name__}: {exc})")
    return summary


@app.get("/api/admin/reviews")
def admin_list_reviews(
    status_filter: str = Query("pending", alias="status"), rating: str = "any", admin: str = Depends(admin_uid),
):
    """Answers users rated, for the administrator to confirm or correct (status = pending | correct | wrong | all)."""
    if status_filter not in ("pending", "correct", "wrong", "all"):
        raise HTTPException(status_code=400, detail="status must be pending, correct, wrong or all.")
    if rating not in ("any", "up", "down"):
        raise HTTPException(status_code=400, detail="rating must be any, up or down.")
    return review_store.list_reviews(status_filter, rating)


class ReviewVerdictIn(BaseModel):
    verdict: Literal["correct", "wrong", "pending"]
    note: str = Field(default="", max_length=review_store.MAX_NOTE_CHARS)


@app.post("/api/admin/reviews/{review_id}/verdict")
def admin_set_review_verdict(review_id: int, req: ReviewVerdictIn, admin: str = Depends(admin_uid)):
    if not review_store.set_verdict(review_id, req.verdict, req.note, _user_contact(admin).get("email", "")):
        raise HTTPException(status_code=404, detail="Review not found.")
    return {"id": review_id, "verdict": req.verdict}


class ReviewTriageIn(BaseModel):
    category: str
    assignee: str = Field(default="", max_length=200)
    resolution: str = Field(default="", max_length=review_store.MAX_NOTE_CHARS)


def _workflow_call(call):
    """Run a review-workflow change: a refusal of the rules is a 400 with a message that is safe to show."""
    try:
        return call()
    except review_store.ReviewError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/admin/reviews/{review_id}/triage")
def admin_triage_review(review_id: int, req: ReviewTriageIn, admin: str = Depends(admin_uid)):
    """Say what kind of fault a reviewed answer showed, who owns it and what was done."""
    if not _workflow_call(lambda: review_store.triage(review_id, req.category, req.assignee, req.resolution)):
        raise HTTPException(status_code=404, detail="Review not found.")
    return {"id": review_id, "workflow": "triaged", "category": req.category}


@app.get("/api/admin/reviews/{review_id}/test-candidate")
def admin_review_test_candidate(review_id: int, admin: str = Depends(admin_uid)):
    """A DRAFT evaluation case for a reviewed answer. A person writes its expectations; it never changes the knowledge base."""
    case = _workflow_call(lambda: review_store.candidate_case(review_id))
    if case is None:
        raise HTTPException(status_code=404, detail="Review not found.")
    return case


class ReviewTestAddedIn(BaseModel):
    case_id: str = Field(max_length=80)


@app.post("/api/admin/reviews/{review_id}/test-added")
def admin_review_test_added(review_id: int, req: ReviewTestAddedIn, admin: str = Depends(admin_uid)):
    if not _workflow_call(lambda: review_store.mark_test_added(review_id, req.case_id)):
        raise HTTPException(status_code=404, detail="Review not found.")
    return {"id": review_id, "workflow": "test_added", "case_id": req.case_id}


class ReviewCloseIn(BaseModel):
    report: str = Field(max_length=200)


@app.post("/api/admin/reviews/{review_id}/close")
def admin_close_review(review_id: int, req: ReviewCloseIn, admin: str = Depends(admin_uid)):
    """Close a review once its evaluation case was shown passing (the report is named)."""
    who = _user_contact(admin).get("email", "") or admin
    if not _workflow_call(lambda: review_store.close_review(review_id, who, req.report)):
        raise HTTPException(status_code=404, detail="Review not found.")
    return {"id": review_id, "workflow": "closed"}


@app.get("/api/admin/requests")
def admin_list_requests(status_filter: str = Query("open", alias="status"), admin: str = Depends(admin_uid)):
    """Use cases people asked for that the library does not have (status = open | handled | all)."""
    if status_filter not in ("open", "handled", "all"):
        raise HTTPException(status_code=400, detail="status must be open, handled or all.")
    return request_store.list_requests(status_filter)


class RequestStatusIn(BaseModel):
    status: Literal["open", "handled"]
    note: str = Field(default="", max_length=request_store.MAX_NOTE_CHARS)


@app.post("/api/admin/requests/{request_id}/status")
def admin_set_request_status(request_id: int, req: RequestStatusIn, admin: str = Depends(admin_uid)):
    if not request_store.set_status(request_id, req.status, req.note, _user_contact(admin).get("email", "")):
        raise HTTPException(status_code=404, detail="Request not found.")
    if req.status == "handled":
        row = request_store.get_request(request_id)
        if row and row["user_email"]:
            _tell(row["user_email"], "resolved", "Your request was added to the library", f"{row['request']}\n{req.note}".strip(),
                  "profile:requests", ref=f"handled:{request_id}")
    return {"id": request_id, "status": req.status}


# ── Knowledge ingestion (administrator only) ─────────────────────────────────────────────────────────────────────────────────────
# Attach a Markdown source (it lands in the bucket under sources/<industry>/), run the real ingestion in the background, be told when it
# finished, then make the result live (or roll back). The server only orchestrates: the work is src/ingestion/* and scripts/ingest_all.py.

_INGESTION_JOBS: Dict[str, Any] = {}


def _ingestion_state():
    """The bucket-backed ingestion state. A function so tests can replace the bucket."""
    from src.ingestion.web_state import StateStore
    return StateStore()


def _ingestion_jobs():
    from src.ingestion.web_jobs import JobManager
    if "manager" not in _INGESTION_JOBS:
        _INGESTION_JOBS["manager"] = JobManager(state_factory=_ingestion_state)
    manager = _INGESTION_JOBS["manager"]
    manager.publisher = _publish_run                 # "publish automatically": the same steps as the Publish button
    return manager


@app.get("/api/admin/ingestion")
def admin_ingestion_status(admin: str = Depends(admin_uid)):
    """Everything the ingestion panel shows: the industries to pick from, the run in progress, recent runs, the result waiting to be
    made live, and which index is live."""
    from src.ingestion import live_index, web_sources
    state = _ingestion_state()
    try:
        industries = web_sources.list_industries(state.storage)
        labels = web_sources.baseline_labels(state.storage)
    except Exception as exc:
        print(f"[server] industries not listed ({type(exc).__name__}: {exc})")
        industries, labels = [], {}
    live = live_index.live_status()
    documents = None
    try:                                              # the Markdown files in the bucket: what the next ingestion reads
        documents = int(state.storage.count_objects(f"{web_sources.SOURCES_PREFIX}/", ".md"))
        if live.get("source") == "candidate":         # when the live index was published, and by whom
            pointer = state.read_pointer() or {}
            live = {**live, "promoted_at": pointer.get("promoted_at", ""), "promoted_by": pointer.get("promoted_by", "")}
    except Exception as exc:
        print(f"[server] bucket details not read ({type(exc).__name__}: {exc})")
    return {
        "industries": [{"folder": f, "label": web_sources.industry_label(f, labels)} for f in industries],
        "doc_types": list(web_sources.DOC_TYPES),
        "documents": documents,
        "running": ingestion_store.running_run(),
        "runs": ingestion_store.list_runs(10),
        "candidate": ingestion_store.ready_candidate(),
        "live": live,
        "unseen": ingestion_store.unseen_count(),
    }


@app.get("/api/admin/ingestion/summary")
def admin_ingestion_summary(admin: str = Depends(admin_uid)):
    """The small thing the app polls for the badge and the toast: is a run going, how many finished runs are unseen, is a result waiting."""
    candidate = ingestion_store.ready_candidate()
    running = ingestion_store.running_run()
    latest = (ingestion_store.list_runs(1) or [None])[0]
    return {"running": bool(running), "unseen": ingestion_store.unseen_count(), "candidate_ready": bool(candidate),
            "latest": {k: latest[k] for k in ("id", "mode", "status", "result", "finished_at", "summary")} if latest else None}


class SourceUploadIn(BaseModel):
    filename: str = Field(min_length=1, max_length=200)
    industry: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=1_100_000)
    replace: bool = False
    header: Optional[Dict[str, Any]] = None        # what the administrator confirmed for a file with a missing or incomplete header
    original_pdf_b64: Optional[str] = Field(default=None, max_length=14_000_000)   # the PDF this Markdown was converted from, kept for reference
    original_pdf_name: Optional[str] = Field(default=None, max_length=200)


@app.post("/api/admin/ingestion/upload")
def admin_ingestion_upload(req: SourceUploadIn, admin: str = Depends(admin_uid)):
    """
    Store an attached Markdown file in the bucket (sources/<industry>/<name>). A file with no header, or an incomplete one, gets
    `needs_header: true` with the missing fields and suggested values: confirm them (send `header`) and the header is added for you.
    """
    from src.ingestion import web_sources
    try:
        result = web_sources.upload(_ingestion_state().storage, req.filename, req.text.encode("utf-8"), req.industry,
                                    replace=req.replace, header=req.header)
    except web_sources.SourceError as exc:
        if exc.needs_header:
            return {"stored": False, "needs_header": True, "message": exc.errors[0], "missing": exc.missing, "suggested": exc.suggested}
        raise HTTPException(status_code=400, detail=" ".join(exc.errors))
    print(f"[ingestion] {_user_contact(admin).get('email', '') or admin} stored {result['object_name']} ({result['bytes']} bytes)")
    if req.original_pdf_b64 and req.original_pdf_name:
        # The PDF this document was converted from is kept beside it for reference, OUTSIDE sources/ (so the pipeline never scans it).
        try:
            pdf = base64.b64decode(req.original_pdf_b64, validate=True)
            pdf_name = web_sources.sanitize_filename(req.original_pdf_name)
            is_word = pdf_name.lower().endswith(".docx") and pdf[:2] == b"PK"
            if (pdf[:5] == b"%PDF-" or is_word) and len(pdf) <= 10_000_000 and pdf_name and web_sources.FILENAME_RE.match(pdf_name) and ".." not in pdf_name:
                key = f"originals/{result['folder']}/{pdf_name}"
                _ingestion_state().storage.write(
                    key, pdf, "application/vnd.openxmlformats-officedocument.wordprocessingml.document" if is_word else "application/pdf")
                result["original_stored"] = key
        except Exception as exc:                                  # the document is already stored: a missing reference copy must not fail it
            print(f"[ingestion] original PDF not kept ({type(exc).__name__}: {exc})")
    return result


class PdfConvertIn(BaseModel):
    filename: str = Field(min_length=1, max_length=200)
    industry: str = Field(min_length=1, max_length=80)
    pdf_b64: str = Field(min_length=1, max_length=14_000_000)        # up to 10 MB of PDF, base64 encoded


@app.post("/api/admin/ingestion/pdf/convert")
def admin_ingestion_pdf_convert(req: PdfConvertIn, admin: str = Depends(admin_uid)):
    """
    Turn an attached PDF into a DRAFT Markdown document for the administrator to review. Nothing is stored. The draft comes with a
    fidelity check against the PDF's own text (numbers, invented or dropped wording) and a suggested header; the administrator edits it,
    confirms they compared it with the original, and stores it through the normal upload route.
    """
    from src.ingestion import docx_to_markdown as d2m
    from src.ingestion import pdf_to_markdown as p2m
    from src.ingestion import web_sources

    def _refuse(why: str) -> HTTPException:
        print(f"[ingestion] conversion of {req.filename[:120]!r} refused: {why}")
        return HTTPException(status_code=400, detail=why)

    name = web_sources.sanitize_filename(req.filename)
    extension = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if extension in ("doc", "ppt"):
        raise _refuse(f"Old-format .{extension} files cannot be read. Open it, use Save As, choose .{extension}x, and attach that.")
    if not name or not web_sources.FILENAME_RE.match(name) or ".." in name or extension not in ("pdf", "docx", "pptx", "txt"):
        raise _refuse("The file name must be a plain name ending in .pdf, .docx, .pptx or .txt.")
    try:
        data = base64.b64decode(req.pdf_b64, validate=True)
    except (binascii.Error, ValueError):
        raise _refuse("The file could not be read (bad encoding).")
    try:
        folder, label = web_sources.folder_and_label(_ingestion_state().storage, req.industry)
    except Exception as exc:
        print(f"[server] industry lookup failed ({type(exc).__name__}: {exc})")
        folder, label = web_sources.resolve_folder(req.industry, []), ""
    try:
        converter = {"pdf": p2m.convert, "docx": d2m.convert, "pptx": d2m.convert_pptx, "txt": d2m.convert_txt}[extension]
        draft = converter(data, name, industry_label=label)
    except p2m.PdfError as exc:                                   # DocError is one of these
        raise _refuse(str(exc))
    print(f"[ingestion] {_user_contact(admin).get('email', '') or admin} converted {name}: fidelity {draft['fidelity']['status']}")
    return {**draft, "markdown_filename": name.rsplit(".", 1)[0] + ".md", "industry": folder}


class IngestionRunIn(BaseModel):
    mode: Literal["check", "apply"] = "apply"
    publish: bool = False                            # publish the result as soon as an ingestion succeeds


@app.post("/api/admin/ingestion/run", status_code=202)
def admin_ingestion_run(req: IngestionRunIn, admin: str = Depends(admin_uid)):
    """Start the real ingestion in the background (apply: the database and a candidate index; check: only what would change)."""
    from src.ingestion.web_jobs import Busy
    try:
        return _ingestion_jobs().start(req.mode, _user_contact(admin).get("email", "") or admin, publish=req.publish)
    except Busy as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.get("/api/admin/ingestion/runs/{run_pk}")
def admin_ingestion_run_detail(run_pk: int, admin: str = Depends(admin_uid)):
    run = ingestion_store.get_run(run_pk)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run


@app.post("/api/admin/ingestion/runs/{run_pk}/seen")
def admin_ingestion_run_seen(run_pk: int, admin: str = Depends(admin_uid)):
    if not ingestion_store.mark_seen(run_pk):
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"id": run_pk, "seen": True}


def _new_use_cases_of(run: Dict[str, Any], storage: Any) -> List[Dict[str, str]]:
    """The use cases a finished run added ({"title", "industry"}): its new files, named from the last ingested inventory in the bucket. [] on any problem."""
    try:
        summary = run.get("summary") or {}         # the run's own record; its "report" is the readable text, not data
        if summary.get("first_run"):
            return []          # the first run from a new service lists EVERY existing file as new: that is not news for the users
        new_keys = list(summary.get("new_files") or [])
        if not new_keys:
            return []
        raw = storage.read("ingestion/baseline/source_inventory.json")
        records = json.loads(raw.decode("utf-8")) if raw else []
        by_key: Dict[str, Dict[str, Any]] = {}
        for r in records:
            for k in (r.get("document_id"), r.get("object_name")):
                if k:
                    by_key[str(k)] = r
        out = []
        for key in new_keys:
            r = by_key.get(str(key)) or {}
            parts = str(r.get("object_name") or key).split("/")
            title = r.get("title") or re.sub(r"[-_]+", " ", parts[-1].rsplit(".", 1)[0]).strip().title()
            industry = r.get("industry") or (re.sub(r"[-_]+", " ", parts[1]).title() if len(parts) > 2 else "")
            out.append({"title": str(title), "industry": str(industry)})
        return out
    except Exception as exc:
        print(f"[server] new use cases not listed ({type(exc).__name__}: {exc})")
        return []


def _announce_new_use_cases(run: Dict[str, Any]) -> None:
    """When an index goes live, tell the users which use cases are new (name and industry). Never breaks the promotion."""
    try:
        items = _new_use_cases_of(run, _ingestion_state().storage)
        if items:
            added = library_updates.record_added(items, run.get("run_id", ""))
            print(f"[server] {added} new use case(s) announced to users")
    except Exception as exc:
        print(f"[server] new use cases not announced: {exc}")


class IngestionPromoteIn(BaseModel):
    run_pk: int


@app.post("/api/admin/ingestion/promote")
def admin_ingestion_promote(req: IngestionPromoteIn, admin: str = Depends(admin_uid)):
    """Make a finished run's index the one the service searches (kept across restarts). Only an explicit action does this."""
    from src.ingestion import live_index
    run = ingestion_store.get_run(req.run_pk)
    if run is None or not run.get("candidate_ready"):
        raise HTTPException(status_code=404, detail="That run has no index waiting to be made live.")
    who = _user_contact(admin).get("email", "") or admin
    try:
        entry = _publish_run(req.run_pk, who)
    except live_index.PromotionError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"live": entry}


def _publish_run(run_pk: int, who: str) -> Dict[str, Any]:
    """Make a finished run's index live, record it and announce what is new. Raises PromotionError when it is not safe."""
    from src.ingestion import live_index
    run = ingestion_store.get_run(run_pk)
    retired = int(((run.get("summary") or {}).get("candidate") or {}).get("retired") or 0)
    entry = live_index.promote(run["run_id"], _ingestion_state(), who, retired=retired)
    ingestion_store.mark_promoted(run_pk, who)
    _announce_new_use_cases(run)
    return entry


@app.post("/api/admin/ingestion/rollback")
def admin_ingestion_rollback(admin: str = Depends(admin_uid)):
    """Undo the last "make live": back to the previous ingested index, or to the one baked into the image."""
    from src.ingestion import live_index
    who = _user_contact(admin).get("email", "") or admin
    try:
        result = live_index.rollback(_ingestion_state(), who)
    except live_index.PromotionError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    for run in ingestion_store.list_runs(100):
        if run["run_id"] == result["undone"]:
            ingestion_store.clear_promotion(run["id"])
    library_updates.remove_run(result["undone"])         # those use cases are no longer live: their notices go too
    return result


class BugStatusIn(BaseModel):
    status: Literal["open", "resolved"]
    note: str = Field(default="", max_length=bug_store.MAX_NOTE_CHARS)


@app.post("/api/admin/bugs/{bug_id}/status")
def admin_set_bug_status(bug_id: int, req: BugStatusIn, admin: str = Depends(admin_uid)):
    if not bug_store.set_status(bug_id, req.status, req.note, _user_contact(admin).get("email", "")):
        raise HTTPException(status_code=404, detail="Bug report not found.")
    if req.status == "resolved":
        try:
            _tell(bug_store.get_reporter(bug_id), "resolved", f"Your bug report #{bug_id} is fixed", req.note.strip() or "Thank you for reporting it.",
                  ref=f"bug-fixed:{bug_id}")
        except Exception as exc:
            print(f"[server] reporter not told ({type(exc).__name__}: {exc})")
    return {"id": bug_id, "status": req.status}


_CASE_STUDY_DOC_TYPES = {"use-cases", "use_cases", "use-case", "use_case", "case-study", "case_study", "case-studies"}


def _case_library_badge(cited_items) -> str:
    """
    "Grounded Case Library" is only honest when at least one CITED source is a use-case / case-study
    document. Otherwise the answer is a capability overview and must not claim to be a case library.
    """
    if any((getattr(i, "doc_type", "") or "").lower() in _CASE_STUDY_DOC_TYPES for i in cited_items):
        return "Grounded Case Library"
    return "Capability overview"


from src.generation.render_markdown import render_sections_markdown as _render_sections_markdown  # noqa: E402


def _history_types(uid: str, session_id: str) -> List[str]:
    """Deliverable types already produced earlier in this conversation (for progressive suggestions)."""
    try:
        from src.conversation.conversation_store import get_conversation_store
        state = get_conversation_store().get_state(_conv_key(uid, session_id))
        return list(getattr(state, "generated_types", []) or [])
    except Exception:
        return []


def _build_deliverable_files(
    d_type: str,
    content: Dict[str, Any],
    title: str,
    uid: str,
    say: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Any]:
    """
    Build the template-driven file for a deliverable (a .pptx for a presentation, a .docx for a
    document or one-pager), record who owns it so its download link can be issued, and copy it to
    the user's Google Drive when connected. Used for a normal answer and for a revision alike.

    Returns {pptx_filename, pptx_url, docx_filename, docx_url, drive}; a failure is logged and leaves
    the file fields empty (the on-screen content is still valid).
    """
    out: Dict[str, Any] = {
        "pptx_filename": None, "pptx_url": None, "docx_filename": None, "docx_url": None,
        "drive": {"connected": False},
    }
    d_type = (d_type or "").upper()
    content = content or {}

    def _say(stage: str, label: str) -> None:       # live status line for the user (stream only)
        if say is not None:
            try:
                say(stage, label)
            except Exception:
                pass

    def _to_drive(path: Path, filename: str, kind: str) -> None:
        try:
            _say("saving", "Saving a copy to Google Drive")
            from src.storage.drive_service import upload_deliverable_to_drive
            res = upload_deliverable_to_drive(
                application_user_id=uid, deliverable_type=d_type, file_path=str(path), file_name=filename,
            )
            if res:
                out["drive"] = res
        except Exception as exc:
            print(f"[server] Drive auto-upload warning for {kind}: {exc}")
            out["drive"] = {"connected": True, "error": str(exc)}

    if d_type == "PRESENTATION":
        try:
            _say("building", "Building your PowerPoint file")
            from src.output.pptx_builder import build_pptx_from_slides, build_pptx
            slides = content.get("slides")
            if slides and isinstance(slides, list):
                path, _uri = build_pptx_from_slides(slides, contact=_user_contact(uid))
            else:
                path, _uri = build_pptx(content, target_count=5, contact=_user_contact(uid))
            out["pptx_filename"] = path.name
            out["pptx_url"] = f"/api/links/download/{quote(path.name)}"   # issues a short-lived signed link
            record_artifact(uid, path.name)
            _to_drive(path, path.name, "PPTX")
        except Exception as exc:
            print(f"[server] Error generating PPTX deliverable: {exc}")

    elif d_type in ("DOCUMENT", "ONE_PAGER", "ONE_SLIDE"):
        # A one-pager is a concise document: it uses the same document template and builder.
        try:
            _say("building", "Building your document")
            from src.output.docx_builder import build_docx
            if content.get("_format") == "one_pager":
                from src.output.docx_builder import build_one_pager_docx
                path = build_one_pager_docx(content, title=title, contact=_user_contact(uid))
            else:
                path = build_docx(content, title=title, template_type="document", contact=_user_contact(uid))
            out["docx_filename"] = path.name
            out["docx_url"] = f"/api/links/download/{quote(path.name)}"
            record_artifact(uid, path.name)
            _to_drive(path, path.name, "DOCX")
        except Exception as exc:
            print(f"[server] Error generating DOCX deliverable ({d_type}): {exc}")

    return out


def _assemble_turn_response(
    req: GenerateRequest,
    uid: str,
    session_id: str,
    conv_resp,
    should_persist: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[str, str], None]] = None,
) -> dict:
    """
    Turn a ConversationResponse into the /api/generate payload, build artifacts, and persist the
    turn. Shared by the blocking and streaming routes so both return an identical contract.

    ``should_persist`` is consulted right before the DB write: a cancelled/disconnected stream
    must not leave a half-finished turn in the user's history.
    """
    _persist_ok = should_persist or (lambda: True)

    if conv_resp.error and not conv_resp.grounded_response:
        print(f"[server] generation error for session {session_id}: {conv_resp.error}")
        monitor.record_question(_user_contact(uid).get("email", ""), session_id, req.query, "error",
                                getattr(conv_resp, "total_latency_ms", 0.0), detail=str(conv_resp.error))
        from src.utils import resilience
        raise HTTPException(status_code=500, detail=resilience.user_message(str(conv_resp.error)))

    # ── Handle Clarification Needed ───────────────────────────────────────────
    if conv_resp.clarification_needed:
        monitor.record_question(_user_contact(uid).get("email", ""), session_id, req.query, "unclear", getattr(conv_resp, "total_latency_ms", 0.0))
        msg = conv_resp.clarification_message or "Could you please clarify your request?"
        turn_data = {
            "session_id": session_id,
            "user_query": req.query,
            "output_type": "chat",
            "response": {"chat_response": msg, "user_facing": {"formatted_markdown": msg, "status_badge": "Clarification needed"}},
            "user_facing": {"formatted_markdown": msg, "status_badge": "Clarification needed"},
            "provenance": {"evidence_drawer": [], "chunk_ids_used": [], "evidence_summary": {}},
            "status_badge": "Clarification needed",
            "evidence_drawer": [],
            "sources": [],
            "related_files": [],
            "include_email": False,
            "include_deck": False,
            "company_context": None,
            "source_quality_note": "conversational",
            "pptx_url": None,
            "eml_url": None,
            "pptx_filename": None,
            "eml_filename": None,
            "error": None,
            "evidence_cleared": True,
            "retrieval_verdict": "MATCH",
            "topic_cluster_count": 0,
            "suggestions": build_suggestions("dead_end"),
        }
        turn_data["response"]["suggestions"] = turn_data["suggestions"]
        try:
            if _persist_ok():
                save_message_turn(
                    session_id=session_id,
                    user_id=uid,
                    user_query=req.query,
                    output_type="chat",
                    response=turn_data["response"],
                    sources=[],
                    related_files=[],
                    include_email=False,
                    include_deck=False,
                    source_quality_note="conversational",
                    company_context=None,
                )
        except Exception as e:
            print(f"[server] Warning saving turn: {e}")
        return turn_data

    # ── Process Grounded Response ─────────────────────────────────────────────
    grounded = conv_resp.grounded_response
    ev_pkg = getattr(conv_resp, "evidence_package", None)

    evidence_items = ev_pkg.items if ev_pkg else []

    # Build strict evidence drawer from authoritative hydrated Phase 5 items
    # ── SOURCE vs EVIDENCE semantic split ────────────────────────────────────────
    # sources_drawer = ALL retrieved items (what the system looked at)
    # evidence_drawer = items whose chunk_id was actually cited in the response
    # related_files   = unique documents from sources_drawer

    cited_chunk_ids: set = set(grounded.chunk_ids_used or [])

    sources_drawer = []
    evidence_drawer = []
    seen_docs: set = set()
    related_files = []

    for item in evidence_items:
        did = item.document_id
        title = item.document_title or did
        section_name = item.section_heading_original or item.section or "Overview"

        item_dict = {
            "doc_id": did,
            "document_id": did,
            "filename": item.source_relative_path or title,
            "title": title,
            "document_title": title,
            "industry": item.industry,
            "doc_type": item.doc_type,
            "section": section_name,
            "score": item.retrieval_score,
            "capability": section_name,
            "relevance_explanation": f"Section: {section_name} | Score: {item.retrieval_score:.2f}",
            # (chunk text is deliberately not included: the UI does not show it, and it made every
            #  response and every stored turn several times larger)
            "chunk_id": item.chunk_id,
            "is_hydrated": item.is_hydrated,
            "source_uri": item.source_uri,
            "source_relative_path": item.source_relative_path,
            "is_cited": item.chunk_id in cited_chunk_ids,
        }
        sources_drawer.append(item_dict)

        # evidence_drawer: ONLY items actually cited by a FACT/DERIVED claim. When the model cited
        # nothing, the drawer stays empty (evidence_cleared=True) instead of presenting everything
        # that was retrieved as if it supported the answer; retrieved documents remain visible
        # through sources_drawer / related_files.
        if item.chunk_id in cited_chunk_ids:
            evidence_drawer.append(item_dict)

        if did not in seen_docs:
            seen_docs.add(did)
            related_files.append({
                "doc_id": did,
                "title": title,
                "filename": item.source_relative_path or title,
                "industry": item.industry,
                "doc_type": item.doc_type,
                "source_path": item.source_relative_path,
                "score": item.retrieval_score,
            })

    sources = [f["title"] for f in related_files]

    # Map output type and markdown formatting
    # ── Intent → (output_type, status_badge) — add new intents here, no elif chains ──
    _INTENT_DISPLAY_MAP = {
        # (No entry for CROSS_DOMAIN_SYNTHESIS: it is an internal routing signal. An answer of that kind is counted as composed, so it is
        # shown as "Generated use case" / ideas, or refused; it never carries a badge of its own.)
        "CAPABILITY_IDEAS":       ("synthesis", "Ideas from existing capabilities"),
        "USE_CASE_DISCOVERY":     ("pitch",     "Grounded Case Library"),
        "COMPARISON":             ("chat",      "Comparative Analysis"),
        "RECOMMENDATION":         ("pitch",     "Evidence-backed"),
        "FACTUAL_LOOKUP":         ("pitch",     "Evidence-backed"),
        "CAPABILITY_COMBINATION": ("pitch",     "Evidence-backed"),
        "CHAT":                   ("chat",      ""),   # conversational — no badge
    }

    if grounded.out_of_scope:
        output_type = "out_of_domain"
        status_badge = "Out of Scope"
        retrieval_verdict = "NO_MATCH"
        markdown_body = (
            grounded.sections[0].claims[0].text
            if grounded.sections and grounded.sections[0].claims
            else "No relevant documents found in knowledge base."
        )
        # A plain "no evidence" is a dead end. Say what the assistant CAN do (the LIMITATION notice
        # already carries its own guidance).
        if not (grounded.error or "").startswith("LIMITATION"):
            markdown_body = dead_end_message(markdown_body)
    elif grounded.intent == "CHAT":
        output_type, status_badge = "chat", ""
        retrieval_verdict = "MATCH"
        # CHAT: render the raw friendly text — no section headers or bullet prefix
        markdown_body = (
            grounded.sections[0].claims[0].text
            if grounded.sections and grounded.sections[0].claims
            else ""
        )
    else:
        retrieval_verdict = "MATCH"
        output_type, status_badge = _INTENT_DISPLAY_MAP.get(
            grounded.intent, ("pitch", "Evidence-backed")
        )
        if grounded.intent == "USE_CASE_DISCOVERY":
            status_badge = _case_library_badge(
                [i for i in evidence_items if i.chunk_id in cited_chunk_ids]
            )
        # Build clean formatted markdown from validated grounded sections.
        markdown_body = _render_sections_markdown(grounded, evidence_items)

        # A use case the system composed (not one found in the knowledge base) says so, up front.
        from src.generation.render_markdown import generated_use_case_notice, is_generated_use_case
        # An answer that cites the user's own attached file is a draft from their material, never a verified
        # library answer, however it was produced (including a shortened or elaborated rework of one).
        _cites_attachment = any(
            i.chunk_id in cited_chunk_ids and getattr(i, "doc_type", "") == "user-attachment" for i in evidence_items
        )
        # What the customer's file says is not a use case: a summary of it is labelled as that, whatever it cites.
        _file_answer = getattr(conv_resp, "route", "") == "file"
        if _file_answer:
            status_badge = cfg.FILE_SUMMARY_LABEL
        elif is_generated_use_case(grounded) or _cites_attachment:
            # Ideas built from existing capabilities (no use case exists for the topic) say so in their own words
            _ideas = grounded.intent == "CAPABILITY_IDEAS" and not _cites_attachment
            status_badge = cfg.IDEAS_LABEL if _ideas else cfg.GENERATED_USE_CASE_LABEL
            markdown_body = generated_use_case_notice(
                grounded, evidence_items, cited_chunk_ids,
                status_badge, cfg.IDEAS_NOTICE if _ideas else cfg.GENERATED_USE_CASE_NOTICE,
            ) + "\n\n" + markdown_body

        # Several requests in one message and the answer left one out: say so.
        _coverage = (getattr(conv_resp, "coverage_note", "") or "").strip()
        if _coverage:
            markdown_body = f"{markdown_body}\n\n> **Not covered:** {_coverage}"

        # Complete-list requests: guarantee coverage of everything that was retrieved.
        _plan_for_cov = getattr(getattr(conv_resp, "resolved_query", None), "retrieval_plan", None)
        if getattr(_plan_for_cov, "completeness_required", False):
            _paging = getattr(conv_resp, "list_paging", None)
            if _paging:
                # A long list was written a page at a time: say where we are and name the rest.
                from src.conversation.list_paging import paging_footer
                _titles = {i.document_id: (i.document_title or i.document_id or "").strip() for i in evidence_items}
                _label = "use cases" if grounded.intent == "USE_CASE_DISCOVERY" else "items"
                _extra = paging_footer(_paging, _titles, _label)
            else:
                _extra = ""                    # the chat never lists source documents
            if _extra:
                markdown_body = f"{markdown_body}\n\n{_extra}".strip()

    # ── Where each part of the answer comes from ─────────────────────────────
    _citation_sources, _claim_citations = [], []
    if grounded.sections:
        from src.generation.render_markdown import citation_index
        _numbers, _citation_sources = citation_index(grounded, evidence_items)
        _by_chunk = {i.chunk_id: i for i in evidence_items}
        for _section in grounded.sections:
            for _claim in _section.claims:
                _docs = sorted({_numbers[_by_chunk[c].document_id] for c in (_claim.chunk_ids or []) if c in _by_chunk and _by_chunk[c].document_id in _numbers})
                _claim_citations.append({"section": _section.label, "text": _claim.text, "level": getattr(_claim.level, "value", _claim.level),
                                         "chunk_ids": list(_claim.chunk_ids or []), "sources": _docs})

    # ── Assemble response object ─────────────────────────────────────────────
    primary_title = (grounded.sections[0].label if grounded.sections else "") or "Econz Solution Intelligence"
    primary_body = markdown_body

    # Key rule: only set 'chat_response' for actual CHAT intents.
    # The response_normalizer uses 'chat_response' presence to skip preamble injection.
    # If we always set it, RAG answers never get their conversational opener.
    _is_chat_intent = (output_type == "chat")

    response_dict = {
        "one_slide_summary": {
            "title": primary_title,
            "body": primary_body,
            "why_it_matters": "",
            "delivery_model": "",
            "metrics": "",
        },
        "user_facing": {
            "title": primary_title,
            "formatted_markdown": primary_body,
            "status_badge": status_badge,
            "summary": primary_body[:280] + ("..." if len(primary_body) > 280 else ""),
        },
        "provenance": {
            "evidence_drawer": evidence_drawer,
            "chunk_ids_used": grounded.chunk_ids_used,
            "evidence_summary": grounded.evidence_summary,
            "generation_model": grounded.generation_model,
            # The sources the answer rests on, numbered in the order it first cites them (the same numbers the in-text markers use when they are on),
            # and, for each statement, the sources it cites: where in the library each part of the answer comes from.
            "citations": _citation_sources,
            "claim_citations": _claim_citations,
        },
        "overall_status": "verified" if grounded.is_grounded else "unverified",
    }

    # Only add chat_response key for true CHAT turns.
    # For RAG/deliverable, the text lives in user_facing.formatted_markdown.
    if _is_chat_intent:
        response_dict["chat_response"] = primary_body
    else:
        response_dict["rag_response"] = primary_body

    # ── Build deliverable payload (new fields — additive, null for plain Q&A) ──
    _deliverables = getattr(conv_resp, "deliverables", None) or []
    _d_intent = None
    if hasattr(conv_resp, "resolved_query") and conv_resp.resolved_query:
        _plan = getattr(conv_resp.resolved_query, "retrieval_plan", None)
        if _plan:
            _d_intent = getattr(_plan, "deliverable_intent", None)

    _primary_deliverable = _deliverables[0] if _deliverables else None
    _dtype_value = (
        _primary_deliverable.type.value
        if _primary_deliverable and hasattr(_primary_deliverable, "type")
        else "NONE"
    )

    _deliverable_payload = None
    if _primary_deliverable and _primary_deliverable.validation_status == "PASS":
        _deliverable_payload = {
            "type":    _dtype_value,
            "format":  getattr(_primary_deliverable, "format", "json"),
            "content": getattr(_primary_deliverable, "content", {}),
        }

    _source_documents = []
    if _deliverables and ev_pkg:
        for item in ev_pkg.items:
            _source_documents.append({
                "document_id": item.document_id,
                "chunk_id":    item.chunk_id,
                "section":     item.section_heading_original or item.section or "",
                "industry":    item.industry,
                "doc_type":    item.doc_type,
                "source_uri":  item.source_uri,
                "document_title": item.document_title or "",
            })

    _validation = {
        "status": _primary_deliverable.validation_status if _primary_deliverable else "PASS",
        "issues": _primary_deliverable.validation_issues if _primary_deliverable else [],
    }

    _all_deliverables_payload = []
    for d in _deliverables:
        _all_deliverables_payload.append({
            "type":              d.type.value if hasattr(d, "type") else "UNKNOWN",
            "format":            getattr(d, "format", "json"),
            "content":           getattr(d, "content", {}),
            "validation_status": getattr(d, "validation_status", "FAIL"),
            "validation_issues": getattr(d, "validation_issues", []),
        })

    # ── Generate Template-Driven Artifacts (PPTX / DOCX) ─────────────────────
    files = {"pptx_filename": None, "pptx_url": None, "docx_filename": None, "docx_url": None,
             "drive": {"connected": False}}
    if _primary_deliverable and _primary_deliverable.validation_status == "PASS":
        files = _build_deliverable_files(
            _dtype_value, getattr(_primary_deliverable, "content", {}), req.query, uid, progress,
        )
    pptx_filename, pptx_url = files["pptx_filename"], files["pptx_url"]
    docx_filename, docx_url = files["docx_filename"], files["docx_url"]
    drive_payload = files["drive"]

    # ── Context-aware "what next?" suggestions ───────────────────────────────────
    _plan_s = getattr(getattr(conv_resp, "resolved_query", None), "retrieval_plan", None)
    _topic_s = getattr(getattr(conv_resp, "resolved_query", None), "standalone_query", "") or req.query
    _targets_s = list(getattr(_plan_s, "target_industries", None) or [])
    if output_type == "out_of_domain":
        _kind_s = "dead_end"
    elif output_type == "chat":
        _kind_s = "chat"
    elif _primary_deliverable and _primary_deliverable.validation_status == "PASS":
        _kind_s = "deliverable"
    else:
        _kind_s = "answer"
    suggestions = build_suggestions(
        _kind_s,
        topic=_topic_s,
        section_labels=[s.label for s in grounded.sections] if _kind_s == "answer" else [],
        target_industries=_targets_s,
        evidence_industries=[i.industry for i in evidence_items if i.industry],
        generated_types=[d.type.value for d in _deliverables if getattr(d, "validation_status", "") == "PASS"],
        history_types=_history_types(uid, session_id),
        has_material=_kind_s == "answer" and any(getattr(i, "doc_type", "") == "user-attachment" for i in evidence_items),
    )
    response_dict["suggestions"] = suggestions

    # Mirror deliverable fields into response_dict for full frontend backward compatibility
    response_dict["deliverables"] = _all_deliverables_payload or None   # persisted with the turn
    if getattr(conv_resp, "proposal_basis", False) and _all_deliverables_payload:
        from src.generation.proposal import PROPOSAL_BANNER
        response_dict["proposal_notice"] = PROPOSAL_BANNER
    response_dict["deliverable_type"] = _dtype_value
    response_dict["deliverable"] = _deliverable_payload
    response_dict["source_documents"] = _source_documents
    response_dict["validation"] = _validation
    response_dict["pptx_filename"] = pptx_filename
    response_dict["pptx_url"] = pptx_url
    response_dict["docx_filename"] = docx_filename
    response_dict["docx_url"] = docx_url
    response_dict["drive"] = drive_payload

    # ── Conversational tone: inject preamble into user_facing.formatted_markdown ────
    # RAG and deliverable responses get a warm 1-line opener.
    # CHAT turns (output_type == "chat") are already conversational — skip them.
    # Failures here are LOGGED loudly, never silently swallowed.
    _uf = response_dict.get("user_facing", {})
    _is_chat_turn = (output_type == "chat")
    _has_deliverable = bool(_dtype_value and _dtype_value.upper() not in ("NONE", ""))
    # Plain answers read like a chat reply and start with the answer itself; only generated files get a lead-in.
    if _has_deliverable and not _is_chat_turn and output_type != "out_of_domain" and _uf.get("formatted_markdown"):
        try:
            from src.generation.grounded_generation_pipeline import conversational_preamble
            _preamble = conversational_preamble(
                intent="deliverable" if _has_deliverable else "rag",
                deliverable_type=_dtype_value or "",
            )
            _existing = _uf["formatted_markdown"]
            # Guard: don't double-prepend. Check if any known preamble prefix already present.
            _already_has_preamble = any(
                _existing.startswith(prefix)
                for prefix in [
                    "Great question", "Sure!", "Happy to help", "Here’s what I found",
                    "Got it!", "Absolutely", "I’ve put together", "Your deck", "Done!",
                    "Here’s your one-pager", "I’ve drafted", "Your pitch", "Your email",
                    "Your document", "Here's what I found", "Here's your one-pager",
                    "I've put together", "I've drafted",
                ]
            )
            if _preamble and not _already_has_preamble:
                _uf["formatted_markdown"] = f"{_preamble}\n\n{_existing}"
                response_dict["user_facing"] = _uf
        except Exception as _pe:
            import traceback
            print(f"[server] conversational_preamble ERROR (non-fatal): {_pe}")
            traceback.print_exc()

    # Persist the fully enriched turn (including all deliverables and generated artifacts) to Cloud SQL / SQLite
    try:
        if _persist_ok():
            save_message_turn(
                session_id=session_id,
                user_id=uid,
                user_query=req.query,
                output_type=output_type,
                response=response_dict,
                sources=sources,
                related_files=related_files,
                include_email=False,
                include_deck=False,
                source_quality_note="case_study",
                company_context=None,
                pptx_filename=pptx_filename,
                # legacy column name: it stores whichever document file (docx) this turn produced
                eml_filename=docx_filename,
            )
    except Exception as e:
        print(f"[server] Warning: Failed to persist turn to DB: {e}")

    try:
        from src.storage.feedback_store import record_event
        record_event(
            uid, session_id, req.query, grounded.intent, output_type,
            evidence_count=len(evidence_items), cited_count=len(cited_chunk_ids),
            # ideas from existing capabilities still mean the library has no use case for the topic: log the gap
            no_answer=(output_type == "out_of_domain"
                       or (grounded.intent == "CAPABILITY_IDEAS" and getattr(conv_resp, "route", "") == "")),
            latency_ms=getattr(conv_resp, "total_latency_ms", 0.0),
        )
    except Exception as e:
        print(f"[server] event not recorded: {e}")

    try:
        _latency = getattr(conv_resp, "total_latency_ms", 0.0) or 0.0
        monitor.record_question(_user_contact(uid).get("email", ""), session_id, req.query, monitor.classify_answer(
            clarification=False, out_of_scope=bool(getattr(grounded, "out_of_scope", False)) or output_type == "out_of_domain",
            proposal=grounded.intent == "CAPABILITY_IDEAS", intent=grounded.intent or "", evidence_count=len(evidence_items),
            error=conv_resp.error or "", latency_ms=_latency), _latency, detail=str(conv_resp.error or ""))
    except Exception as e:
        print(f"[server] question not recorded for system health: {e}")

    # The user was told to contact the administrator (declined), given ideas, or asked what they want to achieve,
    # because the library has no use case for this: the administrator is told someone wants it.
    # (Not for a rework of an earlier answer: "make it shorter" is not a new request for anything.)
    _material_attached = _material_of_turn(req, evidence_items)
    _asked_outcome = _request_outcome(grounded, getattr(conv_resp, "route", ""), has_material=bool(_material_attached))
    if _asked_outcome == "no_match" and not request_store.looks_like_use_case_request(req.query):
        # Only a use case someone wants and the library lacks is the administrator's to add. "I could not find that" for an
        # off-topic question, a price or a small-talk message is not.
        _asked_outcome = None
    if _asked_outcome in request_store.RECORDED_OUTCOMES:
        # Only a NEW use case with a topic needs the administrator. What is saved is the topic: a reply to the assistant's own question
        # ("skip"), a [QA] test message, or a message with nothing in it is not a request, a follow-up is about the topic it follows, and a pasted
        # document is shortened. ("What do you want to achieve?" is a question back to the user: their answer is the request.)
        _resolved = getattr(conv_resp, "resolved_query", None)
        _follow_up = getattr(getattr(_resolved, "turn_intent", None), "value", "") in ("CONTINUE_PREVIOUS", "TOPIC_FOLLOWUP", "DEEPER_SYNTHESIS")
        _topic = request_store.topic_for(req.query, getattr(_resolved, "standalone_query", ""), _follow_up)
        _material = _material_attached
        if _material and not request_store.is_test_message(req.query):
            # Material was attached and the library has nothing close: the administrator is told what the material is about
            # (a short brief written from it), not just "find me relevant use cases for this". The file text is not kept here.
            _record_material_request(uid, _material, req.query, _asked_outcome)
        elif _topic:
            _who = _user_contact(uid)
            _request_recorded(request_store.record_request(uid, _who.get("email", ""), _who.get("name", ""), _topic, _asked_outcome))

    _context_payload = None   # full chunk text is no longer returned (see evidence payload note)

    return {
        "session_id":           session_id,
        "user_query":           req.query,
        "output_type":          output_type,
        "response":             response_dict,
        "user_facing":          response_dict["user_facing"],
        "provenance":           response_dict["provenance"],
        "status_badge":         status_badge,
        "evidence_drawer":      evidence_drawer,      # cited chunks only (or all if no citations)
        "sources_drawer":       sources_drawer,        # ALL retrieved chunks (full retrieval context)
        "sources":              sources,
        "related_files":        related_files,
        "include_email":        False,
        "include_deck":         False,
        "company_context":      None,
        "source_quality_note":  "case_study",
        "pptx_url":             pptx_url,
        "eml_url":              None,
        "pptx_filename":        pptx_filename,
        "docx_url":             docx_url,
        "docx_filename":        docx_filename,
        "eml_filename":         None,
        "error":                grounded.error or None,
        "evidence_cleared":     (len(evidence_drawer) == 0),
        "retrieval_verdict":    retrieval_verdict,
        "topic_cluster_count":  len(related_files),
        # ── New deliverable fields (null / "NONE" for plain Q&A) ─────────────
        "suggestions":          suggestions,
        "deliverable_type":     _dtype_value,
        "deliverable":          _deliverable_payload,
        "deliverables":         _all_deliverables_payload if _all_deliverables_payload else None,
        "context":              _context_payload,
        "source_documents":     _source_documents if _source_documents else None,
        "validation":           _validation,
        "drive":                drive_payload,
    }



# ── Streaming (Server-Sent Events) ────────────────────────────────────────────
#
# Protocol — one JSON object per `data:` line, event names:
#   meta       {stream_id}                 first event; identifies this stream
#   status     {stage, label}              real pipeline stage reached (observational)
#   delta      {text}                      model text fragment — ONLY for free-text CHAT turns
#   result     {...}                       final payload (same contract as POST /api/generate)
#   error      {message, issues?, status?} terminal; nothing is persisted
#   cancelled  {}                          terminal; client went away or aborted
#
# Grounded answers and deliverables are generated as schema-constrained JSON and validated
# (claim grading, citation-leak and structure guards) AFTER generation. Streaming their raw
# tokens would show unvalidated claims, so they are sent whole in `result`, only once validated.

_KEEPALIVE_SECONDS = 15.0
MAX_STREAMS_PER_USER = int(os.environ.get("MAX_CONCURRENT_STREAMS_PER_USER", "3"))

_active_streams: dict = {}
_active_streams_lock = threading.Lock()


def _acquire_stream_slot(uid: str) -> None:
    """Cap concurrent generations per user: each one holds a worker thread and LLM quota."""
    with _active_streams_lock:
        if _active_streams.get(uid, 0) >= MAX_STREAMS_PER_USER:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many requests in progress. Please wait for one to finish.",
            )
        _active_streams[uid] = _active_streams.get(uid, 0) + 1


def _release_stream_slot(uid: str) -> None:
    with _active_streams_lock:
        left = _active_streams.get(uid, 0) - 1
        if left > 0:
            _active_streams[uid] = left
        else:
            _active_streams.pop(uid, None)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _sse_response(
    request: Request,
    uid: str,
    work: Callable[[Callable[[str, dict], None], threading.Event], dict],
) -> StreamingResponse:
    """
    Run ``work(emit, cancel)`` on a worker thread and relay what it emits as an SSE stream.

    - ``work`` returns the final payload (sent as `result`) or raises (sent as `error`).
    - If the client disconnects, ``cancel`` is set so the worker can stop and skip persistence.
    - At most MAX_STREAMS_PER_USER run per user (HTTP 429 beyond that).
    - Events cross from the worker thread to the event loop through an asyncio.Queue, so a stream
      costs no extra executor thread while it waits.
    """
    _acquire_stream_slot(uid)
    cancel = threading.Event()
    stream_id = uuid.uuid4().hex

    async def body():
        loop = asyncio.get_running_loop()
        events: "asyncio.Queue" = asyncio.Queue()

        def emit(event: str, data: dict) -> None:
            loop.call_soon_threadsafe(events.put_nowait, (event, data))

        def runner() -> None:
            from src.utils import resilience
            resilience.set_request_id(stream_id[:12])
            try:
                result = work(emit, cancel)
                if cancel.is_set():
                    emit("cancelled", {})
                else:
                    emit("result", result)
            except GenerationCancelled:
                emit("cancelled", {})
            except HTTPException as exc:
                emit("error", {"message": str(exc.detail), "status": exc.status_code})
            except RevisionError as exc:
                emit("error", {"message": str(exc), "issues": exc.issues})
            except Exception as exc:  # noqa: BLE001 — reported to the client, never swallowed
                print(f"[server] stream worker error: {type(exc).__name__}: {exc}")
                monitor.record_exception("assistant", "assistant_error", "an answer", exc, user=_user_contact(uid).get("email", ""),
                                         trace=traceback.format_exc(limit=12))
                emit("error", {"message": resilience.user_message(exc), "request_id": stream_id[:12]})
            finally:
                _release_stream_slot(uid)
                loop.call_soon_threadsafe(events.put_nowait, None)   # end of stream

        started = False
        try:
            threading.Thread(target=runner, name=f"sse-{stream_id[:6]}", daemon=True).start()
            started = True
            yield _sse("meta", {"stream_id": stream_id})
            last_sent = time.monotonic()
            while True:
                try:
                    item = await asyncio.wait_for(events.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        break
                    if time.monotonic() - last_sent > _KEEPALIVE_SECONDS:
                        last_sent = time.monotonic()
                        yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                event, data = item
                last_sent = time.monotonic()
                yield _sse(event, data)
        finally:
            cancel.set()   # no-op after normal completion; stops the worker if the client left
            if not started:
                _release_stream_slot(uid)

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/api/generate/stream")
def generate_pitch_stream(request: Request, req: GenerateRequest, uid: str = Depends(chat_uid)):
    """Streaming variant of POST /api/generate (see the protocol above)."""
    session_id = _open_turn_session(req, uid)   # 400/403 are returned as normal HTTP errors

    def work(emit, cancel):
        emit("status", {"stage": "starting", "label": "Starting"})
        try:
            conv_resp = process_conversation_turn(
                user_query=req.query.strip(),
                conversation_id=_conv_key(uid, session_id),
                filters=_sanitize_filters(req.filters),
                top_k=cfg.DEFAULT_TOP_K,
                top_n=cfg.DEFAULT_TOP_N,
                progress=lambda stage, label: emit("status", {"stage": stage, "label": label}),
                on_delta=lambda text: emit("delta", {"text": text}),
                cancel_event=cancel,
                sender=_user_contact(uid),
                attachments=_attachment_dicts(req),
                quota=UserQuota(uid, session_id),
            )
        except DeliverableQuotaExceeded as exc:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=exc.message)
        return _assemble_turn_response(
            req, uid, session_id, conv_resp, should_persist=lambda: not cancel.is_set(),
            progress=lambda stage, label: emit("status", {"stage": stage, "label": label}),
        )

    return _sse_response(request, uid, work)


MAX_REVISE_CONTENT_CHARS = 60_000


class ReviseDeliverableRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    action: Literal["revise", "regenerate"] = "revise"
    deliverable_type: str = Field(default="PITCH", max_length=32)
    original_query: str = Field(..., min_length=1, max_length=MAX_QUERY_CHARS,
                                description="The user's request that produced the deliverable.")
    chunk_ids: List[str] = Field(default_factory=list, max_length=50,
                                 description="Evidence the original draft was grounded in.")
    instruction: Optional[str] = Field(default=None, max_length=2000,
                                       description="Natural-language change request (revise only).")
    current_content: Optional[dict] = Field(default=None, description="The draft being revised (revise only).")

    @field_validator("current_content")
    @classmethod
    def _bounded_content(cls, value):
        if value is not None and len(json.dumps(value, default=str)) > MAX_REVISE_CONTENT_CHARS:
            raise ValueError("current_content is too large.")
        return value


@app.post("/api/deliverable/revise")
def revise_deliverable(request: Request, req: ReviseDeliverableRequest, uid: str = Depends(revise_uid)):
    """
    Revise a generated deliverable from a natural-language instruction, or regenerate it from the
    original request. Streams SSE like /api/generate/stream; the `result` event carries the new,
    VALIDATED version. Nothing is stored server-side and the previous draft is never touched —
    on any failure the client simply keeps what it has.

    `chunk_ids` must be evidence this conversation actually used (checked against its saved
    turns), so a client cannot pull arbitrary knowledge-base chunks into a prompt.
    """
    try:
        create_or_get_conversation(req.session_id, uid)   # ownership check
        allowed_chunks = get_turn_chunk_ids(req.session_id, uid)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    if not set(req.chunk_ids) <= allowed_chunks:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="The requested evidence does not belong to this conversation.",
        )

    def work(emit, cancel):
        # Revising or regenerating a deliverable is free as far as the daily allowance goes, but one item can only be revised so often a day.
        kind = deliverable_quota.kind_of(req.deliverable_type)
        if kind:
            try:
                deliverable_quota.use_revision(uid, kind, deliverable_quota.item_key(req.session_id, req.original_query))
            except DeliverableQuotaExceeded as exc:
                raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=exc.message)
        emit("status", {"stage": "starting", "label": "Starting"})
        result = execute_revision(
            action=req.action,
            deliverable_type=req.deliverable_type,
            original_query=req.original_query,
            chunk_ids=req.chunk_ids,
            instruction=req.instruction or "",
            current_content=req.current_content,
            progress=lambda stage, label: emit("status", {"stage": stage, "label": label}),
            cancel_event=cancel,
            sender=_user_contact(uid),
        )
        if cancel.is_set():
            raise GenerationCancelled()
        # A presentation or document has a file behind it: rebuild it from the new content so the
        # download matches what is on screen.
        files = _build_deliverable_files(
            result["type"], result["content"], req.original_query, uid,
            say=lambda stage, label: emit("status", {"stage": stage, "label": label}),
        )
        return {
            "session_id": req.session_id,
            "action": req.action,
            "deliverable_type": result["type"],
            "deliverable": {"type": result["type"], "format": result["format"], "content": result["content"]},
            "validation": result["validation"],
            "files": files,
        }

    return _sse_response(request, uid, work)


class ApproveDraftRequest(BaseModel):
    session_id: str = Field(..., max_length=128)
    draft_title: str = Field(..., min_length=1, max_length=200)
    draft_body: dict                 # the full one_slide_summary dict from the fallback response
    retrieval_verdict: str = Field(..., max_length=32)   # "TOPIC_COVERED" | "NO_MATCH"
    proposed_doc_id: Optional[str] = Field(default=None, max_length=64)  # e.g. "FIN-009"


def _is_kb_approver(uid: str) -> bool:
    """Writing to the knowledge base is restricted to uids listed in KB_APPROVER_UIDS (deny by default)."""
    allowed = {u.strip() for u in os.environ.get("KB_APPROVER_UIDS", "").split(",") if u.strip()}
    return uid in allowed


@app.post("/api/approve-draft")
def approve_draft(req: ApproveDraftRequest, uid: str = Depends(get_current_uid)):
    """
    Feedback loop: save a reviewed TOPIC_COVERED or NO_MATCH draft back into the
    knowledge base so it graduates to a MATCH for future queries.

    Restricted to KB approvers (env KB_APPROVER_UIDS); the draft must come from a conversation
    the caller owns.
    """
    if not _is_kb_approver(uid):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You are not allowed to approve knowledge-base drafts.")
    if req.retrieval_verdict not in ("TOPIC_COVERED", "NO_MATCH"):
        raise HTTPException(
            status_code=400,
            detail="approve-draft is only valid for TOPIC_COVERED or NO_MATCH verdicts.",
        )
    try:
        create_or_get_conversation(req.session_id, uid)   # ownership check
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))

    doc_id = req.proposed_doc_id or f"DRAFT-{int(time.time())}"
    conn = None
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO ingested_documents
                (doc_id, filename, industry, doc_type, source_path)
            VALUES
                (%s, %s, %s, %s, %s)
            ON CONFLICT (doc_id) DO NOTHING
            """,
            (
                doc_id,
                f"{req.draft_title[:80]}.draft",
                "cross_industry",
                "use_case",
                # "draft://" + chunk_count 0 is how a not-yet-embedded draft is recognised
                f"draft://{req.session_id}",
            ),
        )
        inserted = getattr(cur, "rowcount", 1)
        conn.commit()
    except Exception as e:
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        print(f"[approve-draft] DB error: {e}")
        raise HTTPException(status_code=500, detail="Failed to save draft.")
    finally:
        if conn is not None:
            conn.close()

    if inserted == 0:
        raise HTTPException(status_code=409, detail=f"A document with id '{doc_id}' already exists.")
    return {
        "status": "ok",
        "message": (
            "Draft saved as a pending knowledge-base entry. "
            "Run the ingestion pipeline to embed and activate it."
        ),
        "proposed_doc_id": doc_id,
    }


# ── Protected file links ──────────────────────────────────────────────────────
# Downloads and source documents are opened with plain links, which cannot send an
# Authorization header. So the authenticated API issues a short-lived link whose token is bound to
# the user, the resource kind and the filename; the file routes accept only such links.

def _safe_filename(filename: str) -> str:
    return Path(filename).name


@app.get("/api/links/download/{filename}")
def issue_download_link(filename: str, uid: str = Depends(get_current_uid)):
    """Short-lived link to a generated .pptx/.docx — only for files created in the caller's own conversations."""
    safe_name = _safe_filename(filename)
    if not (safe_name.endswith(".pptx") or safe_name.endswith(".docx")):
        raise HTTPException(status_code=400, detail="Only .pptx and .docx downloads are supported.")
    if not user_owns_artifact(uid, safe_name):
        raise HTTPException(status_code=404, detail="File not found.")
    token = make_link_token(uid, "download", safe_name)
    return {"url": f"/api/download/{quote(safe_name)}?t={token}"}


@app.get("/api/links/source/{filename}")
def issue_source_link(filename: str, uid: str = Depends(get_current_uid)):
    """Short-lived link to a knowledge-base source document (shared by all signed-in users)."""
    safe_name = _safe_filename(filename)
    token = make_link_token(uid, "source", safe_name)
    return {"url": f"/api/view-source/{quote(safe_name)}?t={token}"}


@app.get("/api/view-source/{filename}")
def view_source(filename: str, t: Optional[str] = None):
    """
    Serve a source PDF or Markdown document via a short-lived GCS signed URL (302 redirect).
    Requires a link token from /api/links/source/{filename}.
    Dynamically searches across all industry folders in GCS.
    """
    from src.storage.gcs_storage import find_source_uri, generate_signed_url
    safe_name = _safe_filename(filename)
    if verify_link_token(t, "source", safe_name) is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired link.")

    gcs_uri = find_source_uri(safe_name)
    if gcs_uri:
        try:
            signed_url = generate_signed_url(gcs_uri, expiration_minutes=15)
            return RedirectResponse(url=signed_url, status_code=302)
        except Exception as e:
            print(f"[view-source] GCS signed URL error for {safe_name}: {e}")

    print(f"[view-source] NOT FOUND in GCS: {safe_name}")
    raise HTTPException(status_code=404, detail="Source file not found.")


@app.get("/api/download/{filename}")
def download_artifact(filename: str, t: Optional[str] = None):
    """
    Send a generated .pptx or .docx as a download. Requires a link token from /api/links/download/{filename}.
    The app reads the file itself (the copy it just built, else the bucket) and returns it. It used to redirect to a storage address:
    without a signing key that address only works for people with direct bucket access, so everyone else got "access denied".
    """
    safe_name = _safe_filename(filename)
    if not (safe_name.endswith(".pptx") or safe_name.endswith(".docx")):
        raise HTTPException(status_code=400, detail="Only .pptx and .docx downloads are supported.")
    if verify_link_token(t, "download", safe_name) is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired link.")

    is_deck = safe_name.endswith(".pptx")
    media_type = ("application/vnd.openxmlformats-officedocument.presentationml.presentation" if is_deck
                  else "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    headers = {"Content-Disposition": f'attachment; filename="{safe_name}"', "Cache-Control": "private, no-store"}
    local_file = Path(tempfile.gettempdir()) / ("econz_pptx_outputs" if is_deck else "econz_docx_outputs") / safe_name
    if local_file.is_file():
        data = local_file.read_bytes()
    else:                                          # another instance built it, or this one restarted
        try:
            from src.storage.gcs_storage import download_pdf_bytes
            data = download_pdf_bytes(f"gs://{GCS_BUCKET}/{'outputs/pptx' if is_deck else 'outputs/docx'}/{safe_name}")
        except Exception as exc:
            print(f"[download] {safe_name} not available ({type(exc).__name__}: {exc})")
            raise HTTPException(status_code=404, detail="This file is no longer available. Ask for it again.")
    return Response(content=data, media_type=media_type, headers=headers)


@app.get("/api/preview-email/{filename}")
def preview_email(filename: str):
    """Email preview is now generated in-memory. This endpoint is deprecated."""
    raise HTTPException(
        status_code=410,
        detail="Email preview is now returned directly in the /api/generate response as email_html.",
    )


# ── Phase 7 Conversational Endpoint — CONSOLIDATED ───────────────────────────
# /api/conversation/chat has been fully merged into /api/generate.
# There is ONE canonical path. This stub raises an explicit 410 so any caller
# hitting the old endpoint gets a clear, loud error — nothing is silently dropped.

class ConversationChatRequest(BaseModel):
    query: str
    conversation_id: Optional[str] = None
    filters: Optional[dict] = None
    top_k: int = 5
    top_n: int = 5


@app.post("/api/conversation/chat")
def conversation_chat(req: ConversationChatRequest, uid: str = Depends(get_current_uid)):
    """
    REMOVED — consolidated into /api/generate (single canonical path).

    Raises HTTP 410 Gone so callers discover the issue immediately and loudly,
    rather than getting a silently mangled response from a redirect.

    Migration:
        Old: POST /api/conversation/chat  { query, conversation_id, filters }
        New: POST /api/generate           { query, session_id,       filters }
    """
    raise HTTPException(
        status_code=410,
        detail=(
            "This endpoint has been removed. "
            "Use POST /api/generate with { query, session_id, filters } instead. "
            f"Your query was: '{req.query[:60]}'"
        ),
    )


# ── Google Drive Endpoints ────────────────────────────────────────────────────

@app.get("/api/drive/status")
def drive_status(uid: str = Depends(get_current_uid)):
    """Return the current user's Google Drive connection status."""
    conn = get_user_drive_connection(uid)
    if conn and conn.get("status") == "connected":
        return {
            "connected": True,
            "google_account_email": conn.get("google_account_email"),
            "connected_at": str(conn.get("connected_at")),
        }
    return {"connected": False}


@app.get("/api/drive/auth-url")
def drive_auth_url(
    login_hint: Optional[str] = None,
    redirect_uri: Optional[str] = None,
    uid: str = Depends(get_current_uid),
):
    """Generate a Google OAuth 2.0 authorization URL bound to the authenticated user."""
    try:
        url = get_drive_auth_url(
            application_user_id=uid,
            login_hint=login_hint,
            redirect_uri=redirect_uri,
        )
        return {"auth_url": url}
    except Exception as e:
        print(f"[server] Error generating Drive auth URL: {e}")
        raise HTTPException(status_code=500, detail="Could not start Google Drive authorization.")


_OAUTH_PAGE_CSP = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'"


def _oauth_result_page(*, ok: bool, message: str, status_code: int = 200) -> HTMLResponse:
    """
    Small result page shown in the OAuth popup. `message` can contain attacker-controlled text
    (this route is public and echoes the `error` query parameter), so it is HTML-escaped for the
    page and JSON-encoded (with <, >, & escaped) for the script — it can never break out of
    either context. The result is posted only to our own origin.
    """
    payload = (
        {"type": "DRIVE_AUTH_SUCCESS", "email": message}
        if ok else {"type": "DRIVE_AUTH_ERROR", "error": message}
    )
    js = (
        json.dumps(payload)
        .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
        .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    )
    safe = html.escape(message)
    if ok:
        title, heading, colour = "Google Drive Connected", "Google Drive Connected", "#059669"
        body = (f"Successfully authorized <strong>{safe}</strong>. "
                "Deliverables will now automatically save to your Drive.")
        delay = 1200
    else:
        title, heading, colour = "Google Drive Connection Error", "Connection Failed", "#ef4444"
        body = safe
        delay = 3000
    page = f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>{title}</title></head>
<body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; text-align: center; padding: 50px 20px; background: #f8fafc; color: #0f172a;">
  <div style="max-width: 420px; margin: 0 auto; background: white; padding: 32px; border-radius: 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.08);">
    <h2 style="margin: 0 0 8px 0; color: {colour};">{heading}</h2>
    <p style="color: #475569; font-size: 14px;">{body}</p>
    <p style="color: #94a3b8; font-size: 12px;">This window will close automatically...</p>
  </div>
  <script>
    if (window.opener) {{
      window.opener.postMessage({js}, window.location.origin);
      setTimeout(function () {{ window.close(); }}, {delay});
    }} else {{
      setTimeout(function () {{ window.location.href = '/'; }}, 2000);
    }}
  </script>
</body>
</html>"""
    return HTMLResponse(content=page, status_code=status_code, headers={"Content-Security-Policy": _OAUTH_PAGE_CSP})


@app.get("/api/drive/callback", response_class=HTMLResponse)
def drive_callback(
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
):
    """
    Handle Google OAuth 2.0 redirect callback.
    Validates state signature, exchanges code for offline refresh token, and notifies frontend.
    """
    if error:
        # Google sends short codes such as "access_denied"; anything else is not trusted text.
        reason = error if re.fullmatch(r"[A-Za-z0-9_ .-]{1,60}", error) else "unknown_error"
        return _oauth_result_page(ok=False, message=f"Google reported: {reason}", status_code=400)

    if not code or not state:
        return _oauth_result_page(ok=False, message="Missing OAuth code or state parameter.", status_code=400)

    try:
        result = handle_oauth_callback(code=code, state=state)
        return _oauth_result_page(ok=True, message=result.get("google_account_email", ""))
    except Exception as e:
        print(f"[server] Drive OAuth callback error: {type(e).__name__}: {e}")   # detail stays in the log
        return _oauth_result_page(
            ok=False,
            message="Authorization failed. Please close this window and try connecting again.",
            status_code=500,
        )


@app.post("/api/drive/disconnect")
def drive_disconnect(uid: str = Depends(get_current_uid)):
    """Disconnect the current user's Google Drive connection."""
    disconnect_user_drive(uid)
    return {"status": "ok", "message": "Google Drive disconnected."}


class UploadDeliverableRequest(BaseModel):
    deliverable_type: str
    filename: str


@app.post("/api/drive/upload-deliverable")
def drive_upload_deliverable(req: UploadDeliverableRequest, uid: str = Depends(get_current_uid)):
    """
    Manually upload or retry uploading an existing generated PPTX / DOCX file to the user's Drive.
    """
    safe_name = Path(req.filename).name
    is_pptx = safe_name.endswith(".pptx")
    temp_dir = Path(tempfile.gettempdir()) / ("econz_pptx_outputs" if is_pptx else "econz_docx_outputs")
    local_file = temp_dir / safe_name

    # Only a file built for THIS person (as with the download link): otherwise anyone signed in who knew a generated file's name could send
    # somebody else's deck or document to their own Drive.
    if not (safe_name.endswith(".pptx") or safe_name.endswith(".docx")) or not user_owns_artifact(uid, safe_name):
        raise HTTPException(status_code=404, detail=f"Deliverable file '{safe_name}' not found.")
    if not local_file.exists():
        raise HTTPException(status_code=404, detail=f"Deliverable file '{safe_name}' not found locally.")

    result = upload_deliverable_to_drive(
        application_user_id=uid,
        deliverable_type=req.deliverable_type,
        file_path=str(local_file),
        file_name=safe_name,
    )
    return result


# ── Serve Vite React build as SPA (must be LAST — catches all remaining paths) ─
# Hashed assets (JS/CSS bundles named like index-a1b2c3.js) are immutable:
# tell browsers to cache them for 1 year.  index.html and the manifest must
# never be cached so users always get the latest entry-point on a new deploy.
DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

class _CachingStaticFiles(StaticFiles):
    """StaticFiles subclass that sets correct Cache-Control headers:
    - Hashed assets (*/assets/*): immutable, 1 year.
    - Everything else (index.html, manifest, icons): no-cache so the browser
      always revalidates and picks up new asset hashes after a deploy.
    """
    async def __call__(self, scope, receive, send):
        async def send_with_cache(message):
            if message["type"] == "http.response.start":
                path = scope.get("path", "")
                is_hashed_asset = "/assets/" in path
                headers = dict(message.get("headers", []))
                if is_hashed_asset:
                    headers[b"cache-control"] = b"public, max-age=31536000, immutable"
                else:
                    headers[b"cache-control"] = b"no-cache, no-store, must-revalidate"
                message = {**message, "headers": list(headers.items())}
            await send(message)
        await super().__call__(scope, receive, send_with_cache)

if DIST_DIR.exists():
    app.mount("/", _CachingStaticFiles(directory=DIST_DIR, html=True), name="spa")

