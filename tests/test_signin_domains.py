"""
tests/test_signin_domains.py

Optional restriction of sign-in to Econz email domains (ALLOWED_EMAIL_DOMAINS). Off by default: nobody is
locked out until it is switched on. When on, the address must be verified and its domain listed.
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import cfg
from src.storage.chat_store import init_chat_tables


@pytest.fixture()
def server_module(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'domains.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.delenv("ALLOWED_EMAIL_DOMAINS", raising=False)
    monkeypatch.setenv("FIREBASE_API_KEY", "k")
    monkeypatch.setenv("FIREBASE_AUTH_DOMAIN", "x.firebaseapp.com")
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "x")
    monkeypatch.setenv("FIREBASE_APP_ID", "1:2:web:3")
    monkeypatch.delenv("FIREBASE_CONFIG", raising=False)
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    init_chat_tables()
    import api.server as server
    server.app.dependency_overrides.clear()                      # use the real sign-in check
    server._USER_CONTACTS.clear()
    server._VERIFIED_EMAILS.clear()
    yield server
    server._USER_CONTACTS.clear()
    server._VERIFIED_EMAILS.clear()


def _sign_in_as(server, monkeypatch, **claims):
    """Make the token check return these claims, then call /api/me with a (fake) bearer token."""
    monkeypatch.setattr(server.firebase_auth, "verify_id_token", lambda token: {"uid": "u1", **claims})
    return TestClient(server.app).get("/api/me", headers={"Authorization": "Bearer fake"})


def test_by_default_anyone_with_a_valid_sign_in_gets_in(server_module, monkeypatch):
    assert cfg.ALLOWED_EMAIL_DOMAINS == frozenset()
    res = _sign_in_as(server_module, monkeypatch, email="someone@gmail.com", email_verified=True)
    assert res.status_code == 200


def test_the_domain_list_is_parsed_forgivingly(monkeypatch):
    monkeypatch.setenv("ALLOWED_EMAIL_DOMAINS", " Econz.net, @demo.econz.net ,, ")
    assert cfg.ALLOWED_EMAIL_DOMAINS == {"econz.net", "demo.econz.net"}


def test_only_verified_addresses_at_an_allowed_domain_get_in(server_module, monkeypatch):
    monkeypatch.setenv("ALLOWED_EMAIL_DOMAINS", "econz.net,demo.econz.net")
    ok = lambda **c: _sign_in_as(server_module, monkeypatch, **c).status_code
    assert ok(email="vaishnavi.n@econz.net", email_verified=True) == 200
    assert ok(email="Jithin@Demo.Econz.net", email_verified=True) == 200               # case does not matter
    assert ok(email="someone@gmail.com", email_verified=True) == 403                   # another domain
    assert ok(email="vaishnavi.n@econz.net", email_verified=False) == 403              # right domain, not verified
    assert ok(email="vaishnavi.n@econz.net") == 403                                    # no verification claim at all
    assert ok(email="x@econz.net.evil.com", email_verified=True) == 403                # not a suffix trick
    assert ok(email="x@evil-econz.net", email_verified=True) == 403
    assert ok(email="", email_verified=True) == 403                                    # no email
    assert ok() == 403


def test_the_refusal_says_why_and_reveals_nothing_else(server_module, monkeypatch):
    monkeypatch.setenv("ALLOWED_EMAIL_DOMAINS", "econz.net")
    res = _sign_in_as(server_module, monkeypatch, email="someone@gmail.com", email_verified=True)
    assert res.status_code == 403 and res.json() == {"detail": "This workspace is only available to Econz accounts."}


def test_a_refused_account_is_not_remembered(server_module, monkeypatch):
    monkeypatch.setenv("ALLOWED_EMAIL_DOMAINS", "econz.net")
    _sign_in_as(server_module, monkeypatch, email="someone@gmail.com", email_verified=True)
    assert "u1" not in server_module._USER_CONTACTS and "u1" not in server_module._VERIFIED_EMAILS


def test_the_sign_in_page_is_told_which_domains_are_allowed(server_module, monkeypatch):
    client = TestClient(server_module.app)
    assert "allowed_domains" not in client.get("/api/firebase-config").json()          # off: the response is unchanged
    monkeypatch.setenv("ALLOWED_EMAIL_DOMAINS", "econz.net,demo.econz.net")
    body = client.get("/api/firebase-config").json()
    assert body["allowed_domains"] == ["demo.econz.net", "econz.net"] and body["apiKey"] == "k"
