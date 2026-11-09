"""Revise and regenerate for emails, documents, one-pagers and presentations. The model is faked."""
from __future__ import annotations

import copy
import json

import pytest
from fastapi.testclient import TestClient

from src.generation.content_agent import agent as agent_mod
from src.generation.content_agent.models import DeliverableType, GenerationView
from src.generation.content_agent.revision import RevisionError, execute_revision
from src.generation.content_agent.template_resolver import ResolvedTemplate

from tests import test_one_pager as one_pager
from tests import test_pptx_layout as layout

GEN_VIEW = [GenerationView(text="Sensors feed BigQuery and Vertex AI to predict equipment failures.",
                           knowledge_category="capabilities", doc_type="use-cases")]

EMAIL = {
    "subject": "Cut downtime with predictive maintenance", "greeting": "Hi Priya,",
    "body": "Unplanned equipment stops hurt service.\n\nEconz connects sensors to BigQuery and Vertex AI.\n\n"
            "The result is fewer surprise failures.",
    "cta": "Could we book a 20-minute call this week?", "sign_off": "Best,\nAsha Rao\nasha@example.com",
}
DOC = {**one_pager.FULL, "_format": "one_pager"}
DECK = {"slides": [s for s in layout.SLIDES if s["slide_type"] != "next_steps"]}


def _loader(chunk_ids, query):
    return GEN_VIEW, [], "Manufacturing"


@pytest.fixture(autouse=True)
def _no_template_lookup(monkeypatch):
    monkeypatch.setattr("src.generation.content_agent.revision.TemplateResolver.resolve",
                        lambda dtype, industry="": ResolvedTemplate(is_available=False))


class FakeLLM:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def __call__(self, system_prompt, user_prompt):
        self.calls.append({"system": system_prompt, "user": user_prompt})
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return copy.deepcopy(nxt)


def _revise(dtype, current, instruction="Make it shorter", **kw):
    return execute_revision(action="revise", deliverable_type=dtype, original_query="email for plant managers",
                            chunk_ids=["c1"], instruction=instruction, current_content=current,
                            context_loader=_loader, **kw)


# â”€â”€ email â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_an_email_revision_sees_the_current_email_and_the_instruction(monkeypatch):
    llm = FakeLLM({**EMAIL, "subject": "Fewer surprise stops"})
    monkeypatch.setattr(agent_mod, "_gemini_json", llm)
    out = _revise("EMAIL", EMAIL, "Make the subject punchier")
    assert out["type"] == "EMAIL" and out["content"]["subject"] == "Fewer surprise stops"
    prompt = llm.calls[0]["user"]
    assert "Make the subject punchier" in prompt and "Unplanned equipment stops hurt service" in prompt
    assert "outreach email" in llm.calls[0]["system"]


def test_a_revised_email_keeps_the_real_recipient_and_sender(monkeypatch):
    blanked = {**EMAIL, "greeting": "", "sign_off": " "}
    monkeypatch.setattr(agent_mod, "_gemini_json", FakeLLM(blanked))
    out = _revise("EMAIL", EMAIL)
    assert out["content"]["greeting"] == "Hi Priya," and "asha@example.com" in out["content"]["sign_off"]


def test_an_invalid_revision_keeps_the_draft_by_raising(monkeypatch):
    broken = {"subject": "only a subject"}
    monkeypatch.setattr(agent_mod, "_gemini_json", FakeLLM(broken, broken))        # both attempts fail
    with pytest.raises(RevisionError) as exc:
        _revise("EMAIL", EMAIL)
    assert "kept" in str(exc.value)


# â”€â”€ document and one-pager â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_a_one_pager_revision_stays_a_one_pager(monkeypatch):
    revised = {**DOC, "executive_summary": "A tighter summary of the campus assistant."}
    llm = FakeLLM(revised)
    monkeypatch.setattr(agent_mod, "_gemini_json", llm)
    out = _revise("ONE_PAGER", DOC, "Tighten the summary")
    assert out["type"] == "DOCUMENT"                       # a one-pager is a concise document
    assert out["content"]["_format"] == "one_pager"        # so its file is laid out as one page
    assert "_format" not in llm.calls[0]["user"].split("REVISION_INSTRUCTION")[0]   # bookkeeping is not shown
    assert "one-page brief" in llm.calls[0]["user"]


def test_the_one_pager_marker_survives_a_model_that_drops_it(monkeypatch):
    no_marker = {k: v for k, v in DOC.items() if k != "_format"}
    monkeypatch.setattr(agent_mod, "_gemini_json", FakeLLM(no_marker))
    assert _revise("DOCUMENT", DOC)["content"]["_format"] == "one_pager"


# â”€â”€ presentation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_a_presentation_revision_carries_the_slide_limits_and_returns_a_deck(monkeypatch):
    revised = copy.deepcopy(DECK)
    revised["slides"][0]["subtitle"] = "A sharper subtitle"
    llm = FakeLLM(revised)
    monkeypatch.setattr(agent_mod, "_gemini_json", llm)
    monkeypatch.setattr(agent_mod, "_complete_presentation", lambda deck, ctx, q: deck)
    out = _revise("PRESENTATION", DECK, "Sharpen the first subtitle")
    assert out["type"] == "PRESENTATION" and out["content"]["slides"][0]["subtitle"] == "A sharper subtitle"
    assert "LENGTH LIMITS" in llm.calls[0]["system"] and "24 characters" in llm.calls[0]["system"]


def test_a_presentation_without_slides_is_rejected(monkeypatch):
    monkeypatch.setattr(agent_mod, "_gemini_json", FakeLLM({"title": "x"}, {"title": "x"}))
    with pytest.raises(RevisionError):
        _revise("PRESENTATION", DECK)


# â”€â”€ regenerate â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_regenerating_an_email_passes_the_signed_in_sender(monkeypatch):
    seen = {}

    def fake_run(**kw):
        seen.update(kw)
        from src.generation.content_agent.models import DeliverableContent
        return DeliverableContent(type=DeliverableType.EMAIL, format="json", content=EMAIL, validation_status="PASS",
                                  validation_issues=[])

    monkeypatch.setattr("src.generation.content_agent.revision.run_content_agent", fake_run)
    out = execute_revision(action="regenerate", deliverable_type="EMAIL", original_query="email for plant managers",
                           chunk_ids=["c1"], context_loader=_loader, sender={"name": "Asha Rao", "email": "a@x.com"})
    assert out["content"] == EMAIL and seen["sender"] == {"name": "Asha Rao", "email": "a@x.com"}
    assert seen["query"] == "email for plant managers"       # the original request, never the old draft


def test_the_instruction_is_required_for_every_type():
    for dtype in ("EMAIL", "DOCUMENT", "PRESENTATION"):
        with pytest.raises(RevisionError):
            _revise(dtype, EMAIL, "  ")


# â”€â”€ the API: a revised file is rebuilt, owned and downloadable â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

@pytest.fixture()
def server_module(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'rev.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.setenv("LINK_SIGNING_SECRET", "test-secret")
    import api.server as server
    from src.utils.rate_limit import get_rate_limiter

    get_rate_limiter().reset()
    server.app.dependency_overrides[server.get_current_uid] = lambda: "u1"
    yield server
    server.app.dependency_overrides.clear()
    get_rate_limiter().reset()


def _events(text):
    out = {}
    for block in text.split("\n\n"):
        lines = [ln for ln in block.splitlines() if ln and not ln.startswith(":")]
        if len(lines) >= 2 and lines[0].startswith("event:"):
            out[lines[0].split(":", 1)[1].strip()] = json.loads(lines[1].split(":", 1)[1].strip())
    return out


def test_revising_a_document_rebuilds_its_file_and_returns_the_link(server_module, monkeypatch):
    built = {}

    def fake_files(d_type, content, title, uid, say=None):
        built.update(d_type=d_type, content=content, title=title, uid=uid)
        return {"pptx_filename": None, "pptx_url": None, "docx_filename": "new.docx",
                "docx_url": "/api/links/download/new.docx", "drive": {"connected": False}}

    monkeypatch.setattr(server_module, "execute_revision", lambda **kw: {
        "type": "DOCUMENT", "format": "json", "content": DOC, "validation": {"status": "PASS", "issues": []}})
    monkeypatch.setattr(server_module, "_build_deliverable_files", fake_files)
    res = TestClient(server_module.app).post("/api/deliverable/revise", json={
        "session_id": "s-rev", "action": "revise", "deliverable_type": "DOCUMENT", "original_query": "a brief",
        "instruction": "shorter", "current_content": DOC, "chunk_ids": []})
    assert res.status_code == 200, res.text
    result = _events(res.text)["result"]
    assert result["files"]["docx_url"] == "/api/links/download/new.docx"
    assert result["deliverable"]["type"] == "DOCUMENT"
    assert built["d_type"] == "DOCUMENT" and built["title"] == "a brief" and built["uid"] == "u1"


def test_a_built_file_can_be_downloaded_by_its_owner_only(server_module):
    from src.storage.chat_store import record_artifact, user_owns_artifact
    assert not user_owns_artifact("u1", "deck_abc.pptx")
    record_artifact("u1", "deck_abc.pptx")
    record_artifact("u1", "deck_abc.pptx")                 # recording twice is harmless
    assert user_owns_artifact("u1", "deck_abc.pptx")
    assert not user_owns_artifact("someone-else", "deck_abc.pptx")
    client = TestClient(server_module.app)
    assert client.get("/api/links/download/deck_abc.pptx").status_code == 200
    server_module.app.dependency_overrides[server_module.get_current_uid] = lambda: "someone-else"
    assert client.get("/api/links/download/deck_abc.pptx").status_code == 404


def test_the_file_helper_records_ownership_and_survives_a_builder_failure(server_module, monkeypatch, tmp_path):
    from pathlib import Path
    from src.storage.chat_store import user_owns_artifact
    fake = tmp_path / "revised_doc.docx"
    fake.write_bytes(b"x")
    import src.output.docx_builder as dbld
    monkeypatch.setattr(dbld, "build_docx", lambda *a, **k: fake)
    monkeypatch.setattr("src.storage.drive_service.upload_deliverable_to_drive", lambda **k: None)
    out = server_module._build_deliverable_files("DOCUMENT", {"executive_summary": "x"}, "t", "u1")
    assert out["docx_filename"] == "revised_doc.docx" and out["docx_url"].endswith("revised_doc.docx")
    assert user_owns_artifact("u1", "revised_doc.docx")

    monkeypatch.setattr(dbld, "build_docx", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    failed = server_module._build_deliverable_files("DOCUMENT", {"executive_summary": "x"}, "t", "u1")
    assert failed["docx_filename"] is None and failed["docx_url"] is None      # content stays valid; no file

