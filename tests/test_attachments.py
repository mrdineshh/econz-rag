"""
tests/test_attachments.py

Files attached in the chat box are read into text, validated, and enter the pipeline as cited evidence, so
a generated use case is built from the user's own material (and not from unrelated library documents).
"""
import base64
import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.attachments import extract as extract_mod
from src.attachments.evidence import (
    ATTACHMENT_DOC_TYPE, attachment_digest, attachments_to_items, is_attachment, merge_attachments,
)
from src.attachments.extract import MAX_CHARS_PER_FILE, AttachmentError, extract_attachment
from src.generation.intent_classifier import IntentType
from src.generation.prompt_builder_v2 import build_prompt
from src.generation.render_markdown import generated_use_case_notice
from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage
from src.storage.chat_store import init_chat_tables

BRIEF = (
    "Digital Campus on Google Cloud 4.0 gives every student and faculty member Gemini Enterprise for Education, "
    "Workspace for Education and hands-on labs. 71% of business leaders would hire a less experienced candidate "
    "with AI skills."
)


def _library_item(chunk_id="L1", doc_id="CLD-002"):
    return EvidenceItem(
        chunk_id=chunk_id, document_id=doc_id, content="Assess workloads and build a migration roadmap.",
        industry="cloud", doc_type="use-cases", chunk_type="use_case", document_title="Cloud Migration",
        section="Overview", section_heading_original="Overview", source_uri="", source_relative_path="",
        content_hash="", chunk_content_hash="", qdrant_score=0.5, rerank_score=None, retrieval_score=0.5,
        retrieval_rank=1,
    )


def _pkg(items):
    return EvidencePackage(
        query="q", filters=None, top_k=10, top_n=10, items=items, candidate_count=len(items),
        deduplicated_count=len(items), hydrated_count=len(items), mismatched_chunk_ids=[],
        final_count=len(items), retrieval_latency_ms=0.0, reranking_latency_ms=0.0, total_latency_ms=0.0,
        source_chunk_ids=[i.chunk_id for i in items],
    )


# ── Reading files ─────────────────────────────────────────────────────────────

def test_plain_text_and_markdown_are_decoded():
    att = extract_attachment("brief.md", "# Program\nStudents learn on Gemini.".encode("utf-8"))
    assert att.kind == "text" and "Students learn on Gemini." in att.text


def test_docx_text_and_tables_are_read():
    from docx import Document

    doc = Document()
    doc.add_paragraph("Campus AI programme overview")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Metric", "71%"
    buf = io.BytesIO()
    doc.save(buf)
    att = extract_attachment("plan.docx", buf.getvalue())
    assert att.kind == "docx" and "Campus AI programme overview" in att.text and "Metric | 71%" in att.text


def test_pptx_slides_and_notes_are_read():
    from pptx import Presentation

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "DCGC 4.0"
    slide.placeholders[1].text = "Hands-on AI at scale"
    slide.notes_slide.notes_text_frame.text = "Mention the AI Centre of Excellence"
    buf = io.BytesIO()
    prs.save(buf)
    att = extract_attachment("deck.pptx", buf.getvalue())
    assert att.kind == "pptx"
    assert "[Slide 1]" in att.text and "DCGC 4.0" in att.text and "Hands-on AI at scale" in att.text
    assert "AI Centre of Excellence" in att.text


def test_an_email_message_keeps_who_said_what():
    eml = b"From: dean@college.edu\nTo: sales@econz.com\nSubject: AI skilling\n\nWe want every student AI-ready."
    att = extract_attachment("msg.eml", eml)
    assert att.kind == "email" and "From: dean@college.edu" in att.text and "AI-ready" in att.text


def test_html_scripts_are_dropped():
    att = extract_attachment("page.html", b"<html><script>evil()</script><p>Visible text</p></html>")
    assert "Visible text" in att.text and "evil" not in att.text


def test_an_image_is_read_by_the_model(monkeypatch):
    seen = {}

    def fake_read(data, mime):
        seen["mime"] = mime
        return "Slide: Hands-on AI at scale"

    monkeypatch.setattr(extract_mod, "_gemini_read", fake_read)
    att = extract_attachment("slide.PNG", b"\x89PNG....")
    assert att.kind == "image" and att.text == "Slide: Hands-on AI at scale" and seen["mime"] == "image/png"


@pytest.mark.parametrize("name,data,fragment", [
    ("notes.exe", b"MZ", "not supported"),
    ("empty.txt", b"", "empty"),
    ("blank.txt", b"   \n  ", "No readable content"),
    ("broken.docx", b"not a zip", "could not be read"),
])
def test_unreadable_files_give_a_clear_message(name, data, fragment):
    with pytest.raises(AttachmentError) as err:
        extract_attachment(name, data)
    assert fragment in str(err.value)


def test_files_over_the_size_limit_are_refused():
    with pytest.raises(AttachmentError, match="larger than"):
        extract_attachment("big.txt", b"x" * (extract_mod.MAX_FILE_BYTES + 1))


def test_long_files_are_cut_and_flagged():
    att = extract_attachment("long.txt", ("word " * 10000).encode())
    assert len(att.text) == MAX_CHARS_PER_FILE and att.truncated


# ── Evidence ──────────────────────────────────────────────────────────────────

def test_attachments_become_cited_evidence_items():
    items = attachments_to_items([{"name": "dcgc.pptx", "text": BRIEF}, {"name": "msg.txt", "text": "Hello"}])
    assert [i.chunk_id for i in items] == ["ATT-1-1", "ATT-2-1"]
    assert all(is_attachment(i) and i.doc_type == ATTACHMENT_DOC_TYPE for i in items)
    assert items[0].document_title == "dcgc.pptx" and items[0].content == BRIEF
    assert items[0].qdrant_score == 1.0                       # never filtered out as a weak match


def test_long_text_is_split_without_losing_anything():
    text = "\n\n".join(f"Paragraph {n}. " + "word " * 120 for n in range(12))
    items = attachments_to_items([{"name": "long.txt", "text": text}])
    assert len(items) > 1 and len({i.chunk_id for i in items}) == len(items)
    assert all(len(i.content) <= 1800 for i in items)
    assert "Paragraph 11." in items[-1].content


def test_empty_attachments_make_no_items():
    assert attachments_to_items(None) == []
    assert attachments_to_items([{"name": "x", "text": "  "}]) == []


def test_merge_puts_attachments_first_and_keeps_only_relevant_library_documents():
    att = attachments_to_items([{"name": "dcgc.pptx", "text": BRIEF}])
    pkg = _pkg([_library_item("L1", "CLD-002"), _library_item("L2", "CLD-010")])
    kept = merge_attachments(pkg, att, {"CLD-010"})
    assert [i.chunk_id for i in kept.items] == ["ATT-1-1", "L2"]
    assert kept.final_count == 2 and kept.source_chunk_ids == ["ATT-1-1", "L2"]
    assert [i.chunk_id for i in merge_attachments(pkg, att, set()).items] == ["ATT-1-1"]   # nothing relevant
    assert len(merge_attachments(pkg, att, None).items) == 3                                # None keeps all


def test_digest_names_the_files():
    assert attachment_digest([{"name": "dcgc.pptx", "text": BRIEF}], limit=40).startswith("[dcgc.pptx] Digital Campus")


# ── Prompt and notice ─────────────────────────────────────────────────────────

def test_prompt_anchors_the_use_case_to_the_users_material():
    att = attachments_to_items([{"name": "dcgc.pptx", "text": BRIEF}])
    system, user, ids = build_prompt("create a use case around this", _pkg(att), IntentType.CROSS_DOMAIN_SYNTHESIS)
    assert "USER-SUPPLIED MATERIAL" in system and "Never copy an unrelated" in system
    assert 'id="ATT-1-1"' in user and "Digital Campus on Google Cloud" in user and ids == ["ATT-1-1"]


def test_prompt_without_attachments_is_unchanged():
    system, _, _ = build_prompt("q", _pkg([_library_item()]), IntentType.CROSS_DOMAIN_SYNTHESIS)
    assert "USER-SUPPLIED MATERIAL" not in system


def test_notice_says_the_use_case_came_from_the_attachment():
    items = attachments_to_items([{"name": "dcgc.pptx", "text": BRIEF}]) + [_library_item()]
    line = generated_use_case_notice(None, items, {"ATT-1-1", "L1"}, "Generated use case", "From the knowledge base.")
    assert "drafted from the material you attached" in line and "From the knowledge base." not in line
    assert "Based on your attachment: dcgc.pptx." in line and "Built from: Overview." in line


# ── API ───────────────────────────────────────────────────────────────────────

@pytest.fixture()
def server_module(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'attach.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    monkeypatch.setattr("src.retrieval.reranker._get_model", lambda: None)
    monkeypatch.setattr("src.utils.gemini_client.get_gemini_client", lambda: None)
    init_chat_tables()
    import api.server as server

    server.app.dependency_overrides[server.get_current_uid] = lambda: "u1"
    yield server
    server.app.dependency_overrides.clear()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def test_extract_endpoint_returns_the_text(server_module):
    res = TestClient(server_module.app).post(
        "/api/attachments/extract", json={"name": "brief.txt", "data_b64": _b64(BRIEF.encode())}
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["name"] == "brief.txt" and body["text"] == BRIEF and body["kind"] == "text" and not body["truncated"]


def test_extract_endpoint_rejects_bad_input_with_a_readable_message(server_module):
    client = TestClient(server_module.app)
    bad = client.post("/api/attachments/extract", json={"name": "a.txt", "data_b64": "***not base64***"})
    assert bad.status_code == 400
    unsupported = client.post("/api/attachments/extract", json={"name": "a.exe", "data_b64": _b64(b"MZ")})
    assert unsupported.status_code == 422 and "not supported" in unsupported.json()["detail"]


def test_attachments_reach_the_pipeline_on_both_generate_routes(server_module, monkeypatch):
    captured = {}

    def fake_turn(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr(server_module, "process_conversation_turn", fake_turn)
    client = TestClient(server_module.app, raise_server_exceptions=False)
    client.post("/api/generate", json={
        "query": "create a use case around this", "session_id": "s1",
        "attachments": [{"name": "dcgc.pptx", "text": BRIEF}],
    })
    assert captured["attachments"] == [{"name": "dcgc.pptx", "text": BRIEF}]


def test_any_answer_citing_an_attached_file_carries_the_generated_notice(server_module, monkeypatch):
    # e.g. a shortened rework of a drafted use case: its intent is a plain lookup, but it is still a draft.
    from src.conversation.conversation_models import ConversationResponse, ResolvedQuery, TurnIntent
    from src.generation.response_models import CitedClaim, EvidenceLevel, GroundedResponse, GroundedSection

    item = attachments_to_items([{"name": "dcgc.pptx", "text": BRIEF}])[0]
    grounded = GroundedResponse(
        query="make it shorter", intent="FACTUAL_LOOKUP",
        sections=[GroundedSection(label="DCGC", claims=[
            CitedClaim(text="Students learn on Gemini.", level=EvidenceLevel.FACT, chunk_ids=[item.chunk_id])])],
        is_grounded=True, out_of_scope=False, chunk_ids_used=[item.chunk_id],
        evidence_summary={"FACT": 1, "DERIVED": 0, "UNSUPPORTED": 0, "total": 1},
        generation_model="fake", generation_latency_ms=1.0,
    )
    resolved = ResolvedQuery(original_user_query="make it shorter", standalone_query="x", turn_intent=TurnIntent.CONTINUE_PREVIOUS)
    conv = ConversationResponse(
        conversation_id="c", turn_id=2, user_query="make it shorter", resolved_query=resolved,
        grounded_response=grounded, evidence_package=_pkg([item]),
    )
    monkeypatch.setattr(server_module, "process_conversation_turn", lambda **kw: conv)
    res = TestClient(server_module.app).post("/api/generate", json={"query": "make it shorter", "session_id": "s9"})
    body = res.json()
    assert res.status_code == 200, res.text
    assert body["status_badge"] == "Generated use case"
    assert body["response"]["user_facing"]["formatted_markdown"].startswith("> **Generated use case.**")
    assert "Based on your attachment: dcgc.pptx." in body["response"]["user_facing"]["formatted_markdown"]


def test_oversized_attachment_payloads_are_rejected(server_module):
    client = TestClient(server_module.app)
    too_many = [{"name": f"f{n}.txt", "text": "x"} for n in range(6)]
    assert client.post("/api/generate", json={"query": "q", "attachments": too_many}).status_code == 422
    too_big = [{"name": f"f{n}.txt", "text": "x" * 20000} for n in range(4)]   # 80k > 60k in total
    assert client.post("/api/generate", json={"query": "q", "attachments": too_big}).status_code == 422
