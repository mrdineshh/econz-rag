"""
tests/test_scope_gate.py

A request for a use case the library does not cover is refused (contact the administrator) instead of being
composed from unrelated documents; a covered / adjacent one goes on with only the relevant documents.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generation import scope_gate
from src.generation.scope_gate import (
    ScopeVerdict, check_scope, keep_relevant, needs_scope_check, out_of_scope_response,
)
from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage

DCGC_QUERY = "Create a use case for Digital Campus on Google Cloud 4.0 to make students and faculty AI-ready"


def _item(chunk_id, doc_id, title="CLD-002 Cloud Migration"):
    return EvidenceItem(
        chunk_id=chunk_id, document_id=doc_id, content="Assess workloads and build a migration roadmap.",
        industry="cloud", doc_type="use-cases", chunk_type="body", document_title=title, section="Overview",
        section_heading_original="Overview", source_uri="", source_relative_path="", content_hash="",
        chunk_content_hash="", qdrant_score=0.5, rerank_score=None, retrieval_score=0.5, retrieval_rank=1,
    )


def _pkg(items):
    return EvidencePackage(
        query="q", filters=None, top_k=10, top_n=10, items=items, candidate_count=len(items),
        deduplicated_count=len(items), hydrated_count=len(items), mismatched_chunk_ids=[],
        final_count=len(items), retrieval_latency_ms=0.0, reranking_latency_ms=0.0, total_latency_ms=0.0,
        source_chunk_ids=[i.chunk_id for i in items],
    )


def _fake_client(monkeypatch, text=None, error=None):
    class _Models:
        def generate_content(self, **kwargs):
            if error:
                raise error
            return SimpleNamespace(text=text)

    import src.utils.gemini_client as gc
    monkeypatch.setattr(gc, "get_gemini_client", lambda: SimpleNamespace(models=_Models()))


def test_dcgc_request_with_unrelated_cloud_docs_is_out_of_scope(monkeypatch):
    _fake_client(monkeypatch, '{"request_subject": "AI skilling for campuses", "relevant_doc_ids": [], '
                              '"verdict": "NONE", "reasoning": "Docs are about cloud migration, not education."}')
    verdict = check_scope(DCGC_QUERY, [_item("c1", "d1"), _item("c2", "d2")])
    assert verdict.out_of_scope
    assert verdict.relevant_doc_ids == []


def test_covered_request_keeps_only_relevant_documents(monkeypatch):
    _fake_client(monkeypatch, '```json\n{"request_subject": "x", "relevant_doc_ids": ["d1", "ghost"], '
                              '"verdict": "COVERED", "reasoning": "d1 matches."}\n```')
    items = [_item("c1", "d1"), _item("c2", "d2"), _item("c3", "d1")]
    verdict = check_scope("migration roadmap", items)
    assert verdict.verdict == "COVERED"
    assert verdict.relevant_doc_ids == ["d1"]          # unknown ids are dropped
    kept = keep_relevant(_pkg(items), verdict)
    assert [i.chunk_id for i in kept.items] == ["c1", "c3"]
    assert kept.final_count == 2 and kept.source_chunk_ids == ["c1", "c3"]


def test_covered_verdict_naming_no_document_is_treated_as_out_of_scope(monkeypatch):
    _fake_client(monkeypatch, '{"verdict": "ADJACENT", "relevant_doc_ids": [], "reasoning": "vague"}')
    assert check_scope("anything", [_item("c1", "d1")]).out_of_scope


def test_gate_fails_open_when_the_model_call_fails(monkeypatch):
    _fake_client(monkeypatch, error=RuntimeError("boom"))
    verdict = check_scope("anything", [_item("c1", "d1")])
    assert verdict.verdict == "SKIPPED" and not verdict.out_of_scope


def test_no_evidence_is_out_of_scope_without_a_model_call():
    assert check_scope("anything", []).out_of_scope


def test_out_of_scope_response_points_to_the_administrator(monkeypatch):
    monkeypatch.setenv("SCOPE_GATE_ADMIN_CONTACT", "admin@econz.net")
    resp = out_of_scope_response(DCGC_QUERY, ScopeVerdict("NONE", reasoning="not covered"))
    text = resp.sections[0].claims[0].text
    assert resp.out_of_scope and not resp.is_grounded and resp.chunk_ids_used == []
    assert "administrator" in text and "admin@econz.net" in text
    assert resp.error.startswith("LIMITATION")           # the server then adds no extra guidance text


@pytest.mark.parametrize("message", [
    "Create a use case for Digital Campus on Google Cloud (DCGC) 4.0 for students and faculty.",
    "Can you create a use case around this?",
    "Give me a use case for hospital triage",
    "design a solution for airport baggage handling",
    "I need a new proposal for a retail chain",
])
def test_asking_for_something_new_is_checked_whatever_the_planner_decided(message):
    # Seen live: the planner filed the DCGC request under the Cloud industry (a plain lookup) because it says
    # "Google Cloud", so the gate never ran and the user got "the evidence does not contain...".
    assert needs_scope_check(SimpleNamespace(target_domain=""), "SEMANTIC", "use_cases", message)


@pytest.mark.parametrize("message", [
    "Show me the use cases for retail",
    "list all the use cases on manufacturing industry.",
    "What is a use case?",
    "What fraud detection capabilities does Econz have for BFSI?",
    "explain the use cases in brief",
])
def test_looking_up_existing_content_is_not_checked(message):
    assert not needs_scope_check(SimpleNamespace(target_domain=""), "SEMANTIC", "use_cases", message)


def test_only_synthesis_requests_are_checked(monkeypatch):
    monkeypatch.delenv("SCOPE_GATE", raising=False)
    plain = SimpleNamespace(target_domain="")
    assert needs_scope_check(plain, "SYNTHESIS", "synthesis")
    assert needs_scope_check(SimpleNamespace(target_domain="education"), "SEMANTIC", "")
    assert not needs_scope_check(plain, "SEMANTIC", "use_cases")
    monkeypatch.setenv("SCOPE_GATE", "false")
    assert not needs_scope_check(plain, "SYNTHESIS", "synthesis")
