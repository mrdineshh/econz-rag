"""
tests/test_publish_and_profile.py

Automatic publishing after an ingestion, search never answering from content that is not published yet, caches forgotten when a new
library goes live, the profile role, how a request is labelled for the person who made it, and the .txt / .pptx converters.
"""
import io
import sqlite3

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from src.ingestion import docx_to_markdown as d2m
from src.ingestion import live_index, qdrant_indexer as qi, web_jobs
from src.ingestion.web_state import StateStore
from src.retrieval import lexical, retrieval_pipeline as rp
from src.storage import ingestion_store, request_store
from tests.test_ingestion_web import MemStorage, fake_cli
from tests.test_use_case_requests import _client, server_module  # noqa: F401


@pytest.fixture()
def jobs(server_module, monkeypatch, tmp_path):
    ingestion_store._INITIALISED.clear()
    state = StateStore(MemStorage({"sources/bfsi/a.md": b"x"}))
    monkeypatch.setattr(server_module, "_ingestion_state", lambda: state)
    server_module._INGESTION_JOBS.clear()
    server_module._INGESTION_JOBS["manager"] = web_jobs.JobManager(root=tmp_path, state_factory=lambda: state, sync=True,
                                                                   popen=fake_cli(tmp_path, 0))
    published = []
    monkeypatch.setattr(live_index, "promote", lambda run_id, st, who="", retired=0: published.append(who) or {"run_id": run_id})
    return published


def _start(server_module, **body):
    res = _client(server_module, "admin-1").post("/api/admin/ingestion/run", json={"mode": "apply", **body})
    assert res.status_code == 202, res.text
    return ingestion_store.get_run(res.json()["id"])


def test_an_ingestion_asked_to_publish_is_published_when_it_succeeds(server_module, jobs):
    run = _start(server_module, publish=True)
    assert jobs == ["vaishnavi.n@econz.net"] and run["promoted_at"] and not run["candidate_ready"]


def test_without_that_request_the_result_waits_for_the_administrator(server_module, jobs):
    run = _start(server_module)
    assert jobs == [] and run["candidate_ready"] and not run["promoted_at"]


def test_a_refused_publish_leaves_the_result_waiting(server_module, jobs, monkeypatch):
    def refuse(*a, **k):
        raise live_index.PromotionError("The candidate has fewer points than the live index.")
    monkeypatch.setattr(live_index, "promote", refuse)
    run = _start(server_module, publish=True)
    assert run["status"] == "succeeded" and run["candidate_ready"] and not run["promoted_at"]


def test_a_chunk_that_is_not_in_the_live_index_is_not_answered_from():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE chunks (chunk_id TEXT)")
    db.executemany("INSERT INTO chunks VALUES (?)", [("published",), ("waiting",)])
    index = QdrantClient(":memory:")
    qi.ensure_qdrant_collection(index, "c", 4)
    index.upsert("c", [PointStruct(id=qi.chunk_id_to_point_id("published"), vector=[1, 0, 0, 0], payload={"chunk_id": "published"})])
    # "older" is not in the chunks table at all (content kept elsewhere): left as it was
    assert rp._not_yet_published(db, ["published", "waiting", "older"], index, "c") == {"waiting"}
    assert rp._not_yet_published(db, ["waiting"], None, "c") == set()                          # no index to ask: nothing held back
    assert rp._not_yet_published(sqlite3.connect(":memory:"), ["waiting"], index, "c") == set()  # no table: nothing held back


def test_publishing_forgets_what_was_cached_about_the_old_library():
    from src.retrieval import capability_retriever, email_template_retriever, library_catalog
    lexical._cache.update(index="old", stamp=(1, 1), checked=99.0)
    library_catalog._cache["use-cases"] = [{}]
    capability_retriever._INDUSTRY_CACHE.update(industries=["Old"], timestamp=9e12)
    email_template_retriever._CACHED_MANIFEST = [{}]
    live_index._forget_library_caches()
    assert lexical._cache["index"] is None and not library_catalog._cache
    assert capability_retriever._INDUSTRY_CACHE["industries"] == [] and email_template_retriever._CACHED_MANIFEST is None


def test_each_person_has_their_own_role_and_it_never_makes_them_an_administrator(server_module):
    asha, ravi = _client(server_module, "user-1"), _client(server_module, "user-2")
    assert asha.get("/api/profile").json() == {"job_role": ""}
    assert asha.put("/api/profile", json={"job_role": "  Account   Executive "}).json() == {"job_role": "Account Executive"}
    assert asha.put("/api/profile", json={"job_role": "admin"}).status_code == 200
    assert asha.get("/api/profile").json() == {"job_role": "admin"} and ravi.get("/api/profile").json() == {"job_role": ""}
    assert asha.get("/api/admin/requests").status_code == 403
    assert len(asha.put("/api/profile", json={"job_role": "x" * 150}).json()["job_role"]) == 80


def test_my_requests_says_how_each_one_was_logged(server_module):
    request_store.record_request("user-1", "asha@econz.net", "Asha", "claims triage use case for insurers", "declined")
    request_store.submit_material("user-1", "asha@econz.net", "Asha", "cold chain route planning", "brief", "note.txt", "the details")
    sources = {r["request"]: r["source"] for r in request_store.my_requests("user-1")}
    assert sources["claims triage use case for insurers"] == "automatic" and sources["cold chain route planning"] == "sent"


def test_a_text_file_becomes_a_source_with_a_section():
    out = d2m.convert_txt(b"Pulse tracks work, approvals and time for every team in one place.", "pulse_notes.txt")
    assert out["markdown"].startswith("# pulse notes\n\n## pulse notes\n") and out["fidelity"]["status"] == "ok"
    with pytest.raises(d2m.DocError, match="almost no text"):
        d2m.convert_txt(b"hi", "a.txt")


def test_a_presentation_becomes_one_section_per_slide():
    from pptx import Presentation
    deck = Presentation()
    for title, body in (("Capabilities", "Tracks work and approvals"), ("Rollout", "Two weeks per department")):
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
    buffer = io.BytesIO()
    deck.save(buffer)
    out = d2m.convert_pptx(buffer.getvalue(), "pulse-overview.pptx")
    assert "## Capabilities\n\n- Tracks work and approvals" in out["markdown"] and "## Rollout" in out["markdown"] and out["pages"] == 2
    with pytest.raises(d2m.DocError, match="Save As"):
        d2m.convert_pptx(b"\xd0\xcf\x11\xe0old", "a.pptx")
