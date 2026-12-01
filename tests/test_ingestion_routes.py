"""
tests/test_ingestion_routes.py

The administrator's knowledge-ingestion routes: who may use them, the Attach flow over HTTP (including a file with no header), starting a
run and being told it finished, and making a result live. The bucket and the child process are replaced by doubles; the routes, the
validator, the job manager and the run store are the real code.
"""
import json

import pytest

from src.ingestion import live_index, web_jobs
from src.ingestion.web_state import StateStore
from src.storage import ingestion_store
from tests.test_ingestion_web import BARE, FULL, MemStorage, fake_cli
from tests.test_use_case_requests import _client, server_module  # noqa: F401  (fixtures and helpers)


@pytest.fixture()
def bucket(server_module, monkeypatch, tmp_path):
    ingestion_store._INITIALISED.clear()
    storage = MemStorage({"sources/bfsi/a.md": b"x", "sources/digital-native/b.md": b"x"})
    state = StateStore(storage)
    monkeypatch.setattr(server_module, "_ingestion_state", lambda: state)
    server_module._INGESTION_JOBS.clear()
    server_module._INGESTION_JOBS["manager"] = web_jobs.JobManager(root=tmp_path, state_factory=lambda: state, sync=True,
                                                                   popen=fake_cli(tmp_path, 0))
    return storage


def admin(server_module):
    return _client(server_module, "admin-1")


ROUTES = [("get", "/api/admin/ingestion"), ("get", "/api/admin/ingestion/summary"), ("post", "/api/admin/ingestion/rollback"),
          ("post", "/api/admin/ingestion/pdf/convert"),
          ("post", "/api/admin/ingestion/run"), ("post", "/api/admin/ingestion/upload"), ("post", "/api/admin/ingestion/promote"),
          ("get", "/api/admin/ingestion/runs/1"), ("post", "/api/admin/ingestion/runs/1/seen")]


@pytest.mark.parametrize("method,path", ROUTES)
def test_only_the_administrator_can_use_the_ingestion_routes(server_module, bucket, method, path):
    for who in ("user-1", "user-2"):
        res = getattr(_client(server_module, who), method)(path, **({"json": {}} if method == "post" else {}))
        assert res.status_code == 403, (who, path, res.status_code)
    assert bucket.objects.keys() == {"sources/bfsi/a.md", "sources/digital-native/b.md"}                   # nothing was written


def test_the_status_lists_the_industries_the_admin_can_pick(server_module, bucket):
    body = admin(server_module).get("/api/admin/ingestion").json()
    assert [i["folder"] for i in body["industries"]] == ["bfsi", "digital-native"]
    assert body["running"] is None and body["candidate"] is None and body["unseen"] == 0 and "use-cases" in body["doc_types"]


def test_a_complete_file_lands_in_the_bucket(server_module, bucket):
    res = admin(server_module).post("/api/admin/ingestion/upload", json={"filename": "fraud.md", "industry": "BFSI", "text": FULL.decode()})
    assert res.status_code == 200 and res.json()["stored"] and res.json()["object_name"] == "sources/bfsi/fraud.md"
    assert bucket.objects["sources/bfsi/fraud.md"] == FULL


def test_a_file_without_a_header_asks_then_lands_with_the_confirmed_header(server_module, bucket):
    first = admin(server_module).post("/api/admin/ingestion/upload", json={"filename": "airline_use_cases.md", "industry": "Digital Native",
                                                                           "text": BARE.decode()})
    body = first.json()
    assert first.status_code == 200 and body["stored"] is False and body["needs_header"] is True
    assert "title" in body["missing"] and body["suggested"]["title"] == "Airline Revenue Use Cases"
    assert "sources/digital-native/airline_use_cases.md" not in bucket.objects                          # nothing stored yet
    second = admin(server_module).post("/api/admin/ingestion/upload", json={
        "filename": "airline_use_cases.md", "industry": "Digital Native", "text": BARE.decode(),
        "header": {**body["suggested"], "tags": "airline, pricing"}})
    assert second.status_code == 200 and second.json()["stored"] and "title" in second.json()["header_added"]
    stored = bucket.objects["sources/digital-native/airline_use_cases.md"].decode()
    assert stored.startswith("---\nindustry: Digital Native\n") and "## Dynamic pricing" in stored


def test_a_pdf_or_a_duplicate_is_refused_with_a_reason(server_module, bucket):
    pdf = admin(server_module).post("/api/admin/ingestion/upload", json={"filename": "x.pdf", "industry": "bfsi", "text": "%PDF"})
    assert pdf.status_code == 400 and "Only Markdown" in pdf.json()["detail"]
    dup = admin(server_module).post("/api/admin/ingestion/upload", json={"filename": "a.md", "industry": "bfsi", "text": FULL.decode()})
    assert dup.status_code == 400 and "already exists" in dup.json()["detail"] and bucket.objects["sources/bfsi/a.md"] == b"x"
    ok = admin(server_module).post("/api/admin/ingestion/upload", json={"filename": "a.md", "industry": "bfsi", "text": FULL.decode(), "replace": True})
    assert ok.status_code == 200 and ok.json()["replaced"] is True


PDF_BYTES = b"%PDF-1.4\n% a stand-in; the converter is replaced in these tests\n"


def _b64(data: bytes) -> str:
    import base64
    return base64.b64encode(data).decode()


def test_a_pdf_is_converted_to_a_draft_nothing_is_stored(server_module, bucket, monkeypatch):
    from src.ingestion import pdf_to_markdown as p2m
    seen = {}

    def fake_convert(data, filename, industry_label=""):
        seen.update(data=data, filename=filename, label=industry_label)
        return {"markdown": "# Fraud\n\n## Summary\ntext\n", "header": {"title": "Fraud", "doc_type": "use-cases", "primary_audience": "Sales", "tags": [],
                                                                         "last_updated": "2026-11-18"},
                "fidelity": {"status": "ok", "precision": 1.0, "coverage": 1.0, "unsupported_numbers": [], "unknown_words": [], "reasons": []},
                "pages": 6, "retried": False}
    monkeypatch.setattr(p2m, "convert", fake_convert)
    before = dict(bucket.objects)
    res = admin(server_module).post("/api/admin/ingestion/pdf/convert", json={"filename": "FIN-001_Fraud.pdf", "industry": "BFSI", "pdf_b64": _b64(PDF_BYTES)})
    body = res.json()
    assert res.status_code == 200 and body["markdown_filename"] == "FIN-001_Fraud.md" and body["industry"] == "bfsi"
    assert body["fidelity"]["status"] == "ok" and body["header"]["doc_type"] == "use-cases" and body["pages"] == 6
    assert seen["data"] == PDF_BYTES and seen["filename"] == "FIN-001_Fraud.pdf"
    assert bucket.objects == before                                              # converting stores nothing


def test_a_bad_pdf_request_is_refused_with_a_reason(server_module, bucket, monkeypatch):
    from src.ingestion import pdf_to_markdown as p2m
    post = lambda **kw: admin(server_module).post("/api/admin/ingestion/pdf/convert", json={"industry": "bfsi", **kw})
    assert "ending in .pdf" in post(filename="notes.md", pdf_b64=_b64(PDF_BYTES)).json()["detail"]
    assert "ending in .pdf" in post(filename="../x.pdf", pdf_b64=_b64(PDF_BYTES)).json()["detail"]
    assert "bad encoding" in post(filename="x.pdf", pdf_b64="@@not base64@@").json()["detail"]

    def failing(data, filename, industry_label=""):
        raise p2m.PdfError("The PDF is password protected.")
    monkeypatch.setattr(p2m, "convert", failing)
    bad = post(filename="x.pdf", pdf_b64=_b64(PDF_BYTES))
    assert bad.status_code == 400 and "password protected" in bad.json()["detail"]


def test_the_approved_draft_is_stored_as_markdown_and_the_original_pdf_is_kept_outside_sources(server_module, bucket):
    res = admin(server_module).post("/api/admin/ingestion/upload", json={
        "filename": "FIN-001_Fraud.md", "industry": "BFSI", "text": FULL.decode(), "original_pdf_name": "FIN-001_Fraud.pdf", "original_pdf_b64": _b64(PDF_BYTES)})
    body = res.json()
    assert res.status_code == 200 and body["stored"] and body["object_name"] == "sources/bfsi/FIN-001_Fraud.md"
    assert body["original_stored"] == "originals/bfsi/FIN-001_Fraud.pdf" and bucket.objects["originals/bfsi/FIN-001_Fraud.pdf"] == PDF_BYTES
    assert not any(k.startswith("sources/") and k.endswith(".pdf") for k in bucket.objects)       # the pipeline never sees a PDF


def test_a_reference_copy_that_is_not_a_pdf_is_dropped_but_the_document_is_still_stored(server_module, bucket):
    res = admin(server_module).post("/api/admin/ingestion/upload", json={
        "filename": "ok.md", "industry": "bfsi", "text": FULL.decode(), "original_pdf_name": "evil.pdf", "original_pdf_b64": _b64(b"<html>not a pdf</html>")})
    assert res.status_code == 200 and res.json()["stored"] and "original_stored" not in res.json()
    assert "originals/bfsi/evil.pdf" not in bucket.objects


def test_a_run_finishes_and_the_admin_is_told_until_they_look(server_module, bucket):
    res = admin(server_module).post("/api/admin/ingestion/run", json={"mode": "apply"})
    assert res.status_code == 202 and res.json()["id"]
    summary = admin(server_module).get("/api/admin/ingestion/summary").json()
    assert summary == {**summary, "running": False, "unseen": 1, "candidate_ready": True}                # the notification
    assert summary["latest"]["result"].startswith("APPLIED") and summary["latest"]["summary"]["chunks"]["new"] == 11
    run_pk = res.json()["id"]
    detail = admin(server_module).get(f"/api/admin/ingestion/runs/{run_pk}").json()
    assert "result: APPLIED" in detail["report"] and detail["candidate_ready"]
    assert admin(server_module).post(f"/api/admin/ingestion/runs/{run_pk}/seen").json() == {"id": run_pk, "seen": True}
    assert admin(server_module).get("/api/admin/ingestion/summary").json()["unseen"] == 0
    assert bucket.exists("ingestion/candidates/20261118_101500.tar.gz")


def test_a_second_apply_is_refused_while_a_result_waits_to_be_made_live(server_module, bucket):
    admin(server_module).post("/api/admin/ingestion/run", json={"mode": "apply"})
    again = admin(server_module).post("/api/admin/ingestion/run", json={"mode": "apply"})
    assert again.status_code == 409 and "waiting to be made live" in again.json()["detail"]
    assert admin(server_module).post("/api/admin/ingestion/run", json={"mode": "delete"}).status_code == 422


def test_unknown_runs_are_404(server_module, bucket):
    assert admin(server_module).get("/api/admin/ingestion/runs/999").status_code == 404
    assert admin(server_module).post("/api/admin/ingestion/runs/999/seen").status_code == 404
    assert admin(server_module).post("/api/admin/ingestion/promote", json={"run_pk": 999}).status_code == 404


def test_making_a_result_live_records_it_and_a_refusal_is_a_clear_400(server_module, bucket, monkeypatch):
    pk = admin(server_module).post("/api/admin/ingestion/run", json={"mode": "apply"}).json()["id"]
    monkeypatch.setattr(live_index, "promote", lambda run_id, state, who="", retired=0: {"run_id": run_id, "points": 1536, "promoted_by": who})
    res = admin(server_module).post("/api/admin/ingestion/promote", json={"run_pk": pk})
    assert res.status_code == 200 and res.json()["live"]["run_id"] == "20261118_101500"
    assert res.json()["live"]["promoted_by"] == "vaishnavi.n@econz.net"                  # who made it live is recorded (the admin's email)
    run = ingestion_store.get_run(pk)
    assert run["promoted_at"] and not run["candidate_ready"]
    assert admin(server_module).post("/api/admin/ingestion/promote", json={"run_pk": pk}).status_code == 404       # no longer waiting

    pk2 = ingestion_store.create_run("apply", "a")
    ingestion_store.finish_run(pk2, status="succeeded", result="APPLIED (candidate index ready)", exit_code=0, candidate_key="k", candidate_points=5)
    ingestion_store.set_run_id(pk2, "r2")

    def refuse(run_id, state, who="", retired=0):
        raise live_index.PromotionError("The candidate has fewer points than the live index.")
    monkeypatch.setattr(live_index, "promote", refuse)
    bad = admin(server_module).post("/api/admin/ingestion/promote", json={"run_pk": pk2})
    assert bad.status_code == 400 and "fewer points" in bad.json()["detail"] and ingestion_store.get_run(pk2)["candidate_ready"]


def test_rolling_back_makes_the_run_waiting_again(server_module, bucket, monkeypatch):
    pk = admin(server_module).post("/api/admin/ingestion/run", json={"mode": "apply"}).json()["id"]
    ingestion_store.mark_promoted(pk, "a")
    monkeypatch.setattr(live_index, "rollback", lambda state, who="": {"undone": "20261118_101500", "now": "image"})
    res = admin(server_module).post("/api/admin/ingestion/rollback")
    assert res.status_code == 200 and res.json() == {"undone": "20261118_101500", "now": "image"}
    assert ingestion_store.get_run(pk)["candidate_ready"]

    def nothing(state, who=""):
        raise live_index.PromotionError("Nothing to roll back")
    monkeypatch.setattr(live_index, "rollback", nothing)
    assert admin(server_module).post("/api/admin/ingestion/rollback").status_code == 400


def test_the_status_counts_the_markdown_documents_in_the_bucket(server_module, bucket):
    bucket.objects["sources/bfsi/notes.txt"] = b"not markdown"                    # only .md files are ingested
    bucket.objects["originals/bfsi/a.pdf"] = b"%PDF-"                             # and only under sources/
    body = admin(server_module).get("/api/admin/ingestion").json()
    assert body["documents"] == 2                                                 # a.md and b.md


def test_the_status_says_when_the_live_index_was_published_and_by_whom(server_module, bucket, monkeypatch):
    monkeypatch.setattr(live_index, "live_status", lambda state=None: {"source": "candidate", "run_id": "r1", "points": 1535, "path": "x"})
    StateStore(bucket).write_pointer({"run_id": "r1", "source": "candidate", "promoted_at": "2026-11-24T10:00:00+00:00",
                                      "promoted_by": "vaishnavi.n@econz.net", "points": 1535})
    live = admin(server_module).get("/api/admin/ingestion").json()["live"]
    assert live["promoted_at"].startswith("2026-11-24") and live["promoted_by"] == "vaishnavi.n@econz.net"


def test_the_status_still_loads_when_the_bucket_cannot_be_counted(server_module, bucket, monkeypatch):
    monkeypatch.setattr(bucket, "count_objects", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bucket down")), raising=False)
    body = admin(server_module).get("/api/admin/ingestion").json()
    assert body["documents"] is None and [i["folder"] for i in body["industries"]] == ["bfsi", "digital-native"]
