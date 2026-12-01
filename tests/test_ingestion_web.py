"""
tests/test_ingestion_web.py

Knowledge ingestion from the admin panel: the Attach check (including a file with no header), the bucket-backed state, the run store,
the background job, the live swap of an ingested index (on REAL embedded Qdrant folders) and the admin routes.

The bucket is replaced by a dict-backed double of the same four operations. Everything else is the real code.
"""
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.ingestion import live_index, web_jobs, web_sources
from src.ingestion.web_state import StateStore
from src.storage import ingestion_store

KNOWN = ["ai_genai", "bfsi", "digital-native", "healthcare", "it-ites", "retail"]
LABELS = {"digital-native": "Digital Native", "ai_genai": "AI & GenAI", "bfsi": "BFSI"}


class MemStorage:
    """The bucket: names to bytes."""

    def __init__(self, objects=None):
        self.objects = dict(objects or {})

    def exists(self, name):
        return name in self.objects

    def read(self, name):
        return self.objects.get(name)

    def write(self, name, data, content_type="", only_if_absent=False):
        if only_if_absent and name in self.objects:
            raise RuntimeError("412 Precondition Failed")
        self.objects[name] = data

    def list_prefixes(self, prefix):
        return sorted({n[len(prefix):].split("/")[0] for n in self.objects if n.startswith(prefix) and "/" in n[len(prefix):]})

    def list_names(self, prefix, limit=50):
        return sorted(n for n in self.objects if n.startswith(prefix) and "/" not in n[len(prefix):])[:limit]

    def count_objects(self, prefix, suffix=""):
        return sum(1 for n in self.objects if n.startswith(prefix) and n.endswith(suffix))


FULL = (b"---\nindustry: BFSI\ndoc_type: use-cases\ntitle: Fraud cases\nprimary_audience: Sales\ntags: [fraud]\n"
        b"last_updated: '2026-10-22'\n---\n\n## Fraud\nText.\n")
BARE = b"# Airline Revenue Use Cases\n\n## Dynamic pricing\nText.\n\n## Forecasting\nMore.\n"


# ── Attach: the check ─────────────────────────────────────────────────────────

def test_a_complete_file_is_accepted_and_stored_exactly_as_attached():
    storage = MemStorage({"sources/bfsi/existing.md": b"x"})
    result = web_sources.upload(storage, "fraud_cases.md", FULL, "BFSI")
    assert result["stored"] and result["object_name"] == "sources/bfsi/fraud_cases.md" and result["header_added"] == []
    assert storage.objects["sources/bfsi/fraud_cases.md"] == FULL                      # not a byte changed


def test_an_existing_folder_is_matched_however_it_is_spelt():
    assert web_sources.resolve_folder("Digital Native", KNOWN) == "digital-native"
    assert web_sources.resolve_folder("AI & GenAI", KNOWN) == "ai_genai"
    assert web_sources.resolve_folder("IT/ITES", KNOWN) == "it-ites"
    assert web_sources.resolve_folder("Aviation & Travel", KNOWN) == "aviation-travel"      # a genuinely new industry


def test_a_file_with_no_header_asks_for_the_details_and_suggests_them():
    with pytest.raises(web_sources.SourceError) as caught:
        web_sources.validate("airline_use_cases.md", BARE, "Digital Native", KNOWN, labels=LABELS)
    err = caught.value
    assert err.needs_header and "no header block" in err.errors[0]
    assert set(err.missing) == {"doc_type", "title", "primary_audience", "tags", "last_updated"}      # the industry comes from the choice
    assert err.suggested["title"] == "Airline Revenue Use Cases" and err.suggested["doc_type"] == "use-cases"
    assert err.suggested["primary_audience"] == "Sales"
    assert "industry" not in err.suggested and "industry" not in err.missing          # it is taken from the folder the admin chose


def test_the_confirmed_header_is_written_and_everything_added_is_listed():
    storage = MemStorage({"sources/digital-native/old.md": b"x"})
    with pytest.raises(web_sources.SourceError) as caught:
        web_sources.upload(storage, "airline_use_cases.md", BARE, "Digital Native")
    confirmed = {**caught.value.suggested, "tags": "airline, pricing"}
    result = web_sources.upload(storage, "airline_use_cases.md", BARE, "Digital Native", header=confirmed)
    assert result["object_name"] == "sources/digital-native/airline_use_cases.md"
    assert set(result["header_added"]) == {"industry", "doc_type", "title", "primary_audience", "tags", "last_updated"}
    stored = storage.objects[result["object_name"]].decode()
    assert stored.startswith("---\nindustry: Digital Native\ndoc_type: use-cases\n") and "- airline\n- pricing" in stored
    assert stored.endswith(BARE.decode().strip() + "\n") or BARE.decode().strip() in stored      # the body is untouched


def test_an_incomplete_header_only_gets_its_missing_fields_and_keeps_what_it_has():
    partial = b"---\ntitle: My own title\nindustry: BFSI\n---\n\n## Section\nText.\n"
    with pytest.raises(web_sources.SourceError) as caught:
        web_sources.validate("x.md", partial, "bfsi", KNOWN, labels=LABELS)
    assert caught.value.needs_header and "title" not in caught.value.missing and "industry" not in caught.value.missing
    done = web_sources.validate("x.md", partial, "bfsi", KNOWN, labels=LABELS,
                                header={"title": "SHOULD NOT WIN", "doc_type": "use-cases", "primary_audience": "Sales", "tags": [],
                                        "last_updated": "2026-11-18"})
    assert "title" not in done["header_added"] and done["metadata"]["title"] == "My own title"
    assert done["content"].decode().count("title:") == 1


def test_an_unreadable_header_is_replaced_and_the_admin_is_told():
    broken = b"---\ntitle: [unclosed\n---\n\n## S\nText.\n"
    with pytest.raises(web_sources.SourceError) as caught:
        web_sources.validate("x.md", broken, "bfsi", KNOWN)
    assert caught.value.needs_header and "could not be read" in caught.value.errors[0]
    assert caught.value.suggested["doc_type"] == ""                       # nothing in the name hints at a type: the admin must choose one
    with pytest.raises(web_sources.SourceError) as still:
        web_sources.validate("x.md", broken, "bfsi", KNOWN, header={**caught.value.suggested, "title": "Fixed"})
    assert still.value.missing == ["doc_type"]
    done = web_sources.validate("x.md", broken, "bfsi", KNOWN, header={**caught.value.suggested, "title": "Fixed", "doc_type": "use-cases"})
    assert any("unreadable header" in w for w in done["warnings"])


@pytest.mark.parametrize("name,data,why", [
    pytest.param("brochure.pdf", b"%PDF-1.4", "Only Markdown", id="pdf"), pytest.param("../evil.md", FULL, "plain name", id="parent-folder"),
    pytest.param("a/b.md", FULL, "plain name", id="subfolder"), pytest.param(".hidden.md", FULL, "plain name", id="hidden"),
    pytest.param("empty.md", b"", "empty", id="empty"), pytest.param("big.md", b"x" * 1_100_000, "limit", id="too-big"),
    pytest.param("latin.md", "caf\xe9".encode("latin-1") * 3, "UTF-8", id="not-utf8")])
def test_files_that_can_never_be_stored_are_refused_with_a_reason(name, data, why):
    with pytest.raises(web_sources.SourceError) as caught:
        web_sources.validate(name, data, "bfsi", KNOWN)
    assert why in " ".join(caught.value.errors) and not caught.value.needs_header


def test_special_characters_in_filename_are_sanitized_instead_of_rejected():
    storage = MemStorage()
    done = web_sources.upload(storage, "Econz (2024) & Sales, v2.md", FULL, "bfsi")
    assert done["object_name"] == "sources/bfsi/Econz_2024_Sales_v2.md"
    assert web_sources.sanitize_filename("Econz Gemini Enterprise Adoption Guide (v3).pdf") == "Econz Gemini Enterprise Adoption Guide_v3.pdf"
    assert web_sources.sanitize_filename("../evil.pdf") == ""


def test_nothing_is_overwritten_unless_the_admin_says_replace_and_a_race_is_caught():
    storage = MemStorage({"sources/bfsi/fraud_cases.md": b"old"})
    with pytest.raises(web_sources.SourceError) as caught:
        web_sources.upload(storage, "fraud_cases.md", FULL, "bfsi")
    assert "already exists" in caught.value.errors[0] and storage.objects["sources/bfsi/fraud_cases.md"] == b"old"
    done = web_sources.upload(storage, "fraud_cases.md", FULL, "bfsi", replace=True)
    assert done["replaced"] and storage.objects["sources/bfsi/fraud_cases.md"] == FULL

    class Racing(MemStorage):
        def exists(self, name):
            return False                                         # nothing there at check time ...
    racing = Racing({"sources/bfsi/fraud_cases.md": b"someone else"})
    with pytest.raises(web_sources.SourceError) as caught:        # ... but the bucket itself refuses the write
        web_sources.upload(racing, "fraud_cases.md", FULL, "bfsi")
    assert "just created" in caught.value.errors[0] and racing.objects["sources/bfsi/fraud_cases.md"] == b"someone else"


def test_the_industry_label_comes_from_the_last_ingested_inventory():
    inventory = [{"object_name": "sources/digital-native/a.md", "status": "VALID", "industry": "Digital Native"},
                 {"object_name": "sources/pharma/b.md", "status": "VALID", "industry": "Pharmaceuticals & Life Sciences"},
                 {"object_name": "sources/pdf/c.pdf", "status": "UNSUPPORTED_FILE_TYPE", "industry": "X"}]
    labels = web_sources.baseline_labels(MemStorage({"ingestion/baseline/source_inventory.json": json.dumps(inventory).encode()}))
    assert labels == {"digital-native": "Digital Native", "pharma": "Pharmaceuticals & Life Sciences"}
    assert web_sources.industry_label("pharma", labels) == "Pharmaceuticals & Life Sciences"
    assert web_sources.industry_label("aviation-travel", labels) == "Aviation Travel"
    assert web_sources.baseline_labels(MemStorage()) == {}


# ── The bucket-backed state ───────────────────────────────────────────────────

def test_the_baseline_round_trips_through_the_bucket(tmp_path):
    state = StateStore(MemStorage())
    src, dst = tmp_path / "a", tmp_path / "b"
    src.mkdir()
    (src / "source_inventory.json").write_text("[1]")
    (src / "chunk_manifest.json").write_text("{}")
    state.push_baseline(src)
    assert state.pull_baseline(dst) == ["source_inventory.json", "chunk_manifest.json"] and (dst / "chunk_manifest.json").read_text() == "{}"
    assert StateStore(MemStorage()).pull_baseline(tmp_path / "none") == []                    # nothing stored yet: not an error


def test_a_candidate_index_round_trips_and_an_unsafe_archive_is_refused(tmp_path):
    state = StateStore(MemStorage())
    folder = tmp_path / "cand"
    (folder / "collection" / "econz_chunks").mkdir(parents=True)
    (folder / "meta.json").write_text("META")
    (folder / "collection" / "econz_chunks" / "storage.sqlite").write_bytes(b"data")
    (folder / ".lock").write_text("lock")
    pushed = state.push_candidate("20261118_100000", folder)
    assert pushed["key"] == "ingestion/candidates/20261118_100000.tar.gz" and pushed["bytes"] > 0 and len(pushed["sha256"]) == 64
    out = state.pull_candidate("20261118_100000", tmp_path / "out")
    assert (out / "meta.json").read_text() == "META" and (out / "collection" / "econz_chunks" / "storage.sqlite").read_bytes() == b"data"
    assert not (out / ".lock").exists()                                                      # a lock file is never stored

    evil = io.BytesIO()
    with tarfile.open(fileobj=evil, mode="w:gz") as tar:
        info = tarfile.TarInfo("../escaped.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    state.storage.write("ingestion/candidates/evil.tar.gz", evil.getvalue())
    with pytest.raises(ValueError, match="unsafe"):
        state.pull_candidate("evil", tmp_path / "evil_out")
    assert not (tmp_path / "escaped.txt").exists()
    with pytest.raises(FileNotFoundError):
        state.pull_candidate("missing", tmp_path / "m")


def test_the_live_pointer_and_history():
    state = StateStore(MemStorage())
    assert state.read_pointer() is None and state.read_history() == []
    state.write_pointer({"run_id": "r1"})
    state.append_history({"run_id": "r1"})
    state.append_history({"run_id": "r2"})
    assert state.read_pointer() == {"run_id": "r1"} and [h["run_id"] for h in state.read_history()] == ["r1", "r2"]
    state.clear_pointer()
    assert state.read_pointer()["source"] == "image"


# ── The run store ─────────────────────────────────────────────────────────────

@pytest.fixture()
def db(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'runs.db'}")
    monkeypatch.setenv("DRIVE_TOKEN_ENCRYPTION_KEY", "test-key")
    ingestion_store._INITIALISED.clear()
    return tmp_path


def test_a_run_goes_from_running_to_a_notification_the_admin_clears(db):
    pk = ingestion_store.create_run("apply", "admin@econz.net")
    assert ingestion_store.running_run()["id"] == pk and ingestion_store.unseen_count() == 0        # running is not a notification yet
    ingestion_store.finish_run(pk, status="succeeded", result="APPLIED (candidate index ready)", exit_code=0,
                               summary={"chunks": {"new": 11}}, report="the report", candidate_key="ingestion/candidates/r1.tar.gz", candidate_points=1536)
    ingestion_store.set_run_id(pk, "r1")
    assert ingestion_store.running_run() is None and ingestion_store.unseen_count() == 1             # finished: the badge
    ready = ingestion_store.ready_candidate()
    assert ready["id"] == pk and ready["candidate_ready"] and ready["summary"]["chunks"]["new"] == 11
    assert ingestion_store.get_run(pk)["report"] == "the report"
    ingestion_store.mark_seen(pk)
    assert ingestion_store.unseen_count() == 0
    ingestion_store.mark_promoted(pk, "admin@econz.net")
    assert ingestion_store.ready_candidate() is None and ingestion_store.get_run(pk)["promoted_by"] == "admin@econz.net"
    ingestion_store.clear_promotion(pk)
    assert ingestion_store.ready_candidate()["id"] == pk                                              # a rollback makes it waiting again


def test_a_check_or_a_failed_run_never_looks_like_a_result_waiting_to_go_live(db):
    check = ingestion_store.create_run("check", "a")
    ingestion_store.finish_run(check, status="succeeded", result="CHANGES FOUND", exit_code=10)
    failed = ingestion_store.create_run("apply", "a")
    ingestion_store.finish_run(failed, status="failed", result="STOPPED", exit_code=1, error="database unreachable")
    assert ingestion_store.ready_candidate() is None and ingestion_store.unseen_count() == 2
    with pytest.raises(ValueError):
        ingestion_store.create_run("delete", "a")


def test_a_run_left_running_by_a_dead_process_is_marked_failed_at_start_up(db):
    pk = ingestion_store.create_run("apply", "a")
    assert ingestion_store.fail_interrupted() == 1
    run = ingestion_store.get_run(pk)
    assert run["status"] == "failed" and run["result"] == "INTERRUPTED" and "restarted" in run["error"] and not run["seen"]


# ── The live swap, on real Qdrant folders ─────────────────────────────────────

def build_index(folder: Path, n: int, dim: int = 4):
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
    folder.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(folder))
    client.create_collection("econz_chunks", vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
    client.upsert("econz_chunks", points=[PointStruct(id=i + 1, vector=[1.0] + [0.0] * (dim - 1), payload={"i": i}) for i in range(n)])
    client.close()


@pytest.fixture()
def serving(monkeypatch, tmp_path):
    """A service serving a baked index of 5 points, with the ingested-index folder redirected to a temp folder."""
    from src.ingestion import qdrant_indexer as qi
    baked = tmp_path / "baked"
    build_index(baked, 5)
    monkeypatch.setattr(live_index, "BAKED", baked)
    monkeypatch.setattr(live_index, "LIVE_ROOT", tmp_path / "live")
    monkeypatch.setattr(live_index, "CLOSE_OLD_AFTER_S", 0.05)
    monkeypatch.setenv("QDRANT_STORAGE_PATH", str(baked))
    monkeypatch.delenv("QDRANT_URL", raising=False)
    qi.release_shared_qdrant_clients()
    yield SimpleNamespace(baked=baked, tmp=tmp_path, state=StateStore(MemStorage()), qi=qi)
    qi.release_shared_qdrant_clients()
    for client in list(live_index._OPEN.values()):             # close what the promotions opened, so the temp folders can be removed
        try:
            client.close()
        except Exception:
            pass
    live_index._OPEN.clear()


def points_served(qi) -> int:
    return qi.get_shared_qdrant_client().count(collection_name="econz_chunks", exact=True).count


def store_candidate(s, run_id: str, n: int, dim: int = 4):
    folder = s.tmp / f"built_{run_id}"
    build_index(folder, n, dim)
    s.state.push_candidate(run_id, folder)


def test_making_a_candidate_live_changes_what_the_service_searches_and_records_it(serving):
    s = serving
    assert points_served(s.qi) == 5 and live_index.live_status()["source"] == "image"
    store_candidate(s, "r1", 9)
    entry = live_index.promote("r1", s.state, "admin@econz.net")
    assert entry["points"] == 9 and entry["promoted_by"] == "admin@econz.net"
    assert points_served(s.qi) == 9                                                  # the SAME call every search makes now sees 9
    status = live_index.live_status()
    assert status["source"] == "candidate" and status["run_id"] == "r1" and status["points"] == 9
    assert s.state.read_pointer()["run_id"] == "r1" and [h["run_id"] for h in s.state.read_history()] == ["r1"]
    with pytest.raises(live_index.PromotionError, match="already live"):
        live_index.promote("r1", s.state)


def test_a_candidate_that_is_not_safe_is_refused_and_nothing_changes(serving):
    s = serving
    store_candidate(s, "small", 3)                                                   # fewer points: the pipeline never deletes
    with pytest.raises(live_index.PromotionError, match="fewer points"):
        live_index.promote("small", s.state)
    store_candidate(s, "wrongdim", 9, dim=8)
    with pytest.raises(live_index.PromotionError, match="size"):
        live_index.promote("wrongdim", s.state)
    with pytest.raises(live_index.PromotionError):
        live_index.promote("nothing_stored", s.state)
    with pytest.raises(live_index.PromotionError):
        live_index.promote("../escape", s.state)
    assert points_served(s.qi) == 5 and s.state.read_pointer() is None and s.state.read_history() == []
    assert not (live_index.LIVE_ROOT / "small").exists()                             # a refused download is cleaned up


def test_a_smaller_candidate_is_allowed_only_by_the_number_of_retired_points(serving):
    s = serving                                                                      # 5 points are served
    store_candidate(s, "too_small", 3)
    with pytest.raises(live_index.PromotionError, match="fewer points"):
        live_index.promote("too_small", s.state, retired=1)
    store_candidate(s, "replaced", 3)
    assert live_index.promote("replaced", s.state, retired=2)["points"] == 3 and points_served(s.qi) == 3


def test_a_remote_qdrant_is_never_swapped(serving, monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://qdrant.example:6333")
    with pytest.raises(live_index.PromotionError, match="remote"):
        live_index.promote("r1", serving.state)


def test_rolling_back_returns_to_the_previous_ingested_index_then_to_the_image(serving):
    s = serving
    store_candidate(s, "r1", 7)
    store_candidate(s, "r2", 11)
    live_index.promote("r1", s.state)
    live_index.promote("r2", s.state)
    assert points_served(s.qi) == 11
    assert live_index.rollback(s.state) == {"undone": "r2", "now": "r1"} and points_served(s.qi) == 7
    assert s.state.read_pointer()["run_id"] == "r1"
    assert live_index.rollback(s.state) == {"undone": "r1", "now": "image"} and points_served(s.qi) == 5
    assert s.state.read_pointer()["source"] == "image" and live_index.live_status()["source"] == "image"
    with pytest.raises(live_index.PromotionError, match="Nothing to roll back"):
        live_index.rollback(s.state)


def test_after_a_restart_the_service_serves_the_ingested_index_again(serving, monkeypatch):
    s = serving
    store_candidate(s, "r1", 9)
    live_index.promote("r1", s.state)
    # a new process: the environment is back to the baked index and the live folder on disk is gone (a fresh container)
    s.qi.release_shared_qdrant_clients()
    monkeypatch.setenv("QDRANT_STORAGE_PATH", str(s.baked))
    import shutil
    shutil.rmtree(live_index.LIVE_ROOT)
    assert live_index.restore_on_startup(s.state)["run_id"] == "r1"
    assert points_served(s.qi) == 9                                                  # downloaded from the bucket and served


def test_start_up_falls_back_to_the_baked_index_when_the_stored_one_cannot_be_loaded(serving, monkeypatch):
    s = serving
    s.state.write_pointer({"run_id": "gone", "points": 99})                          # recorded as live, but no such index stored
    assert live_index.restore_on_startup(s.state) is None and points_served(s.qi) == 5
    monkeypatch.setenv("QDRANT_STORAGE_PATH", "")
    assert live_index.restore_on_startup(StateStore(MemStorage())) is None           # nothing recorded: the baked index


# ── The background job ────────────────────────────────────────────────────────

def report_for(run_dir: Path, *, result="APPLIED (candidate index ready)", new_chunks=11, final=1536, notes=None):
    files = {"new": ["doc_new"], "changed": [], "removed": [], "unchanged": 50, "renamed": [], "invalid": [], "unsupported": {".pdf": 43},
             "with_warnings": 0, "valid_total": 51}
    chunks = {"new": new_chunks, "changed": 0, "removed": 0, "unchanged": 311, "by_document": {"doc_new": {"new": new_chunks, "changed": 0, "removed": 0}}}
    rep = {"run_id": run_dir.name, "mode": "apply", "files": files, "chunks": chunks, "result": result, "notes": notes or [],
           "index": {"inserted": new_chunks, "updated": 0, "skipped": 311, "failed": 0, "final": final}}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "ingest_report.json").write_text(json.dumps(rep))
    (run_dir / "ingest_report.txt").write_text(f"INGESTION APPLY  run {run_dir.name}   result: {result}\n")


class FakeProc:
    def __init__(self, code, hang=False):
        self.code, self.hang, self.killed = code, hang, False

    def poll(self):
        return None if self.hang and not self.killed else self.code

    def kill(self):
        self.killed = True


def fake_cli(root: Path, code=0, *, report=True, hang=False, calls=None, **report_kw):
    """Stands in for `python scripts/ingest_all.py ...`: writes what the real command writes and prints its 'Report:' line."""
    def popen(cmd, **kw):
        if calls is not None:
            calls.append(list(cmd))
        run_dir = root / "artifacts" / "ingestion" / "runs" / "20261118_101500"
        out = kw["stdout"]
        out.write("  [phase1_inventory] running ...\n")
        if report:
            report_for(run_dir, **report_kw)
            (run_dir / "qdrant_candidate").mkdir(parents=True, exist_ok=True)
            (run_dir / "qdrant_candidate" / "meta.json").write_text("CANDIDATE")
            out.write(f"Report: {run_dir / 'ingest_report.txt'}\n")
        else:
            out.write("Traceback (most recent call last): boom\n")
        out.flush()
        return FakeProc(code, hang)
    return popen


def manager(tmp_path, popen, state=None, **kw):
    return web_jobs.JobManager(root=tmp_path, state_factory=lambda: state or StateStore(MemStorage()), popen=popen, sync=True, **kw)


def test_an_apply_runs_the_real_command_stores_the_candidate_and_the_baseline_and_notifies(db):
    state = StateStore(MemStorage())
    baseline = db / "artifacts" / "ingestion"
    baseline.mkdir(parents=True)
    (baseline / "source_inventory.json").write_text("[]")
    (baseline / "chunk_manifest.json").write_text('{"chunks": []}')
    calls = []
    run = manager(db, fake_cli(db, 0, calls=calls), state).start("apply", "admin@econz.net")
    assert calls[0][1].endswith("ingest_all.py") and "--apply" in calls[0] and "--live-index" in calls[0]
    done = ingestion_store.get_run(run["id"])
    assert done["status"] == "succeeded" and done["result"].startswith("APPLIED") and done["run_id"] == "20261118_101500"
    assert done["candidate_ready"] and done["candidate_points"] == 1536 and not done["seen"]           # the notification exists
    assert done["summary"]["chunks"]["new"] == 11 and done["summary"]["new_files"] == ["doc_new"]
    assert state.storage.exists("ingestion/candidates/20261118_101500.tar.gz")                       # the index is in the bucket
    assert state.storage.exists("ingestion/baseline/chunk_manifest.json")                            # and so is the new baseline
    assert not (db / "artifacts" / "ingestion" / "runs" / "20261118_101500" / "qdrant_candidate").exists()   # no second copy on disk
    assert "result: APPLIED" in done["report"]


def test_a_check_never_stores_a_candidate_or_moves_the_baseline(db):
    state = StateStore(MemStorage())
    calls = []
    run = manager(db, fake_cli(db, 10, calls=calls, result="CHANGES FOUND"), state).start("check", "a")
    done = ingestion_store.get_run(run["id"])
    assert "--apply" not in calls[0] and done["status"] == "succeeded" and not done["candidate_ready"]
    assert state.storage.objects == {}                                                              # nothing written to the bucket


def test_the_first_ever_run_is_marked_so_the_panel_can_explain_why_everything_is_new(db):
    run = manager(db, fake_cli(db, 0)).start("apply", "a")
    assert ingestion_store.get_run(run["id"])["summary"]["first_run"] is True


def test_a_failed_command_is_a_failed_run_with_its_reasons_and_no_candidate(db):
    state = StateStore(MemStorage())
    popen = fake_cli(db, 1, result="STOPPED", notes=["The database dry-run failed. Nothing was written."])
    done = ingestion_store.get_run(manager(db, popen, state).start("apply", "a")["id"])
    assert done["status"] == "failed" and done["result"] == "STOPPED" and "database dry-run failed" in done["error"]
    assert not done["candidate_ready"] and state.storage.objects == {}
    assert not (db / "artifacts" / "ingestion" / "runs" / "20261118_101500" / "qdrant_candidate").exists()      # no index copy left behind


def test_a_command_that_crashes_without_a_report_is_reported_with_its_output(db):
    done = ingestion_store.get_run(manager(db, fake_cli(db, 1, report=False)).start("apply", "a")["id"])
    assert done["status"] == "failed" and done["result"] == "NO REPORT" and "boom" in done["error"]


def test_a_command_that_hangs_is_killed_and_reported(db):
    procs = []

    def popen(cmd, **kw):
        proc = fake_cli(db, 0, hang=True)(cmd, **kw)
        procs.append(proc)
        return proc
    done = ingestion_store.get_run(manager(db, popen, timeout_s=0.05).start("apply", "a")["id"])
    assert done["status"] == "failed" and done["result"] == "TIMED OUT" and procs[0].killed


def test_a_crash_inside_the_job_never_leaves_a_run_stuck_as_running(db):
    class Broken(StateStore):
        def pull_baseline(self, dest):
            raise RuntimeError("bucket unreachable")
    done = ingestion_store.get_run(manager(db, fake_cli(db, 0), Broken(MemStorage())).start("apply", "a")["id"])
    assert done["status"] == "failed" and "bucket unreachable" in done["error"] and ingestion_store.running_run() is None


def test_only_one_run_at_a_time_and_no_second_apply_while_a_result_waits(db):
    ingestion_store.create_run("apply", "a")                                          # one is "running"
    with pytest.raises(web_jobs.Busy, match="already running"):
        manager(db, fake_cli(db, 0)).start("check", "b")
    ingestion_store.fail_interrupted()
    waiting = manager(db, fake_cli(db, 0)).start("apply", "a")                        # finishes with a candidate waiting
    assert ingestion_store.ready_candidate()["id"] == waiting["id"]
    with pytest.raises(web_jobs.Busy, match="waiting to be made live"):
        manager(db, fake_cli(db, 0)).start("apply", "a")
    assert manager(db, fake_cli(db, 10, result="CHANGES FOUND")).start("check", "a")["status"] == "succeeded"   # a check is still allowed
    with pytest.raises(ValueError):
        manager(db, fake_cli(db, 0)).start("delete", "a")



# ── tagging: a file added from the panel is tagged the way the library's own files are ───────────────────────────────────────

HRM_FILE = b"# Use Case: Autonomous HR Recruitment Agent\n\n## Overview\nText.\n\n## Interview screening\nMore recruiting text.\n"


def test_a_new_industry_keeps_the_spelling_the_admin_typed():
    """Seen live: 'Human Resource Management (HRM)' was written into the header as 'Human Resource Management Hrm'."""
    result = web_sources.upload(MemStorage({"sources/bfsi/a.md": b"x"}), "hr.md", HRM_FILE, "Human Resource Management (HRM)",
                                header={"doc_type": "use-cases", "title": "HR Agent", "primary_audience": "Sales", "tags": [], "last_updated": "2026-11-24"})
    assert result["object_name"] == "sources/human-resource-management-hrm/hr.md"
    assert result["metadata"]["industry"] == "Human Resource Management (HRM)"


@pytest.mark.parametrize("typed, expected", [
    ("human resource management (hrm)", "Human Resource Management (HRM)"), ("Aviation", "Aviation"), ("  travel   and  tourism ", "Travel And Tourism"),
    ("EdTech", "EdTech"),
])
def test_how_a_new_industry_is_written(typed, expected):
    assert web_sources.display_label(typed) == expected


def test_a_second_file_for_an_industry_is_tagged_like_the_first_even_before_anything_was_ingested():
    """The folder was made from the panel and nothing has been ingested yet, so no inventory knows its label: its own file does."""
    first = (b"---\nindustry: Human Resource Management (HRM)\ndoc_type: use-cases\ntitle: One\nprimary_audience: Sales\ntags: []\n"
             b"last_updated: '2026-11-18'\n---\n\n## A\nText.\n")
    storage = MemStorage({"sources/human-resource-management-hrm/one.md": first})
    folder, label = web_sources.folder_and_label(storage, "human-resource-management-hrm")        # what the dropdown sends for an existing folder
    assert (folder, label) == ("human-resource-management-hrm", "Human Resource Management (HRM)")
    out = web_sources.upload(storage, "two.md", HRM_FILE, "human-resource-management-hrm",
                             header={"doc_type": "use-cases", "title": "Two", "primary_audience": "Sales", "tags": [], "last_updated": "2026-11-24"})
    assert out["metadata"]["industry"] == "Human Resource Management (HRM)"
    assert b"industry: Human Resource Management (HRM)" in storage.objects["sources/human-resource-management-hrm/two.md"]


def test_an_existing_industry_still_uses_the_ingested_inventory_label():
    storage = MemStorage({"sources/bfsi/a.md": b"x"})
    storage.objects["ingestion/baseline/source_inventory.json"] = json.dumps(
        [{"object_name": "sources/bfsi/a.md", "status": "VALID", "industry": "BFSI"}]).encode()
    assert web_sources.folder_and_label(storage, "bfsi") == ("bfsi", "BFSI")


def test_suggested_tags_are_the_industry_the_type_and_the_words_the_headings_repeat():
    body = "# Retail Demand\n\n## Demand forecasting\nx\n\n## Forecasting accuracy\nx\n\n## Store replenishment\nx\n"
    tags = web_sources.suggest_tags(body, "Retail & E-commerce", "use-cases")
    assert tags[:2] == ["retail-e-commerce", "use-cases"] and "forecasting" in tags and "demand" in tags
    assert len(tags) <= 6 and len(set(tags)) == len(tags)
    assert web_sources.suggest_tags("no headings here", "", "") == []


def test_the_confirmation_form_arrives_with_tags_already_suggested():
    out = None
    try:
        web_sources.upload(MemStorage({"sources/retail/a.md": b"x"}), "demand.md", BARE, "retail")
    except web_sources.SourceError as exc:
        out = exc
    assert out is not None and out.needs_header
    assert out.suggested["tags"] == ["retail", "use-cases", "airline", "dynamic", "forecasting", "pricing"]


# ── a failed run says WHY it failed ──────────────────────────────────────────────────────────────────────────────────────────

def test_a_failed_run_names_the_step_that_failed_not_the_first_note():
    """Run 1 (18 Nov) stopped in the index step, but the panel showed the first-ingestion note as if that were the cause."""
    report = {"steps": [{"name": "phase3_db_write", "exit_code": 0, "note": ""},
                        {"name": "phase4_index", "exit_code": 1, "note": "Reconciliation mismatch: PostgreSQL has 321 chunks, Qdrant has 1535 points"}],
              "notes": ["There is no earlier ingested state to compare with, so everything counts as new.",
                        "Phase 4 failed (0 point(s) failed). The baseline was not moved. See phase4_index.log."]}
    lines = web_jobs.failure_reason(report).splitlines()
    assert lines[0] == "Building the search index stopped: Reconciliation mismatch: PostgreSQL has 321 chunks, Qdrant has 1535 points"
    assert lines[-1].startswith("There is no earlier ingested state")          # background, last
    assert web_jobs.failure_reason({"steps": [], "notes": []}, "boom\nlast line") == "boom\nlast line"

