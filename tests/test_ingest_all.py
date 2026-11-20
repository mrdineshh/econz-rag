"""
tests/test_ingest_all.py

The one-command ingestion (src/ingestion/orchestrator.py). The four phase scripts are replaced by a fake runner here, so nothing touches
the bucket, a database or the index. What is checked: what counts as new / changed / removed, that "check" touches nothing, that "apply"
stops at the first failure and moves the baseline only at the very end, that the live index is never written by an apply, and that
nothing ever deletes.
"""
import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from src.ingestion import orchestrator as orc
from src.ingestion.orchestrator import Paths, diff_chunks, diff_inventory, load_chunks, load_inventory, parse_phase4, run_command


def rec(doc, text="a", status="VALID", **kw):
    r = {"document_id": doc, "file_name": f"{doc}.md", "status": status, "content_hash": f"h-{text}", "errors": [], "warnings": [], "file_extension": ".md"}
    r.update(kw)
    return r


def chunk(cid, doc, text="x"):
    return {"chunk_id": cid, "document_id": doc, "chunk_content_hash": f"c-{text}"}


class World:
    """A fake bucket (what Phase 1 will report) and fake chunks (what Phase 2 will produce), plus the fake runner that serves them."""

    def __init__(self, tmp_path: Path):
        self.paths = Paths(root=tmp_path)
        (tmp_path / "scripts").mkdir()
        for name in ("run_source_inventory.py", "run_chunking.py", "run_phase3_postgres.py", "run_phase4_qdrant.py"):
            (tmp_path / "scripts" / name).write_text("")
        self.paths.baseline_dir.mkdir(parents=True)
        self.paths.live_index.mkdir(parents=True)
        (self.paths.live_index / "meta.json").write_text("LIVE")
        self.inventory, self.chunks = [], []
        self.calls = []                  # (script, args, env-subset)
        self.fail = {}                   # script -> exit code
        self.p4 = "Points Inserted        : {n}\nPoints Updated         : 0\nPoints Skipped (Unchg) : 5\nPoints Failed          : 0\nQdrant Points Final    : 99\nStale Points Detected  : 1214\n"
        self.p4_failed = 0

    def baseline(self, inventory, chunks):
        (self.paths.baseline_dir / "source_inventory.json").write_text(json.dumps(inventory))
        (self.paths.baseline_dir / "chunk_manifest.json").write_text(json.dumps({"chunks": chunks}))

    def runner(self, cmd, env, log_path):
        script, args = Path(cmd[1]).name, list(cmd[2:])
        self.calls.append((script, args, {k: env.get(k) for k in ("QDRANT_STORAGE_PATH", "QDRANT_URL")}))
        code = self.fail.get(script, 0)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        text = f"{script} ran\n"
        if code != 0:
            text += f"ERROR: boom reason from {script}\n"                    # what a phase prints last when it stops
        arg = lambda flag: Path(args[args.index(flag) + 1])
        if script == "run_source_inventory.py" and code == 0:
            (arg("--output-dir") / "source_inventory.json").write_text(json.dumps(self.inventory))
        elif script == "run_chunking.py" and code == 0:
            (arg("--output-dir") / "chunk_manifest.json").write_text(json.dumps({"chunks": self.chunks}))
        elif script == "run_phase4_qdrant.py":
            new = len([c for c in self.chunks if c["chunk_id"].startswith("new")])
            text += self.p4.format(n=new).replace("Points Failed          : 0", f"Points Failed          : {self.p4_failed}")
            storage = env.get("QDRANT_STORAGE_PATH")
            if storage:
                (Path(storage) / "meta.json").write_text("CANDIDATE")           # what Phase 4 does to the index it is pointed at
        log_path.write_text(text, encoding="utf-8")
        return code

    def run(self, mode="check", env=None, **kw):
        out = []
        code = run_command(mode, self.paths, runner=self.runner, env={"X": "1", **(env or {})}, log=out.append,
                           now=lambda: datetime(2026, 11, 18, 10, 0, 0), **kw)
        return code, "\n".join(out)

    def scripts(self):
        return [c[0] for c in self.calls]


@pytest.fixture()
def world(tmp_path):
    return World(tmp_path)


def baseline_state(w):
    return {f: (w.paths.baseline_dir / f).read_text() for f in ("source_inventory.json", "chunk_manifest.json")}


# ── what counts as a change ───────────────────────────────────────────────────

def test_files_are_new_changed_removed_unchanged_invalid_or_unsupported():
    old = {"a": rec("a"), "b": rec("b", "1"), "c": rec("c"), "d": rec("d")}
    new = {"a": rec("a"), "b": rec("b", "2"), "e": rec("e"), "f": rec("f", status="INVALID", errors=["missing title"]),
           "g": rec("g", status="UNSUPPORTED_FILE_TYPE", file_extension=".pdf"), "d": rec("d", status="INVALID")}
    d = diff_inventory(old, new)
    assert d["new"] == ["e"] and d["changed"] == ["b"] and d["unchanged"] == 1
    assert d["removed"] == ["c", "d"]                               # gone, or no longer valid
    assert [i["document"] for i in d["invalid"]] == ["d", "f"] and d["invalid"][1]["errors"] == ["missing title"]
    assert d["unsupported"] == {".pdf": 1}


def test_a_moved_file_is_recognised_as_a_rename_not_two_unrelated_changes():
    d = diff_inventory({"old_path": rec("old_path", "same")}, {"new_path": rec("new_path", "same")})
    assert d["removed"] == ["old_path"] and d["new"] == ["new_path"] and d["renamed"] == [{"from": "old_path", "to": "new_path"}]


def test_chunks_are_new_changed_removed_with_a_count_per_document():
    old = {"c1": {"hash": "x", "document_id": "A"}, "c2": {"hash": "y", "document_id": "A"}, "c3": {"hash": "z", "document_id": "B"}}
    new = {"c1": {"hash": "x", "document_id": "A"}, "c2": {"hash": "CHANGED", "document_id": "A"}, "c4": {"hash": "n", "document_id": "C"}}
    d = diff_chunks(old, new)
    assert (d["new"], d["changed"], d["removed"], d["unchanged"]) == (1, 1, 1, 1)
    assert d["by_document"] == {"A": {"new": 0, "changed": 1, "removed": 0}, "B": {"new": 0, "changed": 0, "removed": 1}, "C": {"new": 1, "changed": 0, "removed": 0}}


def test_missing_files_mean_no_baseline_not_an_error(tmp_path):
    assert load_inventory(tmp_path / "nope.json") == {} and load_chunks(tmp_path / "nope.json") == {}


def test_phase_4_counts_are_read_from_its_output():
    text = "Points Inserted        : 7\nPoints Updated         : 2\nPoints Skipped (Unchg) : 300\nPoints Failed          : 0\nQdrant Points Final    : 1525\nStale Points Detected  : 1214\n"
    assert parse_phase4(text) == {"inserted": 7, "updated": 2, "skipped": 300, "failed": 0, "final": 1525, "stale": 1214}
    assert parse_phase4("nothing useful") == {}


# ── check: safe by construction ───────────────────────────────────────────────

def test_check_with_nothing_new_changes_nothing_and_runs_only_phases_1_and_2(world):
    inv, ch = [rec("a"), rec("b")], [chunk("c1", "a"), chunk("c2", "b")]
    world.baseline(inv, ch)
    world.inventory, world.chunks = inv, ch
    before = baseline_state(world)
    code, out = world.run("check")
    assert code == orc.EXIT_OK and "NO CHANGES" in out
    assert world.scripts() == ["run_source_inventory.py", "run_chunking.py"]          # no database, no embeddings
    assert baseline_state(world) == before and (world.paths.live_index / "meta.json").read_text() == "LIVE"
    [run] = [p for p in world.paths.runs_dir.iterdir() if p.is_dir()]
    assert (run / "ingest_report.txt").exists() and (run / "ingest_report.json").exists() and (run / "source_inventory.json").exists()


def test_check_reports_changes_with_exit_10_and_still_touches_nothing(world):
    world.baseline([rec("a")], [chunk("c1", "a")])
    world.inventory = [rec("a", "2"), rec("b"), rec("gone_pdf", status="UNSUPPORTED_FILE_TYPE", file_extension=".pdf")]
    world.chunks = [chunk("c1", "a", "edited"), chunk("c9", "b")]
    before = baseline_state(world)
    code, out = world.run("check")
    assert code == orc.EXIT_CHANGES
    assert "CHANGES FOUND" in out and "NEW:" in out and "  - b" in out and "CHANGED:" in out and "  - a" in out
    assert "NOT COVERED by this pipeline: 1 x .pdf" in out
    assert world.scripts() == ["run_source_inventory.py", "run_chunking.py"]
    assert baseline_state(world) == before and (world.paths.live_index / "meta.json").read_text() == "LIVE"


def test_a_removed_file_is_only_reported_never_acted_on(world):
    world.baseline([rec("a"), rec("b")], [chunk("c1", "a"), chunk("c2", "b")])
    world.inventory, world.chunks = [rec("a")], [chunk("c1", "a")]
    code, out = world.run("check")
    assert code == orc.EXIT_CHANGES and "REMOVED (reported only, never deleted)" in out and "never deletes" in out
    assert not any("delete" in " ".join(a).lower() for _, a, _ in world.calls)


def test_the_first_ever_run_treats_everything_as_new_and_says_why(world):
    (world.paths.baseline_dir / "chunk_manifest.json").unlink(missing_ok=True)
    world.inventory, world.chunks = [rec("a")], [chunk("c1", "a")]
    code, out = world.run("check")
    assert code == orc.EXIT_CHANGES and "no earlier ingested state" in out


def test_a_failing_phase_1_or_2_stops_the_check_with_a_clear_reason(world):
    world.fail["run_source_inventory.py"] = 1
    code, out = world.run("check")
    assert code == orc.EXIT_FAILED and "Phase 1" in out and world.scripts() == ["run_source_inventory.py"]
    world.fail = {"run_chunking.py": 1}
    world.inventory = [rec("a")]
    code, out = world.run("check")
    assert code == orc.EXIT_FAILED and "Phase 2" in out


# ── apply: ordered, gated, and the live index is never written ────────────────

def changed_world(w):
    w.baseline([rec("a")], [chunk("c1", "a")])
    w.inventory, w.chunks = [rec("a"), rec("b")], [chunk("c1", "a"), chunk("new1", "b")]


def test_apply_runs_the_phases_in_order_with_a_dry_run_before_the_write(world):
    changed_world(world)
    code, out = world.run("apply", db_url="postgresql://proxy/db")
    assert code == orc.EXIT_OK and "APPLIED (candidate index ready)" in out
    assert world.scripts() == ["run_source_inventory.py", "run_chunking.py", "run_phase3_postgres.py", "run_phase3_postgres.py", "run_phase4_qdrant.py"]
    p3_dry, p3_real = world.calls[2][1], world.calls[3][1]
    assert "--dry-run" in p3_dry and "--dry-run" not in p3_real and "--db-url" in p3_real
    assert not any("--force-reembed" in a for _, a, _ in world.calls)


def test_apply_builds_the_candidate_index_and_leaves_the_live_one_alone(world):
    changed_world(world)
    world.run("apply")
    p4_env = world.calls[-1][2]
    [run] = [p for p in world.paths.runs_dir.iterdir() if p.is_dir()]
    assert p4_env["QDRANT_STORAGE_PATH"] == str(run / "qdrant_candidate") and p4_env["QDRANT_URL"] == ""
    assert (run / "qdrant_candidate" / "meta.json").read_text() == "CANDIDATE"
    assert (world.paths.live_index / "meta.json").read_text() == "LIVE"                  # the folder the image copies is untouched


def test_the_baseline_moves_only_after_everything_succeeded(world):
    changed_world(world)
    world.run("apply")
    assert "new1" in (world.paths.baseline_dir / "chunk_manifest.json").read_text()
    [run] = [p for p in world.paths.runs_dir.iterdir() if p.is_dir()]
    assert (run / "previous" / "chunk_manifest.json").exists()                           # and the old one was kept


def test_an_unreachable_database_stops_everything_before_any_write(world):
    changed_world(world)
    world.fail["run_phase3_postgres.py"] = 1
    before = baseline_state(world)
    code, out = world.run("apply")
    assert code == orc.EXIT_FAILED and "database dry-run failed" in out and "Nothing was written" in out
    assert world.scripts().count("run_phase3_postgres.py") == 1 and "run_phase4_qdrant.py" not in world.scripts()
    assert baseline_state(world) == before


def test_a_failed_point_in_phase_4_stops_the_run_and_keeps_the_old_baseline(world):
    changed_world(world)
    world.p4_failed = 2
    before = baseline_state(world)
    code, out = world.run("apply")
    assert code == orc.EXIT_FAILED and "2 point(s) failed" in out and baseline_state(world) == before
    assert (world.paths.live_index / "meta.json").read_text() == "LIVE"


def test_a_mismatch_between_the_diff_and_what_phase_4_wrote_is_flagged(world):
    changed_world(world)
    world.p4 = world.p4.replace("{n}", "5")                        # Phase 4 says 5 inserted; the diff expected 1
    code, out = world.run("apply")
    assert code == orc.EXIT_OK and "wrote 5 point(s) but the manifest diff expected 1" in out


def test_a_failure_shows_the_end_of_the_failing_steps_log_in_the_report(world):
    """The admin cannot open a log file inside the running service, so the report itself must say why a step stopped."""
    changed_world(world)
    world.fail["run_phase3_postgres.py"] = 1
    code, out = world.run("apply")
    assert code == orc.EXIT_FAILED and "Last lines of the failing step's log:" in out and "boom reason from run_phase3_postgres.py" in out

    world.fail = {"run_source_inventory.py": 1}
    code, out = world.run("check")
    assert code == orc.EXIT_FAILED and "boom reason from run_source_inventory.py" in out

    world.fail = {}
    world.p4_failed = 2
    code, out = world.run("apply")
    assert code == orc.EXIT_FAILED and "Phase 4 failed" in out and "Last lines" in out and "Points Failed          : 2" in out
    [run_dir] = [p for p in world.paths.runs_dir.iterdir() if p.is_dir()]
    assert "Points Failed          : 2" in (run_dir / "ingest_report.txt").read_text()            # and it is in the saved report too


def test_the_first_run_explains_why_fewer_points_were_written_than_counted_as_new(world):
    """Without a baseline every chunk counts as new, but chunks already in the index are skipped: that is not a mismatch to review."""
    (world.paths.baseline_dir / "chunk_manifest.json").unlink(missing_ok=True)
    (world.paths.baseline_dir / "source_inventory.json").unlink(missing_ok=True)
    world.inventory, world.chunks = [rec("a"), rec("b")], [chunk("c1", "a"), chunk("c2", "a"), chunk("new1", "b")]     # 3 new, 1 really new
    code, out = world.run("apply")
    assert code == orc.EXIT_OK and "First ingestion from here: 3 chunk(s) counted as new" in out and "added 1 point(s)" in out
    assert "Review the Phase 4 log" not in out
    assert world.paths.baseline_dir.joinpath("chunk_manifest.json").exists()                          # and the baseline now exists


def test_apply_with_nothing_to_do_does_nothing(world):
    world.baseline([rec("a")], [chunk("c1", "a")])
    world.inventory, world.chunks = [rec("a")], [chunk("c1", "a")]
    code, out = world.run("apply")
    assert code == orc.EXIT_OK and "NOTHING TO APPLY" in out
    assert world.scripts() == ["run_source_inventory.py", "run_chunking.py"]


def test_a_remote_qdrant_is_refused_unless_allowed(world):
    changed_world(world)
    code, out = world.run("apply", env={"QDRANT_URL": "http://qdrant.example:6333"})
    assert code == orc.EXIT_REFUSED and "remote Qdrant" in out and world.calls == []     # refused before anything ran
    code, out = world.run("apply", env={"QDRANT_URL": "http://qdrant.example:6333"}, allow_remote_qdrant=True)
    assert code == orc.EXIT_OK and "remote Qdrant written" in out
    assert "QDRANT_STORAGE_PATH" not in {k for k, v in world.calls[-1][2].items() if v}


# ── one at a time, and promoting ──────────────────────────────────────────────

def test_a_second_run_is_refused_while_one_is_running(world):
    world.paths.runs_dir.mkdir(parents=True)
    (world.paths.runs_dir / ".ingest.lock").write_text("busy")
    code, out = world.run("check")
    assert code == orc.EXIT_REFUSED and "another ingestion is running" in out and world.calls == []


def test_a_stale_lock_from_a_crashed_run_is_taken_over(world):
    world.paths.runs_dir.mkdir(parents=True)
    lock = world.paths.runs_dir / ".ingest.lock"
    lock.write_text("crashed")
    old = lock.stat().st_mtime - 7 * 3600
    os.utime(lock, (old, old))
    world.inventory, world.chunks = [rec("a")], [chunk("c1", "a")]
    code, _ = world.run("check")
    assert code in (orc.EXIT_OK, orc.EXIT_CHANGES) and not lock.exists()


def test_the_lock_is_released_after_a_run(world):
    world.inventory, world.chunks = [rec("a")], [chunk("c1", "a")]
    world.run("check")
    assert not (world.paths.runs_dir / ".ingest.lock").exists()


def test_promote_backs_up_the_live_index_then_installs_the_candidate(world):
    changed_world(world)
    world.run("apply")
    [run] = [p for p in world.paths.runs_dir.iterdir() if p.is_dir()]
    code, out = world.run("promote", promote_id=run.name)
    assert code == orc.EXIT_OK and "Promoted run" in out
    assert (world.paths.live_index / "meta.json").read_text() == "CANDIDATE"
    assert (run / "qdrant_previous" / "meta.json").read_text() == "LIVE"                  # the old index is recoverable
    code, out = world.run("promote", promote_id=run.name)
    assert code == orc.EXIT_REFUSED and "already promoted" in out


def test_promote_refuses_a_run_that_did_not_finish_or_does_not_exist(world):
    code, out = world.run("promote", promote_id="20200101_000000")
    assert code == orc.EXIT_REFUSED and "no finished candidate" in out
    changed_world(world)
    world.p4_failed = 1
    world.run("apply")
    [run] = [p for p in world.paths.runs_dir.iterdir() if p.is_dir()]
    code, out = world.run("promote", promote_id=run.name)
    assert code == orc.EXIT_REFUSED and (world.paths.live_index / "meta.json").read_text() == "LIVE"


def test_the_command_line_wires_the_modes_and_never_offers_a_delete_or_force_option():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ingest_all_cli", Path(orc.__file__).resolve().parents[2] / "scripts" / "ingest_all.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    src = Path(cli.__file__).read_text(encoding="utf-8")
    for forbidden in ("--delete", "--force", "--retire", "force-reembed"):
        assert forbidden not in src.replace("never forces a re-embed", "")
    assert "--apply" in src and "--promote-index" in src
