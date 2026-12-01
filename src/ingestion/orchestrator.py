"""
src/ingestion/orchestrator.py

One command for the whole ingestion pipeline, built ONLY on top of the four existing phase scripts (nothing in them is changed):

    Phase 1  scripts/run_source_inventory.py   bucket -> source_inventory.json     (read-only)
    Phase 2  scripts/run_chunking.py           inventory -> chunk_manifest.json    (read-only)
    Phase 3  scripts/run_phase3_postgres.py    manifest -> PostgreSQL              (writes; --dry-run rolls back)
    Phase 4  scripts/run_phase4_qdrant.py      PostgreSQL -> embeddings -> Qdrant  (writes)

Modes (scripts/ingest_all.py is the command line):

    check    (default)  Phases 1 and 2 into a NEW run folder, then a diff against the last ingested state and one report.
                        Reads the bucket; writes nothing to it, the database or the index. Needs no database.
    apply               check, then Phase 3 as a dry-run (the database gate), Phase 3 for real, then Phase 4 into a COPY of the
                        index (a candidate). The live index folder is not touched. The baseline moves only after every step passed.
    promote             copies a finished candidate over the live index (after backing the live one up). Deploying stays separate.

What it never does: delete anything (the pipeline has no deletion step; removals are only reported), pass --force-reembed, touch
the bucket, or deploy. It manages the MARKDOWN content only: the PDF-derived points in the index (embedding_version reindex_v1)
are not in any manifest, so they are neither re-embedded nor treated as removable.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

EXIT_OK, EXIT_CHANGES, EXIT_FAILED, EXIT_REFUSED = 0, 10, 1, 2

_BASELINE_FILES = ("source_inventory.json", "chunk_manifest.json")
_VALID = "VALID"
_BAD_STATUSES = ("INVALID", "PARSE_ERROR", "DOWNLOAD_ERROR")


@dataclass
class Paths:
    """Where things live. Tests point these at a temp folder; the command line uses the project's own."""
    root: Path
    baseline_dir: Path = field(default=None)       # artifacts/ingestion: where the last ingested inventory and manifest are kept
    runs_dir: Path = field(default=None)           # artifacts/ingestion/runs: one folder per run
    live_index: Path = field(default=None)         # data/qdrant_db: the folder the image copies

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.baseline_dir = Path(self.baseline_dir or self.root / "artifacts" / "ingestion")
        self.runs_dir = Path(self.runs_dir or self.baseline_dir / "runs")
        self.live_index = Path(self.live_index or self.root / "data" / "qdrant_db")

    def script(self, name: str) -> Path:
        return self.root / "scripts" / name


# ── Running a phase ───────────────────────────────────────────────────────────

Runner = Callable[[Sequence[str], Dict[str, str], Path], int]


def subprocess_runner(cmd: Sequence[str], env: Dict[str, str], log_path: Path) -> int:
    """Run one phase script, writing everything it prints to `log_path`. Returns its exit code."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(list(cmd), env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(Path(cmd[1]).resolve().parent.parent))
    return proc.returncode


# ── Reading the artifacts ─────────────────────────────────────────────────────

def load_inventory(path: Path) -> Dict[str, Dict[str, Any]]:
    """document_id -> record. {} when the file does not exist (no baseline yet)."""
    if not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    records = data if isinstance(data, list) else next((v for v in data.values() if isinstance(v, list)), [])
    return {r.get("document_id") or r.get("object_name"): r for r in records}


def load_chunks(path: Path) -> Dict[str, Dict[str, Any]]:
    """chunk_id -> {hash, document_id}. {} when the file does not exist."""
    if not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    chunks = data.get("chunks", []) if isinstance(data, dict) else data
    return {c["chunk_id"]: {"hash": c.get("chunk_content_hash", ""), "document_id": c.get("document_id", "")} for c in chunks}


def load_skipped(path: Path) -> List[Dict[str, str]]:
    """The files Phase 2 left out of a manifest, with why: [{document_id, file, reason}]."""
    if not Path(path).exists():
        return []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(data.get("skipped_documents") or []) if isinstance(data, dict) else []


# ── What changed ──────────────────────────────────────────────────────────────

def diff_inventory(old: Dict[str, Dict[str, Any]], new: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Files: new, changed (same path, new content), removed (gone or no longer valid), unchanged, invalid, unsupported."""
    old_valid = {k: v for k, v in old.items() if v.get("status") == _VALID}
    new_valid = {k: v for k, v in new.items() if v.get("status") == _VALID}
    added = sorted(k for k in new_valid if k not in old_valid)
    changed = sorted(k for k in new_valid if k in old_valid and new_valid[k].get("content_hash") != old_valid[k].get("content_hash"))
    removed = sorted(k for k in old_valid if k not in new_valid)
    unchanged = sorted(k for k in new_valid if k in old_valid and k not in changed)
    # A rename is a removal plus an addition with the same content: say so, so nobody retires a file that only moved.
    old_by_hash = {old_valid[k].get("content_hash"): k for k in removed}
    renames = [{"from": old_by_hash[new_valid[k].get("content_hash")], "to": k} for k in added if new_valid[k].get("content_hash") in old_by_hash]
    invalid = [{"document": k, "file": v.get("file_name", ""), "errors": list(v.get("errors") or [])[:3]}
               for k, v in sorted(new.items()) if v.get("status") in _BAD_STATUSES]
    unsupported: Dict[str, int] = {}
    for v in new.values():
        if v.get("status") == "UNSUPPORTED_FILE_TYPE":
            ext = (v.get("file_extension") or Path(v.get("file_name", "")).suffix or "?").lower()
            unsupported[ext] = unsupported.get(ext, 0) + 1
    return {
        "new": added, "changed": changed, "removed": removed, "unchanged": len(unchanged), "renamed": renames, "invalid": invalid,
        "unsupported": unsupported, "with_warnings": sum(1 for v in new_valid.values() if v.get("warnings")),
        "valid_total": len(new_valid),
    }


def diff_chunks(old: Dict[str, Dict[str, Any]], new: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Chunks, by id and content hash: new, changed (same id, new text), removed, unchanged; with a count per document."""
    added = sorted(k for k in new if k not in old)
    changed = sorted(k for k in new if k in old and new[k]["hash"] != old[k]["hash"])
    removed = sorted(k for k in old if k not in new)
    by_doc: Dict[str, Dict[str, int]] = {}
    for kind, ids, src in (("new", added, new), ("changed", changed, new), ("removed", removed, old)):
        for cid in ids:
            by_doc.setdefault(src[cid]["document_id"], {"new": 0, "changed": 0, "removed": 0})[kind] += 1
    return {"new": len(added), "changed": len(changed), "removed": len(removed),
            "unchanged": len(new) - len(added) - len(changed), "by_document": dict(sorted(by_doc.items()))}


# ── The report ────────────────────────────────────────────────────────────────

def has_changes(files: Dict[str, Any], chunks: Dict[str, Any]) -> bool:
    return bool(files["new"] or files["changed"] or files["removed"] or chunks["new"] or chunks["changed"] or chunks["removed"])


def render_text(rep: Dict[str, Any]) -> str:
    f, c = rep["files"], rep["chunks"]
    lines = [
        f"INGESTION {rep['mode'].upper()}  run {rep['run_id']}   result: {rep['result']}",
        "",
        f"Files   : {f['valid_total']} valid Markdown | new {len(f['new'])} | changed {len(f['changed'])} | removed {len(f['removed'])} | unchanged {f['unchanged']}",
        f"Chunks  : new {c['new']} | changed {c['changed']} | removed {c['removed']} | unchanged {c['unchanged']}",
    ]
    for label, key in (("NEW", "new"), ("CHANGED", "changed"), ("REMOVED (reported only, never deleted)", "removed")):
        if f[key]:
            lines += ["", f"{label}:"] + [f"  - {d}" for d in f[key][:25]] + ([f"  ... and {len(f[key]) - 25} more"] if len(f[key]) > 25 else [])
    if f["renamed"]:
        lines += ["", "LIKELY RENAMES (same content under a new path; do not retire the old one by hand):"] + [f"  - {r['from']} -> {r['to']}" for r in f["renamed"]]
    if f["invalid"]:
        lines += ["", "INVALID FILES (skipped):"] + [f"  - {i['file'] or i['document']}: {'; '.join(i['errors']) or 'invalid'}" for i in f["invalid"][:15]]
    if f["unsupported"]:
        kinds = ", ".join(f"{n} x {ext}" for ext, n in sorted(f["unsupported"].items()))
        lines += ["", f"NOT COVERED by this pipeline: {kinds} (only Markdown is ingested; the PDF-derived content already in the index is left as it is)"]
    if f["with_warnings"]:
        lines += [f"", f"{f['with_warnings']} valid file(s) carry warnings (see source_inventory_report.txt)"]
    if rep.get("steps"):
        lines += ["", "STEPS:"] + [f"  {s['name']:<28} exit {s['exit_code']:<3} {s['seconds']:>6.1f}s  {s.get('note', '')}" for s in rep["steps"]]
    if rep.get("notes"):
        lines += ["", "NOTES:"] + ["  - " + n.replace("\n", "\n      ") for n in rep["notes"]]
    if rep.get("next"):
        lines += ["", "NEXT:"] + [f"  {n}" for n in rep["next"]]
    return "\n".join(lines) + "\n"


# ── The run ───────────────────────────────────────────────────────────────────

def log_tail(text: str, lines: int = 12, width: int = 220) -> str:
    """The end of a phase's output, for the report: the lines that say why it stopped (a phase prints its errors last)."""
    tail = [ln[:width].rstrip() for ln in (text or "").strip().splitlines() if ln.strip()][-lines:]
    return "Last lines of the failing step's log:\n" + "\n".join(tail)


class Refused(Exception):
    """A guard stopped the run before it changed anything."""


class _Lock:
    """One ingestion at a time: the phases share fixed report paths and the index folder has a single-process lock."""

    def __init__(self, path: Path, max_age_s: float = 6 * 3600) -> None:
        self.path, self.max_age_s = path, max_age_s

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.time() - self.path.stat().st_mtime > self.max_age_s:      # a crashed run: take it over
                self.path.unlink()
                return self.__enter__()
            raise Refused(f"another ingestion is running (lock file {self.path}). If it crashed, delete that file.")
        os.write(fd, f"{os.getpid()} {datetime.now().isoformat()}".encode())
        os.close(fd)
        return self

    def __exit__(self, *exc) -> None:
        try:
            self.path.unlink()
        except OSError:
            pass


class Ingestion:
    def __init__(self, paths: Paths, runner: Runner = subprocess_runner, env: Optional[Dict[str, str]] = None,
                 db_url: str = "", bucket: str = "", log: Callable[[str], None] = print, now: Callable[[], datetime] = datetime.now) -> None:
        self.paths, self.runner, self.db_url, self.bucket, self.log = paths, runner, db_url, bucket, log
        self.env = dict(os.environ if env is None else env)
        self.env.setdefault("PYTHONIOENCODING", "utf-8")
        self.now = now
        self.steps: List[Dict[str, Any]] = []

    # -- one phase -----------------------------------------------------------
    def _step(self, name: str, script: str, args: Sequence[str], run_dir: Path, env: Optional[Dict[str, str]] = None) -> Tuple[int, str]:
        cmd = [sys.executable, str(self.paths.script(script)), *args]
        log_path = run_dir / f"{name}.log"
        self.log(f"  [{name}] running ...")
        t0 = time.perf_counter()
        code = self.runner(cmd, env if env is not None else self.env, log_path)
        text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        note = "" if code == 0 else ("; ".join(text.strip().splitlines()[-1:]) if text.strip() else "no output")[:120]
        self.steps.append({"name": name, "exit_code": code, "seconds": time.perf_counter() - t0, "log": str(log_path), "note": note})
        self.log(f"  [{name}] exit {code}")
        return code, text

    def _write_report(self, run_dir: Path, rep: Dict[str, Any]) -> None:
        rep["steps"] = self.steps
        (run_dir / "ingest_report.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
        (run_dir / "ingest_report.txt").write_text(render_text(rep), encoding="utf-8")

    # -- check ---------------------------------------------------------------
    def check(self, run_dir: Path) -> Tuple[int, Dict[str, Any]]:
        run_dir.mkdir(parents=True, exist_ok=True)
        p1 = ["--output-dir", str(run_dir)] + (["--bucket", self.bucket] if self.bucket else [])
        code, log1 = self._step("phase1_inventory", "run_source_inventory.py", p1, run_dir)
        if code != 0 or not (run_dir / "source_inventory.json").exists():
            return self._failed(run_dir, "mode", "Phase 1 (bucket inventory) failed; nothing was compared.", log1)
        code, log2 = self._step("phase2_chunking", "run_chunking.py",
                                ["--inventory", str(run_dir / "source_inventory.json"), "--output-dir", str(run_dir)], run_dir)
        if code != 0 or not (run_dir / "chunk_manifest.json").exists():
            return self._failed(run_dir, "mode", "Phase 2 (chunking) failed or its validation did not pass.", log2)

        old_inv = load_inventory(self.paths.baseline_dir / "source_inventory.json")
        new_inv = load_inventory(run_dir / "source_inventory.json")
        old_chunks = load_chunks(self.paths.baseline_dir / "chunk_manifest.json")
        new_chunks = load_chunks(run_dir / "chunk_manifest.json")
        # A skipped file counts as it was last ingested (unchanged), or as invalid when it never was: not as new, changed or removed.
        skipped = load_skipped(run_dir / "chunk_manifest.json")
        for item in skipped:
            doc_id = item["document_id"]
            if old_inv.get(doc_id, {}).get("status") == _VALID:
                new_inv[doc_id] = old_inv[doc_id]
                new_chunks.update({cid: c for cid, c in old_chunks.items() if c["document_id"] == doc_id})
            else:
                new_inv.pop(doc_id, None)
        files = diff_inventory(old_inv, new_inv)
        chunks = diff_chunks(old_chunks, new_chunks)
        files["invalid"] += [{"document": s["document_id"], "file": s["file"], "errors": [s["reason"]]} for s in skipped]
        changed = has_changes(files, chunks)
        rep = {"run_id": run_dir.name, "mode": "check", "files": files, "chunks": chunks, "notes": [],
               "result": "CHANGES FOUND" if changed else "NO CHANGES",
               "next": (["python scripts/ingest_all.py --apply      (database + candidate index; the live index is not touched)"] if changed else [])}
        rep["first_run"] = not (self.paths.baseline_dir / "chunk_manifest.json").exists()
        if rep["first_run"]:
            rep["notes"].append("There is no earlier ingested state to compare with, so everything counts as new "
                                "(chunks that are already in the index are not embedded again).")
        if files["removed"]:
            rep["notes"].append("Removed files are only reported: this pipeline never deletes, so their content stays in the database "
                                "and the index.")
        if chunks["removed"] and files["changed"]:
            rep["notes"].append("Sections that a replaced file no longer contains are taken out of the new index when you publish it. Their "
                                "text is kept in the database, so a rollback still works.")
        if files["invalid"]:
            rep["notes"].append(f"{len(files['invalid'])} file(s) are skipped until they are fixed; the other files are not affected.")
        for item in skipped:
            rep["notes"].append(f"Skipped {item['file']}: {item['reason']}.")
        self._write_report(run_dir, rep)
        return (EXIT_CHANGES if changed else EXIT_OK), rep

    def _failed(self, run_dir: Path, mode: str, why: str, log: str = "") -> Tuple[int, Dict[str, Any]]:
        empty_f = {"new": [], "changed": [], "removed": [], "unchanged": 0, "renamed": [], "invalid": [], "unsupported": {}, "with_warnings": 0, "valid_total": 0}
        empty_c = {"new": 0, "changed": 0, "removed": 0, "unchanged": 0, "by_document": {}}
        rep = {"run_id": run_dir.name, "mode": "check", "files": empty_f, "chunks": empty_c, "result": "FAILED", "notes": [why], "next": []}
        if log.strip():
            rep["notes"].append(log_tail(log))
        self._write_report(run_dir, rep)
        return EXIT_FAILED, rep

    # -- apply ---------------------------------------------------------------
    def apply(self, run_dir: Path, allow_remote_qdrant: bool = False) -> Tuple[int, Dict[str, Any]]:
        remote = (self.env.get("QDRANT_URL") or "").strip()
        if remote and not allow_remote_qdrant:
            raise Refused("QDRANT_URL points at a remote Qdrant, so a candidate copy of the index is not possible. "
                          "Unset it, or pass --allow-remote-qdrant to write to that server directly.")
        code, rep = self.check(run_dir)
        if code == EXIT_FAILED:
            return code, rep
        rep["mode"] = "apply"
        if code == EXIT_OK:
            rep["result"] = "NOTHING TO APPLY"
            self._write_report(run_dir, rep)
            return EXIT_OK, rep

        db_args = (["--db-url", self.db_url] if self.db_url else [])
        manifest = str(run_dir / "chunk_manifest.json")
        # The database gate: the existing dry-run connects, validates and rolls back. If it cannot, nothing has been written.
        c, log3 = self._step("phase3_db_dry_run", "run_phase3_postgres.py", ["--manifest", manifest, "--dry-run", *db_args], run_dir)
        if c != 0:
            return self._stop(run_dir, rep, "The database dry-run failed (cannot connect, or validation failed). Nothing was written. "
                                            "From this machine use the Cloud SQL proxy or --db-url.", log3)
        self._backup_baseline(run_dir)
        c, log3 = self._step("phase3_db_write", "run_phase3_postgres.py", ["--manifest", manifest, *db_args], run_dir)
        if c != 0:
            return self._stop(run_dir, rep, "Phase 3 failed while writing. The baseline was not moved.", log3)

        env4 = dict(self.env)
        candidate = run_dir / "qdrant_candidate"
        if not remote:
            self._copy_index(self.paths.live_index, candidate)
            env4["QDRANT_STORAGE_PATH"], env4["QDRANT_URL"] = str(candidate), ""
        c, text = self._step("phase4_index", "run_phase4_qdrant.py", list(db_args), run_dir, env=env4)
        stats = parse_phase4(text)
        rep["index"] = stats
        if c != 0 or stats.get("failed", 0) > 0:
            return self._stop(run_dir, rep, f"Phase 4 failed ({stats.get('failed', 0)} point(s) failed). The baseline was not moved.", text)
        expected = rep["chunks"]["new"] + rep["chunks"]["changed"]
        written = stats.get("inserted", 0) + stats.get("updated", 0)
        if written != expected:
            if rep.get("first_run"):
                # Nothing was ever recorded as ingested, so every chunk counted as new; the ones already in the index are skipped by hash.
                rep["notes"].append(f"First ingestion from here: {expected} chunk(s) counted as new, {stats.get('skipped', 0)} were already in the "
                                    f"index and skipped, and Phase 4 added {written} point(s) (the genuinely new or changed ones).")
            else:
                rep["notes"].append(f"Phase 4 wrote {written} point(s) but the manifest diff expected {expected}. Review the Phase 4 log before promoting.")

        if stats.get("retired"):
            rep["notes"].append(f"{stats['retired']} outdated section(s) of replaced files were taken out of the new index.")

        self._move_baseline(run_dir)                       # only now does the last-ingested state move
        rep["result"] = "APPLIED (candidate index ready)" if not remote else "APPLIED (remote Qdrant written)"
        rep["notes"].append("The live index folder was not touched." if not remote else "The remote Qdrant was written directly.")
        rep["next"] = ([f"python scripts/ingest_all.py --promote-index {run_dir.name}   (copies the candidate over data/qdrant_db, after a backup)",
                        "then run the release gate, build a 0%-traffic candidate and test it; deploying is a separate step that needs your approval"]
                       if not remote else ["run the release gate and deploy as usual"])
        self._write_report(run_dir, rep)
        return EXIT_OK, rep

    def _stop(self, run_dir: Path, rep: Dict[str, Any], why: str, log: str = "") -> Tuple[int, Dict[str, Any]]:
        rep["result"], rep["next"] = "STOPPED", []
        rep["notes"].append(why)
        if log.strip():
            rep["notes"].append(log_tail(log))                 # the admin cannot open the log file inside the service: show its end here
        self._write_report(run_dir, rep)
        return EXIT_FAILED, rep

    def _move_baseline(self, run_dir: Path) -> None:
        """
        This run's inventory and manifest become the "last ingested" state. A skipped file was NOT ingested: it keeps its earlier
        record and chunks, or has none, so the next run looks at it again.
        """
        skipped = {s["document_id"] for s in load_skipped(run_dir / "chunk_manifest.json")}
        if not skipped:
            for name in _BASELINE_FILES:
                shutil.copy2(run_dir / name, self.paths.baseline_dir / name)
            return

        def _read(path: Path, empty: Any) -> Any:
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else empty

        inventory = _read(run_dir / "source_inventory.json", [])
        manifest = _read(run_dir / "chunk_manifest.json", {})
        old = load_inventory(self.paths.baseline_dir / "source_inventory.json")
        old_manifest = _read(self.paths.baseline_dir / "chunk_manifest.json", {})
        records = []
        for record in inventory:
            doc_id = record.get("document_id")
            if doc_id not in skipped:
                records.append(record)
            elif old.get(doc_id, {}).get("status") == _VALID:
                records.append(old[doc_id])
        manifest["chunks"] = manifest.get("chunks", []) + [c for c in old_manifest.get("chunks", []) if c.get("document_id") in skipped]
        for name, data in (("source_inventory.json", records), ("chunk_manifest.json", manifest)):
            (self.paths.baseline_dir / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def _backup_baseline(self, run_dir: Path) -> None:
        prev = run_dir / "previous"
        prev.mkdir(exist_ok=True)
        for f in self.paths.baseline_dir.glob("*"):
            if f.is_file():
                shutil.copy2(f, prev / f.name)

    @staticmethod
    def _copy_index(src: Path, dst: Path) -> None:
        if not src.exists():
            raise Refused(f"the live index folder {src} does not exist, so there is nothing to copy as a candidate.")
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".lock"))

    # -- promote -------------------------------------------------------------
    def promote(self, run_id: str) -> Dict[str, Any]:
        run_dir = self.paths.runs_dir / run_id
        candidate = run_dir / "qdrant_candidate"
        report = run_dir / "ingest_report.json"
        if not candidate.exists() or not report.exists():
            raise Refused(f"run {run_id} has no finished candidate index (expected {candidate}).")
        if not str(json.loads(report.read_text(encoding="utf-8")).get("result", "")).startswith("APPLIED"):
            raise Refused(f"run {run_id} did not finish applying, so its candidate is not safe to use.")
        backup = run_dir / "qdrant_previous"
        if backup.exists():
            raise Refused(f"run {run_id} was already promoted (backup {backup} exists).")
        self._copy_index(self.paths.live_index, backup)
        shutil.rmtree(self.paths.live_index)
        shutil.copytree(candidate, self.paths.live_index, ignore=shutil.ignore_patterns(".lock"))
        return {"run_id": run_id, "backup": str(backup), "live": str(self.paths.live_index)}


_P4_FIELDS = {"inserted": r"Points Inserted\s*:\s*(\d+)", "updated": r"Points Updated\s*:\s*(\d+)", "skipped": r"Points Skipped[^:]*:\s*(\d+)",
              "failed": r"Points Failed\s*:\s*(\d+)", "final": r"Qdrant Points Final\s*:\s*(\d+)", "stale": r"Stale Points Detected\s*:\s*(\d+)",
              "retired": r"Points Retired\s*:\s*(\d+)"}


def parse_phase4(text: str) -> Dict[str, int]:
    """The counts Phase 4 prints, read from its output (the phase itself is not changed)."""
    out: Dict[str, int] = {}
    for key, pattern in _P4_FIELDS.items():
        m = re.search(pattern, text or "")
        if m:
            out[key] = int(m.group(1))
    return out


def new_run_id(now: Optional[datetime] = None) -> str:
    return (now or datetime.now()).strftime("%Y%m%d_%H%M%S")


def run_command(mode: str, paths: Paths, *, runner: Runner = subprocess_runner, env: Optional[Dict[str, str]] = None, db_url: str = "",
                bucket: str = "", allow_remote_qdrant: bool = False, promote_id: str = "", log: Callable[[str], None] = print,
                now: Callable[[], datetime] = datetime.now) -> int:
    """The command line's body. Returns the exit code; never raises for an expected refusal."""
    ing = Ingestion(paths, runner=runner, env=env, db_url=db_url, bucket=bucket, log=log, now=now)
    try:
        with _Lock(paths.runs_dir / ".ingest.lock"):
            if mode == "promote":
                result = ing.promote(promote_id)
                log(f"Promoted run {result['run_id']}: the live index is now the candidate. Backup of the old one: {result['backup']}")
                log("Next: run the release gate, build a 0%-traffic candidate and test it. Deploying needs your approval.")
                return EXIT_OK
            run_dir = paths.runs_dir / new_run_id(now())
            code, rep = ing.apply(run_dir, allow_remote_qdrant) if mode == "apply" else ing.check(run_dir)
            log("")
            log(render_text(rep))
            log(f"Report: {run_dir / 'ingest_report.txt'}")
            return code
    except Refused as exc:
        log(f"REFUSED: {exc}")
        return EXIT_REFUSED
