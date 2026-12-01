"""
src/ingestion/web_jobs.py

Runs the real ingestion from the admin panel, in the background, inside the service.

    start("apply")  ->  a row in ingestion_runs (status running)  ->  a background thread that:
        1. pulls the last ingested baseline from the bucket,
        2. runs the real command  `python scripts/ingest_all.py --apply --live-index <the index being served>`  as a child process
           (so a heavy run cannot take the service's own memory, and a crash in it cannot take the service down),
        3. reads the command's own report,
        4. after a successful apply: stores the candidate index and the new baseline in the bucket,
        5. records how it ended. That record IS the notification: a finished run the admin has not looked at yet.

Nothing here is simulated: the status shown is the status of the real child process, and the report is the one the command wrote.
Rules: one run at a time; a new apply is refused while an earlier candidate is still waiting to be made live (its chunks are in the
database and its vectors only in that candidate, so a second candidate built from the live index would silently lack them).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.ingestion import live_index
from src.storage import ingestion_store

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_TIMEOUT_S = 30 * 60


class Busy(Exception):
    """A run cannot start now. The message is safe to show to the admin."""


def _tail(text: str, lines: int = 12) -> str:
    return "\n".join((text or "").strip().splitlines()[-lines:])


_STEP_WORDS = {
    "phase1_inventory": "Reading the files in the bucket", "phase2_chunking": "Splitting the files into sections",
    "phase3_db_dry_run": "Checking the database", "phase3_db_write": "Saving to the database", "phase4_index": "Building the search index",
}


def failure_reason(report: Dict[str, Any], output: str = "") -> str:
    """
    Why a run stopped, most useful line first: the step that failed and its own message ("Building the search index stopped: Reconciliation
    mismatch ..."), then the other notes. The note that says nothing was ingested here before is background, not a reason, so it goes last
    (it used to come first, and the panel showed it as the cause of every first failure).
    """
    lines: List[str] = []
    for step in report.get("steps") or []:
        if step.get("exit_code") not in (0, None):
            what = _STEP_WORDS.get(step.get("name", ""), step.get("name", "A step"))
            lines.append(f"{what} stopped: {step.get('note') or 'it failed (see the report)'}")
    notes = [n for n in report.get("notes", []) if n]
    background = [n for n in notes if n.startswith("There is no earlier ingested state")]
    lines += [n for n in notes if n not in background and n not in lines] + background
    return "\n".join(lines) or _tail(output)


class JobManager:
    def __init__(self, root: Path = PROJECT_ROOT, state_factory: Optional[Callable[[], Any]] = None, store: Any = ingestion_store,
                 popen: Callable[..., Any] = subprocess.Popen, python: str = sys.executable, timeout_s: float = DEFAULT_TIMEOUT_S,
                 sync: bool = False) -> None:
        self.root, self.store, self.popen, self.python, self.timeout_s = Path(root), store, popen, python, timeout_s
        self._state_factory = state_factory
        self._lock = threading.Lock()
        self.publisher: Optional[Callable[[int, str], Any]] = None      # set by the server: publishes a finished run
        self._sync = sync                                     # tests run the job in the calling thread

    def _state(self) -> Any:
        if self._state_factory:
            return self._state_factory()
        from src.ingestion.web_state import StateStore
        return StateStore()

    # -- starting ------------------------------------------------------------
    def start(self, mode: str, who: str, publish: bool = False) -> Dict[str, Any]:
        if mode not in ("check", "apply"):
            raise ValueError("mode must be check or apply")
        with self._lock:
            if self.store.running_run():
                raise Busy("An ingestion is already running. Wait for it to finish.")
            if mode == "apply":
                waiting = self.store.ready_candidate()
                if waiting:
                    raise Busy(f"The result of ingestion #{waiting['id']} is waiting to be made live. Make it live (or roll back) before "
                               "ingesting again, otherwise the new run would not include it.")
            pk = self.store.create_run(mode, who)
        job = (pk, mode, who if publish and mode == "apply" else "")
        if self._sync:
            self._run(*job)
        else:
            threading.Thread(target=self._run, args=job, daemon=True, name=f"ingestion-{pk}").start()
        return self.store.get_run(pk)

    # -- the job -------------------------------------------------------------
    def _run(self, pk: int, mode: str, publish_as: str = "") -> None:
        try:
            self._run_inner(pk, mode)
            if publish_as:
                self._publish(pk, publish_as)
        except Exception as exc:                              # a crash in the job itself: say so, never leave "running"
            print(f"[ingestion] run {pk} crashed: {type(exc).__name__}: {exc}")
            try:
                self.store.finish_run(pk, status="failed", result="ERROR", exit_code=None, error=f"{type(exc).__name__}: {exc}")
            except Exception:
                pass

    def _publish(self, pk: int, who: str) -> None:
        """
        Publish a run that just succeeded. The same safety check as the Publish button applies; when it refuses (or anything else
        goes wrong) the result simply stays waiting for the administrator, and the log says why. Search is never left half changed.
        """
        run = self.store.get_run(pk)
        if not self.publisher or not run or not run.get("candidate_ready"):
            return
        try:
            self.publisher(pk, who)
            print(f"[ingestion] run {pk} published automatically for {who}")
        except Exception as exc:
            print(f"[ingestion] run {pk} NOT published automatically ({type(exc).__name__}: {exc}); waiting for the administrator")

    def _run_inner(self, pk: int, mode: str) -> None:
        baseline_dir = self.root / "artifacts" / "ingestion"
        runs_dir = baseline_dir / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        state = self._state()
        had_local = (baseline_dir / "chunk_manifest.json").exists()
        found = state.pull_baseline(baseline_dir)             # the bucket is the durable copy; the container's disk is not
        first_run = not found and not had_local               # nothing was ever ingested from here: everything will count as new
        log_path = runs_dir / f"job_{pk}.log"

        cmd = [self.python, str(self.root / "scripts" / "ingest_all.py"), "--live-index", str(live_index.active_path())]
        if mode == "apply":
            cmd.append("--apply")
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            kwargs: Dict[str, Any] = {"cwd": str(self.root), "env": env, "stdout": log, "stderr": subprocess.STDOUT}
            if os.name == "posix":
                kwargs["preexec_fn"] = lambda: os.nice(10)      # the service keeps answering users while this runs
            proc = self.popen(cmd, **kwargs)
            deadline = time.monotonic() + self.timeout_s
            code: Optional[int] = None
            while code is None:
                code = proc.poll()
                if code is None:
                    if time.monotonic() > deadline:
                        proc.kill()
                        self.store.finish_run(pk, status="failed", result="TIMED OUT", exit_code=None,
                                              error=f"The ingestion ran longer than {self.timeout_s / 60:.0f} minutes and was stopped.")
                        return
                    time.sleep(0.5 if not self._sync else 0.01)
        output = log_path.read_text(encoding="utf-8", errors="replace")

        match = re.search(r"^Report:\s*(.+?)\s*$", output, re.M)
        run_dir = Path(match.group(1)).parent if match else None
        report_json = run_dir / "ingest_report.json" if run_dir else None
        if not report_json or not report_json.exists():
            tail = _tail(output)
            print(f"[ingestion] run {pk} NO REPORT (exit {code}). Last output:\n{tail}")
            self.store.finish_run(pk, status="failed", result="NO REPORT", exit_code=code,
                                  error="The ingestion produced no report.\n" + tail)
            return
        import json
        report = json.loads(report_json.read_text(encoding="utf-8"))
        text = (run_dir / "ingest_report.txt").read_text(encoding="utf-8") if (run_dir / "ingest_report.txt").exists() else ""
        run_id = run_dir.name
        self.store.set_run_id(pk, run_id)
        summary = {"files": {k: (len(v) if isinstance(v, list) else v) for k, v in report["files"].items() if k != "renamed"},
                   "chunks": {k: v for k, v in report["chunks"].items() if k != "by_document"},
                   "by_document": report["chunks"].get("by_document", {}), "new_files": report["files"].get("new", []),
                   "changed_files": report["files"].get("changed", []), "invalid": report["files"].get("invalid", []),
                   "first_run": first_run}

        if code not in (0, 10):                               # 1 failed, 2 refused
            reason = failure_reason(report, output)
            print(f"[ingestion] run {pk} FAILED (exit {code}): {reason[:600]}")
            shutil.rmtree(run_dir / "qdrant_candidate", ignore_errors=True)    # a failed run keeps no copy of the index in the service's memory
            self.store.finish_run(pk, status="failed", result=report.get("result", "FAILED"), exit_code=code, summary=summary,
                                  report=text, error=reason)
            return

        candidate_key, points = "", None
        if mode == "apply" and str(report.get("result", "")).startswith("APPLIED"):
            candidate = run_dir / "qdrant_candidate"
            pushed = state.push_candidate(run_id, candidate)   # the finished index, kept in the bucket
            state.push_baseline(baseline_dir)                  # and the new "last ingested" state
            candidate_key, points = pushed["key"], (report.get("index") or {}).get("final")
            shutil.rmtree(candidate, ignore_errors=True)       # the container's disk is memory: do not keep a second copy
            summary["candidate"] = {**pushed, "points": points, "retired": (report.get("index") or {}).get("retired", 0)}
        self.store.finish_run(pk, status="succeeded", result=report.get("result", ""), exit_code=code, summary=summary, report=text,
                              candidate_key=candidate_key, candidate_points=points)
