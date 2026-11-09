"""
scripts/run_conversation_eval.py

Runs the whole-conversation gold set (eval/conversation_gold.json) through the real conversational pipeline and the real
models, and reports every turn that did not behave as expected. Unlike the unit tests, nothing about the model is stubbed:
this is the check that catches "it answered, but with the wrong thing".

    python scripts/run_conversation_eval.py                       # every case once
    python scripts/run_conversation_eval.py --repeat 3            # model judgements can flap: 3 runs each
    python scripts/run_conversation_eval.py --only dcgc_paste_after_ask
    python scripts/run_conversation_eval.py --library path/to/lib.py   # a module with install(pipeline_module) that swaps retrieval

Exit code 1 when any check fails. Results are written to eval/runs/conversation_<timestamp>.json.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GOLD = ROOT / "eval" / "conversation_gold.json"


def classify(resp) -> str:
    from src.generation.render_markdown import is_generated_use_case
    g = resp.grounded_response
    if g is None:
        return "clarify"
    if getattr(resp, "deliverables", None):
        return "deliverable"
    if g.out_of_scope:
        return "refused"
    if g.intent == "CHAT":
        return "chat"
    if is_generated_use_case(g):
        return "ideas"
    return "library"


def answer_text(resp) -> str:
    from src.generation.render_markdown import render_sections_markdown
    if getattr(resp, "deliverables", None):
        return " ".join(json.dumps(d.content, default=str) for d in resp.deliverables)
    g = resp.grounded_response
    if g is None:
        return resp.clarification_message or ""
    text = render_sections_markdown(g) if g.sections else (g.error or "")
    note = (getattr(resp, "coverage_note", "") or "").strip()
    return f"{text}\n\nNot covered: {note}" if note else text            # what the server shows after the answer


def source_docs(resp) -> list:
    pkg = getattr(resp, "evidence_package", None)
    g = resp.grounded_response
    if pkg is None or not getattr(pkg, "items", None):
        return []
    if getattr(resp, "deliverables", None) or g is None:
        return sorted({i.document_id for i in pkg.items})
    used = set(g.chunk_ids_used or [])
    return sorted({i.document_id for i in pkg.items if i.chunk_id in used})


def check_turn(resp, expect: dict) -> list:
    from src.generation.render_markdown import is_generated_use_case
    problems = []
    outcome = classify(resp)
    wanted = expect.get("outcome")
    if wanted:
        wanted = [wanted] if isinstance(wanted, str) else wanted
        if outcome not in wanted:
            problems.append(f"outcome was '{outcome}', expected {wanted}")
    docs, text = source_docs(resp), answer_text(resp)
    low = text.lower()
    if expect.get("cites_any") and not any(d.startswith(tuple(expect["cites_any"])) for d in docs):
        problems.append(f"none of the sources {docs} start with any of {expect['cites_any']}")
    unless = expect.get("cites_any_unless_refused")
    if unless and outcome not in ("refused", "clarify") and not any(d.startswith(tuple(unless)) for d in docs):
        problems.append(f"answered, but from none of {unless} (sources: {docs}): it does not use the library at all")
    bad = [d for d in docs if d.startswith(tuple(expect.get("cites_none", [])))]
    if bad:
        problems.append(f"cited sources that must not be used: {bad}")
    if expect.get("ends_with_question"):
        last = next((ln for ln in reversed(text.strip().splitlines()) if ln.strip()), "")
        if not last.strip().rstrip("*_> ").endswith("?"):
            problems.append(f"does not end with a question to the user (last line: {last.strip()[:90]!r})")
    for term in expect.get("text_none", []):
        if term.lower() in low:
            problems.append(f"text contains '{term}'")
    for group in expect.get("text_any", []):
        if not any(t.lower() in low for t in group):
            problems.append(f"text contains none of {group}")
    if expect.get("not_generated") and resp.grounded_response is not None and is_generated_use_case(resp.grounded_response):
        problems.append("labelled as a generated use case")
    if expect.get("proposal_marked"):
        marked = bool(getattr(resp, "proposal_basis", False))
        subtitle_ok = False
        for d in getattr(resp, "deliverables", None) or []:
            slides = (d.content or {}).get("slides", []) if isinstance(d.content, dict) else []
            subtitle_ok = subtitle_ok or any(str(s.get("subtitle", "")).startswith("Proposal concept") for s in slides if s.get("slide_type") == "title_slide")
        if not (marked and subtitle_ok):
            problems.append(f"deliverable not marked as a proposal (proposal_basis={marked}, title slide marked={subtitle_ok})")
    return problems


def run_case(case: dict, process, make_store) -> list:
    store, conv = make_store(), f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
    rows = []
    for turn in case["turns"]:
        buf = io.StringIO()
        started = time.perf_counter()
        try:
            with contextlib.redirect_stdout(buf):
                resp = process(turn["say"], conv, store=store)
        except Exception as exc:                      # a crash is a failure, not a reason to stop the run
            rows.append({"say": turn["say"][:100], "outcome": "crash", "problems": [f"crashed: {type(exc).__name__}: {exc}"], "text": "", "docs": [], "seconds": 0})
            break
        problems = check_turn(resp, turn.get("expect", {}))
        rows.append({"say": turn["say"][:100], "outcome": classify(resp), "problems": problems,
                     "text": answer_text(resp)[:700], "docs": source_docs(resp), "seconds": round(time.perf_counter() - started, 1)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--only", default="")
    ap.add_argument("--library", default="")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from src.conversation import conversational_pipeline as cp
    from src.conversation.conversation_store import InMemoryConversationStore
    if args.library:
        spec = importlib.util.spec_from_file_location("eval_library", args.library)
        lib = importlib.util.module_from_spec(spec); spec.loader.exec_module(lib)
        lib.install(cp)

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    cases = [c for c in json.load(open(GOLD, encoding="utf-8"))["cases"] if not only or c["id"] in only]
    report, failed = [], 0
    for case in cases:
        runs = [run_case(case, cp.process_conversation_turn, InMemoryConversationStore) for _ in range(args.repeat)]
        bad_runs = sum(1 for rows in runs if any(r["problems"] for r in rows))
        failed += bad_runs
        status = "PASS" if bad_runs == 0 else ("FLAKY" if bad_runs < args.repeat else "FAIL")
        print(f"\n[{status}] {case['id']}  ({args.repeat - bad_runs}/{args.repeat} runs clean)  - {case.get('why', '')}")
        for n, rows in enumerate(runs, 1):
            for r in rows:
                if r["problems"]:
                    print(f"   run {n}: '{r['say']}' -> {r['outcome']}")
                    for p in r["problems"]:
                        print(f"        x {p}")
        report.append({"id": case["id"], "status": status, "runs": runs})

    out = ROOT / "eval" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"conversation_{time.strftime('%Y%m%d_%H%M%S')}.json"
    json.dump(report, open(path, "w", encoding="utf-8"), indent=1)
    total = len(cases) * args.repeat
    print(f"\n{total - failed}/{total} case-runs clean. Report: {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
