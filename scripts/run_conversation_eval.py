"""
scripts/run_conversation_eval.py

Runs the whole-conversation gold set (eval/conversation_gold.json) through the real conversational pipeline and the real
models, and reports every turn that did not behave as expected. Unlike the unit tests, nothing about the model is stubbed:
this is the check that catches "it answered, but with the wrong thing".

    python scripts/run_conversation_eval.py                       # the gate: every case, 2 runs each
    python scripts/run_conversation_eval.py --repeat 3            # model judgements can flap: 3 runs each
    python scripts/run_conversation_eval.py --only dcgc_paste_after_ask   # exploring one case (never passes the gate)
    python scripts/run_conversation_eval.py --library path/to/lib.py   # a module with install(pipeline_module) that swaps retrieval

It is the RELEASE GATE: thresholds are in eval/release_gate.json, accepted failures in eval/accepted_failures.json (see
src/evaluation/release_gate.py for the rules). Exit code 1 when the verdict is BLOCKED. The report written to
eval/runs/conversation_<timestamp>.json holds the run metadata (code revision, models, prompt fingerprint, evaluation
set, knowledge base), the gate decision, and for every turn the classification, validation result, retrieval and
per-stage timing, so two reports can be compared.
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


def check_turn(resp, expect: dict, seconds: float = 0.0) -> list:
    from src.generation.render_markdown import is_generated_use_case
    problems = []
    trace = getattr(resp, "trace", None) or {}
    for key, actual, label in (("max_llm_calls", trace.get("llm_calls"), "model calls"),
                               ("max_tokens_in", trace.get("tokens_in"), "input tokens"),
                               ("max_tokens_out", trace.get("tokens_out"), "output tokens"),
                               ("max_seconds", seconds, "seconds")):
        if key in expect and actual is not None and actual > expect[key]:
            problems.append(f"performance: {actual} {label} is over the limit of {expect[key]}")
    outcome = classify(resp)
    wanted = expect.get("outcome")
    if wanted:
        wanted = [wanted] if isinstance(wanted, str) else wanted
        if outcome not in wanted:
            problems.append(f"outcome was '{outcome}', expected {wanted}")
    docs, text = source_docs(resp), answer_text(resp)
    low = text.lower()
    if "max_source_docs" in expect and len(docs) > expect["max_source_docs"]:
        problems.append(f"built from {len(docs)} source documents {docs}, expected at most {expect['max_source_docs']}")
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


@contextlib.contextmanager
def case_environment(case: dict):
    """
    Cases with a `setup` run against a throwaway database, never the one the machine is configured for: reviewer
    corrections are written to it, and reviewed guidance is switched on for the case only. Everything is put back after.
    """
    setup = case.get("setup")
    if not setup:
        yield
        return
    import os
    import tempfile
    saved = {k: os.environ.get(k) for k in ("DATABASE_URL", "REVIEW_GUIDANCE")}
    folder = tempfile.mkdtemp(prefix="econz-eval-")
    try:
        # A run against a local library (a sqlite copy, as scripts/run_local_preview.py makes) keeps its chunks: the throwaway database starts as a COPY of it,
        # so the retrieval of the case finds the library and only the reviews are the case's own. (An empty database made these cases crash with "no such
        # table: chunks" whenever the library was not on the machine's default database.)
        current = saved.get("DATABASE_URL") or ""
        source = Path(current[len("sqlite:///"):]) if current.startswith("sqlite:///") else None
        target = Path(folder) / "review_setup.db"
        if source is not None and source.is_file():
            import shutil as _shutil
            _shutil.copyfile(source, target)
        os.environ["DATABASE_URL"] = f"sqlite:///{target}"
        os.environ["REVIEW_GUIDANCE"] = "true"
        from src.storage import review_store
        from src.storage.chat_store import init_chat_tables
        init_chat_tables()
        for n, review in enumerate(setup.get("reviews", []), 1):
            review_store.record_rating(f"eval-user-{n}", "eval@example.com", f"eval-session-{n}", 1, review["question"],
                                       review.get("answer", "an earlier answer"), "badge", [], "down", review.get("reason", ""))
            rid = review_store.list_reviews("pending")["reviews"][0]["id"]
            review_store.set_verdict(rid, review["verdict"], review.get("note", ""), "eval@example.com")
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        import shutil
        shutil.rmtree(folder, ignore_errors=True)


def run_case(case: dict, process, make_store) -> list:
    store, conv = make_store(), f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
    rows = []
    with case_environment(case):
        for turn in case["turns"]:
            buf = io.StringIO()
            started = time.perf_counter()
            try:
                with contextlib.redirect_stdout(buf):
                    resp = process(turn["say"], conv, store=store)
            except Exception as exc:                      # a crash is a failure, not a reason to stop the run
                rows.append({"say": turn["say"][:100], "outcome": "crash", "problems": [f"crashed: {type(exc).__name__}: {exc}"], "text": "", "docs": [], "seconds": 0})
                break
            seconds = round(time.perf_counter() - started, 1)
            problems = check_turn(resp, turn.get("expect", {}), seconds)
            rows.append({"say": turn["say"][:100], "outcome": classify(resp), "problems": problems,
                         "text": answer_text(resp)[:700], "docs": source_docs(resp), "seconds": seconds,
                         **turn_record(resp)})
    return rows


def turn_record(resp) -> dict:
    """What the system did on this turn, for comparing runs: its classification, validation result, retrieval and timing."""
    g = resp.grounded_response
    pkg = getattr(resp, "evidence_package", None)
    plan = getattr(getattr(resp, "resolved_query", None), "retrieval_plan", None)
    return {
        "classification": {
            "route": getattr(resp, "route", "") or "normal",
            "answer_intent": getattr(g, "intent", None),
            "turn_intent": getattr(getattr(getattr(resp, "resolved_query", None), "turn_intent", None), "value", None),
            "retrieval_mode": getattr(plan, "retrieval_mode", None),
            "clarification": bool(getattr(resp, "clarification_needed", False)),
        },
        "validation": {
            "grounded": getattr(g, "is_grounded", None), "evidence_summary": getattr(g, "evidence_summary", None),
            "error": (getattr(g, "error", "") or getattr(resp, "error", "") or None),
            "proposal_basis": bool(getattr(resp, "proposal_basis", False)),
        },
        "retrieval": {
            "chunks": getattr(pkg, "final_count", None), "retrieval_ms": getattr(pkg, "retrieval_latency_ms", None),
            "rerank_ms": getattr(pkg, "reranking_latency_ms", None), "total_ms": getattr(pkg, "total_latency_ms", None),
        } if pkg is not None else None,
        "trace": getattr(resp, "trace", None),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2, help="runs per case (the gate needs at least eval/release_gate.json min_repeats)")
    ap.add_argument("--only", default="", help="comma-separated case ids (a partial run can never PASS the gate)")
    ap.add_argument("--library", default="")
    ap.add_argument("--gate-config", default=str(ROOT / "eval" / "release_gate.json"))
    ap.add_argument("--accepted", default=str(ROOT / "eval" / "accepted_failures.json"))
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from src.conversation import conversational_pipeline as cp
    from src.conversation.conversation_store import InMemoryConversationStore
    from src.evaluation import release_gate, run_metadata
    lib = None
    if args.library:
        spec = importlib.util.spec_from_file_location("eval_library", args.library)
        lib = importlib.util.module_from_spec(spec); spec.loader.exec_module(lib)
        lib.install(cp)

    all_cases = json.load(open(GOLD, encoding="utf-8"))["cases"]
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    cases = [c for c in all_cases if not only or c["id"] in only]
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

    gate_cfg = release_gate.load_json(args.gate_config, {})
    accepted = release_gate.load_json(args.accepted, {}).get("accepted", [])
    decision = release_gate.evaluate(report, all_cases, gate_cfg, accepted)       # against the WHOLE set: a partial run cannot pass
    metadata = run_metadata.collect(GOLD, lib, args.library, {"repeat": args.repeat, "only": sorted(only) or None, "partial": bool(only)})

    out = ROOT / "eval" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"conversation_{time.strftime('%Y%m%d_%H%M%S')}.json"
    json.dump({"metadata": metadata, "gate": decision, "cases": report}, open(path, "w", encoding="utf-8"), indent=1)

    t, lat = decision["totals"], decision["latency"]
    print(f"\n{'=' * 78}\nRELEASE GATE: {decision['verdict']}")
    for reason in decision["reasons"]:
        print(f"  - {reason}")
    print(f"clean case-runs: {t['clean']}/{t['case_runs']} ({t['clean_rate']:.1%}); cases: {t['cases']}; repeats: {args.repeat}")
    for sev, v in decision["by_severity"].items():
        if v["case_runs"]:
            print(f"  {sev:8} {v['clean']}/{v['case_runs']} clean")
    for e in decision["accepted"]:
        print(f"  ACCEPTED failure: {e['case']} ({e['severity']}, {e['clean_runs']}) by {e['accepted_by']}: {e['reason']}")
    if decision["uncovered_categories"]:
        print("  categories with no case yet: " + ", ".join(f"{k} {release_gate.CATEGORIES[k]}" for k in decision["uncovered_categories"]))
    if lat:
        a = lat["all"]
        print(f"latency (seconds): p50 {a['p50']}  p95 {a['p95']}  max {a['max']}  "
              f"({'gated' if decision['latency_gated'] else 'reported only: no baseline threshold set'})")
    cost = decision.get("cost") or {}
    if cost:
        c, tin, tout = cost["llm_calls"], cost["tokens_in"], cost["tokens_out"]
        print(f"per turn: model calls mean {c['mean']} p50 {c['p50']} p95 {c['p95']} max {c['max']}; tokens in mean {tin['mean']:.0f} "
              f"p95 {tin['p95']:.0f}; tokens out mean {tout['mean']:.0f} p95 {tout['p95']:.0f}; total tokens {cost['total_tokens_in']} in "
              f"({cost.get('total_tokens_in_cached', 0)} of them served from the provider's cache) / "
              f"{cost['total_tokens_out']} out over {cost['turns']} turns")
        print("  where it goes (per turn):")
        for name, v in list(cost["by_caller"].items())[:8]:
            print(f"    {name.replace('src.', ''):62} {v['calls_per_turn']:>5} calls  {v['seconds_per_turn']:>5}s  "
                  f"{v['tokens_in_per_turn']:>6} in  {v['tokens_out_per_turn']:>5} out")
    print(f"revision {metadata['application_revision']} (dirty: {metadata['git']['dirty']}), prompts {metadata['prompts']['hash']}, "
          f"model {metadata['generation_model']}, knowledge base: {metadata['knowledge_base'].get('source')}")
    print(f"Report: {path}")
    return 1 if decision["verdict"] == "BLOCKED" else 0


if __name__ == "__main__":
    sys.exit(main())
