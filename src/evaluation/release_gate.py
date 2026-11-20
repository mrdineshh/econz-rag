"""
src/evaluation/release_gate.py

Decides whether a conversation-evaluation report allows a release. Pure functions: they read a report and a few small
JSON files, and call nothing else, so the decision is the same on any machine and can be unit tested.

Terms (do not confuse them):
  case        one scenario in eval/conversation_gold.json (one or more turns)
  case-run    one execution of one case (a case is run several times because model output varies)
  clean       a case-run in which every turn met every expectation and nothing crashed

Rules (thresholds live in eval/release_gate.json, never in code):
  * every critical case-run must be clean (default 100%)          -> else BLOCKED
  * overall share of clean case-runs at least `min_clean_rate`     -> else BLOCKED
  * each case run at least `min_repeats` times                     -> else BLOCKED (one run cannot show flakiness)
  * every case has a valid severity and category                   -> else BLOCKED
  * a failure may be accepted only by an explicit entry in eval/accepted_failures.json (who, why, when); an accepted
    failure does not block, and is listed in the report so it stays visible.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

SEVERITIES = ("critical", "major", "minor")
CATEGORIES = {
    "A": "Query understanding and routing",
    "B": "Industry and use-case retrieval",
    "C": "Multi-turn conversation handling",
    "D": "Pasted-text understanding",
    "E": "Sales pitch and email generation",
    "F": "Presentation and document generation",
    "G": "Evidence grounding and citation correctness",
    "H": "Out-of-scope detection",
    "I": "Derived suggestion labelling",
    "J": "Reviewer correction and feedback handling",
    "K": "Response consistency",
    "L": "Performance",
}

DEFAULT_GATE = {"min_clean_rate": 0.95, "critical_min_clean_rate": 1.0, "min_repeats": 2,
                "latency_p95_max_s": None, "latency_max_s": None}


def load_json(path: Optional[Path], default: Any) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")) if path and Path(path).exists() else default
    except Exception:
        return default


def validate_gold(cases: List[Dict[str, Any]]) -> List[str]:
    """Problems with the evaluation set itself (so a mistake in it cannot quietly weaken the gate)."""
    problems, seen = [], set()
    for case in cases:
        cid = case.get("id", "?")
        if cid in seen:
            problems.append(f"{cid}: duplicate id")
        seen.add(cid)
        if case.get("severity") not in SEVERITIES:
            problems.append(f"{cid}: severity must be one of {SEVERITIES}")
        cats = case.get("categories")
        if not cats or any(c not in CATEGORIES for c in cats):
            problems.append(f"{cid}: categories must be a non-empty list of {sorted(CATEGORIES)}")
        if not case.get("turns"):
            problems.append(f"{cid}: no turns")
        if case.get("needs_expectation"):
            problems.append(f"{cid}: still a draft (needs_expectation): a person must write its expectations first")
        for n, turn in enumerate(case.get("turns", []), 1):
            if not turn.get("say") or not isinstance(turn.get("expect"), dict) or not turn["expect"]:
                problems.append(f"{cid} turn {n}: needs `say` and a non-empty `expect`")
            elif "TODO" in turn["expect"]:
                problems.append(f"{cid} turn {n}: the `expect` still has a TODO")
    return problems


def case_run_is_clean(rows: List[Dict[str, Any]]) -> bool:
    return bool(rows) and all(not r.get("problems") and r.get("outcome") != "crash" for r in rows)


def _percentile(values: List[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def latency_stats(report: List[Dict[str, Any]]) -> Dict[str, Any]:
    secs = [r["seconds"] for c in report for run in c["runs"] for r in run if r.get("seconds")]
    if not secs:
        return {}
    by_outcome: Dict[str, List[float]] = {}
    for c in report:
        for run in c["runs"]:
            for r in run:
                if r.get("seconds"):
                    by_outcome.setdefault(r["outcome"], []).append(r["seconds"])
    def block(v):
        return {"n": len(v), "p50": round(statistics.median(v), 1), "p95": round(_percentile(v, .95), 1), "max": round(max(v), 1)}
    return {"all": block(secs), "by_outcome": {k: block(v) for k, v in sorted(by_outcome.items())}}


def release_allowed(runs_dir: Path, fingerprint: str, max_age_hours: float = 24.0, now: Optional[float] = None) -> Dict[str, Any]:
    """
    May this exact code be released? True only if a COMPLETE gate run (not partial) passed on code with this fingerprint
    less than `max_age_hours` ago. Looks at every report in `runs_dir`, newest first, and says why when the answer is no.
    """
    import time as _time
    now = _time.time() if now is None else now
    reports = sorted(Path(runs_dir).glob("conversation_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not reports:
        return {"allowed": False, "reason": f"no evaluation report found in {runs_dir}: run scripts/run_conversation_eval.py"}
    newest_seen = None
    for path in reports:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            meta, gate = data["metadata"], data["gate"]
        except Exception:
            continue
        if meta.get("partial") or gate.get("verdict") != "PASS":
            newest_seen = newest_seen or f"{path.name}: {'partial run' if meta.get('partial') else gate.get('verdict')}"
            continue
        if meta.get("code_fingerprint") != fingerprint:
            newest_seen = newest_seen or f"{path.name}: passed, but on different code (the code has changed since)"
            continue
        age_hours = (now - path.stat().st_mtime) / 3600.0
        if age_hours > max_age_hours:
            return {"allowed": False, "reason": f"the last passing gate for this code ({path.name}) is {age_hours:.0f} h old (limit {max_age_hours:.0f} h)"}
        return {"allowed": True, "reason": f"{path.name} passed {gate['totals']['clean']}/{gate['totals']['case_runs']} on this exact code, {age_hours:.1f} h ago",
                "report": path.name}
    return {"allowed": False, "reason": f"no passing, complete gate run for this code. Newest: {newest_seen or 'none readable'}"}


def cost_stats(report: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Where the model cost goes, from the per-turn traces: model calls and tokens per turn (overall and by outcome), and the
    callers (module.function) that account for the calls, time and tokens. Tokens are the real unit of cost; dollars appear
    only when prices are configured (see stage_timing._estimate_cost).
    """
    turns = [(r["outcome"], r["trace"]) for c in report for run in c["runs"] for r in run if r.get("trace")]
    if not turns:
        return {}

    def block(values: List[float]) -> Dict[str, float]:
        return {"mean": round(statistics.mean(values), 1), "p50": round(statistics.median(values), 1),
                "p95": round(_percentile(values, .95), 1), "max": round(max(values), 1)}

    callers: Dict[str, Dict[str, float]] = {}
    for _, trace in turns:
        for name, agg in (trace.get("by_caller") or {}).items():
            slot = callers.setdefault(name, {"calls": 0, "ms": 0.0, "tokens_in": 0, "tokens_out": 0, "tokens_cached": 0})
            slot["calls"] += agg.get("n", 0)
            slot["ms"] += agg.get("ms", 0.0)
            slot["tokens_in"] += agg.get("tokens_in", 0)
            slot["tokens_out"] += agg.get("tokens_out", 0)
            slot["tokens_cached"] += agg.get("tokens_cached", 0)
    n = len(turns)
    by_caller = {name: {"calls_per_turn": round(v["calls"] / n, 2), "seconds_per_turn": round(v["ms"] / 1000.0 / n, 2),
                        "tokens_in_per_turn": round(v["tokens_in"] / n), "tokens_out_per_turn": round(v["tokens_out"] / n),
                        "tokens_cached_per_turn": round(v["tokens_cached"] / n)}
                 for name, v in sorted(callers.items(), key=lambda kv: -(kv[1]["tokens_in"] + 4 * kv[1]["tokens_out"]))}
    by_outcome: Dict[str, Dict[str, Any]] = {}
    for outcome in sorted({o for o, _ in turns}):
        t = [tr for o, tr in turns if o == outcome]
        by_outcome[outcome] = {"turns": len(t), "llm_calls": block([x.get("llm_calls", 0) for x in t]),
                               "tokens_in": block([x.get("tokens_in", 0) for x in t]), "tokens_out": block([x.get("tokens_out", 0) for x in t])}
    costs = [t["estimated_cost_usd"] for _, t in turns if t.get("estimated_cost_usd") is not None]
    return {
        "turns": n,
        "llm_calls": block([t.get("llm_calls", 0) for _, t in turns]),
        "tokens_in": block([t.get("tokens_in", 0) for _, t in turns]),
        "tokens_out": block([t.get("tokens_out", 0) for _, t in turns]),
        "embed_calls": block([t.get("embed_calls", 0) for _, t in turns]),
        "total_tokens_in": sum(t.get("tokens_in", 0) for _, t in turns),
        "total_tokens_in_cached": sum(t.get("tokens_in_cached", 0) for _, t in turns),   # the part the provider served from its cache
        "total_tokens_out": sum(t.get("tokens_out", 0) for _, t in turns),
        "estimated_cost_usd_total": round(sum(costs), 4) if costs else None,
        "by_outcome": by_outcome,
        "by_caller": by_caller,
    }


def evaluate(report: List[Dict[str, Any]], gold_cases: List[Dict[str, Any]], gate: Optional[Dict[str, Any]] = None,
             accepted: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    gate = {**DEFAULT_GATE, **(gate or {})}
    meta = {c["id"]: c for c in gold_cases}
    accepted_ids = {a["case_id"]: a for a in (accepted or []) if a.get("case_id") and a.get("reason") and a.get("accepted_by")}
    reasons: List[str] = []

    gold_problems = validate_gold(gold_cases)
    reasons += [f"evaluation set: {p}" for p in gold_problems]

    totals = {"cases": len(report), "case_runs": 0, "clean": 0}
    by_sev = {s: {"case_runs": 0, "clean": 0} for s in SEVERITIES}
    by_cat = {k: {"case_runs": 0, "clean": 0} for k in CATEGORIES}
    flaky, failing, accepted_used, too_few_runs = [], [], [], []

    for c in report:
        cid, runs = c["id"], c["runs"]
        info = meta.get(cid, {})
        sev = info.get("severity") if info.get("severity") in SEVERITIES else "major"
        cleans = [case_run_is_clean(r) for r in runs]
        totals["case_runs"] += len(runs)
        totals["clean"] += sum(cleans)
        by_sev[sev]["case_runs"] += len(runs)
        by_sev[sev]["clean"] += sum(cleans)
        for cat in info.get("categories", []):
            if cat in by_cat:
                by_cat[cat]["case_runs"] += len(runs)
                by_cat[cat]["clean"] += sum(cleans)
        if len(runs) < gate["min_repeats"]:
            too_few_runs.append(cid)
        if all(cleans):
            continue
        entry = {"case": cid, "severity": sev, "clean_runs": f"{sum(cleans)}/{len(runs)}", "unclean_runs": len(runs) - sum(cleans),
                 "status": "FLAKY" if any(cleans) else "FAIL"}
        (flaky if any(cleans) else failing).append(entry)
        if cid in accepted_ids:
            accepted_used.append({**entry, **{k: accepted_ids[cid][k] for k in ("reason", "accepted_by")}})

    accepted_cases = {a["case"] for a in accepted_used}
    blocking = [e for e in failing + flaky if e["case"] not in accepted_cases]

    crit_failed = [e for e in blocking if e["severity"] == "critical"]
    if crit_failed:
        # (critical_min_clean_rate is 1.0 by default: one unclean critical run blocks. A lower value is a conscious choice.)
        crit = by_sev["critical"]
        crit_rate = crit["clean"] / crit["case_runs"] if crit["case_runs"] else 1.0
        if crit_rate < gate["critical_min_clean_rate"]:
            reasons.append("critical cases not clean enough (" + ", ".join(f"{e['case']} {e['clean_runs']}" for e in crit_failed)
                           + f"): {crit_rate:.1%} of critical case-runs clean, required {gate['critical_min_clean_rate']:.0%}")
    rate = totals["clean"] / totals["case_runs"] if totals["case_runs"] else 0.0
    # An explicitly accepted failure does not block the release, but the real rate is always reported next to the effective one.
    effective_clean = totals["clean"] + sum(e["unclean_runs"] for e in accepted_used)
    effective_rate = effective_clean / totals["case_runs"] if totals["case_runs"] else 0.0
    if effective_rate < gate["min_clean_rate"]:
        reasons.append(f"clean case-runs {rate:.1%} (accepted failures counted as clean: {effective_rate:.1%}) is below {gate['min_clean_rate']:.0%}")
    if too_few_runs:
        reasons.append(f"fewer than {gate['min_repeats']} runs for: " + ", ".join(too_few_runs))
    missing = sorted(set(meta) - {c["id"] for c in report})
    if missing and not gold_problems:
        reasons.append("cases not run: " + ", ".join(missing))

    lat = latency_stats(report)
    perf = []
    if lat and gate.get("latency_p95_max_s") is not None and lat["all"]["p95"] > gate["latency_p95_max_s"]:
        perf.append(f"p95 latency {lat['all']['p95']}s exceeds {gate['latency_p95_max_s']}s")
    if lat and gate.get("latency_max_s") is not None and lat["all"]["max"] > gate["latency_max_s"]:
        perf.append(f"max latency {lat['all']['max']}s exceeds {gate['latency_max_s']}s")
    reasons += perf

    coverage = {k: {"name": CATEGORIES[k], **v, "cases": sorted(c["id"] for c in gold_cases if k in c.get("categories", []))}
                for k, v in by_cat.items()}
    return {
        "verdict": "BLOCKED" if reasons else "PASS",
        "reasons": reasons,
        "gate": gate,
        "totals": {**totals, "clean_rate": round(rate, 4), "effective_clean_rate": round(effective_rate, 4)},
        "by_severity": by_sev,
        "failing": failing, "flaky": flaky, "accepted": accepted_used,
        "uncovered_categories": [k for k, v in coverage.items() if not v["cases"]],
        "coverage": coverage,
        "latency": lat,
        "cost": cost_stats(report),
        "latency_gated": gate.get("latency_p95_max_s") is not None or gate.get("latency_max_s") is not None,
    }
