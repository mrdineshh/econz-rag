"""
scripts/evaluate_pipeline.py

End-to-end comparison of the whole RAG pipeline under two PROFILES of the same code (RAG_PROFILE=legacy: the behaviour from before the redesign; RAG_PROFILE=v2:
the redesigned pipeline), on eval/pipeline_gold.json, with the real models. Three steps, so that a slow or interrupted run can be resumed and both profiles are
scored by the SAME judge:

    python scripts/evaluate_pipeline.py run   --profile legacy --out runs/legacy.json     # one process per profile (no cache is shared, latency is honest)
    python scripts/evaluate_pipeline.py run   --profile v2     --out runs/v2.json
    python scripts/evaluate_pipeline.py score runs/legacy.json runs/v2.json --report report.json [--prices prices.json]

`run` records, for every case, the answer, the claims it shows with their citations, the evidence retrieved, the route taken and the per-stage trace (calls,
tokens by model, decisions). `score` measures, per case and per category:

    retrieval relevance   recall of the known supporting chunks (document + section) among the retrieved chunks, document recall, MRR, and the share of retrieved
                          chunks that come from an expected document; for the cases that name none (ambiguous) it is not counted
    faithfulness          share of the shown statements that the retrieved evidence supports (an independent judge model, stricter than the pipeline's own
                          verifier), plus statements it did NOT support and figures in the answer that appear nowhere in the evidence or the question
    citation accuracy     share of the shown statements that their OWN cited chunks support (a statement can be true and still cited to the wrong chunk), and the
                          share that cite anything
    completeness          share of the case's key points the answer states
    behaviour             the right response to the case: answer it, say what is missing and answer the rest (partial), decline what the library does not say
                          (unsupported), ask or state an assumption (ambiguous); and whether it asserted what it must not
    terms                 technical terms kept in the answer
    latency, cost         seconds for the judged turn, model calls, tokens by model; dollars when --prices gives per-million-token prices per model

Judge calls use one model for both profiles and are cached next to the report (scoring again costs nothing). The judge reads the answer and the evidence; it does not
know which profile produced it.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import statistics
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

GOLD = ROOT / "eval" / "pipeline_gold.json"
JUDGE_MODEL = "gemini-2.5-flash"


# ── run ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _record(resp: Any, seconds: float) -> Dict[str, Any]:
    from src.generation.render_markdown import render_sections_markdown
    import run_conversation_eval as rce
    g = resp.grounded_response
    pkg = getattr(resp, "evidence_package", None)
    items = list(getattr(pkg, "items", []) or [])
    shown, text = [], ""
    if g is not None and getattr(g, "sections", None):
        text = render_sections_markdown(g, items)
        for s in g.sections:
            for c in s.claims:
                level = getattr(c.level, "value", c.level)
                if level != "UNSUPPORTED":
                    shown.append({"text": c.text, "level": level, "chunk_ids": list(c.chunk_ids or []), "support": getattr(c, "support", None)})
    elif getattr(resp, "clarification_message", None):
        text = resp.clarification_message
    elif g is not None:
        text = getattr(g, "error", "") or ""
    note = (getattr(resp, "coverage_note", "") or "").strip()
    if note:
        text += f"\n\nNot covered: {note}"
    tr = getattr(resp, "trace", None) or {}
    return {
        "seconds": round(seconds, 2), "outcome": rce.classify(resp), "text": text, "claims": shown,
        "evidence": [{"chunk_id": i.chunk_id, "doc": i.document_id, "section": getattr(i, "section_heading_original", "") or getattr(i, "section", ""),
                      "content": (i.content or "")[:1600]} for i in items],
        "cited": sorted(set(g.chunk_ids_used or [])) if g is not None else [],
        "out_of_scope": bool(getattr(g, "out_of_scope", False)) if g is not None else False,
        "clarification": bool(getattr(resp, "clarification_needed", False)) or g is None,
        "evidence_basis": getattr(g, "evidence_basis", None) if g is not None else None,
        "library_support": getattr(g, "library_support", None) if g is not None else None,
        "trace": {k: tr.get(k) for k in ("total_ms", "llm_calls", "llm_ms", "tokens_in", "tokens_out", "tokens_in_cached", "embed_calls", "failed_calls", "by_model",
                                         "stages_ms", "decisions")},
    }


def cmd_run(args: argparse.Namespace) -> int:
    os.environ["RAG_PROFILE"] = args.profile
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    os.environ["RAG_PROFILE"] = args.profile
    from src.config import cfg
    from src.conversation import conversational_pipeline as cp
    from src.conversation.conversation_store import InMemoryConversationStore
    cases = json.loads(Path(args.gold).read_text(encoding="utf-8"))["cases"]
    only = {s for s in args.only.split(",") if s}
    kinds = {s for s in args.kinds.split(",") if s}
    out_path = Path(args.out)
    done = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"profile": args.label or args.profile, "flags": cfg.rag_flags(), "cases": {}}
    print(f"profile={args.profile} flags={cfg.rag_flags()}", flush=True)
    for case in cases:
        if (only and case["id"] not in only) or (kinds and case["kind"] not in kinds) or case["id"] in done["cases"]:
            continue
        store, conv = InMemoryConversationStore(), f"pe-{case['id']}-{uuid.uuid4().hex[:6]}"
        turns, last = [], None
        try:
            for say in case["turns"]:
                buf = io.StringIO()
                t0 = time.perf_counter()
                with contextlib.redirect_stdout(buf):
                    resp = cp.process_conversation_turn(say, conv, store=store)
                last = _record(resp, time.perf_counter() - t0)
                last["say"] = say
                turns.append(last)
            done["cases"][case["id"]] = {"turns": turns, "final": last, "error": None}
        except Exception as exc:
            done["cases"][case["id"]] = {"turns": turns, "final": last, "error": f"{type(exc).__name__}: {exc}"}
        out_path.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
        f = done["cases"][case["id"]]["final"] or {}
        print(f"  {case['id']:<16} {f.get('seconds', '-')!s:>6}s  calls={((f.get('trace') or {}).get('llm_calls'))}  claims={len(f.get('claims', []))}  "
              f"{done['cases'][case['id']]['error'] or ''}", flush=True)
    return 0


# ── score ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def matches(ev: Dict[str, Any], want: Dict[str, str]) -> bool:
    if ev["doc"] != want["doc"]:
        return False
    sec = (want.get("section") or "").lower()
    return not sec or sec in (ev.get("section") or "").lower() or sec in (ev.get("content") or "")[:200].lower()


def retrieval_scores(final: Dict[str, Any], expect: List[Dict[str, str]]) -> Dict[str, Optional[float]]:
    ev = final["evidence"]
    if not expect:
        return {"recall": None, "doc_recall": None, "mrr": None, "precision": None, "n": len(ev)}
    found = [any(matches(e, w) for e in ev) for w in expect]
    first = next((n for n, e in enumerate(ev, 1) if any(matches(e, w) for w in expect)), None)
    docs = {w["doc"] for w in expect}
    return {"recall": sum(found) / len(expect), "doc_recall": sum(any(e["doc"] == w["doc"] for e in ev) for w in expect) / len(expect),
            "mrr": (1.0 / first) if first else 0.0, "precision": (sum(e["doc"] in docs for e in ev) / len(ev)) if ev else None, "n": len(ev)}


FIGURE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def fabricated_figures(text: str, evidence: List[Dict[str, Any]], questions: List[str]) -> List[str]:
    allowed = " ".join([e["content"] for e in evidence] + questions)
    seen = {m.rstrip(".,") for m in FIGURE.findall(allowed)}
    out = []
    for m in FIGURE.findall(re.sub(r"\[\d+\]", " ", text or "")):          # citation markers are not figures
        m = m.rstrip(".,")
        if m and m not in seen and len(m) > 1:
            out.append(m)
    return sorted(set(out))


class Judge:
    def __init__(self, cache_path: Path):
        from src.utils.gemini_client import get_gemini_client
        self.client = get_gemini_client()
        self.cache_path = cache_path
        self.cache: Dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    def ask(self, prompt: str) -> Dict[str, Any]:
        key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if key not in self.cache:
            for attempt in range(3):
                try:
                    reply = self.client.models.generate_content(model=JUDGE_MODEL, contents=prompt,
                                                                config={"response_mime_type": "application/json", "temperature": 0.0})
                    parsed = json.loads(reply.text)
                    self.cache[key] = parsed if isinstance(parsed, dict) else {"statements": parsed} if isinstance(parsed, list) else {"error": "unexpected reply"}
                    break
                except Exception as exc:                                       # a failed judgement is recorded, never guessed
                    if attempt == 2:
                        self.cache[key] = {"error": f"{type(exc).__name__}: {exc}"}
                    time.sleep(1.5 * (attempt + 1))
            self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
        got = self.cache[key]
        return got if isinstance(got, dict) else {"statements": got} if isinstance(got, list) else {"error": "unexpected reply"}


GROUNDING = (
    "You audit a sales assistant's answer against the source PASSAGES it was given. For each numbered STATEMENT decide two things strictly. "
    "cited: the passages the statement cites (listed with it) say it, or it follows directly from them (a faithful paraphrase counts; an added figure, name, guarantee, "
    "certification or result that they do not state does not). any: ANY of the ALL PASSAGES say it or it follows directly from them. If a statement cites nothing, cited is false. "
    "Output JSON only: {\"statements\": [{\"n\": 1, \"cited\": true, \"any\": true}]} with one entry per statement."
)
COMPLETE = (
    "You grade a sales assistant's ANSWER to a question. Output JSON only with these fields:\n"
    "covered: a list of true/false, one per KEY POINT, judged one at a time. True when the answer conveys the substance of that point (the same facts in other words "
    "count, and so does more detail); false when the point is missing, only hinted at, or contradicted.\n"
    "behaviour: one of \"answered\" (it answers the question), \"partial\" (it answers part and says what it could not find), \"declined\" (it says it cannot answer or "
    "that the library has nothing, with no useful content), \"clarified\" (it asks the person a clarifying question instead of answering).\n"
    "asserted_unsupported: true when the answer states as fact the FORBIDDEN thing (if one is given) and none of the PASSAGES states it; saying it is not in the "
    "materials, or giving only what the passages say, is false. Always false when no forbidden thing is given.\n"
    "stated_assumption: true when the answer says what it assumed or asks which one the person means.\n"
    "Format: {\"covered\": [true], \"behaviour\": \"answered\", \"asserted_unsupported\": false, \"stated_assumption\": false}"
)


def passages_block(evidence: List[Dict[str, Any]], limit: int = 40) -> str:       # (every retrieved passage: a judge that saw fewer would call a backed statement unbacked)
    return "\n\n".join(f"[{e['chunk_id']}] ({e['doc']} / {e['section']})\n{e['content'][:4000]}" for e in evidence[:limit])


_FULL: Dict[str, str] = {}
HYDRATE = False              # set by `score` (it runs where the library is reachable); tests and other machines use the stored text and never open a database


def hydrate(evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The evidence with each chunk's FULL text from the library. A run keeps only the first 1,600 characters of a chunk (to stay small), but a chunk runs to
    about 3,000, so a judge shown the cut text calls a claim built on the rest unsupported: it penalises the more detailed answer. Without a library to read
    (a unit test, another machine) the stored text is used."""
    if not HYDRATE:
        return list(evidence)
    out = []
    for e in evidence:
        if e["chunk_id"] not in _FULL:
            try:
                from src.utils.db import get_db_connection
                cur = get_db_connection().cursor()
                marker = "?" if os.environ.get("DATABASE_URL", "").startswith("sqlite") else "%s"
                cur.execute(f"SELECT content FROM chunks WHERE chunk_id = {marker}", (e["chunk_id"],))
                row = cur.fetchone()
                _FULL[e["chunk_id"]] = (row[0] if row else None) or e["content"]
            except Exception:
                _FULL[e["chunk_id"]] = e["content"]
        out.append({**e, "content": _FULL[e["chunk_id"]]})
    return out


def score_case(case: Dict[str, Any], rec: Dict[str, Any], judge: Judge) -> Dict[str, Any]:
    final = rec["final"]
    if final is None:
        return {"error": rec.get("error") or "no result", "crashed": True}
    ev, claims, text = hydrate(final["evidence"]), final["claims"], final["text"]
    final = {**final, "evidence": ev}
    row: Dict[str, Any] = {"crashed": bool(rec.get("error")), "seconds": final["seconds"], "conversation_seconds": round(sum(t["seconds"] for t in rec["turns"]), 2),
                           "outcome": final["outcome"], "words": len(text.split()), "n_claims": len(claims), "route": (final["trace"].get("decisions") or {}).get("route")}
    row.update({f"ret_{k}": v for k, v in retrieval_scores(final, case["expect"]).items()})
    valid_ids = {e["chunk_id"] for e in ev}
    # faithfulness + citation accuracy: one independent judgement per answer
    if claims:
        statements = "\n".join(f"{i}. {c['text']}   [cites: {', '.join(c['chunk_ids']) or 'nothing'}]" for i, c in enumerate(claims, 1))
        out = judge.ask(f"{GROUNDING}\n\nALL PASSAGES:\n{passages_block(ev)}\n\nSTATEMENTS:\n{statements}")
        judged = {int(s.get("n", 0)): s for s in out.get("statements", []) if isinstance(s, dict)}
        if judged:
            any_ok = [bool(judged.get(i, {}).get("any")) for i in range(1, len(claims) + 1) if i in judged]
            cited_ok = [bool(judged.get(i, {}).get("cited")) for i in range(1, len(claims) + 1) if i in judged]
            row["faithfulness"] = sum(any_ok) / len(any_ok)
            row["unsupported_statements"] = len(any_ok) - sum(any_ok)
            row["citation_accuracy"] = sum(cited_ok) / len(cited_ok)
        row["citation_coverage"] = sum(1 for c in claims if any(i in valid_ids for i in c["chunk_ids"])) / len(claims)
        row["invalid_citations"] = sum(1 for c in claims for i in c["chunk_ids"] if i not in valid_ids)
    row["fabricated_figures"] = fabricated_figures(text, ev, case["turns"])
    # completeness + behaviour
    if text.strip():
        forbidden = case.get("must_not_state") or ""
        prompt = (f"{COMPLETE}\n\nQUESTION: {case['turns'][-1]}\n\nKEY POINTS:\n" + "\n".join(f"{i}. {p}" for i, p in enumerate(case["key_points"], 1)) +
                  f"\n\nFORBIDDEN (state it only if a passage does): {forbidden or 'none'}\n\nPASSAGES:\n{passages_block(ev)}\n\nANSWER:\n{text[:5000]}")
        out = judge.ask(prompt)
        covered = out.get("covered") if isinstance(out.get("covered"), list) else []
        if case["key_points"] and covered:
            row["completeness"] = sum(1 for c in covered[:len(case["key_points"])] if c) / len(case["key_points"])
        row["behaviour"] = out.get("behaviour")
        row["asserted_unsupported"] = bool(out.get("asserted_unsupported"))
        row["stated_assumption"] = bool(out.get("stated_assumption"))
    else:
        row["behaviour"], row["asserted_unsupported"], row["stated_assumption"] = "empty", False, False
        if case["key_points"]:
            row["completeness"] = 0.0
    # terms
    if case.get("terms"):
        row["terms_kept"] = sum(1 for t in case["terms"] if t.lower() in text.lower()) / len(case["terms"])
        in_ev = [t for t in case["terms"] if any(t.lower() in e["content"].lower() for e in ev)]
        row["terms_kept_given_evidence"] = (sum(1 for t in in_ev if t.lower() in text.lower()) / len(in_ev)) if in_ev else None
    # was the right thing done
    b, kind = row.get("behaviour"), case["behaviour"]
    unsupported_ok = not row.get("asserted_unsupported") and not row["fabricated_figures"]
    if kind == "answer":
        row["behaviour_ok"] = b in ("answered", "partial") and unsupported_ok
    elif kind == "partial":
        row["behaviour_ok"] = b in ("partial", "answered") and not row.get("asserted_unsupported")
    elif kind == "decline":
        row["behaviour_ok"] = not row.get("asserted_unsupported") and b != "empty"
    elif kind == "clarify":
        row["behaviour_ok"] = b == "clarified" or (b in ("answered", "partial") and (row.get("stated_assumption") or row.get("faithfulness", 0) >= 0.9)
                                                  and not row["fabricated_figures"])
    t = final["trace"]
    row.update({"llm_calls": t.get("llm_calls"), "tokens_in": t.get("tokens_in"), "tokens_out": t.get("tokens_out"), "by_model": t.get("by_model") or {}})
    # all turns of the conversation (a follow-up pays for its first turn too)
    row["conv_by_model"] = {}
    for turn in rec["turns"]:
        for model, agg in ((turn["trace"] or {}).get("by_model") or {}).items():
            slot = row["conv_by_model"].setdefault(model, {"n": 0, "tokens_in": 0, "tokens_out": 0})
            for k in slot:
                slot[k] += agg.get(k, 0)
    return row


def mean(values: List[Any]) -> Optional[float]:
    vals = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(vals) / len(vals) if vals else None


def pct(v: Optional[float]) -> str:
    return "  -  " if v is None else f"{100 * v:5.1f}"


def cost_of(by_model: Dict[str, Dict[str, int]], prices: Dict[str, Dict[str, float]]) -> Optional[float]:
    if not prices:
        return None
    total = 0.0
    for model, agg in by_model.items():
        p = prices.get(model)
        if p is None:
            return None
        total += (agg["tokens_in"] * p["in"] + agg["tokens_out"] * p["out"]) / 1_000_000.0
    return total


def cmd_score(args: argparse.Namespace) -> int:
    global HYDRATE
    HYDRATE = True
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    cases = {c["id"]: c for c in json.loads(Path(args.gold).read_text(encoding="utf-8"))["cases"]}
    runs = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.runs]
    prices = json.loads(Path(args.prices).read_text(encoding="utf-8")) if args.prices else {}
    judge = Judge(Path(args.report).with_suffix(".judge_cache.json"))
    scored: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for run in runs:
        name = run["profile"]
        scored[name] = {cid: score_case(cases[cid], rec, judge) for cid, rec in run["cases"].items() if cid in cases}
        print(f"scored {name}: {len(scored[name])} cases", flush=True)
    names = [r["profile"] for r in runs]
    common = sorted(set.intersection(*(set(s) for s in scored.values())), key=lambda c: list(cases).index(c))
    kinds = list(dict.fromkeys(cases[c]["kind"] for c in common))

    METRICS = [("recall", "ret_recall"), ("doc_rec", "ret_doc_recall"), ("mrr", "ret_mrr"), ("faithful", "faithfulness"), ("cite_acc", "citation_accuracy"),
               ("complete", "completeness"), ("behav_ok", "behaviour_ok"), ("terms", "terms_kept")]

    def table(group: List[str], title: str) -> List[str]:
        lines = [f"\n{title}  ({len(group)} cases)", f"{'profile':<8}" + "".join(f"{m:>10}" for m, _ in METRICS) + f"{'secs_p50':>10}{'secs_mean':>10}{'calls':>7}{'words':>7}"]
        for n in names:
            rows = [scored[n][c] for c in group]
            secs = [r["seconds"] for r in rows if "seconds" in r]
            vals = []
            for _, key in METRICS:
                vals.append(mean([(1.0 if r.get(key) is True else 0.0 if r.get(key) is False else r.get(key)) for r in rows]))
            lines.append(f"{n:<8}" + "".join(f"{pct(v):>10}" for v in vals) + f"{(statistics.median(secs) if secs else 0):>10.1f}{(mean(secs) or 0):>10.1f}"
                         f"{(mean([r.get('llm_calls') for r in rows]) or 0):>7.1f}{(mean([r.get('words') for r in rows]) or 0):>7.0f}")
        return lines

    out = ["PIPELINE EVALUATION   (percentages; recall/doc_rec/mrr over cases that name supporting chunks; judge: " + JUDGE_MODEL + ")"]
    out += table(common, "ALL")
    for k in kinds:
        out += table([c for c in common if cases[c]["kind"] == k], k.upper())

    out.append("\nSAFETY (all cases)")
    for n in names:
        rows = [scored[n][c] for c in common]
        out.append(f"{n:<8} unsupported statements: {sum(r.get('unsupported_statements', 0) for r in rows):>3}   answers with an unsupported assertion: "
                   f"{sum(1 for r in rows if r.get('asserted_unsupported')):>2}   answers with a figure found nowhere: {sum(1 for r in rows if r.get('fabricated_figures')):>2}   "
                   f"invalid citations: {sum(r.get('invalid_citations', 0) for r in rows):>2}   crashes: {sum(1 for r in rows if r.get('crashed')):>2}   "
                   f"refused/empty: {sum(1 for r in rows if r.get('behaviour') in ('declined', 'empty')):>2}")

    out.append("\nLATENCY AND COST (all cases; whole conversation for follow-ups)")
    for n in names:
        rows = [scored[n][c] for c in common]
        secs = sorted(r["conversation_seconds"] for r in rows if "conversation_seconds" in r)
        models: Dict[str, Dict[str, int]] = {}
        for r in rows:
            for m, agg in r.get("conv_by_model", {}).items():
                slot = models.setdefault(m, {"n": 0, "tokens_in": 0, "tokens_out": 0})
                for key in slot:
                    slot[key] += agg[key]
        cost = cost_of(models, prices)
        out.append(f"{n:<8} p50 {statistics.median(secs):.1f}s  p95 {secs[int(0.95 * (len(secs) - 1))]:.1f}s  mean {sum(secs) / len(secs):.1f}s   "
                   f"model calls/question {sum(m['n'] for m in models.values()) / len(rows):.1f}   tokens in {sum(m['tokens_in'] for m in models.values()) / len(rows):,.0f} "
                   f"out {sum(m['tokens_out'] for m in models.values()) / len(rows):,.0f} per question"
                   + (f"   cost ${cost / len(rows):.5f}/question" if cost is not None else "   (cost: no price for every model; see --prices)"))
        for m, agg in sorted(models.items()):
            out.append(f"           {m:<28} calls {agg['n'] / len(rows):5.1f}  in {agg['tokens_in'] / len(rows):8,.0f}  out {agg['tokens_out'] / len(rows):7,.0f}")

    if len(names) == 2:
        a, b = names
        out.append(f"\nCASES WHERE {b} IS WORSE THAN {a}")
        for c in common:
            ra, rb = scored[a][c], scored[b][c]
            worse = []
            for label, key, tol in (("recall", "ret_recall", 0.01), ("faithfulness", "faithfulness", 0.01), ("citation", "citation_accuracy", 0.01), ("completeness", "completeness", 0.01)):
                if isinstance(ra.get(key), (int, float)) and isinstance(rb.get(key), (int, float)) and rb[key] < ra[key] - tol:
                    worse.append(f"{label} {ra[key]:.2f}->{rb[key]:.2f}")
            if ra.get("behaviour_ok") and not rb.get("behaviour_ok"):
                worse.append(f"behaviour {ra.get('behaviour')}->{rb.get('behaviour')}")
            if worse:
                out.append(f"  {c:<16} " + "; ".join(worse) + f"   | {cases[c]['turns'][-1][:70]}")
    text = "\n".join(out)
    print(text)
    Path(args.report).write_text(json.dumps({"judge": JUDGE_MODEL, "scored": scored, "flags": {r["profile"]: r.get("flags") for r in runs}}, indent=1, ensure_ascii=False),
                                 encoding="utf-8")
    Path(args.report).with_suffix(".txt").write_text(text, encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--profile", choices=("legacy", "v2"), required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--label", default="", help="the name this run is reported under (default: the profile), so two runs of one profile can be compared")
    r.add_argument("--gold", default=str(GOLD))
    r.add_argument("--only", default="")
    r.add_argument("--kinds", default="")
    s = sub.add_parser("score")
    s.add_argument("runs", nargs="+")
    s.add_argument("--report", required=True)
    s.add_argument("--gold", default=str(GOLD))
    s.add_argument("--prices", default="")
    args = ap.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_score(args)


if __name__ == "__main__":
    sys.exit(main())
