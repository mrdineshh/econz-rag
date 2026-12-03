"""
scripts/benchmark_retrieval.py

Measures retrieval quality and latency on the gold sets, for one or more CONFIGURATIONS of the same code, through the path production takes:

    need (read once and cached) -> query plan (configure_plan) -> adaptive retrieval (hybrid vector + BM25, weighted rank fusion, semantic ranker,
    relevance selection with diversity) -> context step (ContextBuilder + ContextOptimizer)

and reports, per gold kind and overall:

    recall          share of the known supporting chunks (document + section) that were found
    equiv_recall    the same, counting a chunk as found when a retrieved chunk says (almost) the same thing (embedding similarity >= --equiv-sim).
                    Industry documents repeat the same sections ("Key Pillars", "Relevant GCP Services"), so a near-identical chunk from another
                    industry answers a question as well as the labelled one; the strict recall understates quality, this one shows by how much
    all_found       share of questions where EVERY known supporting chunk was found (the multi-document figure that matters)
    mrr             how early the first supporting chunk appears
    docs / folders  distinct documents and folders among the chunks (evidence spread), duplicates among them, and the chunk count
    context_*       the same, for what is left after the context step (what a deliverable is written from), and what the step lost
    latency         retrieval, and the whole turn's retrieval + context, p50 / p95 / mean in milliseconds

A configuration is a set of environment settings (src/config.py reads them on every call). "baseline" pins every setting this redesign added to the
value that reproduces the earlier behaviour; "new" is the shipped defaults. So the comparison is the same code with the design off and on.

    python scripts/benchmark_retrieval.py --gold single,multi --configs baseline,new --out report.json
    python scripts/benchmark_retrieval.py --gold multi --configs baseline --config "diverse:RELEVANCE_DIVERSITY=0.2,ADAPTIVE_EXPANSION=true"
    python scripts/benchmark_retrieval.py --show report.json            # print a saved report

Run it where the library and the models are reachable (scripts/run_local_preview.py's sandbox is a read-only copy of the live library). Scores from the
semantic ranker are cached per (reference, chunk) by default, so a grid of settings costs one set of calls; pass --no-score-cache to time honestly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GOLD_FILES = {"single": ROOT / "eval" / "retrieval_gold.json", "multi": ROOT / "eval" / "retrieval_multidoc_gold.json"}

# Every setting the redesign added or made tunable, at the value that reproduces the earlier behaviour.
BASELINE = {
    "ADAPTIVE_EXPANSION": "false", "RELEVANCE_DIVERSITY": "0", "CONTEXT_PACKING": "legacy", "CONTEXT_CROSS_DOCUMENT_DEDUPE": "false",
    "BM25_K1": "1.4", "BM25_B": "0.75", "BM25_WEIGHT_SECTION": "3", "BM25_WEIGHT_TITLE": "2", "BM25_WEIGHT_TAGS": "2", "RRF_K": "60",
    "LEX_WEIGHT": "0.3", "LEX_DEPTH": "30", "CONTEXT_MAX_CHARS": "8000", "TOP_K_SEMANTIC": "30", "TOP_N_SEMANTIC": "10", "RELEVANCE_CANDIDATES": "20",
}


def _norm_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def folder_of(path: str) -> str:
    p = (path or "").replace("\\", "/").strip("/")
    return p.rsplit("/", 1)[0] if "/" in p else ""


def matches(item: Any, want: Dict[str, str]) -> bool:
    doc = getattr(item, "document_id", None) or item.get("document_id")
    if doc != want["doc"]:
        return False
    section = (want.get("section") or "").lower()
    if not section:
        return True
    sec = getattr(item, "section", None) if not isinstance(item, dict) else item.get("section")
    head = getattr(item, "section_heading_original", None) if not isinstance(item, dict) else item.get("section_heading_original")
    return section in f"{sec or ''} {head or ''}".lower()


def judge(items: List[Any], expect: List[Dict[str, str]]) -> Dict[str, Any]:
    found = [any(matches(i, w) for i in items) for w in expect]
    docs_found = [any((getattr(i, "document_id", "") == w["doc"]) for i in items) for w in expect]
    first = next((n for n, i in enumerate(items, start=1) if any(matches(i, w) for w in expect)), None)
    seen, dup = set(), 0
    for i in items:
        key = hashlib.md5(_norm_text(getattr(i, "content", ""))[:600].encode()).hexdigest()
        dup += key in seen
        seen.add(key)
    expected_docs = {w["doc"] for w in expect}
    return {"recall": sum(found) / len(expect), "all_found": all(found), "doc_recall": sum(docs_found) / len(expect),
            "mrr": (1.0 / first) if first else 0.0, "n": len(items), "docs": len({i.document_id for i in items}),
            "folders": len({folder_of(getattr(i, "source_relative_path", "")) for i in items}), "dups": dup,
            "unrelated": sum(1 for i in items if i.document_id not in expected_docs)}


def explain(pkg: Any, expect: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """For each known supporting chunk: selected (at which place), dropped by selection (its relevance and why), or never a candidate."""
    out = []
    dropped = (pkg.selection or {}).get("dropped_chunks", [])
    for want in expect:
        place = next((n for n, i in enumerate(pkg.items, start=1) if matches(i, want)), None)
        if place:
            detail = pkg.items[place - 1].score_detail or {}
            out.append({"doc": want["doc"], "section": want.get("section", ""), "status": "selected", "place": place, "relevance": detail.get("relevance"),
                        "first_stage_rank": detail.get("first_stage_rank")})
            continue
        hit = next((d for d in dropped if matches(d, want)), None)
        if hit:
            out.append({"doc": want["doc"], "section": want.get("section", ""), "status": "dropped", "relevance": hit.get("relevance"), "reason": hit.get("reason"),
                        "first_stage_rank": hit.get("first_stage_rank")})
        else:
            out.append({"doc": want["doc"], "section": want.get("section", ""), "status": "not retrieved"})
    return out


class Equivalence:
    """Whether a retrieved chunk says (almost) the same as a labelled supporting chunk: cosine similarity of their embeddings."""

    def __init__(self, threshold: float):
        self.threshold, self.vectors, self.expected_text = threshold, {}, {}

    def _vec(self, text: str):
        key = text[:1500]
        if key not in self.vectors:
            from src.generation import claim_verifier as cv
            self.vectors[key] = cv.default_embedder([key])[0]
        return self.vectors[key]

    def _expected(self, want: Dict[str, str]) -> str:
        key = (want["doc"], want.get("section", ""))
        if key not in self.expected_text:
            from src.utils.db import get_db_connection
            cur = get_db_connection().cursor()
            cur.execute("SELECT content, section_heading_original, section FROM chunks WHERE document_id = ? AND chunk_index >= 0" if os.environ.get("DATABASE_URL", "").startswith("sqlite")
                        else "SELECT content, section_heading_original, section FROM chunks WHERE document_id = %s AND chunk_index >= 0", (want["doc"],))
            rows = cur.fetchall()
            section = (want.get("section") or "").lower()
            self.expected_text[key] = next((r[0] for r in rows if not section or section in f"{r[1]} {r[2]}".lower()), "")
        return self.expected_text[key]

    def covered(self, items: List[Any], expect: List[Dict[str, str]]) -> float:
        from src.generation import claim_verifier as cv
        hits = 0
        for want in expect:
            if any(matches(i, want) for i in items):
                hits += 1
                continue
            text = self._expected(want)
            if text and any(cv._cosine(self._vec(text), self._vec(getattr(i, "content", "") or "")) >= self.threshold for i in items):
                hits += 1
        return hits / len(expect)


class CachedScorer:
    """Memoises the relevance scorer per (reference, chunk): the same candidates are scored once however many configurations are compared."""

    def __init__(self, inner: Any):
        self.inner, self.name, self.cache = inner, getattr(inner, "name", "?"), {}

    def score(self, reference: str, items: List[Dict[str, Any]]) -> List[float]:
        missing = [it for it in items if (reference, it.get("chunk_id")) not in self.cache]
        if missing:
            for it, s in zip(missing, self.inner.score(reference, missing)):
                self.cache[(reference, it.get("chunk_id"))] = s
        return [self.cache[(reference, it.get("chunk_id"))] for it in items]


def load_cases(kinds: List[str]) -> List[Dict[str, Any]]:
    cases = []
    for kind in kinds:
        for c in json.loads(GOLD_FILES[kind].read_text(encoding="utf-8"))["cases"]:
            cases.append({**c, "kind": c.get("kind", kind) if kind == "multi" else "single"})
    return cases


def read_needs(cases: List[Dict[str, Any]], cache_path: Path) -> Dict[str, Any]:
    """The need for each question, read once (a model call) and kept, so every configuration is given the same reading."""
    from src.conversation import need_reader
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    for c in cases:
        if c["q"] not in cache:
            found = need_reader.read_need(c["q"])
            cache[c["q"]] = None if found is None else {
                "need": found.need, "capabilities": found.capabilities, "search_queries": found.search_queries, "industry_only": found.industry_only,
                "write_request": found.write_request, "needs_extra_searches": found.needs_extra_searches, "asks": found.asks,
                "core_question": found.core_question, "self_contained": found.self_contained}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    return {q: (need_reader.Need(**v) if v else None) for q, v in cache.items()}


def _with_env(env: Dict[str, str], fn):
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return fn()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_config(name: str, env: Dict[str, str], cases: List[Dict[str, Any]], needs: Dict[str, Any], scorer: Optional[CachedScorer],
               context_variants: Optional[Dict[str, Dict[str, str]]] = None, equivalence: Optional[Equivalence] = None) -> Dict[str, Any]:
    from src.context.context_builder import ContextBuilder
    from src.context.context_optimizer import ContextOptimizer
    from src.conversation import need_reader, query_vocab
    from src.config import cfg
    from src.retrieval import query_plan
    from src.retrieval.adaptive import retrieve_adaptive
    from src.retrieval.query_director import direct_query
    from src.retrieval.retrieval_pipeline import retrieve_evidence_multi_query

    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    rows = []
    try:
        vocab = query_vocab.get_vocabulary()
        for c in cases:
            need = needs.get(c["q"])
            t0 = time.perf_counter()
            plan = direct_query(c["q"])
            if need is not None:
                need_reader.apply_to_plan(plan, need)
            search = query_plan.build_query_plan(original=c["q"], standalone=(need.need if need else c["q"]), need=need, entities=None,
                                                 confidence=0.95, vocab=vocab)
            query_plan.configure_plan(plan, search, need, None)
            if scorer is not None:
                plan.relevance_scorer = scorer
            top_k, top_n = cfg.mode_limits("SEMANTIC")                                  # (as the conversation takes them)
            pkg = retrieve_adaptive(retrieve_evidence_multi_query, queries=plan.search_queries, filters=None, top_k=top_k, top_n=top_n, plan=plan,
                                    retrieval_mode="SEMANTIC", completeness_required=False)
            t1 = time.perf_counter()
            opt = ContextOptimizer.optimize(ContextBuilder.build(pkg, industry=""), query=c["q"], retrieval_mode="SEMANTIC")
            t2 = time.perf_counter()
            variants = {}
            for variant, variant_env in (context_variants or {}).items():       # the same retrieved package, packed differently
                v = _with_env(variant_env, lambda: ContextOptimizer.optimize(ContextBuilder.build(pkg, industry=""), query=c["q"], retrieval_mode="SEMANTIC"))
                variants[variant] = {**judge(v.items, c["expect"]), "chars": v.total_chars}
                if equivalence is not None:
                    variants[variant]["equiv_recall"] = equivalence.covered(v.items, c["expect"])
            sel = judge(pkg.items, c["expect"])
            ctx = judge(opt.items, c["expect"])
            if equivalence is not None:
                sel["equiv_recall"], ctx["equiv_recall"] = equivalence.covered(pkg.items, c["expect"]), equivalence.covered(opt.items, c["expect"])
            why = explain(pkg, c["expect"])
            rows.append({"id": c.get("id") or c["q"][:40], "q": c["q"], "kind": c["kind"], "selection": sel, "context": {**ctx, "chars": opt.total_chars},
                         "retrieval_ms": (t1 - t0) * 1000.0, "context_ms": (t2 - t1) * 1000.0, "turn_ms": (t2 - t0) * 1000.0,
                         "queries": len(plan.search_queries), "adaptive": (pkg.selection or {}).get("adaptive"), "context_variants": variants,
                         "found": [[i.document_id, i.section] for i in pkg.items], "expectations": why})
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return {"name": name, "env": env, "rows": rows}


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _pct(values: List[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))] if ordered else 0.0


def summarise(result: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    groups = {"all": result["rows"]}
    for kind in sorted({r["kind"] for r in result["rows"]}):
        groups[kind] = [r for r in result["rows"] if r["kind"] == kind]
    for label, rows in groups.items():
        if not rows:
            continue
        sel, ctx = [r["selection"] for r in rows], [r["context"] for r in rows]
        out[label] = {
            "questions": len(rows),
            "recall": _mean([s["recall"] for s in sel]), "all_found": _mean([1.0 if s["all_found"] else 0.0 for s in sel]),
            "equiv_recall": _mean([s["equiv_recall"] for s in sel if "equiv_recall" in s]) if any("equiv_recall" in s for s in sel) else None,
            "context_equiv_recall": _mean([c["equiv_recall"] for c in ctx if "equiv_recall" in c]) if any("equiv_recall" in c for c in ctx) else None,
            "doc_recall": _mean([s["doc_recall"] for s in sel]), "mrr": _mean([s["mrr"] for s in sel]),
            "chunks": _mean([s["n"] for s in sel]), "docs": _mean([s["docs"] for s in sel]), "folders": _mean([s["folders"] for s in sel]),
            "dups": _mean([s["dups"] for s in sel]), "unrelated": _mean([s["unrelated"] for s in sel]),
            "context_recall": _mean([c["recall"] for c in ctx]), "context_all_found": _mean([1.0 if c["all_found"] else 0.0 for c in ctx]),
            "context_chunks": _mean([c["n"] for c in ctx]), "context_docs": _mean([c["docs"] for c in ctx]),
            "context_chars": _mean([c["chars"] for c in ctx]), "lost_in_context": _mean([s["recall"] - c["recall"] for s, c in zip(sel, ctx)]),
            "queries": _mean([r["queries"] for r in rows]),
            "expanded": _mean([1.0 if (r["adaptive"] or {}).get("expanded") else 0.0 for r in rows]),
            "retrieval_ms_p50": statistics.median([r["retrieval_ms"] for r in rows]), "retrieval_ms_p95": _pct([r["retrieval_ms"] for r in rows], 0.95),
            "retrieval_ms_mean": _mean([r["retrieval_ms"] for r in rows]),
            "turn_ms_p50": statistics.median([r["turn_ms"] for r in rows]), "turn_ms_p95": _pct([r["turn_ms"] for r in rows], 0.95),
        }
    return out


def expand_variants(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Each context variant becomes its own column: the retrieval figures are the configuration's, the context figures are the variant's."""
    out = list(results)
    for result in results:
        names = sorted({v for r in result["rows"] for v in (r.get("context_variants") or {})})
        for variant in names:
            rows = [{**r, "context": r["context_variants"][variant]} for r in result["rows"] if variant in (r.get("context_variants") or {})]
            out.append({"name": f"{result['name']}+{variant}", "env": result["env"], "rows": rows})
    return out


def print_report(results: List[Dict[str, Any]]) -> None:
    results = expand_variants(results)
    summaries = {r["name"]: summarise(r) for r in results}
    labels = list(next(iter(summaries.values())).keys())
    metrics = [("questions", "{:.0f}"), ("recall", "{:.3f}"), ("equiv_recall", "{:.3f}"), ("all_found", "{:.3f}"), ("doc_recall", "{:.3f}"), ("mrr", "{:.3f}"), ("chunks", "{:.1f}"),
               ("docs", "{:.2f}"), ("folders", "{:.2f}"), ("dups", "{:.2f}"), ("unrelated", "{:.2f}"), ("context_recall", "{:.3f}"),
               ("context_equiv_recall", "{:.3f}"), ("context_all_found", "{:.3f}"), ("context_chunks", "{:.1f}"), ("context_docs", "{:.2f}"), ("context_chars", "{:.0f}"),
               ("lost_in_context", "{:.3f}"), ("queries", "{:.2f}"), ("expanded", "{:.2f}"), ("retrieval_ms_p50", "{:.0f}"), ("retrieval_ms_p95", "{:.0f}"),
               ("turn_ms_p50", "{:.0f}"), ("turn_ms_p95", "{:.0f}")]
    names = list(summaries)
    for label in labels:
        print(f"\n== {label} ==")
        print(f"{'metric':22}" + "".join(f"{n:>14}" for n in names))
        for key, fmt in metrics:
            vals = [summaries[n].get(label, {}).get(key) for n in names]
            print(f"{key:22}" + "".join(f"{(fmt.format(v) if v is not None else '-'):>14}" for v in vals))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="single,multi")
    ap.add_argument("--configs", default="baseline,new", help="baseline, new")
    ap.add_argument("--config", action="append", default=[], help='a named configuration: "name:SETTING=value,SETTING=value" (on top of the shipped defaults)')
    ap.add_argument("--base", default="", help="start --config configurations from the baseline settings instead of the shipped defaults")
    ap.add_argument("--context-variant", action="append", default=[], help='a context packing to compare on the same retrieval: "name:SETTING=value,..."')
    ap.add_argument("--show", default="", help="print a saved report and exit")
    ap.add_argument("--out", default="")
    ap.add_argument("--cache", default=str(ROOT / "eval" / "runs" / "benchmark_need_cache.json"))
    ap.add_argument("--no-score-cache", action="store_true")
    ap.add_argument("--equiv-sim", type=float, default=0.0, help="also report equiv_recall: a labelled chunk counts as found when a retrieved chunk is at least this similar (0 = off; 0.9 is a fair value)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.show:
        saved = json.loads(Path(args.show).read_text(encoding="utf-8"))
        print_report(saved["configs"])
        return 0
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from src.retrieval import relevance
    from src.config import cfg

    cases = load_cases([k for k in args.gold.split(",") if k])
    if args.limit:
        cases = cases[: args.limit]
    needs = read_needs(cases, Path(args.cache))
    scorer = None if args.no_score_cache else CachedScorer(relevance.make_scorer(cfg))
    configs: List[tuple] = []
    for name in [c for c in args.configs.split(",") if c]:
        configs.append((name, dict(BASELINE) if name == "baseline" else {}))
    for spec in args.config:
        name, _, rest = spec.partition(":")
        settings = dict(BASELINE) if args.base == "baseline" else {}
        settings.update(dict(kv.split("=", 1) for kv in rest.split(",") if kv))
        configs.append((name, settings))
    variants: Dict[str, Dict[str, str]] = {}
    for spec in args.context_variant:
        vname, _, rest = spec.partition(":")
        variants[vname] = dict(kv.split("=", 1) for kv in rest.split(",") if kv)
    results = []
    for name, env in configs:
        print(f"[benchmark] {name}: {len(cases)} questions ...", flush=True)
        results.append(run_config(name, env, cases, needs, scorer, variants, Equivalence(args.equiv_sim) if args.equiv_sim else None))
    print_report(results)
    if args.out:
        Path(args.out).write_text(json.dumps({"configs": results, "summary": {r["name"]: summarise(r) for r in expand_variants(results)}}, indent=1,
                                             ensure_ascii=False, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
