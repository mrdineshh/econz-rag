"""
Flexible multi-document retrieval: adaptive query expansion, hybrid / fusion settings, evidence diversity, and context packing that does not
suppress relevant supporting evidence.

What this pins:
  * a clear question is searched once; a first pass that comes back thin is widened with the searches the plan held in reserve, through the same
    retrieval (same filters), and only the better result is used;
  * the BM25 and fusion constants are settings that default to the earlier values;
  * with diversity on, a chunk that repeats an already chosen one (same section, same document) yields to evidence from another document, nothing
    about how MANY chunks are chosen changes, and similar text in different documents is NOT treated as redundancy;
  * the adaptive context packing has no per-category cap and no absolute score cut-off, gives every relevant document a place before any document
    gets a second chunk, skips (not stops at) a chunk that does not fit, keeps corroborating text from other documents, and keeps every locator
    (folder, source path, lines, pages when present). The legacy packing is unchanged.
No network: the ranker and the retrieval are faked.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import cfg
from src.context.context_builder import ContextBuilder
from src.context.context_optimizer import ContextOptimizer, folder_of
from src.generation.content_agent.context_adapter import ContextAdapter
from src.generation.content_agent.models import GenerationView
from src.retrieval import adaptive, lexical, query_plan as qp, relevance
from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage

ROOT = Path(__file__).resolve().parent.parent


# ── helpers ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def evidence(chunk_id, doc, text="Some text about the topic.", section="Use Case 1", score=0.8, rank=1, doc_type="use-cases", selected=False,
             relevance_score=None, path=None, lines=(10, 20), **extra):
    detail = {"selected": selected, "relevance": relevance_score} if (selected or relevance_score is not None) else {}
    return EvidenceItem(
        chunk_id=chunk_id, document_id=doc, content=text, industry="Cross Industry", doc_type=doc_type, chunk_type="use_case", document_title=f"Title {doc}",
        section=section, section_heading_original=section, source_uri=f"gs://lib/{doc}.md", source_relative_path=path or f"{doc.replace('doc_', '')}/use-cases.md",
        content_hash="h", chunk_content_hash="h", qdrant_score=score, rerank_score=None, retrieval_score=score, retrieval_rank=rank,
        source_start_line=lines[0], source_end_line=lines[1], score_detail=detail, **extra)


def package(items):
    return EvidencePackage(query="q", filters=None, top_k=30, top_n=10, items=items, candidate_count=len(items), deduplicated_count=len(items),
                           hydrated_count=len(items), mismatched_chunk_ids=[], final_count=len(items), retrieval_latency_ms=10.0, reranking_latency_ms=5.0,
                           total_latency_ms=20.0, source_chunk_ids=[i.chunk_id for i in items], selection={})


def words(n, seed="alpha"):
    return " ".join(f"{seed}{i}" for i in range(n))


# ── adaptive query expansion ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def plan_with(expansion=("the understood need", "an alternative phrasing")):
    return SimpleNamespace(search_queries=["the question"], query_weights=[1.0], query_roles=["original"], expansion_queries=list(expansion),
                           expansion_weights=[0.8, 0.6])


def retriever(selections):
    """A retrieval that returns the next prepared (selection, chunks) each time it is called, and records the calls."""
    calls = []

    def retrieve(**kw):
        calls.append(kw)
        selection, count = selections[min(len(calls) - 1, len(selections) - 1)]
        pkg = package([evidence(f"c{n}", f"doc{n}") for n in range(count)])
        pkg.selection = dict(selection)
        return pkg
    retrieve.calls = calls
    return retrieve


GOOD = ({"status": "ok", "best_relevance": 0.9, "insufficient": False, "uncovered_parts": []}, 5)
THIN = ({"status": "ok", "best_relevance": 0.2, "insufficient": True, "uncovered_parts": []}, 5)
WEAK = ({"status": "ok", "best_relevance": 0.3, "insufficient": False, "uncovered_parts": []}, 5)
GAP = ({"status": "ok", "best_relevance": 0.9, "insufficient": False, "uncovered_parts": ["the second part"]}, 5)


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_EXPANSION", "true")


@pytest.mark.parametrize("selection,reason", [
    ({"status": "ok", "insufficient": True}, "nothing relevant enough"),
    ({"status": "ok", "uncovered_parts": ["tracking deals"]}, "a part of the question has no relevant chunk: tracking deals"),
    ({"status": "ok", "best_relevance": 0.2}, "weakly relevant"),
])
def test_a_thin_first_pass_is_recognised_from_what_was_found(selection, reason):
    assert reason in adaptive.thin_reason(selection)


def test_a_good_first_pass_or_one_that_cannot_be_judged_is_not_thin():
    assert adaptive.thin_reason(GOOD[0]) == "" and adaptive.thin_reason({}) == "" and adaptive.thin_reason(None) == ""
    assert adaptive.thin_reason({"best_relevance": 0.1}) == ""                 # no relevance selection ran: nothing to judge by


def test_a_clear_question_that_finds_good_evidence_is_searched_once(on):
    retrieve = retriever([GOOD])
    pkg = adaptive.retrieve_adaptive(retrieve, ["the question"], plan_with(), filters=None, top_n=10)
    assert len(retrieve.calls) == 1 and pkg.selection["adaptive"] == {"expanded": False}


@pytest.mark.parametrize("first", [THIN, WEAK, GAP])
def test_a_thin_first_pass_is_widened_with_the_searches_held_in_reserve(on, first):
    retrieve = retriever([first, GOOD])
    pkg = adaptive.retrieve_adaptive(retrieve, ["the question"], plan_with(), filters=None, top_n=10)
    assert len(retrieve.calls) == 2
    second = retrieve.calls[1]
    assert second["queries"] == ["the question", "the understood need", "an alternative phrasing"]            # a superset of the first pass
    assert second["plan"].query_weights == [1.0, 0.8, 0.6] and second["plan"].query_roles == ["original", "expansion", "expansion"]
    assert pkg.selection["adaptive"]["expanded"] and pkg.selection["adaptive"]["used"] == "wider"
    assert pkg.selection["adaptive"]["queries_added"] == ["the understood need", "an alternative phrasing"]


def test_both_passes_use_the_same_filters_and_limits(on):
    # an expansion widens the phrasing of the search, never its scope: the caller's filters and limits go to both passes unchanged
    retrieve = retriever([THIN, GOOD])
    adaptive.retrieve_adaptive(retrieve, ["the question"], plan_with(), filters={"industry": "Healthcare"}, top_k=30, top_n=10, retrieval_mode="SEMANTIC")
    for call in retrieve.calls:
        assert call["filters"] == {"industry": "Healthcare"} and call["top_k"] == 30 and call["top_n"] == 10 and call["retrieval_mode"] == "SEMANTIC"


def test_the_plan_the_caller_passed_is_not_changed(on):
    plan = plan_with()
    adaptive.retrieve_adaptive(retriever([THIN, GOOD]), ["the question"], plan, filters=None)
    assert plan.search_queries == ["the question"] and plan.query_weights == [1.0]


def test_the_wider_result_is_used_only_if_it_is_not_worse(on):
    worse = ({"status": "ok", "best_relevance": 0.1, "insufficient": True, "uncovered_parts": ["a", "b"]}, 5)
    first = ({"status": "ok", "best_relevance": 0.4, "insufficient": False, "uncovered_parts": ["a"]}, 5)
    pkg = adaptive.retrieve_adaptive(retriever([first, worse]), ["the question"], plan_with(), filters=None)
    assert pkg.selection["adaptive"]["used"] == "first"


def test_a_wider_search_that_fails_leaves_the_first_result(on):
    calls = []

    def retrieve(**kw):
        calls.append(kw)
        if len(calls) == 2:
            raise RuntimeError("vector store down")
        pkg = package([evidence("c1", "doc1")])
        pkg.selection = dict(THIN[0])
        return pkg
    pkg = adaptive.retrieve_adaptive(retrieve, ["the question"], plan_with(), filters=None)
    assert pkg.final_count == 1 and pkg.selection["adaptive"]["failed"]


def test_the_cost_of_both_passes_is_the_cost_of_the_retrieval(on):
    pkg = adaptive.retrieve_adaptive(retriever([THIN, GOOD]), ["the question"], plan_with(), filters=None)
    assert pkg.total_latency_ms == 40.0 and pkg.retrieval_latency_ms == 20.0


def test_it_does_nothing_when_switched_off_or_when_nothing_is_in_reserve(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_EXPANSION", "false")
    retrieve = retriever([THIN, GOOD])
    adaptive.retrieve_adaptive(retrieve, ["the question"], plan_with(), filters=None)
    assert len(retrieve.calls) == 1
    monkeypatch.setenv("ADAPTIVE_EXPANSION", "true")
    retrieve = retriever([THIN, GOOD])
    adaptive.retrieve_adaptive(retrieve, ["the question"], plan_with(expansion=[]), filters=None)
    assert len(retrieve.calls) == 1


def test_the_threshold_for_a_thin_result_is_a_setting(monkeypatch):
    assert adaptive.thin_reason({"status": "ok", "best_relevance": 0.45}) != "" or cfg.ADAPTIVE_EXPAND_BELOW <= 0.45
    monkeypatch.setenv("ADAPTIVE_EXPAND_BELOW", "0.9")
    assert "weakly relevant" in adaptive.thin_reason({"status": "ok", "best_relevance": 0.8})
    monkeypatch.setenv("ADAPTIVE_EXPAND_BELOW", "0.1")
    assert adaptive.thin_reason({"status": "ok", "best_relevance": 0.8}) == ""


# ── the query plan holds the searches it did not use ────────────────────────────────────────────────────────────────────────────────

def need(**kw):
    base = dict(need="Find tools that keep track of deals and renewals", capabilities=["track deals", "watch renewals"],
                search_queries=["deal tracking software", "renewal management"], needs_extra_searches=False)
    base.update(kw)
    return SimpleNamespace(**base)


def test_a_clear_question_is_planned_narrow_and_the_rest_is_kept_in_reserve():
    plan = qp.build_query_plan("how do we track deals and watch renewals", "", need=need(capabilities=["track deals"]), confidence=0.95)
    assert [q.role for q in plan.queries].count("original") == 1 and len(plan.queries) <= 2          # (searched narrow first)
    texts = [q.text for q in plan.expansions]
    assert plan.expansions and all(q.role == "expansion" for q in plan.expansions)
    assert not set(t.lower() for t in texts) & set(q.text.lower() for q in plan.queries)             # nothing is searched twice
    assert "deal tracking software" in texts or "track deals" in texts or any("renewal" in t for t in texts)


def test_the_reserve_is_capped_and_stays_on_the_questions_subject(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_MAX_EXTRA_QUERIES", "1")
    plan = qp.build_query_plan("how do we track deals", "", need=need(search_queries=["deal tracking software", "weather in paris", "pipeline view"]), confidence=0.95)
    assert len(plan.expansions) == 1
    monkeypatch.setenv("ADAPTIVE_MAX_EXTRA_QUERIES", "6")
    plan = qp.build_query_plan("how do we track deals", "", need=need(search_queries=["deal tracking software", "weather in paris"]), confidence=0.95)
    assert "weather in paris" not in [q.text for q in plan.expansions]                                 # an expansion that leaves the subject is dropped


def test_configure_plan_puts_everything_on_the_retrieval_plan():
    plan = qp.build_query_plan("how do we track deals and watch renewals", "", need=need(), confidence=0.95)
    target = SimpleNamespace()
    qp.configure_plan(target, plan, need(), [{"text": "Musubi", "type": "product"}, {"text": "Tuesday", "type": "date"}])
    assert target.search_queries == plan.texts() and target.query_weights == plan.weights() and target.near_dedupe is True
    assert target.expansion_queries == [q.text for q in plan.expansions] and len(target.expansion_weights) == len(target.expansion_queries)
    assert target.relevance["parts"] == ["track deals", "watch renewals"] and target.relevance["entities"] == ["Musubi"]    # only the entity types that count
    qp.configure_plan(None, plan, need())                                                              # no plan: nothing happens


# ── hybrid and fusion constants are settings ────────────────────────────────────────────────────────────────────────────────────────

def test_the_keyword_and_fusion_constants_are_settings_with_the_earlier_values_as_defaults(monkeypatch):
    assert (cfg.BM25_K1, cfg.BM25_B, cfg.RRF_K) == (1.4, 0.75, 60)
    assert (cfg.BM25_WEIGHT_SECTION, cfg.BM25_WEIGHT_TITLE, cfg.BM25_WEIGHT_TAGS) == (3, 2, 2)
    monkeypatch.setenv("RRF_K", "10")
    flat, steep = lexical.reciprocal_rank_fusion([["a", "b"]], k=60), lexical.reciprocal_rank_fusion([["a", "b"]])
    assert steep["a"] / steep["b"] > flat["a"] / flat["b"]                                             # a lower k rewards the top rank more
    assert lexical.reciprocal_rank_fusion([["a"]], k=60)["a"] == pytest.approx(1 / 61)                # an explicit k still wins


def test_a_changed_bm25_setting_applies_to_the_index_already_built(monkeypatch):
    rows = [{"chunk_id": "x", "document_id": "d1", "section": "Renewals", "document_title": "Doc", "content": "contracts renew yearly " * 3, "tags": []},
            {"chunk_id": "y", "document_id": "d2", "section": "Other", "document_title": "Doc", "content": "renewals " + words(60), "tags": []}]
    index = lexical._Index(rows)
    before = index.search("renewals", 2, None)
    monkeypatch.setenv("BM25_WEIGHT_SECTION", "0")
    rebuilt = lexical._Index(index.rows)
    assert rebuilt.params != index.params and rebuilt.search("renewals", 2, None) != before
    lexical._cache.update(index=index, stamp=(1, 0), checked=0.0)
    assert lexical._current(index).params == lexical._params()
    lexical.reset_cache()


# ── evidence diversity ───────────────────────────────────────────────────────────────────────────────────────────────────────────────

class FixedScorer:
    name = "fixed"

    def __init__(self, table):
        self.table = table

    def score(self, reference, items):
        return [self.table[i["chunk_id"]] for i in items]


def candidates(spec):
    """spec: (chunk_id, document, section, text). The candidates are given best first, as the first-stage ranking gives them."""
    return [{"chunk_id": c, "document_id": d, "section": s, "section_heading_original": s, "content": text, "document_title": d, "qdrant_score": 0.8}
            for c, d, s, text in spec]


def select(spec, table, diversity=0.0, same_doc=0.5, limit=0, entities=(), parts=(), min_score=0.2):
    settings = relevance.Settings(min_score=min_score, relative_floor=0.0, min_keep=0, support_min=0.0, diversity=diversity, diversity_same_document=same_doc)
    return relevance.select_evidence(candidates(spec), {"question": "q", "intent": "", "parts": list(parts)}, settings, scorer=FixedScorer(table),
                                     entities=entities, max_keep=limit)


SPEC = [("a1", "docA", "Intro", "alpha text one"), ("a2", "docA", "Details", "alpha text two"), ("a3", "docA", "More", "alpha text three"),
        ("b1", "docB", "Intro", "beta text one")]
TABLE = {"a1": 0.95, "a2": 0.90, "a3": 0.85, "b1": 0.80}


def test_without_diversity_the_order_is_relevance_alone():
    assert [i["chunk_id"] for i in select(SPEC, TABLE).items] == ["a1", "a2", "a3", "b1"]


def test_with_diversity_evidence_from_another_document_is_not_crowded_out():
    chosen = select(SPEC, TABLE, diversity=0.3, limit=2).items
    assert [i["chunk_id"] for i in chosen] == ["a1", "b1"]            # the second chunk of docA yields to docB's best
    assert [i["chunk_id"] for i in select(SPEC, TABLE, diversity=0.0, limit=2).items] == ["a1", "a2"]


def test_diversity_never_changes_how_many_chunks_are_chosen():
    for limit in (2, 3, 4):
        assert len(select(SPEC, TABLE, diversity=0.4, limit=limit).items) == len(select(SPEC, TABLE, diversity=0.0, limit=limit).items) == limit
    assert {i["chunk_id"] for i in select(SPEC, TABLE, diversity=0.4).items} == {"a1", "a2", "a3", "b1"}      # nothing relevant is dropped when there is room


def test_the_order_is_the_priority_the_context_packs_by():
    order = [i["chunk_id"] for i in select(SPEC, TABLE, diversity=0.3).items]
    assert order.index("b1") < order.index("a3")


def test_a_second_section_of_the_same_document_is_less_redundant_than_the_same_section():
    spec = [("a1", "docA", "Intro", "x"), ("a2", "docA", "Intro", "y"), ("a3", "docA", "Other", "z")]
    table = {"a1": 0.9, "a2": 0.88, "a3": 0.8}
    assert [i["chunk_id"] for i in select(spec, table, diversity=0.2, limit=2).items] == ["a1", "a3"]    # same section: heavy redundancy; another section less


def test_similar_text_in_different_documents_is_corroboration_not_redundancy():
    text = "automate document review for loan onboarding"
    spec = [("bfsi", "docBFSI", "KYC", text), ("nbfc", "docNBFC", "KYC", text), ("bfsi2", "docBFSI", "Other", "something else")]
    table = {"bfsi": 0.95, "nbfc": 0.93, "bfsi2": 0.90}
    assert [i["chunk_id"] for i in select(spec, table, diversity=0.5, limit=2).items] == ["bfsi", "nbfc"]


def test_a_part_of_the_question_and_a_named_entity_are_covered_before_diversity_decides():
    spec = [("a1", "docA", "Intro", "alpha"), ("a2", "docA", "Intro2", "alpha"), ("b1", "docB", "Musubi overview", "Musubi tracks deals"), ("c1", "docC", "Other", "gamma")]
    table = {"a1": 0.95, "a2": 0.94, "b1": 0.70, "c1": 0.60}
    chosen = [i["chunk_id"] for i in select(spec, table, diversity=0.1, limit=2, entities=["Musubi"]).items]
    assert "b1" in chosen                                             # the entity the question names is covered, though two others score higher


def test_the_diversity_settings_are_settings_and_the_baseline_pins_them_off(monkeypatch):
    assert cfg.RELEVANCE_DIVERSITY == 0.3 and cfg.RELEVANCE_DIVERSITY_SAME_DOCUMENT == 0.5          # (measured: see the setting)
    monkeypatch.setenv("RELEVANCE_DIVERSITY", "0")
    assert cfg.RELEVANCE_DIVERSITY == 0.0
    monkeypatch.setenv("RELEVANCE_DIVERSITY", "0.25")
    monkeypatch.setenv("RELEVANCE_DIVERSITY_SAME_DOCUMENT", "7")
    s = relevance.Settings.from_config()
    assert s.diversity == 0.25 and s.diversity_same_document == 1.0                                    # (clamped to 0..1)


# ── context packing ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def optimize(items, **kw):
    return ContextOptimizer.optimize(ContextBuilder.build(package(items), industry=""), query="q", retrieval_mode="SEMANTIC", **kw)


@pytest.fixture()
def adaptive_packing(monkeypatch):
    monkeypatch.setenv("CONTEXT_PACKING", "adaptive")


def six_use_cases(**kw):
    return [evidence(f"u{n}", f"doc{n}", text=words(30, f"w{n}x"), section=f"Use Case {n}", rank=n, score=0.8 - n * 0.01, **kw) for n in range(1, 7)]


def test_the_legacy_packing_still_caps_each_category(monkeypatch):
    monkeypatch.setenv("CONTEXT_PACKING", "legacy")
    assert len(optimize(six_use_cases()).items) == 4                                                    # four per category, as before


def test_the_legacy_packing_still_applies_the_absolute_score_cut_off(monkeypatch):
    monkeypatch.setenv("CONTEXT_PACKING", "legacy")
    low = evidence("low", "docL", text=words(30, "low"), score=cfg.CONTEXT_MIN_SCORE - 0.1)
    assert [i.chunk_id for i in optimize([low]).items] == []


def test_the_adaptive_packing_has_no_per_category_cap(adaptive_packing):
    assert len(optimize(six_use_cases()).items) == 6


def test_a_cap_is_applied_only_when_the_caller_asks_for_one(adaptive_packing):
    assert len(optimize(six_use_cases(), max_per_category=3).items) == 3


def test_there_is_no_absolute_score_cut_off_only_a_share_of_the_best(adaptive_packing):
    items = [evidence("best", "docA", text=words(30, "a"), score=0.40, rank=1), evidence("near", "docB", text=words(30, "b"), score=0.30, rank=2),
             evidence("far", "docC", text=words(30, "c"), score=0.10, rank=3)]
    kept = [i.chunk_id for i in optimize(items).items]
    assert kept == ["best", "near"]                                  # 0.30 is under the old absolute 0.30+ cut-off for the lot, here it is 75% of the best
    assert "far" not in kept


def test_a_chunk_chosen_by_relevance_selection_is_not_dropped_for_a_low_vector_score(adaptive_packing):
    items = [evidence("best", "docA", text=words(30, "a"), score=0.80, rank=1), evidence("chosen", "docB", text=words(30, "b"), score=0.05, rank=2, selected=True)]
    assert [i.chunk_id for i in optimize(items).items] == ["best", "chosen"]


def test_every_relevant_document_gets_a_place_before_any_document_gets_a_second_chunk(adaptive_packing, monkeypatch):
    monkeypatch.setenv("CONTEXT_PACK_CHARS", "1400")                      # room for three chunks of about 430 characters, not for five
    big = lambda n, doc, rank: evidence(f"{doc}{n}", doc, text=words(60, f"{doc}{n}"), section=f"Use Case {doc}{n}", rank=rank)
    items = [big(1, "docA", 1), big(2, "docA", 2), big(3, "docA", 3), big(1, "docB", 4), big(1, "docC", 5)]
    kept = optimize(items).items
    assert {i.document_id for i in kept} == {"docA", "docB", "docC"}              # B and C are not shut out by A's three chunks
    assert len(kept) == 3 and len([i for i in kept if i.document_id == "docA"]) == 1


def test_a_chunk_that_does_not_fit_is_skipped_and_smaller_ones_after_it_are_still_tried(adaptive_packing, monkeypatch):
    monkeypatch.setenv("CONTEXT_PACK_CHARS", "900")
    monkeypatch.setenv("CONTEXT_MIN_FRAGMENT_CHARS", "0")
    items = [evidence("small1", "docA", text="s" * 100, rank=1), evidence("huge", "docA", text="h" * 2000 + " end", section="Use Case 2", rank=2),
             evidence("small2", "docA", text="t" * 100 + " tail", section="Use Case 3", rank=3)]
    assert [i.chunk_id for i in optimize(items).items] == ["small1", "small2"]


def test_a_relevant_document_whose_chunk_does_not_fit_whole_still_gets_its_opening_sentences(adaptive_packing, monkeypatch):
    monkeypatch.setenv("CONTEXT_PACK_CHARS", "1000")
    text = "First sentence of the second document. " + "Another sentence follows here. " * 40
    items = [evidence("a", "docA", text=words(100, "a"), rank=1), evidence("b", "docB", text=text, section="Use Case 2", rank=2)]
    kept = {i.chunk_id: i for i in optimize(items).items}
    assert "b" in kept and kept["b"].truncated and kept["b"].content.startswith("First sentence") and kept["b"].content.endswith(".")
    assert not kept["a"].truncated
    monkeypatch.setenv("CONTEXT_MIN_FRAGMENT_CHARS", "0")
    assert "b" not in {i.chunk_id for i in optimize(items).items}                  # switched off: never cut


def test_corroborating_text_from_another_document_is_kept_and_a_repeat_inside_one_document_is_not(adaptive_packing, monkeypatch):
    same = "automate document review for loan and customer onboarding with extraction and human checks " * 2
    cross = [evidence("bfsi", "docBFSI", text=same, rank=1), evidence("nbfc", "docNBFC", text=same, section="Use Case 2", rank=2)]
    assert {i.chunk_id for i in optimize(cross).items} == {"bfsi", "nbfc"}
    within = [evidence("one", "docA", text=same, rank=1), evidence("two", "docA", text=same, section="Use Case 2", rank=2)]
    assert [i.chunk_id for i in optimize(within).items] == ["one"]
    monkeypatch.setenv("CONTEXT_CROSS_DOCUMENT_DEDUPE", "true")
    assert [i.chunk_id for i in optimize(cross).items] == ["bfsi"]                  # the older behaviour, on request


def test_every_locator_survives_the_context_step(adaptive_packing):
    item = evidence("c1", "doc_healthcare_use_cases", text=words(30, "h"), path="healthcare/use-cases.md", lines=(41, 77), page_start=3, page_end=4,
                    also_found_in=["doc_bfsi_use_cases/c9"], parent_section="Use cases", selected=True, relevance_score=0.91)
    kept = optimize([item]).items[0]
    assert (kept.source_relative_path, kept.folder, kept.source_start_line, kept.source_end_line) == ("healthcare/use-cases.md", "healthcare", 41, 77)
    assert (kept.page_start, kept.page_end, kept.parent_section, kept.also_found_in, kept.relevance) == (3, 4, "Use cases", ["doc_bfsi_use_cases/c9"], 0.91)
    assert kept.source_uri == "gs://lib/doc_healthcare_use_cases.md" and kept.document_title == "Title doc_healthcare_use_cases" and kept.chunk_type == "use_case"
    _, lineage = ContextAdapter.split(optimize([item]))
    view = lineage[0]
    assert (view.folder, view.source_relative_path, view.source_start_line, view.source_end_line, view.page_start, view.page_end) == (
        "healthcare", "healthcare/use-cases.md", 41, 77, 3, 4)
    assert view.document_title and view.also_found_in == ["doc_bfsi_use_cases/c9"] and view.document_id == "doc_healthcare_use_cases"


def test_a_missing_page_is_none_not_invented():
    item = evidence("c1", "docA", text=words(30, "h"))
    assert item.page_start is None and item.page_end is None
    assert ContextAdapter.split(ContextOptimizer.optimize(ContextBuilder.build(package([item])), retrieval_mode="SEMANTIC"))[1][0].page_start is None


@pytest.mark.parametrize("path,folder", [("healthcare/use-cases.md", "healthcare"), ("a/b/c.md", "a/b"), ("c.md", ""), ("", ""), ("a\\b.md", "a")])
def test_the_folder_is_the_path_without_the_file(path, folder):
    assert folder_of(path) == folder


def test_the_prompt_text_keeps_later_categories_when_one_block_overflows(monkeypatch):
    views = [GenerationView(text="u" * 300, knowledge_category="use_cases"), GenerationView(text="c" * 40, knowledge_category="capabilities"),
             GenerationView(text="p" * 40, knowledge_category="company_positioning")]
    monkeypatch.setenv("CONTEXT_PACKING", "legacy")
    legacy = ContextAdapter.format_for_prompt(views, max_chars=250)
    monkeypatch.setenv("CONTEXT_PACKING", "adaptive")
    adaptive_text = ContextAdapter.format_for_prompt(views, max_chars=250)
    assert "Company Positioning" not in legacy and "Capabilities" in legacy                              # the earlier rule: stop at the first block that does not fit
    assert "Capabilities" in adaptive_text and "Company Positioning" in adaptive_text                  # the later categories still get their turn


def test_the_context_budget_has_one_name_and_one_default(monkeypatch):
    assert cfg.CONTEXT_PACK_CHARS == cfg.CONTEXT_MAX_CHARS == 8000
    monkeypatch.setenv("CONTEXT_MAX_CHARS", "3000")
    assert cfg.CONTEXT_PACK_CHARS == 3000                                                               # the older name still counts
    monkeypatch.setenv("CONTEXT_PACK_CHARS", "4000")
    assert cfg.CONTEXT_PACK_CHARS == 4000
    monkeypatch.delenv("CONTEXT_PACKING", raising=False)
    assert cfg.CONTEXT_PACKING == "adaptive"                                                            # what the benchmark chose


def test_the_new_context_settings_are_settings(monkeypatch):
    for name, value, attr in (("CONTEXT_RELATIVE_FLOOR", "0.3", "CONTEXT_RELATIVE_FLOOR"), ("CONTEXT_JACCARD_THRESHOLD", "0.5", "CONTEXT_JACCARD_THRESHOLD"),
                              ("CONTEXT_MIN_FRAGMENT_CHARS", "123", "CONTEXT_MIN_FRAGMENT_CHARS")):
        monkeypatch.setenv(name, value)
        assert float(getattr(cfg, attr)) == float(value)
    monkeypatch.setenv("CONTEXT_RELATIVE_FLOOR", "oops")
    assert cfg.CONTEXT_RELATIVE_FLOOR == 0.6


# ── the benchmark measures what it says ─────────────────────────────────────────────────────────────────────────────────────────────

def load_benchmark():
    spec = importlib.util.spec_from_file_location("benchmark_retrieval", ROOT / "scripts" / "benchmark_retrieval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_benchmark_judges_recall_ranks_spread_and_duplicates():
    bm = load_benchmark()
    items = [evidence("c1", "docA", text="same text here", section="Use Case 1"), evidence("c2", "docB", text="other", section="Overview", path="b/x.md"),
             evidence("c3", "docA", text="same text here", section="Use Case 9")]
    result = bm.judge(items, [{"doc": "docB", "section": "overview"}, {"doc": "docA", "section": "Use Case 1"}, {"doc": "docZ", "section": ""}])
    assert result["recall"] == pytest.approx(2 / 3) and result["all_found"] is False and result["doc_recall"] == pytest.approx(2 / 3)
    assert result["mrr"] == 1.0 and result["n"] == 3 and result["docs"] == 2 and result["dups"] == 1 and result["unrelated"] == 0 and result["folders"] == 2
    assert bm.judge([], [{"doc": "docA"}])["mrr"] == 0.0


def test_the_benchmark_scorer_cache_scores_each_chunk_once():
    bm = load_benchmark()
    calls = []

    class Inner:
        name = "inner"

        def score(self, reference, items):
            calls.append([i["chunk_id"] for i in items])
            return [0.5] * len(items)
    cached = bm.CachedScorer(Inner())
    cached.score("q", [{"chunk_id": "a"}, {"chunk_id": "b"}])
    cached.score("q", [{"chunk_id": "b"}, {"chunk_id": "c"}])
    assert calls == [["a", "b"], ["c"]]


def test_the_benchmark_baseline_pins_every_setting_the_redesign_added():
    bm = load_benchmark()
    for name in bm.BASELINE:
        assert hasattr(cfg, name) or name.startswith(("TOP_K_", "TOP_N_")), name                          # a setting that no longer exists would pin nothing
    shipped_off = {"ADAPTIVE_EXPANSION": "false", "RELEVANCE_DIVERSITY": "0", "CONTEXT_PACKING": "legacy"}
    assert all(bm.BASELINE[k] == v for k, v in shipped_off.items())


def test_the_multi_document_gold_set_names_known_chunks_in_at_least_two_documents():
    import json
    cases = json.loads((ROOT / "eval" / "retrieval_multidoc_gold.json").read_text(encoding="utf-8"))["cases"]
    assert len(cases) >= 30 and {c["kind"] for c in cases} == {"parallel", "complementary", "related"}
    assert all(len(c["expect"]) == 2 and len({e["doc"] for e in c["expect"]}) == 2 and all(e["section"] for e in c["expect"]) for c in cases)


def test_the_search_depth_and_chunks_kept_per_mode_are_settings(monkeypatch):
    assert cfg.mode_limits("SEMANTIC") == (30, 10) and cfg.mode_limits("SYNTHESIS") == (40, 15) and cfg.mode_limits("COMPARISON") == (50, 20)
    assert cfg.mode_limits("NO_SUCH_MODE", (7, 3)) == (7, 3)                                          # an unknown mode keeps the caller's own limits
    monkeypatch.setenv("TOP_K_SEMANTIC", "60")
    monkeypatch.setenv("TOP_N_SEMANTIC", "oops")
    assert cfg.mode_limits("SEMANTIC") == (60, 10)                                                    # (a bad value falls back to the default)
    bm = load_benchmark()
    for name, value in bm.BASELINE.items():
        if name.startswith(("TOP_K_", "TOP_N_")):
            monkeypatch.setenv(name, value)
    assert cfg.mode_limits("SEMANTIC") == (30, 10)                                                    # the baseline pins the earlier limits
