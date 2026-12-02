"""
From an understood question to the searches, and the fused, de-duplicated evidence.

The retrieval itself runs for real (weighted rank fusion, hybrid keyword search, near-duplicate folding, evidence packaging) over a tiny
library. Only the two stores are stood in for: the vector search ranks by shared concepts, and chunk text comes from a dictionary.
"""
import itertools
import re
from types import SimpleNamespace

import pytest

from src.config import cfg
from src.retrieval import lexical, query_plan as qp
from src.retrieval import retrieval_pipeline as rp
from src.retrieval.reranker import HybridReranker

# ── a tiny library ───────────────────────────────────────────────────────────────

CHUNKS = {
    "crm_what": ("doc_crm_musubi", "Crm", "Musubi is a customer lifecycle platform that unifies customer, deal, contract and revenue information in one record."),
    "crm_use": ("doc_crm_musubi", "Crm", "Sales teams manage contacts, track every deal from lead to close, and keep notes in one history."),
    "crm_copy": ("doc_crm_partner", "Crm", "Musubi is a customer lifecycle platform that unifies customer, deal, contract and revenue information in one record!"),
    "proc": ("doc_ai_genai", "AI & GenAI", "Procurement review analyses contracts and spending to find renewal risks, anomalies and savings."),
    "fraud": ("doc_bfsi", "BFSI", "Fraud detection scores card transactions in real time with streaming analytics to catch suspicious payments."),
    "hospital": ("doc_health", "Healthcare", "Patient scheduling reduces waiting time for hospital appointments and follow up visits."),
    "stock": ("doc_retail", "Retail & E-commerce", "Demand forecasting helps stores avoid stockouts and overstocking of products."),
    "hr": ("doc_hr", "HRM", "Recruitment agent screens candidates and schedules interviews for hiring teams."),
}
# words the stand-in vector search treats as meaning the same thing (a real embedding model does this for real)
CONCEPTS = [
    {"crm", "customer", "customers", "client", "clients", "deal", "deals", "lead", "leads", "contact", "contacts", "musubi", "sales", "pipeline", "record", "records", "relationship", "lifecycle"},
    {"contract", "contracts", "renewal", "renewals", "agreement", "agreements", "procurement", "spending", "spend"},
    {"fraud", "suspicious", "transactions", "payments", "card"},
    {"patient", "patients", "hospital", "appointments", "doctor", "doctors"},
    {"stock", "stockouts", "inventory", "stores", "demand", "forecasting"},
    {"recruitment", "candidates", "interviews", "hiring", "recruit"},
]


def _vector(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    vec = [float(sum(1 for w in words if w in group)) for group in CONCEPTS]
    return vec if any(vec) else [0.0] * len(CONCEPTS)


def _cosine(a, b):
    na, nb = sum(x * x for x in a) ** 0.5, sum(x * x for x in b) ** 0.5
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


@pytest.fixture
def library(monkeypatch):
    rows = [{"chunk_id": cid, "document_id": doc, "industry": ind, "doc_type": "use-cases", "chunk_type": "use_case", "document_title": doc,
             "section": cid, "tags": [], "content": text} for cid, (doc, ind, text) in CHUNKS.items()]
    index = lexical._Index(rows)

    def search_qdrant(query_vector, top_k, filters=None, collection_name=None, client=None):
        scored = [{"chunk_id": r["chunk_id"], "qdrant_score": _cosine(query_vector, _vector(r["content"])), "point_id": None} for r in rows]
        return [c for c in sorted(scored, key=lambda c: -c["qdrant_score"]) if c["qdrant_score"] > 0][:top_k]

    def hydrate(conn, ids):
        by_id = {r["chunk_id"]: r for r in rows}
        return {i: {**by_id[i], "source_uri": f"uri/{by_id[i]['document_id']}", "source_relative_path": f"{by_id[i]['document_id']}.md",
                    "chunk_content_hash": "", "content_hash": "h", "section_heading_original": by_id[i]["section"]} for i in ids if i in by_id}

    monkeypatch.setattr(rp, "search_qdrant", search_qdrant)
    monkeypatch.setattr(rp, "hydrate_chunks_from_postgres", hydrate)
    monkeypatch.setattr(rp, "_not_yet_published", lambda *a, **k: set())
    monkeypatch.setattr(lexical, "lexical_search", lambda conn, query, top_k=30, industry_synonyms=None, doc_type=None: index.search(query, top_k, None))
    return rows


def _retrieve(queries, weights=None, entities=(), near_dedupe=False, top_n=5, roles=None, min_similarity=None):
    plan = SimpleNamespace(structured_filters={}, query_weights=weights, entity_terms=list(entities), near_dedupe=near_dedupe,
                           query_roles=roles, min_similarity=min_similarity)
    return rp.retrieve_evidence_multi_query(
        queries=queries, top_k=8, top_n=top_n, plan=plan, conn=object(), qdrant_client=object(), hybrid=True,
        embedder_fn=_vector, reranker=HybridReranker(), retrieval_mode="SEMANTIC")


def _ids(package):
    return [i.chunk_id for i in package.items]


class _ConceptJudge:
    """A stand-in cross-encoder for the tiny library: relevance is the overlap of meaning (the same concepts the stand-in vectors use)."""
    name = "concepts"

    def score(self, reference, items):
        return [_cosine(_vector(reference), _vector(item["content"])) for item in items]


def _select_through_the_pipeline(question, intent="", parts=(), entities=(), top_n=5, scorer=None):
    plan = SimpleNamespace(structured_filters={}, query_weights=[1.0], entity_terms=[], near_dedupe=True, query_roles=["original"],
                           min_similarity=None, relevance={"question": question, "intent": intent, "parts": list(parts), "entities": list(entities)},
                           relevance_scorer=scorer or _ConceptJudge())
    return rp.retrieve_evidence_multi_query(queries=[question], top_k=8, top_n=top_n, plan=plan, conn=object(), qdrant_client=object(),
                                            hybrid=True, embedder_fn=_vector, retrieval_mode="SEMANTIC")


# ── the planner ──────────────────────────────────────────────────────────────────

def _need(**over):
    base = dict(need="a CRM to keep customer and deal records", capabilities=["track deals", "keep notes"],
                search_queries=["CRM for sales", "customer relationship management"], industry_only="", write_request=[],
                needs_extra_searches=True)
    base.update(over)
    return SimpleNamespace(**base)


def test_a_question_that_stands_alone_is_the_primary_search():
    plan = qp.build_query_plan("do we have fraud detection for banks", "fraud detection use cases for banking",
                               _need(need="fraud detection for banks", capabilities=[], search_queries=[], needs_extra_searches=False),
                               confidence=0.97)
    assert plan.primary == "do we have fraud detection for banks"
    assert plan.texts() == ["do we have fraud detection for banks"] and plan.queries[0].role == "original"


def test_a_question_that_points_back_is_searched_by_its_understood_form():
    assert qp.choose_primary("and for banking?", "fraud detection use cases for banking") == "fraud detection use cases for banking"
    assert qp.choose_primary("what about that one", "Procurement Review renewals") == "Procurement Review renewals"


def test_an_unclear_question_adds_the_understood_need_and_close_rewordings():
    plan = qp.build_query_plan("anything to store all his customer and deal information", "CRM for customer and deal records",
                               _need(), confidence=0.8)
    assert plan.queries[0].role == "original" and plan.queries[0].weight == cfg.SEARCH_WEIGHT_PRIMARY
    assert [q.role for q in plan.queries[1:]][0] == "need"
    assert max(q.weight for q in plan.queries[1:]) < cfg.SEARCH_WEIGHT_PRIMARY
    assert len(plan.queries) <= cfg.SEARCH_MAX_QUERIES and plan.reasons


def test_several_things_asked_at_once_get_a_search_each():
    plan = qp.build_query_plan("track deals and keep notes about contacts", "track deals and keep notes about contacts",
                               _need(need="track deals and keep notes about contacts", search_queries=[], needs_extra_searches=False),
                               confidence=0.97)
    assert [q.role for q in plan.queries].count("capability") == 2


def test_a_search_with_nothing_in_common_with_the_question_is_dropped_at_once():
    vocab = SimpleNamespace(known_words={"customer", "deal", "records", "crm"}, terms={})
    plan = qp.build_query_plan("anything to store customer and deal information", "x",
                               _need(search_queries=["EHR hospital patient scheduling", "customer deal records CRM"]), confidence=0.7, vocab=vocab)
    assert "EHR hospital patient scheduling" not in plan.texts()
    assert "customer deal records CRM" in plan.texts()
    assert any("leaves the question's subject" in r for r in plan.reasons)


def test_a_rewording_that_shares_no_word_is_kept_for_the_meaning_check_when_the_library_uses_its_words():
    anchors = {"store", "customer", "deal", "information"}
    assert qp.is_intent_preserving("sales pipeline tracking", anchors, known_words={"sales", "pipeline", "tracking"})
    assert not qp.is_intent_preserving("blockchain quantum ledgers", anchors, known_words={"crm"})
    assert not qp.is_intent_preserving("", anchors)


def test_the_best_rewording_of_all_is_not_thrown_away():
    # the usual NAME of the kind of system shares only "customer" with the question, and must survive
    plan = qp.build_query_plan("anything to store all his customer and deal information", "x",
                               _need(search_queries=["customer relationship management"]), confidence=0.8)
    assert "customer relationship management" in plan.texts()


def test_library_names_in_the_question_are_passed_on():
    vocab = SimpleNamespace(known_words=set(), terms={"musubi": ("Musubi", "product"), "healthcare": ("Healthcare", "industry")})
    plan = qp.build_query_plan("does musubi work for healthcare clients", "x", _need(search_queries=[], needs_extra_searches=False),
                               confidence=0.97, vocab=vocab)
    assert plan.entities == ["Musubi", "Healthcare"]


def test_the_plan_can_be_traced():
    trace = qp.build_query_plan("something for leads", "CRM for leads", _need(), confidence=0.6).trace()
    assert trace["primary"] == "something for leads" and trace["queries"][0]["role"] == "original" and trace["reasons"]


# ── fusion ───────────────────────────────────────────────────────────────────────

def test_what_the_persons_own_question_finds_outranks_what_only_an_alternative_finds(library):
    package = _retrieve(["a place to keep deals", "contracts and renewals"], weights=[1.0, 0.5])
    ids = _ids(package)
    assert ids.index("crm_use") < ids.index("proc")


def test_a_chunk_several_searches_agree_on_rises(library):
    single = _ids(_retrieve(["contracts and renewals"], weights=[1.0]))
    agreed = _ids(_retrieve(["contracts and renewals", "renewal of agreements", "spending on contracts"], weights=[1.0, 0.6, 0.6]))
    assert single[0] == agreed[0] == "proc"


def test_the_keyword_search_runs_for_every_query_not_only_the_first(library):
    # "recruitment" shares no concept word with the first query; only a keyword hit from the SECOND query can bring the chunk in
    package = _retrieve(["customer records", "recruitment agent"], weights=[1.0, 0.6])
    assert "hr" in _ids(package)


def test_a_library_name_in_the_question_lifts_that_products_evidence(library):
    plain = _ids(_retrieve(["contract records"], weights=[1.0]))
    boosted = _ids(_retrieve(["contract records"], weights=[1.0], entities=["Musubi"]))
    # without the name an unrelated document's chunk ranks above Musubi's note-keeping chunk; with it, Musubi's chunk comes first
    assert plain.index("proc") < plain.index("crm_use")
    assert boosted.index("crm_use") < boosted.index("proc")


def test_a_search_that_drifted_to_another_subject_is_not_run(library, capsys):
    # the third search is about hospitals: far from the CRM question and from the need read from it, so it must not bring hospital evidence in
    queries = ["keep customer and deal records", "customer deal tracking", "hospital patient appointments"]
    roles = ["original", "alternative", "alternative"]
    without = _ids(_retrieve(queries, weights=[1.0, 0.6, 0.6], roles=roles, min_similarity=None))
    guarded = _ids(_retrieve(queries, weights=[1.0, 0.6, 0.6], roles=roles, min_similarity=0.6))
    assert "hospital" in without and "hospital" not in guarded
    assert "search dropped, too far from the question" in capsys.readouterr().out
    assert "crm_use" in guarded


def test_the_persons_question_and_the_understood_need_are_never_dropped_by_the_meaning_check(library):
    queries = ["where do we keep who we sell to", "a CRM to keep customer records and deals"]
    guarded = _retrieve(queries, weights=[1.0, 0.8], roles=["original", "need"], min_similarity=0.99)
    assert {"crm_what", "crm_use"} & set(_ids(guarded))                 # the need still searched although it is far from the vague question


# ── relevance selection inside the retrieval ─────────────────────────────────────

def test_the_package_carries_selected_chunks_their_scores_and_what_was_dropped(library):
    package = _select_through_the_pipeline("keep customer and deal records")
    assert package.items and all(i.score_detail["selected"] for i in package.items)
    assert {"question", "relevance", "reason", "vector", "fusion", "first_stage_rank"} <= set(package.items[0].score_detail)
    assert package.selection["scorer"] == "concepts" and package.selection["selected"] == len(package.items)
    assert package.selection["thresholds"]["min_score"] > 0
    assert all("chunk_id" in d and "reason" in d for d in package.selection["dropped_chunks"])


def test_source_metadata_survives_selection(library):
    first = _select_through_the_pipeline("keep customer and deal records").items[0]
    assert first.document_id and first.source_uri.startswith("uri/") and first.source_relative_path.endswith(".md") and first.chunk_id


def test_only_chunks_about_the_question_reach_the_answer_not_the_top_n(library):
    package = _select_through_the_pipeline("keep customer and deal records", top_n=8)
    assert {i.chunk_id for i in package.items} <= {"crm_what", "crm_use", "crm_copy"}         # eight were allowed; only the CRM ones are relevant


def test_a_question_the_library_cannot_answer_is_marked_insufficient(library):
    package = _select_through_the_pipeline("quantum teleportation of cargo")
    assert package.selection["insufficient"] is True and len(package.items) <= package.selection["thresholds"]["min_keep"]


def test_a_two_part_question_keeps_evidence_for_both_parts(library):
    package = _select_through_the_pipeline("track deals and watch contract renewals", parts=["track every deal for a customer", "contract renewals and agreements"],
                                           top_n=3)
    docs = {i.document_id for i in package.items}
    assert "doc_crm_musubi" in docs and "doc_ai_genai" in docs
    assert package.selection["uncovered_parts"] == []


def test_a_failing_scorer_inside_the_pipeline_still_returns_evidence_and_records_the_fallback(library):
    class Down:
        name = "vertex"

        def score(self, reference, items):
            raise TimeoutError("no answer")

    package = _select_through_the_pipeline("customer and deal records", scorer=Down())
    assert package.items and package.selection["status"].startswith("fallback") and package.selection["scorer"] == "lexical"


def test_without_relevance_references_the_old_top_n_is_unchanged(library):
    plan = SimpleNamespace(structured_filters={}, query_weights=[1.0], entity_terms=[], near_dedupe=False, query_roles=None, min_similarity=None)
    package = rp.retrieve_evidence_multi_query(queries=["keep customer and deal records"], top_k=8, top_n=5, plan=plan, conn=object(),
                                               qdrant_client=object(), hybrid=True, embedder_fn=_vector, reranker=HybridReranker())
    assert package.selection == {} and all(i.score_detail == {} for i in package.items)


# ── near-duplicates ──────────────────────────────────────────────────────────────

def test_the_same_text_in_two_documents_is_shown_once_and_both_sources_are_kept(library):
    ids = _ids(_retrieve(["customer and deal information"], weights=[1.0], near_dedupe=True))
    kept = [i for i in ("crm_what", "crm_copy") if i in ids]
    assert len(kept) == 1
    package = _retrieve(["customer and deal information"], weights=[1.0], near_dedupe=True)
    winner = next(i for i in package.items if i.chunk_id in ("crm_what", "crm_copy"))
    other = "crm_copy" if winner.chunk_id == "crm_what" else "crm_what"
    assert any(entry.endswith(f"/{other}") for entry in winner.also_found_in)
    assert winner.document_id and winner.source_uri and winner.source_relative_path          # lineage kept


def test_without_the_switch_nothing_is_folded(library):
    ids = _ids(_retrieve(["customer and deal information"], weights=[1.0], near_dedupe=False))
    assert "crm_what" in ids and "crm_copy" in ids


def test_different_text_is_never_folded():
    items = [{"chunk_id": "a", "document_id": "d1", "content": "Fraud detection scores card payments in real time."},
             {"chunk_id": "b", "document_id": "d2", "content": "Demand forecasting avoids stockouts in stores for retail teams."}]
    assert [i["chunk_id"] for i in rp.dedupe_near_duplicates(items)] == ["a", "b"]


def test_the_same_content_hash_is_one_chunk_and_order_is_kept():
    items = [{"chunk_id": "a", "document_id": "d1", "content": "x y z", "chunk_content_hash": "H"},
             {"chunk_id": "b", "document_id": "d2", "content": "something else entirely here", "chunk_content_hash": "I"},
             {"chunk_id": "c", "document_id": "d3", "content": "x y z", "chunk_content_hash": "H"}]
    out = rp.dedupe_near_duplicates(items)
    assert [i["chunk_id"] for i in out] == ["a", "b"] and out[0]["also_found_in"] == ["d3/c"]


# ── differently worded questions find the same evidence ──────────────────────────

# The same need, asked six ways. Three use plain words the stand-in vector search recognises; three are vague or roundabout and use none of
# them (so searched on their own they find nothing). A stand-in for the understanding step supplies what it really supplies: the same
# normalised need for all of them, since reading the meaning is what it is for. The wording of the question itself still differs and is
# still searched first.
PARAPHRASES = [
    "do we have anything to store all my client's customer and deal information",
    "a tool to keep track of leads and contacts for the sales team",
    "I need a CRM",
    "where do we keep who we sell to",
    "a way for the team to never drop the ball with prospects",
    "somewhere everyone can see what stage every opportunity is at",
]
VAGUE = PARAPHRASES[3:]
THE_NEED = SimpleNamespace(need="a CRM platform to keep customer, contact and deal records in one place",
                           capabilities=["track deals", "keep customer records"],
                           search_queries=["customer relationship management", "CRM for sales deals and contacts"],
                           industry_only="", write_request=[], needs_extra_searches=True)


def _top(question, use_plan, n=3):
    if use_plan:
        plan = qp.build_query_plan(question, question, THE_NEED, confidence=0.7)
        return _ids(_retrieve(plan.texts(), weights=plan.weights(), near_dedupe=True, top_n=n))
    return _ids(_retrieve([question], weights=None, top_n=n))


def _agreement(use_plan):
    tops = [set(_top(q, use_plan)) for q in PARAPHRASES]
    pairs = list(itertools.combinations(tops, 2))
    # two wordings that both find nothing do not "agree": an empty result is not shared evidence
    return sum((len(a & b) / len(a | b)) if (a | b) else 0.0 for a, b in pairs) / len(pairs), tops


def test_differently_worded_questions_retrieve_substantially_the_same_evidence(library):
    agreement, tops = _agreement(use_plan=True)
    assert agreement >= 0.6, f"average overlap {agreement:.2f}: {tops}"
    for question, top in zip(PARAPHRASES, tops):
        assert top & {"crm_what", "crm_use", "crm_copy"}, f"{question!r} did not reach the CRM evidence: {top}"


def test_the_planned_search_is_more_consistent_than_searching_each_wording_alone(library):
    planned, _ = _agreement(use_plan=True)
    alone, _ = _agreement(use_plan=False)
    assert planned > alone + 0.3, f"planned {planned:.2f} vs alone {alone:.2f}"


@pytest.mark.parametrize("question", VAGUE)
def test_a_vague_wording_finds_nothing_alone_and_the_right_evidence_when_planned(library, question):
    crm = {"crm_what", "crm_use", "crm_copy"}
    assert not (set(_top(question, use_plan=False)) & crm)
    assert set(_top(question, use_plan=True)) & crm


def test_the_question_still_ranks_first_when_it_is_clear(library):
    plan = qp.build_query_plan("renewal of agreements", "renewal of agreements", SimpleNamespace(
        need="contract renewals", capabilities=[], search_queries=["a CRM for deals"], industry_only="", write_request=[],
        needs_extra_searches=False), confidence=0.97)
    assert plan.texts() == ["renewal of agreements"]                 # nothing was added to a question that needs nothing
    assert _ids(_retrieve(plan.texts(), weights=plan.weights(), near_dedupe=True, top_n=1)) == ["proc"]


# ── the question without who is asking (a client's sector is background, not a limit) ──────────────────────────

def test_core_question_is_read_and_searched_beside_the_original():
    from src.conversation import need_reader as nr
    from src.retrieval import query_plan as qp
    need = nr.from_dict({"need": "How contract renewals are handled for banking clients", "capabilities": ["contract renewals"],
                          "search_queries": [], "core_question": "How do we handle contract renewals?"},
                         "a client from the banking sector emailed asking how we handle contract renewals", "", [])
    assert need.core_question == "How do we handle contract renewals?"
    plan = qp.build_query_plan("a client from the banking sector emailed asking how we handle contract renewals", "", need=need)
    roles = {q.role: q.weight for q in plan.queries}
    assert "core" in roles and roles["core"] == roles["original"]


def test_a_core_question_that_leaves_the_subject_is_dropped():
    from src.conversation import need_reader as nr
    from src.retrieval import query_plan as qp
    need = nr.from_dict({"need": "contract renewals", "capabilities": ["contract renewals"], "search_queries": [],
                          "core_question": "weather forecast tomorrow"}, "how do we handle contract renewals", "", [])
    assert "core" not in {q.role for q in qp.build_query_plan("how do we handle contract renewals", "", need=need).queries}

