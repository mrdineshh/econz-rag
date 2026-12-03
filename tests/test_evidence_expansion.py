"""
Scope classification and capability discovery as a STAGED evidence expansion (src/generation/scope_gate.py, capability_ideas.py).

What this pins:
  * NONE and ADJACENT are a first reading of one retrieval, not a final ruling: related and distributed evidence is searched for, in bounded
    rounds, before a request is answered as a synthesis or declined as insufficient;
  * a capability counts when the document STATES it and it does a real part of what the need asks, judged by meaning: no exact three-word phrase
    copied from the need and no "same output" verdict is required, so a valid relationship in other words, or in another industry, is accepted;
  * the answer says what kind of support it rests on: direct, synthesis (supported capabilities combined, never claimed as done) or insufficient;
  * nothing is invented (a capability the document does not state, a name or figure it lacks, a link to a need nobody stated is dropped) and
    nothing is widened (the caller's filters, the library's own retrieval and the user's attachments are as they were).
The embedding model and the language models are faked (a synonym-dictionary "embedding", scripted judge and reviewer), so these test the LOGIC.
"""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.config import cfg
from src.conversation import query_understanding_agent as qua
from src.conversation.conversation_store import InMemoryConversationStore
from src.generation import capability_ideas as ci
from src.generation import scope_gate
from src.generation.capability_ideas import CapabilityMatch, IDEAS_INTENT, find_capability_evidence
from src.generation.scope_gate import ScopeVerdict
from src.retrieval.retrieval_pipeline import EvidenceItem
from tests.test_capability_ideas import _ideas_answer, _library_answer, _package
from tests.test_claim_verification import fake_embed

CP = "src.conversation.conversational_pipeline"

NEED = "Warn operators before equipment failure and keep customers informed by message"
DOCS = {
    "MNT-001": "Predictive maintenance sends an alert when equipment shows signs of failure. Teams monitor every machine on dashboards.",
    "EML-001": "Gmail workflow automation sorts incoming messages and routes each message to the right team.",
    "CRM-001": "Musubi tracks every deal from lead to won or lost. Every deal has an owner who is named.",
    "RET-004": "Retail demand forecasting uses sales history to plan stock. Planners review the forecast weekly.",
}


def item(doc_id, chunk=None, doc_type="use-cases", text=None):
    return EvidenceItem(
        chunk_id=chunk or f"{doc_id}-1", document_id=doc_id, content=text or DOCS.get(doc_id, "A document."), industry="Cross Industry", doc_type=doc_type,
        chunk_type="use_case", document_title=f"Title {doc_id}", section="Overview", section_heading_original="Overview", source_uri="",
        source_relative_path="", content_hash="", chunk_content_hash="", qdrant_score=0.6, rerank_score=None, retrieval_score=0.6, retrieval_rank=1,
    )


class Script:
    """The planner, judge and sceptical reviewer, told apart by their instructions. `judges` is the judge's answer per call (the last repeats)."""

    def __init__(self, plan=None, judges=(), confirm=None):
        self.plan, self.judges, self.confirm = plan, list(judges), confirm
        self.judge_inputs, self.confirm_inputs, self.plan_calls = [], [], 0

    def install(self, monkeypatch):
        outer = self

        class Models:
            def generate_content(self, **kw):
                system = kw["config"]["system_instruction"]
                if "GENERAL capabilities" in system:
                    outer.plan_calls += 1
                    return SimpleNamespace(text=json.dumps(outer.plan))
                if "sceptical reviewer" in system:
                    outer.confirm_inputs.append(kw["contents"])
                    answer = outer.confirm(kw["contents"]) if callable(outer.confirm) else outer.confirm
                    return SimpleNamespace(text=json.dumps(answer))
                outer.judge_inputs.append(kw["contents"])
                return SimpleNamespace(text=json.dumps(outer.judges[min(len(outer.judge_inputs) - 1, len(outer.judges) - 1)]))

        import src.utils.gemini_client as gc
        monkeypatch.setattr(gc, "get_gemini_client", lambda: SimpleNamespace(models=Models()))
        return self


def confirmed(*entries):
    """The reviewer's answer: entries are (doc_id, capability, serves[, relation])."""
    return {"checked": [{"doc_id": e[0], "capability": e[1], "serves": e[2], "relation": e[3] if len(e) > 3 else "component"} for e in entries],
            "reasoning": "reviewed"}


ALERTS = ("MNT-001", "Sends an alert when equipment shows signs of failure", "Early alerts about equipment failure")
EMAIL = ("EML-001", "Sorts incoming messages and routes each message to the right team", "Route messages to customers")


def library(queries_seen=None):
    """A library search that finds the maintenance document for failure / alert / equipment queries and the email one for email queries."""
    def search(query):
        if queries_seen is not None:
            queries_seen.append(query)
        q = query.lower()
        if "message" in q:
            return _package([item("EML-001")])
        if any(w in q for w in ("alert", "failure", "equipment", "maintenance")):
            return _package([item("MNT-001")])
        return _package([])
    return search


TWO_PART_PLAN = (NEED, ["failure alerts for equipment"], True)

JUDGE_PART_ONE = {"verdict": "IDEAS", "relevant_doc_ids": ["MNT-001"], "transfers": {"MNT-001": "warn operators of failing equipment"},
                  "parts": {"MNT-001": "Early alerts about equipment failure"}, "not_covered": ["keep customers informed by message"],
                  "follow_up_queries": ["message routing to customers"], "reasoning": "covers the warning part"}
JUDGE_BOTH = {"verdict": "IDEAS", "relevant_doc_ids": ["MNT-001", "EML-001"],
              "transfers": {"MNT-001": "warn operators of failing equipment", "EML-001": "route messages to customers"},
              "parts": {"MNT-001": "Early alerts about equipment failure", "EML-001": "Route messages to customers"},
              "not_covered": [], "follow_up_queries": [], "reasoning": "two documents, two parts"}


# ── the staged search: related, then distributed ─────────────────────────────────────────────────────────────────────────────────────

def test_evidence_spread_over_two_documents_is_found_in_a_second_round_and_both_are_used(monkeypatch):
    script = Script(judges=[JUDGE_PART_ONE, JUDGE_BOTH], confirm=confirmed(ALERTS, EMAIL)).install(monkeypatch)
    seen = []
    pkg, match = find_capability_evidence(NEED, library(seen), plan=TWO_PART_PLAN, embedder=fake_embed)
    assert match.found and match.support == "synthesis"
    assert sorted(match.relevant_doc_ids) == ["EML-001", "MNT-001"] and sorted(i.document_id for i in pkg.items) == ["EML-001", "MNT-001"]
    assert seen == ["failure alerts for equipment", "message routing to customers"]       # the second search is what the judge said was missing
    assert [s["stage"] for s in match.stages] == ["plan", "related", "distributed", "verify", "outcome"]
    assert match.stages[2]["looking_for"] == ["keep customers informed by message"]
    assert match.not_covered == [] and len(script.judge_inputs) == 2
    # each document is tied to the part of the need it serves
    assert match.contributions["EML-001"]["serves"] == "Route messages to customers" and match.contributions["MNT-001"]["relation"] == "component"


def test_the_need_is_not_read_again_when_the_caller_has_already_read_it(monkeypatch):
    script = Script(judges=[JUDGE_BOTH], confirm=confirmed(ALERTS, EMAIL)).install(monkeypatch)
    find_capability_evidence(NEED, library(), plan=(NEED, ["failure alerts for equipment", "message to customers"], True), embedder=fake_embed)
    assert script.plan_calls == 0


def test_a_part_nothing_covers_is_said_not_filled(monkeypatch):
    # the second round finds nothing for the email part: what is supported is offered, and the gap is stated
    Script(judges=[JUDGE_PART_ONE], confirm=confirmed(ALERTS)).install(monkeypatch)
    pkg, match = find_capability_evidence(NEED, lambda q: _package([item("MNT-001")]) if "failure" in q else _package([]), plan=TWO_PART_PLAN, embedder=fake_embed)
    assert match.found and [i.document_id for i in pkg.items] == ["MNT-001"]
    assert match.not_covered == ["keep customers informed by message"]
    query = ci.ideas_query(NEED, pkg, match)
    assert "No capability found covers: keep customers informed by message" in query and "never cover it with an idea" in query


def test_the_second_round_stops_when_it_finds_nothing_new_and_does_not_loop(monkeypatch):
    script = Script(judges=[JUDGE_PART_ONE], confirm=confirmed(ALERTS)).install(monkeypatch)
    seen = []
    find_capability_evidence(NEED, lambda q: (seen.append(q), _package([item("MNT-001")]))[1], plan=TWO_PART_PLAN, embedder=fake_embed)
    assert seen == ["failure alerts for equipment", "message routing to customers"] and len(script.judge_inputs) == 1    # nothing new: no re-judging, no third round


def test_rounds_and_searches_are_bounded_by_settings(monkeypatch):
    script = Script(judges=[JUDGE_PART_ONE, JUDGE_BOTH], confirm=confirmed(ALERTS, EMAIL)).install(monkeypatch)
    monkeypatch.setenv("EXPANSION_MAX_ROUNDS", "1")                                      # related capabilities only
    seen = []
    pkg, match = find_capability_evidence(NEED, library(seen), plan=TWO_PART_PLAN, embedder=fake_embed)
    assert seen == ["failure alerts for equipment"] and [s["stage"] for s in match.stages].count("distributed") == 0
    monkeypatch.setenv("EXPANSION_MAX_ROUNDS", "5")
    monkeypatch.setenv("EXPANSION_MAX_SEARCHES", "1")                                    # one search in all
    seen.clear()
    find_capability_evidence(NEED, library(seen), plan=TWO_PART_PLAN, embedder=fake_embed)
    assert len(seen) == 1


def test_a_judge_that_names_no_missing_search_ends_after_the_first_round(monkeypatch):
    # (the older judge answer has no follow-up searches: behaviour is unchanged, one round)
    script = Script(judges=[{"verdict": "IDEAS", "relevant_doc_ids": ["MNT-001"], "transfers": {"MNT-001": "warn"}, "parts": {"MNT-001": "alerts about equipment failure"}}],
                    confirm=confirmed(ALERTS)).install(monkeypatch)
    seen = []
    find_capability_evidence(NEED, library(seen), plan=TWO_PART_PLAN, embedder=fake_embed)
    assert seen == ["failure alerts for equipment"] and len(script.judge_inputs) == 1


def test_evidence_already_in_hand_is_judged_together_with_what_is_found(monkeypatch):
    # the gate found MNT-001 related; the expansion adds the email document; both are judged as one pool
    script = Script(judges=[JUDGE_BOTH], confirm=confirmed(ALERTS, EMAIL)).install(monkeypatch)
    seed = _package([item("MNT-001")])
    pkg, match = find_capability_evidence(NEED, lambda q: _package([item("EML-001")]), seed_package=seed,
                                          plan=(NEED, ["message routing to customers"], True), embedder=fake_embed)
    assert sorted(i.document_id for i in pkg.items) == ["EML-001", "MNT-001"] and match.stages[1]["seeds"] == 1
    assert "MNT-001" in script.judge_inputs[0] and "EML-001" in script.judge_inputs[0]


# ── insufficient evidence ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_when_nothing_in_the_library_supports_it_the_evidence_is_insufficient(monkeypatch):
    Script(judges=[{"verdict": "NONE", "relevant_doc_ids": [], "reasoning": "nothing fits"}]).install(monkeypatch)
    pkg, match = find_capability_evidence(NEED, library(), plan=TWO_PART_PLAN, embedder=fake_embed)
    assert pkg is None and not match.found and match.support == "insufficient"
    assert match.stages[-1] == {"stage": "outcome", "support": "insufficient", "documents": []}


def test_a_request_with_no_stated_goal_is_unclear_not_insufficient_and_nothing_is_searched(monkeypatch):
    Script(plan={"need": "", "need_stated": False, "capability_queries": ["document search"]}).install(monkeypatch)
    seen = []
    pkg, match = find_capability_evidence("a use case for Digital Campus", library(seen), embedder=fake_embed)
    assert pkg is None and match.support == "unclear" and seen == []


# ── relationships are judged by meaning, not by copied words or an identical output ──────────────────────────────────────────────────

def one_doc(monkeypatch, entry, judge_parts="Early alerts about equipment failure"):
    Script(judges=[{"verdict": "IDEAS", "relevant_doc_ids": ["MNT-001"], "transfers": {"MNT-001": "warn operators"}, "parts": {"MNT-001": judge_parts}}],
           confirm={"checked": [entry]}).install(monkeypatch)
    return find_capability_evidence(NEED, library(), plan=(NEED, ["failure alerts for equipment"], True), embedder=fake_embed)


def test_a_valid_relationship_in_other_words_is_accepted_without_three_copied_words(monkeypatch):
    # "Early alerts about equipment failure" shares no run of three words with the need, and means a real part of it
    pkg, match = one_doc(monkeypatch, {"doc_id": "MNT-001", "capability": ALERTS[1], "serves": "Early alerts about equipment failure", "relation": "component"})
    assert match.found
    assert not any(w in NEED.lower() for w in ("early alerts about",))                          # (the words really are different)


def test_a_part_that_is_not_about_the_need_is_rejected_whatever_the_reviewer_says(monkeypatch):
    pkg, match = one_doc(monkeypatch, {"doc_id": "MNT-001", "capability": ALERTS[1], "serves": "Track deals and report on the pipeline", "relation": "direct"})
    assert pkg is None and not match.found                                                       # (that part is about deals, not about this need)


def test_a_reviewer_that_names_no_part_the_capability_serves_is_not_believed(monkeypatch):
    pkg, _ = one_doc(monkeypatch, {"doc_id": "MNT-001", "capability": ALERTS[1], "serves": "", "relation": "direct"})
    assert pkg is None


def test_no_same_output_verdict_is_needed_and_a_false_one_does_not_veto_a_real_part(monkeypatch):
    entry = {"doc_id": "MNT-001", "capability": ALERTS[1], "serves": "Early alerts about equipment failure", "relation": "component", "same_output": False}
    pkg, match = one_doc(monkeypatch, entry)
    assert match.found                                                                           # a component that does a real part is not rejected for producing something different
    assert "same_output" not in ci._CONFIRM_PROMPT and "need_words" not in ci._CONFIRM_PROMPT


@pytest.mark.parametrize("relation", ["side_need", "unrelated"])
def test_the_reviewer_can_still_reject_a_side_need_or_an_unrelated_capability(monkeypatch, relation):
    pkg, _ = one_doc(monkeypatch, {"doc_id": "MNT-001", "capability": ALERTS[1], "serves": "Early alerts about equipment failure", "relation": relation})
    assert pkg is None


@pytest.mark.parametrize("relation", ["direct", "component", "enabler"])
def test_a_direct_component_or_enabling_capability_is_accepted(monkeypatch, relation):
    pkg, _ = one_doc(monkeypatch, {"doc_id": "MNT-001", "capability": ALERTS[1], "serves": "Early alerts about equipment failure", "relation": relation})
    assert pkg is not None


def test_the_older_reviewer_answer_with_need_words_still_works(monkeypatch):
    pkg, _ = one_doc(monkeypatch, {"doc_id": "MNT-001", "need_words": "warn operators before equipment failure"})
    assert pkg is not None


# ── nothing is invented ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_capability_the_document_does_not_state_is_dropped(monkeypatch):
    off_topic = {"doc_id": "MNT-001", "capability": "Quantum blockchain drones deliver pizza", "serves": "Early alerts about equipment failure", "relation": "direct"}
    assert one_doc(monkeypatch, off_topic)[0] is None


def test_a_name_or_figure_the_document_lacks_is_dropped(monkeypatch):
    invented_name = {"doc_id": "MNT-001", "capability": "Warns of failure with Salesforce Einstein alerts", "serves": "Early alerts about equipment failure", "relation": "direct"}
    assert one_doc(monkeypatch, invented_name)[0] is None
    invented_figure = {"doc_id": "MNT-001", "capability": "Sends an alert 48 hours before equipment failure", "serves": "Early alerts about equipment failure", "relation": "direct"}
    assert one_doc(monkeypatch, invented_figure)[0] is None
    assert one_doc(monkeypatch, {"doc_id": "MNT-001", "capability": ALERTS[1], "serves": "Early alerts about equipment failure", "relation": "direct"})[0] is not None


def test_an_id_the_library_never_returned_is_dropped(monkeypatch):
    Script(judges=[{"verdict": "IDEAS", "relevant_doc_ids": ["MNT-001", "GHOST-9"], "transfers": {"MNT-001": "warn", "GHOST-9": "invented"},
                    "parts": {"MNT-001": "alerts about equipment failure", "GHOST-9": "x"}}],
           confirm=confirmed(ALERTS, ("GHOST-9", "invented", "invented capability"))).install(monkeypatch)
    pkg, match = find_capability_evidence(NEED, library(), plan=TWO_PART_PLAN, embedder=fake_embed)
    assert match.relevant_doc_ids == ["MNT-001"]


def test_a_failing_reviewer_means_no_synthesis_never_an_unchecked_one(monkeypatch):
    def broken(_):
        raise RuntimeError("model down")
    Script(judges=[JUDGE_BOTH], confirm=broken).install(monkeypatch)
    pkg, match = find_capability_evidence(NEED, library(), plan=TWO_PART_PLAN, embedder=fake_embed)
    assert pkg is None and match.support == "insufficient"


def test_combined_capabilities_are_not_said_to_work_together_unless_a_document_says_so(monkeypatch):
    Script(judges=[JUDGE_BOTH], confirm=confirmed(ALERTS, EMAIL)).install(monkeypatch)
    pkg, match = find_capability_evidence(NEED, library(), plan=(NEED, ["failure alerts for equipment", "message routing to customers"], True), embedder=fake_embed)
    query = ci.ideas_query(NEED, pkg, match)
    assert "COMBINATION" in query and "only if a document says so" in query
    from src.generation.prompt_builder_v2 import _LENGTH_RULES_IDEAS
    assert "different documents" in _LENGTH_RULES_IDEAS and "not_covered" in _LENGTH_RULES_IDEAS
    assert ci._JUDGE_PROMPT.count("Do not claim two documents work together unless a document says so") == 1


# ── permissions and sources are as they were ────────────────────────────────────────────────────────────────────────────────────────

def test_attachments_never_join_the_library_evidence_of_an_expansion(monkeypatch):
    Script(judges=[JUDGE_BOTH], confirm=confirmed(ALERTS, EMAIL)).install(monkeypatch)
    attachment = item("ATT-1", chunk="ATT-1-1", doc_type="user-attachment", text="The customer's own plan names equipment alerts and messages.")
    pkg, match = find_capability_evidence(NEED, lambda q: _package([attachment, item("EML-001")]), seed_package=_package([attachment, item("MNT-001")]),
                                          plan=TWO_PART_PLAN, embedder=fake_embed)
    assert all(i.doc_type != "user-attachment" for i in pkg.items)
    assert "ATT-1" not in json.dumps(match.stages) and "ATT-1" not in match.relevant_doc_ids


def test_every_search_goes_through_the_callers_own_search_and_nothing_around_it(monkeypatch):
    Script(judges=[JUDGE_PART_ONE, JUDGE_BOTH], confirm=confirmed(ALERTS, EMAIL)).install(monkeypatch)
    only_these = {"MNT-001", "EML-001"}
    calls = []

    def restricted(query):                                   # (a search that can only ever return what the caller may see)
        calls.append(query)
        return library()(query)
    pkg, _ = find_capability_evidence(NEED, restricted, plan=TWO_PART_PLAN, embedder=fake_embed)
    assert {i.document_id for i in pkg.items} <= only_these and len(calls) == 2


def test_the_scope_gate_reads_more_documents_and_more_of_each_but_within_settings(monkeypatch):
    items = [item(f"D{n}", chunk=f"D{n}-{c}", text=f"Document {n} passage {c}. " * 3) for n in range(20) for c in (1, 2, 3)]
    payload = scope_gate._docs_payload(items)
    assert len(payload) == cfg.SCOPE_GATE_MAX_DOCS == 12 and all(len(d["snippets"]) == cfg.SCOPE_GATE_CHUNKS_PER_DOC == 2 for d in payload)
    assert payload[0]["snippet"] == payload[0]["snippets"][0]                                  # (the older single-snippet shape is still there)
    monkeypatch.setenv("SCOPE_GATE_MAX_DOCS", "3")
    monkeypatch.setenv("SCOPE_GATE_CHUNKS_PER_DOC", "1")
    payload = scope_gate._docs_payload(items)
    assert len(payload) == 3 and all(len(d["snippets"]) == 1 for d in payload)


def test_none_and_adjacent_are_a_first_reading_that_leads_to_expansion():
    assert ScopeVerdict("COVERED").support == "direct" and not ScopeVerdict("COVERED").expandable
    assert ScopeVerdict("ADJACENT").support == "related" and ScopeVerdict("ADJACENT").expandable
    assert ScopeVerdict("NONE").support == "none" and ScopeVerdict("NONE").expandable and ScopeVerdict("NONE").out_of_scope
    assert not ScopeVerdict("SKIPPED").expandable
    assert "several docs" in scope_gate._SYSTEM_PROMPT and "NONE is not the end" in scope_gate._SYSTEM_PROMPT   # distributed evidence is named as related


# ── through the conversation: direct, synthesis, insufficient ───────────────────────────────────────────────────────────────────────

def conversation(monkeypatch, scope, script, message="Create a use case to warn operators before equipment failure and keep customers informed by message", filters=None,
                 deliverable=False, agent_ok=False, ideas=True, adjacent_docs=("CLD-002",), plan_search=None):
    """One real turn: the retrieval, the gate and the writer are faked; the staged expansion, the capability judge and the reviewer run for real."""
    monkeypatch.setenv("CAPABILITY_IDEAS", "true" if ideas else "false")
    script.install(monkeypatch)
    monkeypatch.setattr("src.generation.claim_verifier.default_embedder", fake_embed)
    monkeypatch.setenv("CLAIM_VERIFY_SEMANTIC", "true")
    first = _package([item("CLD-002", text="Cloud migration moves workloads to Google Cloud.")])
    searches, captured, made = [], {}, {}

    def understand(q, history=None, prior=""):
        return qua.QueryUnderstandingResult(
            category=qua.QueryCategory.DELIVERABLE if deliverable else qua.QueryCategory.RAG_QUERY, standalone_query=q,
            deliverable_type="PRESENTATION" if deliverable else "", deliverable_types=["PRESENTATION"] if deliverable else [],
            chat_response="", active_industries=[], resolved_reference="", confidence=0.5, source="test", rationale="")

    def retrieve(**kw):
        if kw.get("top_k") == 30 and kw.get("plan") is None:                     # an expansion search (the first retrieval is the other call)
            searches.append({"query": kw["query"], "filters": kw.get("filters")})
            return (plan_search or library())(kw["query"])
        return first

    def generate(query, evidence_package, **kw):
        captured.update(kw, query=query, evidence=[i.document_id for i in evidence_package.items])
        if scope.verdict == "COVERED":                       # a library answer: its claims are stated by the documents
            return _library_answer([i.chunk_id for i in evidence_package.items][:1])
        return _ideas_answer([i.chunk_id for i in evidence_package.items][:1])

    def agent(**kw):
        made["called"] = True
        from src.generation.content_agent.models import DeliverableContent
        return DeliverableContent(type=kw["deliverable_type"], format="json", validation_status="PASS",
                                  content={"slides": [{"slide_type": "title_slide", "title": "T", "subtitle": "S"}]})

    with (
        patch(f"{CP}.understand_query", understand),
        patch(f"{CP}.retrieve_evidence", side_effect=retrieve),
        patch(f"{CP}.retrieve_evidence_multi_query", return_value=first),
        patch(f"{CP}.generate_grounded_response", side_effect=generate),
        patch(f"{CP}.check_scope", return_value=scope),
        patch("src.generation.content_agent.agent.run_content_agent", side_effect=agent),
        patch("src.generation.content_agent.template_resolver.TemplateResolver.resolve", return_value=None),
    ):
        from src.conversation.conversational_pipeline import process_conversation_turn
        resp = process_conversation_turn(message, "conv-expand", store=InMemoryConversationStore(), filters=filters)
    return resp, captured, searches, made


PLAN = {"need": NEED, "need_stated": True, "capability_queries": ["failure alerts for equipment", "message routing to customers"]}


def test_a_directly_covered_question_is_not_expanded_and_is_labelled_direct(monkeypatch):
    resp, captured, searches, _ = conversation(monkeypatch, ScopeVerdict("COVERED", relevant_doc_ids=["CLD-002"]), Script(PLAN, [JUDGE_BOTH], confirmed(ALERTS, EMAIL)))
    assert searches == [] and "answer_mode" not in captured
    assert resp.grounded_response.evidence_basis == "direct" and resp.grounded_response.expansion == []


def test_none_is_expanded_and_a_supported_synthesis_is_labelled_as_one(monkeypatch):
    resp, captured, searches, _ = conversation(monkeypatch, ScopeVerdict("NONE", reasoning="not in the first retrieval"),
                                               Script(PLAN, [JUDGE_BOTH], confirmed(ALERTS, EMAIL)))
    g = resp.grounded_response
    assert not g.out_of_scope and g.intent == IDEAS_INTENT and g.evidence_basis == "synthesis"
    assert sorted(captured["evidence"]) == ["EML-001", "MNT-001"] and captured["answer_mode"] == "ideas"      # the documents that together support it, no others
    assert [s["stage"] for s in g.expansion][-1] == "outcome" and g.expansion[-1]["support"] == "synthesis"
    assert "COMBINATION" in captured["query"]                                                                 # the writer is told how far a combination may be claimed


def test_nothing_supported_even_after_expanding_is_insufficient_and_declined(monkeypatch):
    resp, captured, searches, _ = conversation(monkeypatch, ScopeVerdict("NONE"), Script(PLAN, [{"verdict": "NONE", "relevant_doc_ids": []}]))
    g = resp.grounded_response
    assert g.out_of_scope and g.evidence_basis == "insufficient" and captured == {}                           # nothing was written
    assert searches and g.expansion and g.expansion[-1]["support"] == "insufficient"
    assert "administrator" in g.sections[0].claims[0].text                                                   # the existing honest message and the gap record


def test_adjacent_documents_are_expanded_around_and_the_new_evidence_is_used(monkeypatch):
    judge = {**JUDGE_BOTH, "relevant_doc_ids": ["MNT-001", "EML-001"]}
    resp, captured, searches, _ = conversation(monkeypatch, ScopeVerdict("ADJACENT", relevant_doc_ids=["CLD-002"], reasoning="related"),
                                               Script(PLAN, [judge], confirmed(ALERTS, EMAIL)))
    g = resp.grounded_response
    assert g.evidence_basis == "synthesis" and sorted(captured["evidence"]) == ["EML-001", "MNT-001"] and searches


def test_adjacent_documents_stand_when_the_expansion_confirms_nothing_more(monkeypatch):
    # never worse than before: the related documents the gate named are still offered as ideas
    resp, captured, searches, _ = conversation(monkeypatch, ScopeVerdict("ADJACENT", relevant_doc_ids=["CLD-002"], reasoning="related"),
                                               Script(PLAN, [{"verdict": "NONE", "relevant_doc_ids": []}]))
    assert resp.grounded_response.evidence_basis == "synthesis" and captured["evidence"] == ["CLD-002"] and searches


def test_expansion_can_be_switched_off_for_adjacent_documents(monkeypatch):
    monkeypatch.setenv("EXPANSION_FOR_ADJACENT", "false")
    resp, captured, searches, _ = conversation(monkeypatch, ScopeVerdict("ADJACENT", relevant_doc_ids=["CLD-002"]), Script(PLAN, [JUDGE_BOTH], confirmed(ALERTS, EMAIL)))
    assert searches == [] and captured["evidence"] == ["CLD-002"]


def test_the_callers_filters_apply_to_every_expansion_search(monkeypatch):
    # an expansion widens the phrasing and depth of the search, never its scope
    filters = {"industry": "Manufacturing"}
    resp, _, searches, _ = conversation(monkeypatch, ScopeVerdict("NONE"), Script(PLAN, [JUDGE_PART_ONE, JUDGE_BOTH], confirmed(ALERTS, EMAIL)), filters=filters)
    assert len(searches) >= 2 and all(s["filters"] == filters for s in searches)


def test_without_caller_filters_expansion_searches_carry_none(monkeypatch):
    _, _, searches, _ = conversation(monkeypatch, ScopeVerdict("NONE"), Script(PLAN, [JUDGE_BOTH], confirmed(ALERTS, EMAIL)))
    assert searches and all(s["filters"] is None for s in searches)


def test_the_capability_search_switch_still_turns_the_whole_expansion_off(monkeypatch):
    resp, captured, searches, _ = conversation(monkeypatch, ScopeVerdict("NONE"), Script(PLAN, [JUDGE_BOTH], confirmed(ALERTS, EMAIL)), ideas=False)
    assert resp.grounded_response.out_of_scope and searches == [] and resp.grounded_response.evidence_basis == "insufficient"


# ── a deck, email or document on related capabilities is a PROPOSAL, or nothing ─────────────────────────────────────────────────────

def test_a_deck_on_supported_related_capabilities_is_built_as_a_proposal(monkeypatch):
    resp, _, searches, made = conversation(monkeypatch, ScopeVerdict("NONE"), Script(PLAN, [JUDGE_BOTH], confirmed(ALERTS, EMAIL)), deliverable=True)
    assert made.get("called") and resp.deliverables and resp.proposal_basis is True                             # built, and marked as a proposal
    assert searches and resp.grounded_response.evidence_basis == "synthesis"


def test_a_deck_with_insufficient_evidence_is_still_refused(monkeypatch):
    resp, _, searches, made = conversation(monkeypatch, ScopeVerdict("NONE"), Script(PLAN, [{"verdict": "NONE", "relevant_doc_ids": []}]), deliverable=True)
    assert not made.get("called") and not resp.deliverables and resp.grounded_response.out_of_scope
    assert searches and resp.grounded_response.evidence_basis == "insufficient"
    assert cfg.DELIVERABLE_OUT_OF_SCOPE_MESSAGE in resp.grounded_response.sections[0].claims[0].text


def test_a_deck_is_refused_as_before_when_that_expansion_is_switched_off(monkeypatch):
    monkeypatch.setenv("EXPANSION_FOR_DELIVERABLES", "false")
    resp, _, searches, made = conversation(monkeypatch, ScopeVerdict("NONE"), Script(PLAN, [JUDGE_BOTH], confirmed(ALERTS, EMAIL)), deliverable=True)
    assert not made.get("called") and resp.grounded_response.out_of_scope and searches == []


def test_a_deck_on_a_stretch_nobody_confirmed_is_not_built(monkeypatch):
    # seen live: a deck for space tourism was built from "Workforce Intelligence" (a side need nobody stated): the reviewer says so, so no deck
    side = {"checked": [{"doc_id": "MNT-001", "capability": ALERTS[1], "serves": "Early alerts about equipment failure", "relation": "side_need"}]}
    resp, _, _, made = conversation(monkeypatch, ScopeVerdict("ADJACENT", relevant_doc_ids=["CLD-002"]),
                                    Script(PLAN, [{**JUDGE_BOTH, "relevant_doc_ids": ["MNT-001"]}], side), deliverable=True)
    assert not made.get("called") and not resp.deliverables and resp.grounded_response.out_of_scope


# ── settings ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_expansion_limits_are_settings(monkeypatch):
    assert (cfg.EXPANSION_MAX_ROUNDS, cfg.EXPANSION_MAX_SEARCHES, cfg.EXPANSION_PER_QUERY, cfg.EXPANSION_DEEP_PER_QUERY) == (2, 12, 4, 8)
    assert cfg.EXPANSION_FOR_ADJACENT is True and cfg.EXPANSION_FOR_DELIVERABLES is True
    for name, value in (("EXPANSION_MAX_ROUNDS", "3"), ("EXPANSION_MAX_SEARCHES", "5"), ("CAPABILITY_LINK_MIN_SIMILARITY", "0.7")):
        monkeypatch.setenv(name, value)
    assert cfg.EXPANSION_MAX_ROUNDS == 3 and cfg.EXPANSION_MAX_SEARCHES == 5 and cfg.CAPABILITY_LINK_MIN_SIMILARITY == 0.7
    monkeypatch.setenv("EXPANSION_MAX_ROUNDS", "oops")
    assert cfg.EXPANSION_MAX_ROUNDS == 2


def test_without_a_way_to_measure_meaning_a_link_is_judged_by_wording_and_only_ever_rejected(monkeypatch):
    # no embedding available: the part must share enough words with the need (a faithful rewording is lost, a wrong link is never accepted)
    monkeypatch.setenv("CLAIM_VERIFY_SEMANTIC", "false")
    assert ci._link_is_on_need("warn operators before equipment failure", NEED)[0] is True
    assert ci._link_is_on_need("track deals in a pipeline", NEED)[0] is False
