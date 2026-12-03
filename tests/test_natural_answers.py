"""
Natural, intent-driven answers (ANSWER_STYLE=natural, the default).

What this pins:
  * the writer is told to answer what was asked, as fully as the question deserves, in the form that fits (a fact, an explanation, a comparison, a
    summary, a list, a recommendation, a technical walk-through), in the library's own terminology, with no fixed Challenge / Solution / Outcome
    layout, no sales voice, no cap on sentences or sections, and no instruction to leave technical terms out;
  * nothing after the writer undoes that: no relabelling into Challenge / Solution / Outcome, no rewrite of technical lines into customer benefits,
    no cap on sentences or sections; repetition is the one thing removed, and only repetition (a statement that adds a figure, a name, or support
    from another document stays);
  * the answer is shown as the writer shaped it (a prose paragraph or a list), under a heading only when it says something; citations stay on every
    statement, can be shown as numbered markers, and are in the response's provenance;
  * the earlier style is still there under ANSWER_STYLE=legacy, and a deliverable the person asks for (a deck, an email, a one-pager) has its own
    schema either way.
No network: the writer is faked.
"""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.config import cfg
from src.conversation.followup import refinement_constraint
from src.generation import answer_plan as ap
from src.generation import grounded_generation_pipeline as gp
from src.generation import prompt_builder_v2 as pb
from src.generation.intent_classifier import IntentClassification, IntentType
from src.generation.prompt_builder_v2 import build_prompt
from src.generation.render_markdown import citation_index, render_sections_markdown
from src.generation.response_models import CitedClaim, EvidenceLevel, GeminiResponseDraft, GroundedResponse, GroundedSection
from src.generation.tighten import dedupe_sections
from src.quality import answer_checks
from tests.test_answer_generation import _Model, _need, _understanding, counted  # noqa: F401  (counted is a fixture)
from tests.test_answer_consistency import _evidence, _package as _consistency_package
from tests.test_capability_ideas import server_module  # noqa: F401  (a fixture)
from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage

TECH = ("Pub/Sub and Dataflow ingest the device telemetry into BigQuery, where Vertex AI trains the anomaly detection models, and Looker raises "
        "alerts to the maintenance team. The same pipeline also feeds a GKE service that exposes the scores to the plant systems.")


def item(cid="c1", doc="d1", content=TECH, title="Predictive maintenance", path="manufacturing/use-cases.md", section="Use Case 2", lines=(10, 40), **kw):
    return EvidenceItem(chunk_id=cid, document_id=doc, content=content, industry="Manufacturing", doc_type="use-cases", chunk_type="body",
                        document_title=title, section=section, section_heading_original=section, source_uri=f"gs://lib/{doc}.md",
                        source_relative_path=path, content_hash="h", chunk_content_hash="h", qdrant_score=0.9, rerank_score=None, retrieval_score=0.9,
                        retrieval_rank=1, source_start_line=lines[0], source_end_line=lines[1], **kw)


def package(items=None):
    items = items if items is not None else [item()]
    return EvidencePackage(query="q", filters=None, top_k=5, top_n=5, items=items, candidate_count=len(items), deduplicated_count=len(items),
                           hydrated_count=len(items), mismatched_chunk_ids=[], final_count=len(items), retrieval_latency_ms=1.0, reranking_latency_ms=1.0,
                           total_latency_ms=2.0, source_chunk_ids=[i.chunk_id for i in items])


def system_prompt(intent=IntentType.FACTUAL_LOOKUP, **kw):
    return build_prompt("how does predictive maintenance work", package(), intent, **kw)[0]


# ── the writer's prompt ───────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_default_style_is_natural_and_only_the_word_legacy_selects_the_old_one(monkeypatch):
    assert cfg.ANSWER_STYLE == "natural"
    for value, expected in (("legacy", "legacy"), ("LEGACY", "legacy"), (" legacy ", "legacy"), ("natural", "natural"), ("anything", "natural"), ("", "natural")):
        monkeypatch.setenv("ANSWER_STYLE", value)
        assert cfg.ANSWER_STYLE == expected


def test_the_natural_prompt_asks_for_an_answer_that_fits_the_question_not_a_template():
    system = system_prompt()
    assert "HOW TO ANSWER" in system and "The length follows the question" in system and "Fit the form to what was asked" in system
    for form in ("explain", "compare", "summarise", "list", "recommend", "technical question"):
        assert form in system
    assert "Never pad, and never cut a distinct fact or figure just to be short" in system
    assert 'Do NOT use "Challenge / Solution / Outcome" labels unless the person asked for that structure' in system


@pytest.mark.parametrize("gone", [
    "NON-TECHNICAL SALES PEOPLE", "SELL THE SOLUTION", "sales professional with no technical background", "Never exceed 4 sections",
    "each ONE sentence of at most 25 words", "ONE sentence of at most", "solution consultant", "Avoid words such as \"workflow\"", "never lists cloud services or tools", "PLAIN ENGLISH",
    "Do not name cloud services or tools unless the user asked"])
def test_the_natural_prompt_has_none_of_the_fixed_voice_limits_or_term_bans(gone):
    assert gone not in system_prompt()
    assert gone not in system_prompt(IntentType.USE_CASE_DISCOVERY) and gone not in system_prompt(IntentType.CROSS_DOMAIN_SYNTHESIS)


def test_the_natural_prompt_keeps_technical_terminology_and_citations():
    system = system_prompt()
    assert "keep the exact names of products, services and technical terms the evidence uses" in system and "BigQuery, Vertex AI, Pub/Sub" in system
    assert "Do not swap a precise term for a vaguer everyday word" in system
    assert "add a short plain explanation the first time you use it instead of leaving it out" in system
    assert "cite at least one chunk_id for every FACT and DERIVED claim" in system and "cites ALL the chunks it rests on" in system


def test_the_natural_prompt_allows_synthesis_across_documents_without_inventing():
    system = system_prompt()
    assert "combine them" in system and "which points come from which use case, product or industry" in system
    assert "where documents agree, say so" in system.lower() or "where documents agree" in system
    assert "You MAY combine evidence from several documents, compare it" in system
    for forbidden in ("Customer names, case study references", "Fake ROI figures, SLA guarantees, or certification claims"):
        assert forbidden in system                                          # the grounding rules are not loosened


def test_the_natural_prompt_removes_repetition_without_deleting_evidence():
    system = system_prompt()
    assert "Say each thing once" in system and "keep every distinct fact, figure, name, condition and caveat that helps" in system


def test_a_follow_up_is_optional_in_the_natural_prompt_and_never_repeats_a_question():
    system = system_prompt()
    assert "`follow_up`: optional" in system and "it is REQUIRED" not in system
    assert 'never repeat or rephrase a question you already asked (lines beginning "Assistant asked:"' in system


def test_the_natural_output_schema_lets_a_section_be_prose_and_headingless():
    system = system_prompt()
    assert 'use "" when the answer is one continuous piece' in system and '"paragraph" for prose' in system and '"bullets" for parallel items' in system


def test_a_short_answer_request_does_not_bring_back_section_and_sentence_caps():
    system = build_prompt("q", package(), IntentType.FACTUAL_LOOKUP, concise=True)[0]
    assert "KEEP IT SHORT" not in system and "At most" not in system.split("HOW TO ANSWER")[0]
    legacy = None


def test_the_list_rules_have_no_limit_no_labels_and_a_description_for_each_item():
    system = build_prompt("list the use cases", _consistency_package(_evidence(5)), IntentType.USE_CASE_DISCOVERY)[0]
    assert "ANSWER FORMAT — A LIST" in system and "no limit on how many" in system and "No Challenge / Solution / Outcome labels" in system
    assert "exactly ONE bullet" not in system and "22 words" not in system and "Do not name tools" not in system


def test_the_refine_rules_follow_what_was_asked_and_keep_names_and_figures():
    system = build_prompt("make it shorter", package(), IntentType.FACTUAL_LOOKUP, answer_mode="refine")[0]
    assert "THE USER IS REFINING YOUR PREVIOUS ANSWER" in system and "Names, figures and the cited facts stay exact" in system
    assert "Challenge:" not in system.split("ANSWER FORMAT — THE USER IS REFINING")[1].split("## HOW TO ANSWER")[0]


def test_the_ideas_format_keeps_capability_and_idea_apart_without_the_fixed_voice_or_cap():
    system = build_prompt("ideas", package(), IntentType.CROSS_DOMAIN_SYNTHESIS, knowledge_type="synthesis", answer_mode="ideas")[0]
    for label in ('"Goal: ..."', '"Capability: ..."', '"Idea: ..."', '"Next step: ..."'):
        assert label in system                                                # what the library does (FACT) stays apart from how it could apply (DERIVED)
    assert "confident, constructive voice" not in system and "Avoid hedging" not in system and "each ONE sentence of at most 25 words" not in system
    assert "promise results, figures or timelines" in system and "Never say or imply that Econz has done this" in system


def test_the_intent_notes_ask_for_substance_not_a_template():
    for intent in (IntentType.FACTUAL_LOOKUP, IntentType.CROSS_DOMAIN_SYNTHESIS, IntentType.COMPARISON, IntentType.RECOMMENDATION):
        assert "ANSWER FORMAT (Challenge" not in system_prompt(intent)
    assert "PROVEN" in system_prompt(IntentType.CROSS_DOMAIN_SYNTHESIS) and "INFERRED" in system_prompt(IntentType.CROSS_DOMAIN_SYNTHESIS)
    assert "persuasive, consultative voice is what was asked for" in system_prompt(IntentType.RECOMMENDATION)      # a pitch was asked for, so a pitch voice is right


def test_the_legacy_prompt_is_still_there_to_roll_back_to(monkeypatch):
    monkeypatch.setenv("ANSWER_STYLE", "legacy")
    system = system_prompt()
    assert "NON-TECHNICAL SALES PEOPLE" in system and "Never exceed 4 sections" in system and "HOW TO ANSWER" not in system


# ── the formats of an answer plan ─────────────────────────────────────────────────────────────────────────────────────────────────────

NATURAL_KINDS = ("direct_answer", "options", "solution_detail", "list", "comparison", "explanation", "steps", "recommendation", "summary", "multi_part")


@pytest.mark.parametrize("kind", NATURAL_KINDS)
def test_no_natural_format_caps_bullets_or_sections_or_requires_labels(kind):
    spec = ap.formats()["natural_formats"][kind]
    assert spec["max_claims_per_section"] == 0 and spec["labels"] is False and spec["keep_template"] is False
    text = spec["instruction"].lower()
    for cap in ("at most", "no more than", "maximum", "{max_sections}", "{max_claims}", "challenge, solution or outcome", "exactly one"):
        assert cap not in text, cap


def test_every_natural_format_exists_for_every_legacy_one():
    data = ap.formats()
    assert set(data["natural_formats"]) == set(data["formats"]) == set(NATURAL_KINDS)
    assert data["natural_common_rules"] and "Say each thing once, but keep every distinct fact" in data["natural_common_rules"]


def test_a_single_solution_explained_is_explained_not_filled_into_a_template():
    plan = ap.plan_answer(_understanding("single_solution", "explain"), _need())
    assert plan.key == "solution_detail" and plan.labels is False and plan.keep_template is False and plan.max_claims == 0
    assert "components and services" in plan.instruction and "no required labels" in plan.instruction.lower()


def test_a_list_is_every_item_with_a_description_not_one_line_each():
    plan = ap.plan_answer(_understanding("list", "list"), _need())
    assert plan.key == "list" and plan.keep_template is False
    assert "every relevant one by its own name" in plan.instruction and "a description of what it does" in plan.instruction


def test_a_comparison_covers_the_same_aspects_and_says_when_each_fits():
    plan = ap.plan_answer(_understanding("comparison", "compare"), _need())
    assert "SAME aspects" in plan.instruction and "when each fits best" in plan.instruction


def test_the_legacy_formats_are_untouched_under_the_legacy_style(monkeypatch):
    monkeypatch.setenv("ANSWER_STYLE", "legacy")
    plan = ap.plan_answer(_understanding("single_solution", "explain"), _need())
    assert plan.keep_template is True and plan.labels is True
    assert "at most" in ap.plan_answer(_understanding("yes_no", ""), _need()).instruction.lower()


def test_a_shaped_natural_prompt_carries_the_shape_and_the_rules_but_no_layout():
    plan = ap.plan_answer(_understanding("comparison", "compare"), _need())
    system, user, _ = build_prompt("compare a and b", package(), IntentType.COMPARISON, answer_plan=plan, original_question="compare a and b")
    assert "ANSWER SHAPE FOR THIS QUESTION" in system and "SAME aspects" in system and "RULES FOR EVERY ANSWER" in system
    assert "Challenge / Solution / Outcome labels unless the person asked" in system


# ── what happens to the writer's answer ──────────────────────────────────────────────────────────────────────────────────────────────

def draft(sections, **over):
    base = {"intent": "FACTUAL_LOOKUP", "sections": sections, "follow_up": "", "not_covered": []}
    base.update(over)
    return GeminiResponseDraft(**base)


def claim(text, ids=("c1",), level="FACT"):
    return {"text": text, "level": level, "chunk_ids": list(ids)}


EXPLANATION = [
    {"label": "", "style": "paragraph", "claims": [
        claim("Predictive maintenance on the line starts with Pub/Sub and Dataflow, which move the device telemetry into BigQuery."),
        claim("Vertex AI then trains anomaly detection models on that history, and Looker raises alerts to the maintenance team."),
        claim("A GKE service exposes the scores to the plant systems, fed by the same pipeline.")]}]


def run(monkeypatch, sections, evidence=None, plan=None, query="how does predictive maintenance work", **kw):
    monkeypatch.setattr(gp, "_call_gemini", _Model(draft(sections)))
    monkeypatch.setattr(gp, "classify_intent", lambda **k: IntentClassification(intent=IntentType.FACTUAL_LOOKUP, confidence=0.9, source="rules"))
    return gp.generate_grounded_response(query, evidence or package(), answer_plan=plan, **kw)


def texts(result):
    return [c.text for s in result.sections for c in s.claims]


def test_technical_terms_survive_untouched_and_nothing_is_rewritten_for_a_non_technical_reader(monkeypatch, counted):
    result = run(monkeypatch, EXPLANATION, concise=True)
    assert texts(result) == [c["text"] for c in EXPLANATION[0]["claims"]]                    # word for word what the writer wrote
    joined = " ".join(texts(result))
    for term in ("Pub/Sub", "Dataflow", "BigQuery", "Vertex AI", "Looker", "GKE", "pipeline", "anomaly detection"):
        assert term in joined
    assert counted["plain"] == 0 and counted["label"] == 0                                    # no plain-language rewrite call, no relabelling call


def test_no_challenge_solution_outcome_label_is_added(monkeypatch, counted):
    result = run(monkeypatch, EXPLANATION)
    assert not any(t.startswith(("Challenge:", "Solution:", "Outcome:")) for t in texts(result))
    assert result.sections[0].style == "paragraph" and result.sections[0].label == ""


def test_the_legacy_style_still_relabels_and_rewrites(monkeypatch, counted, legacy_style):
    run(monkeypatch, EXPLANATION, concise=True)
    assert counted["plain"] == 1                                                              # the plain-language pass ran, as before
    assert counted["label"] == 1


def test_there_is_no_cap_on_sentences_or_sections(monkeypatch, counted):
    sections = [{"label": f"Part {n}", "style": "bullets", "claims": [claim(f"Distinct point {n}.{m} about aspect{n}x{m} of the maintenance design.") for m in range(5)]}
                for n in range(6)]
    result = run(monkeypatch, sections, concise=True)
    assert len(result.sections) == 6 and sum(len(s.claims) for s in result.sections) == 30
    assert cfg.ANSWER_MAX_SECTIONS == 3                                                       # (the legacy cap exists, and does not apply here)


def test_repetition_is_removed_but_the_answer_is_not_shortened_for_its_own_sake(monkeypatch, counted):
    sections = [{"label": "", "style": "paragraph", "claims": [
        claim("The anomaly detection models are trained in Vertex AI on the stored telemetry history."),
        claim("The anomaly detection models are trained in Vertex AI on the stored telemetry history."),
        claim("Maintenance teams are alerted through Looker when a reading looks unusual.")]}]
    result = run(monkeypatch, sections, concise=True)
    assert len(texts(result)) == 2 and result.chunk_ids_used == ["c1"]


def test_a_cross_document_answer_keeps_every_document_it_cites(monkeypatch, counted):
    items = [item("c1", "d1", "Predictive maintenance sends alerts when equipment shows signs of failure.", title="Manufacturing use cases", section="Use Case 2"),
             item("c2", "d2", "The retail demand forecasting use case plans stock from sales history.", title="Retail use cases", section="Use Case 2",
                  path="retail/use-cases.md")]
    sections = [{"label": "", "style": "paragraph", "claims": [
        claim("In manufacturing, equipment alerts reach the maintenance team when signs of failure appear.", ("c1",)),
        claim("In retail, stock is planned from sales history instead.", ("c2",)),
        claim("Both turn history into an early signal, for different decisions.", ("c1", "c2"), "DERIVED")]}]
    result = run(monkeypatch, sections, package(items))
    assert sorted(result.chunk_ids_used) == ["c1", "c2"]
    assert result.sections[0].claims[2].chunk_ids == ["c1", "c2"]


def test_a_follow_up_is_asked_after_a_list_of_use_cases_and_ideas_but_not_after_an_ordinary_answer(monkeypatch, counted):
    monkeypatch.setattr(gp, "_call_gemini", _Model(draft([{"label": "Predictive maintenance", "style": "bullets", "claims": [claim("Warns of equipment failure early.")]}],
                                                         intent="USE_CASE_DISCOVERY")))
    monkeypatch.setattr(gp, "classify_intent", lambda **k: IntentClassification(intent=IntentType.USE_CASE_DISCOVERY, confidence=0.9, source="rules"))
    assert gp.generate_grounded_response("list the use cases", package()).follow_up              # an open request: it ends with a question (the release gate holds this)
    monkeypatch.setattr(gp, "classify_intent", lambda **k: IntentClassification(intent=IntentType.FACTUAL_LOOKUP, confidence=0.9, source="rules"))
    assert gp.generate_grounded_response("what does it track", package()).follow_up == ""          # a direct question that was answered is not followed by a scripted one
    ideas = gp.generate_grounded_response("ideas for x", package(), answer_mode="ideas")
    assert ideas.follow_up                                                                       # ideas always end with a question that sharpens them


def test_the_legacy_style_still_always_asks_after_a_list(monkeypatch, counted, legacy_style):
    monkeypatch.setattr(gp, "_call_gemini", _Model(draft([{"label": "Predictive maintenance", "style": "bullets", "claims": [claim("Warns of equipment failure early.")]}],
                                                         intent="USE_CASE_DISCOVERY")))
    monkeypatch.setattr(gp, "classify_intent", lambda **k: IntentClassification(intent=IntentType.USE_CASE_DISCOVERY, confidence=0.9, source="rules"))
    assert gp.generate_grounded_response("list the use cases", package()).follow_up


def test_an_invented_figure_is_still_blocked_in_the_natural_style(monkeypatch, counted):
    # the freedom is in the form, not in the grounding
    sections = [{"label": "", "style": "paragraph", "claims": [claim("Vertex AI trains the models on the telemetry history held in BigQuery."),
                                                              claim("This cuts unplanned downtime by 45% in the first year.")]}]
    result = run(monkeypatch, sections)
    levels = {c.text[:20]: c.level for s in result.sections for c in s.claims}
    assert levels["This cuts unplanned "] == EvidenceLevel.UNSUPPORTED and not result.is_grounded
    assert [c.text for c in result.flagged_claims] == ["This cuts unplanned downtime by 45% in the first year."]


# ── removing repetition without deleting evidence ────────────────────────────────────────────────────────────────────────────────────

def cc(text, ids=("c1",)):
    return CitedClaim(text=text, level=EvidenceLevel.FACT, chunk_ids=list(ids))


def sec(*claims, label="x"):
    return GroundedSection(label=label, claims=list(claims), style="bullets")


REPEAT = "The anomaly detection models are trained in Vertex AI on the stored telemetry history."


def test_a_plain_repeat_is_removed():
    sections = [sec(cc(REPEAT), cc(REPEAT))]
    assert dedupe_sections(sections) == 1 and len(sections[0].claims) == 1


def test_a_repeat_in_other_words_is_removed_when_it_adds_nothing():
    sections = [sec(cc(REPEAT), cc("Anomaly detection models are trained in Vertex AI on the stored telemetry history."))]
    assert dedupe_sections(sections) == 1


def test_a_statement_that_adds_a_figure_or_a_name_is_kept():
    sections = [sec(cc(REPEAT), cc("The anomaly detection models are trained in Vertex AI on the stored telemetry history of 40 plants."),
                    cc("The anomaly detection models are trained in Vertex AI on the stored telemetry history, as Looker shows."))]
    assert dedupe_sections(sections) == 0


def test_a_statement_backed_by_another_document_is_corroboration_not_repetition():
    sections = [sec(cc(REPEAT, ("c1",))), sec(cc(REPEAT, ("c2",)), label="other")]
    assert dedupe_sections(sections) == 0 and len(sections) == 2


def test_a_statement_that_adds_a_new_idea_is_kept_even_if_it_starts_the_same_way():
    sections = [sec(cc("Maintenance teams are alerted when a reading looks unusual."),
                    cc("Maintenance teams are alerted when a reading looks unusual, and the alert names the machine and the likely cause."))]
    assert dedupe_sections(sections) == 0


def test_a_removed_statement_loses_no_citation():
    first, again = cc(REPEAT, ("c1", "c2")), cc(REPEAT, ("c2",))
    sections = [sec(first, again)]
    dedupe_sections(sections)
    assert sections[0].claims == [first] and set(first.chunk_ids) >= {"c1", "c2"}


def test_an_emptied_section_goes_and_the_order_is_kept():
    sections = [sec(cc(REPEAT), cc("Looker raises alerts to the maintenance team about unusual readings."), label="a"), sec(cc(REPEAT), label="b")]
    assert dedupe_sections(sections) == 1 and [s.label for s in sections] == ["a"]


def test_the_share_that_counts_as_a_repeat_is_a_setting(monkeypatch):
    near = "The anomaly detection models are trained in Vertex AI on the telemetry history held for every plant."
    sections = [sec(cc(REPEAT), cc(near))]
    assert dedupe_sections(sections) == 0
    monkeypatch.setenv("ANSWER_DUPLICATE_SHARE", "0.5")
    assert dedupe_sections([sec(cc(REPEAT), cc(near))]) == 1


# ── how the answer is shown ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def answer(*sections, follow_up=""):
    return GroundedResponse(query="q", intent="FACTUAL_LOOKUP", sections=list(sections), is_grounded=True, out_of_scope=False, chunk_ids_used=["c1"],
                            evidence_summary={}, generation_model="m", generation_latency_ms=0.0, follow_up=follow_up, library_support=0.9)


def S(label, style, *claims):
    return GroundedSection(label=label, style=style, claims=list(claims))


def test_a_prose_section_is_shown_as_a_paragraph_and_a_list_as_bullets():
    md = render_sections_markdown(answer(S("", "paragraph", cc("First point."), cc("Second point."))))
    assert md == "First point. Second point."
    md = render_sections_markdown(answer(S("Options", "bullets", cc("One."), cc("Two.")), S("Why", "paragraph", cc("Because."))))
    assert md == "### Options\n- One.\n- Two.\n\n### Why\nBecause."


def test_a_single_generic_heading_is_not_shown_but_a_meaningful_one_is():
    assert not render_sections_markdown(answer(S("Response", "paragraph", cc("Text here is enough.")))).startswith("###")
    assert render_sections_markdown(answer(S("Predictive maintenance", "paragraph", cc("Text here is enough.")))).startswith("### Predictive maintenance")
    assert render_sections_markdown(answer(S("Overview", "paragraph", cc("One.")), S("Detail", "paragraph", cc("Two.")))).startswith("### Overview")


def test_labelled_lines_are_shown_as_written_and_not_reordered_into_challenge_solution_outcome():
    md = render_sections_markdown(answer(S("Case", "bullets", cc("Outcome: fewer stops."), cc("Challenge: unplanned downtime."), cc("Solution: early alerts."))))
    assert md.index("**Outcome:**") < md.index("**Challenge:**") < md.index("**Solution:**")      # the order the writer chose


def test_an_unsupported_statement_is_dropped_when_there_is_supported_content_and_the_reasoning_note_appears():
    bad = CitedClaim(text="An invented claim.", level=EvidenceLevel.UNSUPPORTED, chunk_ids=[])
    derived = CitedClaim(text="So the two fit together.", level=EvidenceLevel.DERIVED, chunk_ids=["c1"])
    md = render_sections_markdown(answer(S("", "paragraph", cc("A supported fact."), bad, derived), follow_up="Which plant is this for?"))
    assert "invented" not in md and md.startswith("A supported fact. So the two fit together.")
    assert cfg.EXPLANATORY_NOTE in md and md.endswith("Which plant is this for?")


def test_the_legacy_renderer_still_merges_and_orders_labelled_lines(legacy_style):
    md = render_sections_markdown(answer(S("Case", "paragraph", cc("Outcome: fewer stops."), cc("Challenge: unplanned downtime."))))
    assert md.index("**Challenge:**") < md.index("**Outcome:**") and md.startswith("### Case\n- ")           # one layout, whatever style the writer chose


# ── citations ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

EVIDENCE = [item("c1", "d1", title="Manufacturing use cases", path="manufacturing/use-cases.md", section="Use Case 2", lines=(41, 77)),
            item("c2", "d2", title="Retail use cases", path="retail/use-cases.md", section="Use Case 2", lines=(5, 20), page_start=3, page_end=4),
            item("c3", "d1", title="Manufacturing use cases", path="manufacturing/use-cases.md", section="Use Case 5", lines=(90, 120))]


def cited_answer():
    return answer(S("", "paragraph", cc("Manufacturing warns early.", ("c1",)), cc("Retail plans stock.", ("c2",)),
                    cc("Both use history, and manufacturing adds an IoT platform.", ("c1", "c2", "c3"))))


def test_sources_are_numbered_by_the_order_the_answer_first_cites_them_one_per_document():
    numbers, sources = citation_index(cited_answer(), EVIDENCE)
    assert numbers == {"d1": 1, "d2": 2} and [s["n"] for s in sources] == [1, 2]
    one = sources[0]
    assert one["title"] == "Manufacturing use cases" and one["source_path"] == "manufacturing/use-cases.md" and one["folder"] == "manufacturing"
    assert one["chunk_ids"] == ["c1", "c3"] and one["sections"] == ["Use Case 2", "Use Case 5"] and one["lines"] == [[41, 77], [90, 120]]
    assert sources[1]["pages"] == [[3, 4]] and sources[0]["pages"] == []                          # a page is reported only when the record has one


def test_inline_markers_are_off_by_default_and_numbered_when_on(monkeypatch):
    plain = render_sections_markdown(cited_answer(), EVIDENCE)
    assert "[1]" not in plain and plain.startswith("Manufacturing warns early. Retail plans stock.")
    marked = render_sections_markdown(cited_answer(), EVIDENCE, inline_citations=True)
    assert marked.startswith("Manufacturing warns early. [1] Retail plans stock. [2] Both use history, and manufacturing adds an IoT platform. [1][2]")
    monkeypatch.setenv("ANSWER_INLINE_CITATIONS", "true")
    assert "[1]" in render_sections_markdown(cited_answer(), EVIDENCE)
    assert "[1]" not in render_sections_markdown(cited_answer())                                  # no evidence to number from: no markers


def test_an_unsupported_statement_cites_nothing():
    bad = CitedClaim(text="Invented.", level=EvidenceLevel.UNSUPPORTED, chunk_ids=["c2"])
    numbers, _ = citation_index(answer(S("", "paragraph", cc("Fact.", ("c1",)), bad)), EVIDENCE)
    assert numbers == {"d1": 1}


def test_the_response_carries_the_numbered_sources_and_the_sources_of_each_statement(server_module, monkeypatch):
    from src.conversation.conversation_models import ConversationResponse, ResolvedQuery, TurnIntent
    grounded = cited_answer().model_copy(update={"chunk_ids_used": ["c1", "c2", "c3"]})
    resolved = ResolvedQuery(original_user_query="q", standalone_query="q", turn_intent=TurnIntent.NEW_QUERY)
    conv = ConversationResponse(conversation_id="c", turn_id=1, user_query="how does it work", resolved_query=resolved, grounded_response=grounded,
                                evidence_package=package(EVIDENCE))
    monkeypatch.setattr(server_module, "process_conversation_turn", lambda **kw: conv)
    body = TestClient(server_module.app).post("/api/generate", json={"query": "how does it work", "session_id": "s-nat"}).json()
    prov = body["response"]["provenance"]
    assert [c["n"] for c in prov["citations"]] == [1, 2] and prov["citations"][0]["folder"] == "manufacturing"
    claims = prov["claim_citations"]
    assert [c["sources"] for c in claims] == [[1], [2], [1, 2]] and claims[2]["chunk_ids"] == ["c1", "c2", "c3"] and claims[0]["level"] == "FACT"
    md = body["response"]["user_facing"]["formatted_markdown"]
    assert md.startswith("Manufacturing warns early.") and "###" not in md and body["response"]["user_facing"]["title"] == "Econz Solution Intelligence"


# ── the follow-up requests the person makes ──────────────────────────────────────────────────────────────────────────────────────────

def test_a_request_for_more_detail_asks_for_the_whole_explanation_not_a_template():
    text = refinement_constraint("longer", 120)
    assert "ELABORATE properly" in text and "what it is, the problem it addresses, how it works" in text
    assert "Challenge / Solution / Outcome" not in text and "never a list of tools" not in text and "never which tool does what" not in text


def test_a_request_for_shorter_keeps_its_word_limit_because_the_person_asked_for_it():
    text = refinement_constraint("shorter", 200)
    assert "at most 80 words" in text and "technical terms" in text and "One bullet per label" not in text


def test_a_request_for_simpler_explains_the_terms_instead_of_deleting_them():
    text = refinement_constraint("simpler", 100)
    assert "plain everyday language" in text and "keep the key terms but explain each in a few words" in text


def test_a_choose_or_compare_request_is_answered_directly_without_a_length_cap():
    text = refinement_constraint("analysis", 100)
    assert "ANSWER THE QUESTION DIRECTLY" in text and "110 words" not in text and "as much detail as the evidence supports" in text


def test_the_legacy_requests_are_unchanged_under_the_legacy_style(legacy_style):
    assert "Challenge / Solution / Outcome" in refinement_constraint("longer", 120) and "110 words" in refinement_constraint("analysis", 100)


# ── the quality checks and the gold sets ─────────────────────────────────────────────────────────────────────────────────────────────

def test_a_use_case_list_is_checked_as_headed_items_each_described_not_for_the_old_labels():
    good = "### Predictive maintenance\nWarns the maintenance team early when equipment shows signs of failure.\n\n### Quality inspection\nCameras catch defects on the line."
    results = {name: ok for name, ok, _ in answer_checks.check_answer({"expect": {"format": "use_case_list"}}, {"text": good})}
    assert results["use cases as headed items, each described"] is True
    bare = {name: ok for name, ok, _ in answer_checks.check_answer({"expect": {"format": "use_case_list"}}, {"text": "### Only a name\n"})}
    assert bare["use cases as headed items, each described"] is False
    none = {name: ok for name, ok, _ in answer_checks.check_answer({"expect": {"format": "use_case_list"}}, {"text": "Just a paragraph with no headings at all."})}
    assert none["use cases as headed items, each described"] is False


def test_the_gold_cases_no_longer_demand_the_old_layout_or_a_closing_question():
    gold = json.loads(open("eval/conversation_gold.json", encoding="utf-8").read())["cases"]
    by_id = {c["id"]: c for c in gold}
    listing = by_id["list_is_name_and_one_line"]["turns"][0]["expect"]
    assert "ends_with_question" not in listing and "Challenge:" in listing["text_none"]                      # (no labels are still a requirement of a list)
    detail = by_id["detail_one_use_case"]["turns"][1]["expect"]
    assert ["Challenge", "Solution"] not in detail["text_any"] and detail["text_any"][0][0] == "readmission"
    answer_gold = json.loads(open("eval/answer_gold.json", encoding="utf-8").read())["cases"]
    assert next(c for c in answer_gold if c["id"] == "brief_followup")["expect"]["format"] == "any"


# ── what stays as it was ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_requested_deliverable_keeps_its_own_schema_whatever_the_style(monkeypatch):
    # decks, emails and one-pagers are written by the content agent from their own schemas; the answer style does not reach them
    import inspect
    from src.generation.content_agent import agent
    source = inspect.getsource(agent)
    assert "ANSWER_STYLE" not in source and "answer_formats" not in source
    from src.generation.content_agent.models import DeliverableType
    assert {t.name for t in DeliverableType} >= {"PRESENTATION", "EMAIL", "ONE_PAGER", "DOCUMENT"}


def test_the_user_material_rules_still_put_the_document_summary_first():
    system = build_prompt("what does this say", package([item("ATT-1-0", "ATT-1", "A brief from a customer about dispatch.", title="brief.pdf")
                                                         ]).__class__(**{**package().__dict__, "items": [SimpleNamespace(**{**item("ATT-1-0", "ATT-1").__dict__, "doc_type": "user-attachment"})]}),
                          IntentType.FACTUAL_LOOKUP)[0]
    assert "Document summary" in system and "ALWAYS start your answer" in system

def test_the_copy_guard_does_not_rewrite_a_list_or_ideas_in_the_natural_style_and_still_does_for_prose(monkeypatch, counted):
    copied = "Warns the maintenance team early when a machine shows the first signs of wear and failure."
    source = SimpleNamespace(items=[SimpleNamespace(chunk_id="c1", content=copied, document_title="", industry="", section="")])
    calls = []
    monkeypatch.setattr(gp, "_rewrite_if_copied", lambda *a, **k: calls.append(1) or (a[0], a[1]))
    monkeypatch.setattr(gp, "_call_gemini", _Model(draft([{"label": "Predictive maintenance", "style": "bullets", "claims": [claim(copied)]}], intent="USE_CASE_DISCOVERY")))
    monkeypatch.setattr(gp, "classify_intent", lambda **k: IntentClassification(intent=IntentType.USE_CASE_DISCOVERY, confidence=0.9, source="rules"))
    gp.generate_grounded_response("list the use cases", package())
    assert calls == []                                                           # a list: no second generation
    monkeypatch.setattr(gp, "classify_intent", lambda **k: IntentClassification(intent=IntentType.FACTUAL_LOOKUP, confidence=0.9, source="rules"))
    gp.generate_grounded_response("how does it work", package())
    assert calls == [1]                                                          # prose keeps the guard
    monkeypatch.setenv("COPY_GUARD_FOR_LISTS", "true")
    monkeypatch.setattr(gp, "classify_intent", lambda **k: IntentClassification(intent=IntentType.USE_CASE_DISCOVERY, confidence=0.9, source="rules"))
    gp.generate_grounded_response("list the use cases", package())
    assert calls == [1, 1]                                                       # switched back on
