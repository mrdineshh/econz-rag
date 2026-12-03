"""
Answer generation: the shape of an answer follows what the question means, the writer sees the person's own words and the understood need,
what the library cannot cover is stated (not guessed), and no extra model call is made to learn what is already known.
"""
import json
from types import SimpleNamespace

import pytest

from src.generation import answer_plan as ap
from src.generation import grounded_generation_pipeline as gp
from src.generation.intent_classifier import IntentType
from src.generation.prompt_builder_v2 import build_prompt
from src.generation.response_models import GeminiResponseDraft
from src.retrieval.retrieval_pipeline import EvidenceItem, EvidencePackage


def _understanding(answer_type="", intent=""):
    return SimpleNamespace(answer_type=answer_type, intent=intent)


def _need(asks=(), capabilities=()):
    return SimpleNamespace(asks=list(asks), capabilities=list(capabilities))


def _item(cid="c1", doc="d1", content="Musubi keeps every customer record in one place.", rank=1):
    return EvidenceItem(chunk_id=cid, document_id=doc, content=content, industry="Crm", doc_type="one-pager", chunk_type="body",
                        document_title="Musubi", section="What it is", section_heading_original="What it is", source_uri="u", source_relative_path="p",
                        content_hash="h", chunk_content_hash="h", qdrant_score=0.8, rerank_score=0.9, retrieval_score=0.9, retrieval_rank=rank)


def _package(items=None, selection=None):
    items = items if items is not None else [_item()]
    return EvidencePackage(query="q", filters=None, top_k=5, top_n=5, items=items, candidate_count=len(items), deduplicated_count=len(items),
                           hydrated_count=len(items), mismatched_chunk_ids=[], final_count=len(items), retrieval_latency_ms=1.0,
                           reranking_latency_ms=1.0, total_latency_ms=2.0, source_chunk_ids=[i.chunk_id for i in items], selection=selection or {})


# ── the plan follows the meaning ─────────────────────────────────────────────────

@pytest.mark.parametrize("answer_type,intent,expected", [
    ("yes_no", "other", "direct_answer"), ("comparison", "compare", "comparison"), ("steps", "how_to", "steps"),
    ("explanation", "explain", "explanation"), ("list", "list", "list"), ("document", "summarise", "summary"),
    ("single_solution", "find_solution", "options"), ("single_solution", "explain", "solution_detail"),
    ("", "compare", "comparison"), ("", "recommend", "recommendation"), ("", "", "options")])
def test_the_format_is_chosen_from_the_answer_type_and_intent(answer_type, intent, expected):
    assert ap.plan_answer(_understanding(answer_type, intent), _need()).key == expected


def test_a_question_with_several_parts_gets_a_section_per_part():
    plan = ap.plan_answer(_understanding("single_solution", "find_solution"), _need(["track deals", "watch renewals"]))
    assert plan.key == "multi_part" and plan.parts == ["track deals", "watch renewals"]
    assert "track deals; watch renewals" in plan.instruction


def test_features_one_solution_needs_are_not_several_questions():
    plan = ap.plan_answer(_understanding("single_solution", "find_solution"), _need(capabilities=["track deals", "watch renewals", "notes"]))
    assert plan.key == "options" and plan.parts == []


def test_the_same_words_can_mean_different_answers():
    # "one pager" and "email" appear in both: only the understood meaning differs, and the format follows it
    about_it = ap.plan_answer(_understanding("explanation", "explain"), _need())        # "what does the healthcare one pager cover"
    to_write = ap.plan_answer(_understanding("document", "deliverable"), _need())       # (a request to write one never reaches this step)
    assert about_it.key == "explanation" and about_it.key != "solution_detail"
    assert to_write.key != "solution_detail"


def test_only_the_use_case_formats_keep_the_challenge_solution_outcome_layout():
    data = ap.formats()["formats"]
    assert {k for k, v in data.items() if v["labels"]} == {"solution_detail"}
    assert {k for k, v in data.items() if v["keep_template"]} == {"solution_detail", "list"}
    for key, spec in data.items():
        if not spec["keep_template"]:
            assert "No Challenge, Solution or Outcome labels" in spec["instruction"], key


def test_the_formats_are_data_and_an_edit_applies_at_once(legacy_style, monkeypatch, tmp_path):
    data = json.loads((ap._DEFAULT_PATH).read_text(encoding="utf-8"))
    data["formats"]["direct_answer"]["instruction"] = "Answer in exactly one word."
    path = tmp_path / "formats.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert "exactly one word" not in ap.plan_answer(_understanding("yes_no", ""), _need()).instruction
    monkeypatch.setenv("ANSWER_FORMATS_PATH", str(path))
    assert "exactly one word" in ap.plan_answer(_understanding("yes_no", ""), _need()).instruction


def test_a_broken_formats_file_gives_no_plan_not_a_wrong_one(monkeypatch, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    monkeypatch.setenv("ANSWER_FORMATS_PATH", str(bad))
    assert ap.plan_answer(_understanding("list", "list"), _need()) is None


def test_the_limits_in_the_instructions_come_from_settings(legacy_style, monkeypatch):
    assert "at most 3 sections" in ap.plan_answer(_understanding("document", "summarise"), _need()).instruction
    monkeypatch.setenv("ANSWER_MAX_SECTIONS", "5")
    assert "at most 5 sections" in ap.plan_answer(_understanding("document", "summarise"), _need()).instruction


# ── what the library covers ──────────────────────────────────────────────────────

def test_coverage_notes_say_what_is_missing_and_never_invent_it():
    notes = ap.coverage_notes({"insufficient": True, "uncovered_parts": ["use blockchain"]})
    assert any("little that is directly relevant" in n for n in notes) and any("use blockchain" in n for n in notes)
    assert ap.coverage_notes({"insufficient": False, "uncovered_parts": []}) == []
    assert ap.coverage_notes(None) == []


# ── the prompt ───────────────────────────────────────────────────────────────────

def _prompt(plan, original="where do we keep who we sell to", query="a CRM to keep customer and deal records", coverage=None, **extra):
    return build_prompt(query, _package(), IntentType.FACTUAL_LOOKUP, answer_plan=plan, original_question=original, coverage=coverage, **extra)


def test_the_writer_sees_both_the_persons_words_and_the_understood_need():
    system, user, _ = _prompt(ap.plan_answer(_understanding("single_solution", "find_solution"), _need()))
    assert "where do we keep who we sell to" in user and "a CRM to keep customer and deal records" in user
    assert user.index("a CRM to keep customer and deal records") < user.index("where do we keep who we sell to")


def test_the_persons_words_are_not_repeated_when_they_are_the_query():
    _, user, _ = _prompt(ap.plan_answer(_understanding("yes_no", ""), _need()), original="do we have a CRM", query="Do we have a CRM")
    assert user.count("do we have a crm") + user.count("Do we have a CRM") == 1


def test_each_kind_of_question_gets_its_own_shape_not_one_template(legacy_style):
    prompts = {k: _prompt(ap.plan_answer(_understanding(t, i), _need()))[0] for k, (t, i) in
               {"direct": ("yes_no", ""), "compare": ("comparison", "compare"), "steps": ("steps", "how_to"), "summary": ("document", "summarise")}.items()}
    assert len(set(prompts.values())) == 4
    assert "The FIRST bullet is the answer itself" in prompts["direct"]
    assert "SAME aspects in the same order" in prompts["compare"]
    assert "ordered steps" in prompts["steps"]
    for p in prompts.values():
        assert "ONE STRUCTURE EVERY TIME" not in p and "Follow the ANSWER FORMAT (Challenge" not in p


def test_the_long_standing_layout_still_applies_where_it_is_meant_to(legacy_style):
    system, _, _ = _prompt(ap.plan_answer(_understanding("single_solution", "explain"), _need()))
    assert "ONE STRUCTURE EVERY TIME" in system


def test_no_plan_means_the_prompt_is_exactly_as_before(legacy_style):
    with_none = build_prompt("q", _package(), IntentType.FACTUAL_LOOKUP)
    assert "ANSWER SHAPE FOR THIS QUESTION" not in with_none[0] and "Kind of answer wanted" not in with_none[1]
    assert "ONE STRUCTURE EVERY TIME" in with_none[0]


def test_what_the_library_does_not_cover_is_put_to_the_writer_and_the_not_covered_field_is_described():
    system, user, _ = _prompt(ap.plan_answer(_understanding("document", "summarise"), _need()),
                              coverage=["No relevant evidence was found for: use blockchain. Say so plainly for each."])
    assert "No relevant evidence was found for: use blockchain" in user and "How well the library covers" in user
    assert "`not_covered`" in system and "never fill a gap with a guess" in system.lower()
    assert "disagree, say so and cite both" in system


def test_a_technical_question_is_told_it_may_be_technical():
    system, _, _ = _prompt(ap.plan_answer(_understanding("steps", "how_to"), _need()))
    assert "the rule above about describing only what it does for the customer does not apply" in system
    other, _, _ = _prompt(ap.plan_answer(_understanding("yes_no", ""), _need()))
    assert "does not apply to this answer" not in other


def test_the_evidence_given_to_the_writer_is_only_what_was_selected():
    items = [_item("a", "d1", "Musubi keeps every customer record in one place."), _item("b", "d2", "Fraud scoring for card payments.", 2)]
    _, user, included = build_prompt("q", _package(items[:1]), IntentType.FACTUAL_LOOKUP)
    assert included == ["a"] and "Fraud scoring" not in user


# ── generation: no extra calls, the field is kept, behaviour without a plan unchanged ──

class _Model:
    def __init__(self, draft):
        self.draft, self.prompts = draft, []

    def __call__(self, system_prompt, user_prompt, model_name, max_retries=1, response_schema=None):
        self.prompts.append((system_prompt, user_prompt))
        return self.draft, 5.0


def _draft(**over):
    base = {"intent": "FACTUAL_LOOKUP", "sections": [{"label": "Answer", "style": "bullets", "claims": [
        {"text": "Yes. Musubi keeps every customer record in one place.", "level": "FACT", "chunk_ids": ["c1"]}]}], "follow_up": "",
        "not_covered": ["send invitations"]}
    base.update(over)
    return GeminiResponseDraft(**base)


@pytest.fixture
def counted(monkeypatch):
    calls = {"classify": 0, "label": 0, "plain": 0}
    import src.generation.claim_labels as cl
    import src.generation.plain_language as pl

    monkeypatch.setattr(gp, "classify_intent", lambda **k: calls.__setitem__("classify", calls["classify"] + 1) or pytest.fail("classified"))
    monkeypatch.setattr(cl, "label_unlabelled_claims", lambda sections: calls.__setitem__("label", calls["label"] + 1) or False)
    real_plain = pl.plain_language_pass
    monkeypatch.setattr(pl, "plain_language_pass", lambda sections, query="", technical=None: calls.__setitem__("plain", calls["plain"] + 1) or real_plain(sections, query, technical))
    return calls


def test_with_a_plan_no_model_call_classifies_the_intent_and_none_labels_the_claims(monkeypatch, counted):
    model = _Model(_draft())
    monkeypatch.setattr(gp, "_call_gemini", model)
    plan = ap.plan_answer(_understanding("yes_no", ""), _need())
    result = gp.generate_grounded_response("a CRM for customer records", _package(), answer_plan=plan, original_question="do we have a CRM",
                                           coverage=["note"])
    assert counted["classify"] == 0 and counted["label"] == 0
    assert result.answer_type == "direct_answer" and result.intent == "FACTUAL_LOOKUP"
    assert result.not_covered == ["send invitations"]
    assert result.sections and result.sections[0].claims[0].chunk_ids == ["c1"]          # the claim still points at its source
    assert "do we have a CRM" in model.prompts[0][1] and "note" in model.prompts[0][1]


def test_a_comparison_plan_uses_the_comparison_intent_family(monkeypatch, counted):
    monkeypatch.setattr(gp, "_call_gemini", _Model(_draft(intent="COMPARISON")))
    result = gp.generate_grounded_response("compare", _package(), answer_plan=ap.plan_answer(_understanding("comparison", "compare"), _need()))
    assert result.intent == "COMPARISON" and result.answer_type == "comparison"


def test_a_direct_answer_carries_no_follow_up_question(monkeypatch, counted):
    monkeypatch.setattr(gp, "_call_gemini", _Model(_draft(follow_up="Which matters most to you?")))
    result = gp.generate_grounded_response("q", _package(), answer_plan=ap.plan_answer(_understanding("yes_no", ""), _need()))
    assert result.follow_up == ""


def test_without_a_plan_nothing_about_the_old_path_changes(monkeypatch):
    from src.generation.intent_classifier import IntentClassification
    seen = {"classify": 0}
    monkeypatch.setattr(gp, "classify_intent", lambda **k: seen.__setitem__("classify", seen["classify"] + 1) or IntentClassification(
        intent=IntentType.FACTUAL_LOOKUP, confidence=0.9, source="rules"))
    monkeypatch.setattr(gp, "_call_gemini", _Model(_draft()))
    result = gp.generate_grounded_response("q", _package())
    assert seen["classify"] == 1 and result.answer_type == "" and result.not_covered == []


def test_an_answer_with_nothing_left_uncovered_says_nothing_is_missing(monkeypatch, counted):
    monkeypatch.setattr(gp, "_call_gemini", _Model(_draft(not_covered=[])))
    result = gp.generate_grounded_response("q", _package(), answer_plan=ap.plan_answer(_understanding("yes_no", ""), _need()))
    assert result.not_covered == []
