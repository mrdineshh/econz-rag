"""The answer-quality checks themselves (no model, no network)."""
from __future__ import annotations

import json
from pathlib import Path

from src.quality.answer_checks import check_answer, score

GOOD_LIST = ("### Defect inspection\n- **Challenge:** manual checks miss defects.\n- **Solution:** Vertex AI vision models.\n"
             "- **Outcome:** consistent quality reporting.\n\n### Line monitoring\n- **Challenge:** slow response.\n"
             "- **Solution:** streaming analytics.\n- **Outcome:** earlier alerts.")


def run(case_expect, text, **extra):
    outcome = {"text": text, "intent": "", "clarification": False, "deliverables": [], **extra}
    return check_answer({"expect": case_expect}, outcome)


def failed(results):
    return [n for n, ok, _ in results if not ok]


def test_a_use_case_list_in_the_right_format_passes():
    assert not failed(run({"format": "use_case_list", "any_of": [["defect"]]}, GOOD_LIST))


def test_a_use_case_answer_written_as_a_paragraph_fails_the_format_check(legacy_style):
    prose = "Econz helps manufacturers spot defects with vision models and report quality consistently across plants."
    assert "use cases as Challenge / Solution / Outcome" in failed(run({"format": "use_case_list"}, prose))


def test_labels_out_of_order_are_caught(legacy_style):
    bad = "### X\n- **Outcome:** a thing here.\n- **Challenge:** another thing.\n- **Solution:** a third."
    assert failed(run({"format": "use_case_list"}, bad))


def test_prose_must_not_have_headings_and_respects_the_word_limit():
    assert not failed(run({"format": "prose", "max_words": 30}, "It is short. It reads like a person wrote it."))
    assert "reads as prose (no headings)" in failed(run({"format": "prose"}, "### Heading\nOne. Two."))
    assert any("at most" in n for n in failed(run({"max_words": 3}, "one two three four five six")))


def test_term_groups_need_one_hit_each_and_forbidden_terms_must_be_absent():
    r = run({"any_of": [["alpha", "beta"], ["gamma"]], "none_of": ["delta"]}, "beta and delta appear here, plenty of words")
    names = failed(r)
    assert any("gamma" in n for n in names) and not any("alpha" in n for n in names) and any("delta" in n for n in names)


def test_templates_and_leaked_citations_are_flagged():
    assert "no template opener" in failed(run({}, "Here's what the Econz knowledge base has on that. Plenty more words follow."))
    assert "no raw citation tags" in failed(run({}, "Some claim here with a tag [doc_ai_genai_use_cases] and more words."))


def test_clarify_and_chat_and_deliverable_expectations():
    assert not failed(run({"format": "clarify"}, "Who is it for?", clarification=True))
    assert failed(run({"format": "clarify"}, "Here is the email."))
    assert not failed(run({"format": "chat"}, "Hello! How can I help you today?", intent="CHAT"))
    deck = {"type": "PRESENTATION", "status": "PASS", "content": {"slides": [{"slide_type": "architecture_glance"}, {"slide_type": "recommended_next_steps"}]}}
    expect = {"format": "deliverable:PRESENTATION", "slides_include": ["architecture_glance"], "slides_exclude": ["fit_assessment"]}
    assert not failed(run(expect, "", deliverables=[deck]))
    assert failed(run(expect, "", deliverables=[{**deck, "status": "FAIL"}]))
    email = {"type": "EMAIL", "status": "PASS", "content": {"greeting": "Hi Priya,", "body": "Packwell can cut downtime."}}
    assert not failed(run({"format": "deliverable:EMAIL", "all_of": ["Priya", "Packwell"], "none_of": ["Sarah"]}, "", deliverables=[email]))


def test_score_is_the_share_of_passing_checks():
    assert score([("a", True, ""), ("b", False, "x")]) == 0.5 and score([]) == 0.0


def test_the_gold_file_is_well_formed():
    gold = json.loads((Path(__file__).resolve().parents[1] / "eval" / "answer_gold.json").read_text(encoding="utf-8"))
    ids = [c["id"] for c in gold["cases"]]
    assert len(ids) == len(set(ids)) and len(ids) >= 10
    for c in gold["cases"]:
        assert c["q"].strip() and "expect" in c
        assert c["expect"].get("format", "any") in ("any", "chat", "clarify", "prose", "bullets", "use_case_list") or c["expect"]["format"].startswith("deliverable:")


# ── the turn reader (parsing and comparison only; no model) ──────────────────

def test_the_reading_is_validated_and_never_raises():
    from src.conversation.turn_reader import parse_reading

    r = parse_reading({"act": "DETAIL", "item_index": 2, "standalone_query": "  tell me more  about X ", "deliverables": ["one-pager", "email", "poster"],
                       "constraints": {"length": "SHORT", "audience": "CFO"}, "missing_info": ["recipient", "mood"],
                       "clarifying_question": "Who is it for?", "confidence": 7})
    assert r.act == "detail" and r.item_index == 2 and r.standalone_query == "tell me more about X"
    assert r.deliverables == ["ONE_PAGER", "EMAIL"] and r.length == "short" and r.audience == "CFO"
    assert r.missing_info == ["recipient"] and r.clarifying_question and r.confidence == 1.0
    for junk in (None, "text", [], {"act": "dance", "item_index": "x", "confidence": "high"}):
        assert parse_reading(junk).act == "lookup"            # unknown act: the safe default
    # an item index only means something for "detail"; a question only when something is missing
    assert parse_reading({"act": "rework", "item_index": 3}).item_index is None
    assert parse_reading({"act": "lookup", "clarifying_question": "Which?"}).clarifying_question is None


def test_agreement_between_the_reading_and_the_route_that_ran():
    from src.conversation.turn_reader import TurnReading, agrees

    assert agrees(TurnReading(act="chat"), "chat") and not agrees(TurnReading(act="chat"), "lookup")
    assert agrees(TurnReading(act="detail"), "detail") and agrees(TurnReading(act="analysis"), "analysis")
    assert agrees(TurnReading(act="off_topic"), "lookup")                      # looked up, then dead-ended
    assert agrees(TurnReading(act="deliverable", missing_info=["recipient"]), "clarify")   # stopped to ask: still agrees
    assert not agrees(TurnReading(error="timeout"), "lookup")


def test_the_conversation_digest_names_items_and_flags_an_open_question():
    from src.conversation.turn_reader import conversation_digest
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_turn_reader_eval import build_state
    state = build_state([{"user": "use cases?", "assistant": "Vision finds defects. Maintenance predicts failures.", "items": ["Vision", "Maintenance"]}], pending=True)
    text = conversation_digest(state)
    assert "USER: use cases?" in text and "1. Vision; 2. Maintenance" in text
    assert "just asked who the email is for" in text
