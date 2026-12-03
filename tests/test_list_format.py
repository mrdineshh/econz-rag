"""
tests/test_list_format.py

How answers read:
  * a list of use cases gives each use case's NAME and ONE plain line, not the full Challenge / Solution / Outcome
  * a list, ideas or "suggest use cases" always ends with a specific question that finds out what the user needs
  * the language is simple and exact
"""
from src.generation.grounded_generation_pipeline import clean_follow_up, specific_follow_up
from src.generation.intent_classifier import IntentType
from src.generation.prompt_builder_v2 import build_prompt
from tests.test_answer_consistency import _evidence, _package


def _system(intent):
    system, _, _ = build_prompt("use cases for banks", _package(_evidence(3)), intent)
    return system


def test_a_list_asks_for_the_name_and_one_line_not_the_detail(legacy_style):
    system = _system(IntentType.USE_CASE_DISCOVERY)
    assert "NAME AND ONE LINE EACH" in system and "exactly ONE bullet" in system
    assert "No \"Challenge:\", \"Solution:\" or \"Outcome:\" labels" in system
    assert "Return a grounded catalog" in system and "Client Context" not in system    # the old three-claim catalogue is gone


def test_a_single_use_case_still_gets_the_full_structure(legacy_style):
    system = _system(IntentType.FACTUAL_LOOKUP)
    assert '"Challenge: ..."' in system and "NAME AND ONE LINE" not in system


def test_a_specific_follow_up_question_is_required_for_lists_and_ideas(legacy_style):
    system = _system(IntentType.USE_CASE_DISCOVERY)
    assert "it is REQUIRED" in system and "2 or 3 concrete choices" in system and "Would you like to know more" in system


def test_the_language_rules_are_in_every_answer(legacy_style):
    for intent in (IntentType.USE_CASE_DISCOVERY, IntentType.FACTUAL_LOOKUP, IntentType.CROSS_DOMAIN_SYNTHESIS):
        system = _system(intent)
        assert "PLAIN ENGLISH" in system and "Say \"use\" not \"leverage\"" in system and "spelling mistakes" in system


def test_the_fallback_question_offers_choices_from_the_answer():
    q = specific_follow_up(["Fraud Detection and Anomaly Analytics - BFSI", "Conversational Banking", "Regulatory Reporting Automation"])
    assert q.startswith("Which of these is closest to what you need:")
    assert "Fraud Detection and Anomaly Analytics, Conversational Banking or Regulatory Reporting Automation" in q
    assert "problem you want to solve" in q


def test_the_fallback_question_copes_with_one_or_no_names_and_duplicates():
    assert specific_follow_up(["Only One"]).startswith("What problem do you want to solve?")
    assert specific_follow_up([]).startswith("What problem do you want to solve?")
    q = specific_follow_up(["Same", "same", "Other"])
    assert q.count("Same") + q.count("same") == 1


def test_a_list_line_starts_with_what_the_use_case_does():
    from src.generation.grounded_generation_pipeline import tighten_one_liner
    assert tighten_one_liner("This use case improves self-service rates and cuts costs.") == "Improves self-service rates and cuts costs."
    assert tighten_one_liner("This approach aims to reduce fraud losses.") == "Reduce fraud losses."
    assert tighten_one_liner("The solution is designed to flag unusual payments.") == "Flag unusual payments."
    assert tighten_one_liner("Spots fraud as it happens.") == "Spots fraud as it happens."         # already good: untouched
    assert tighten_one_liner("This use case") == "This use case"                                   # nothing left: untouched
    assert tighten_one_liner("") == ""


def test_a_follow_up_with_figures_or_links_is_dropped():
    assert clean_follow_up("Which matters most to you: lower fraud losses or faster approvals?")
    assert clean_follow_up("Want to see the 3 options at https://x.example?") == ""
