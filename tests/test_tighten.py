"""Short answers: repeated and surplus lines go, whole and unchanged lines stay."""
from types import SimpleNamespace

from src.generation.tighten import tighten_sections


def _section(*texts):
    return SimpleNamespace(label="s", claims=[SimpleNamespace(text=t) for t in texts])


def _texts(sections):
    return [c.text for s in sections for c in s.claims]


def test_a_line_that_repeats_another_section_is_removed():
    sections = [_section("Solution: Account managers can approve contracts and handle renewals."),
                _section("Solution: Managers can handle renewals and approve contracts using the platform.",
                         "Outcome: Invoices reach the finance team faster.")]
    assert tighten_sections(sections) == 1
    assert _texts(sections) == ["Solution: Account managers can approve contracts and handle renewals.",
                                "Outcome: Invoices reach the finance team faster."]


def test_only_three_sentences_stay_under_one_label():
    lines = ["Solution: Keeps company records.", "Solution: Tracks every deal stage.", "Solution: Sends signature requests.",
             "Solution: Builds marketing audiences.", "Solution: Reports recurring revenue."]
    sections = [_section(*lines)]
    assert tighten_sections(sections) == 2
    assert _texts(sections) == lines[:3]


def test_a_section_left_with_nothing_is_dropped():
    sections = [_section("Outcome: Renewals are raised early so none are missed."),
                _section("Outcome: Renewals are raised early, so none are missed.")]
    tighten_sections(sections)
    assert len(sections) == 1


def test_different_lines_are_all_kept():
    sections = [_section("Challenge: Customer data sits in separate systems.", "Solution: One shared record for each customer.",
                         "Outcome: Handovers between teams go smoothly.")]
    assert tighten_sections(sections) == 0
