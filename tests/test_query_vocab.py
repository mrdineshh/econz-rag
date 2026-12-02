"""Spelling help for library names: safe corrections only, doubtful ones are hints, ordinary words are left alone."""
from src.conversation import query_vocab as qv

VOCAB = qv.build_vocabulary(
    industries=["Healthcare", "Manufacturing", "BFSI", "Retail & E-commerce", "Pharmaceuticals & Life Sciences"],
    titles=["Musubi One Pager", "Intelligent Document Processing", "Procurement Review", "Customer 360 and Personalization Analytics"],
    headings=["Contract Management", "Predictive Maintenance", "Fraud Detection"],
)


def _fix(text):
    return qv.correct(text, VOCAB)


def test_a_misspelt_industry_is_corrected():
    text, found = _fix("whats the use cases for helthcare indusrty")
    assert "Healthcare" in text and found[0].applied and found[0].edits == 1


def test_a_swapped_letter_in_an_industry_is_corrected():
    assert "Healthcare" in _fix("show helathcare use cases")[0]


def test_a_misspelt_product_name_is_corrected():
    text, found = _fix("do we have musubbi for contracts")
    assert "Musubi" in text and found[0].kind == "product"


def test_a_word_the_library_already_uses_is_never_changed():
    text, found = _fix("manage contract renewals and fraud detection for retail")
    assert text == "manage contract renewals and fraud detection for retail" and found == []


def test_an_ordinary_word_near_a_name_is_left_alone():
    for sentence in ("a music player for the team", "we plan to review the process", "contact the manager about leads"):
        assert _fix(sentence)[0] == sentence


def test_a_match_too_far_away_is_ignored():
    text, found = _fix("tell me about manufctrng")          # three edits from "manufacturing"
    assert text == "tell me about manufctrng" and found == []


def test_a_short_misspelling_is_only_a_hint_and_is_not_applied():
    text, found = _fix("a rview tool")                       # one edit, but five letters: too short to trust
    assert text == "a rview tool"
    assert [(c.original, c.suggestion, c.applied) for c in found] == [("rview", "Review", False)]


def test_a_long_misspelling_one_edit_away_is_applied():
    text, found = _fix("a procuremnt tool")
    assert text == "a Procurement tool" and found[0].applied


def test_two_names_equally_close_are_not_guessed():
    vocab = qv.build_vocabulary(["Bankings", "Bankingz"])
    assert qv.check("tell me about bankinge", vocab) == []


def test_short_words_are_not_corrected():
    assert _fix("what is the plan for pos")[0] == "what is the plan for pos"


def test_only_whole_words_change():
    text, _ = qv.correct("helthcare and helthcarefoo", VOCAB)
    assert text == "Healthcare and helthcarefoo"


def test_the_hint_text_names_the_doubt():
    hint = qv.hints_for_prompt([qv.Correction("rview", "Review", 80.0, 1, "product", applied=False)])
    assert '"rview"' in hint and "Review" in hint and "Use it only if it fits" in hint


def test_a_name_with_punctuation_is_never_matched_by_closeness():
    vocab = qv.build_vocabulary(["IT/ITES", "Healthcare"])
    assert qv.check("send invites to customers", vocab) == []


def test_rapidfuzz_is_a_declared_requirement():
    from pathlib import Path
    requirements = (Path(__file__).resolve().parent.parent / "requirements.txt").read_text(encoding="utf-8")
    assert any(line.strip().lower().startswith("rapidfuzz") for line in requirements.splitlines())


def test_without_the_package_words_are_left_exactly_as_written(monkeypatch):
    monkeypatch.setattr(qv, "AVAILABLE", False)
    assert qv.correct("show helthcare use cases", VOCAB) == ("show helthcare use cases", [])


def test_a_new_industry_is_understood_without_a_code_change():
    vocab = qv.build_vocabulary(["Healthcare", "Telecommunications"])
    assert "Telecommunications" in qv.correct("use cases for telecomunications", vocab)[0]
