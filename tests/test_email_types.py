"""
tests/test_email_types.py

The library has four email scenarios (Template A cold outreach, B follow-up after a discovery call or demo, C event or webinar
invite or re-engagement nudge, D executive nurture). Measured on the real library before this change, every email was written in the
cold-outreach shape: an invite never mentioned the webinar, a follow-up never asked what was discussed and wrote "I'm attaching a
brief overview of how similar institutions have approached this" (an attachment that does not exist and a claim about other clients).
"""
import pytest

from src.conversation import email_details as ed
from src.conversation import email_type as et
from src.generation.content_agent import agent as ag
from src.generation.content_agent.template_resolver import ResolvedTemplate


# ── which scenario ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ("write a cold outreach email to a bank about fraud detection", et.COLD_OUTREACH),
    ("draft a first-touch email for a retailer", et.COLD_OUTREACH),
    ("write a follow-up email after our discovery call with a bank", et.FOLLOW_UP),
    ("email following up on the demo we did yesterday", et.FOLLOW_UP),
    ("thank you for the call, send a note", et.FOLLOW_UP),
    ("write an email inviting a retail prospect to our webinar on AI demand forecasting", et.EVENT_INVITE),
    ("a re-engagement nudge for a lapsed lead", et.EVENT_INVITE),
    ("email about our upcoming workshop", et.EVENT_INVITE),
    ("write an executive nurture email for a bank CIO", et.EXEC_NURTURE),
    ("a thought leadership note for the CFO", et.EXEC_NURTURE),
    ("a follow-up email inviting them to the webinar", et.EVENT_INVITE),             # an invitation beats "follow-up"
])
def test_the_scenario_is_read_from_the_users_words(text, expected):
    assert et.detect(text) == (expected, True)


@pytest.mark.parametrize("text", ["write an email to the CIO of Acme", "draft an email about fraud detection", "email for the VP of sales",
                                  "write an email to an executive at a bank", "follow the instructions in the file"])
def test_words_that_name_no_scenario_leave_it_unspecified(text):
    # ("an executive", "VP" and "follow" alone must not turn an ordinary email into a nurture note or a follow-up)
    assert et.detect(text) == ("", False)


# ── the questions depend on the scenario ─────────────────────────────────────

def _details(**kw):
    return {**{f: "" for f in ed.FIELDS}, "skip": False, **kw}


def test_a_cold_outreach_asks_what_it_always_asked_and_nothing_more():
    d = _details(email_type=et.COLD_OUTREACH)
    msg = ed.followup_message(d)
    assert "Recipient's name" in msg and "Company" in msg and "role" in msg.lower()
    assert "discussed" not in msg.lower() and "event" not in msg.lower() and "Kind of email" not in msg
    assert ed.needs_followup(d) and not ed.needs_followup(_details(email_type=et.COLD_OUTREACH, recipient_name="Priya", company="Packwell"))


def test_a_follow_up_asks_what_was_discussed_and_will_not_draft_without_it_unless_skipped():
    known = dict(email_type=et.FOLLOW_UP, recipient_name="Rohan Mehta", company="Zenith Bank")
    assert ed.needs_followup(_details(**known))                                    # name and company known, the recap is not
    msg = ed.followup_message(_details(**known))
    assert "What you discussed" in msg and "Recipient's name" not in msg and "will not make up what was discussed" in msg
    assert "follow-up email" in msg
    assert not ed.needs_followup(_details(**known, discussed="real-time fraud alerts and the pilot scope"))
    assert not ed.needs_followup(_details(**known, skip=True))                     # skipping is always allowed


def test_an_event_invite_asks_for_the_event_and_then_for_when_and_where():
    known = dict(email_type=et.EVENT_INVITE, recipient_name="Meera Iyer", company="ShopNest")
    assert ed.needs_followup(_details(**known))
    msg = ed.followup_message(_details(**known))
    assert "The event" in msg and "registration link" in msg and "without a date or link" in msg
    named = _details(**known, event_name="AI Demand Forecasting for Retail")
    assert not ed.needs_followup(named)                                            # the name is enough to write an invite
    assert "The date and time" in ed.followup_message({**named, "company": ""})   # asked when the form is shown anyway
    assert not ed.needs_followup(_details(**known, skip=True))


def test_an_executive_note_asks_what_the_executive_cares_about_only_when_the_form_is_shown():
    d = _details(email_type=et.EXEC_NURTURE, recipient_name="Arjun Rao", company="Zenith Bank")
    assert not ed.needs_followup(d)                                                # the topic is optional
    assert "What the executive cares about" in ed.followup_message({**d, "company": ""})


def test_an_unspecified_kind_is_asked_about_with_an_optional_question():
    msg = ed.followup_message(_details())
    assert "Kind of email" in msg and "cold outreach if you skip" in msg and msg.startswith("Before I draft this email,")
    assert "Kind of email" not in ed.followup_message(_details(email_type=et.FOLLOW_UP))


def test_the_scenario_survives_the_reply_and_a_reply_can_change_it(monkeypatch):
    monkeypatch.setattr(ed, "extract_email_details", ed.extract_email_details)
    base = _details(email_type=et.EVENT_INVITE, event_name="Retail AI webinar")
    reply = {**_details(), "recipient_name": "Meera Iyer", "company": "ShopNest"}          # a reply that names no scenario
    assert ed.merge(base, reply)["email_type"] == et.EVENT_INVITE
    assert ed.merge(base, {**reply, "email_type": et.FOLLOW_UP})["email_type"] == et.FOLLOW_UP


def test_the_fallback_without_a_model_still_reads_the_scenario_and_a_link(monkeypatch):
    import src.utils.gemini_client as gc
    monkeypatch.setattr(gc, "get_gemini_client", lambda: (_ for _ in ()).throw(RuntimeError("model down")))
    out = ed.extract_email_details("write an email inviting them to the webinar https://example.com/reg.")
    assert out["email_type"] == et.EVENT_INVITE and out["event_link"] == "https://example.com/reg"


def _fake_model(monkeypatch, reply):
    import json
    import src.utils.gemini_client as gc
    from types import SimpleNamespace
    models = SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(text=json.dumps(reply), usage_metadata=None))
    monkeypatch.setattr(gc, "get_gemini_client", lambda: SimpleNamespace(models=models))


def test_the_topic_of_a_follow_up_is_not_taken_as_what_was_discussed(monkeypatch):
    """Measured: 'a follow-up after our discovery call about fraud detection' was read as 'discussed: fraud detection', so the
    question about the call was skipped and the recap was made up."""
    _fake_model(monkeypatch, {"recipient_name": "", "company": "", "discussed": "fraud detection", "next_step": "", "is_answer": True, "skip": False})
    out = ed.extract_email_details("write a follow-up email after our discovery call with a bank about fraud detection")
    assert out["email_type"] == et.FOLLOW_UP and out["discussed"] == ""
    assert "What you discussed" in ed.followup_message(out)


def test_call_details_the_user_actually_gives_are_kept(monkeypatch):
    _fake_model(monkeypatch, {"recipient_name": "Rohan Mehta", "company": "Zenith Bank", "discussed": "real-time fraud alerts and pilot scope",
                              "next_step": "a technical session", "is_answer": True, "skip": False})
    out = ed.extract_email_details("follow-up email to Rohan Mehta at Zenith Bank: we discussed real-time fraud alerts and pilot scope, next step is a technical session")
    assert out["discussed"] == "real-time fraud alerts and pilot scope" and out["next_step"] == "a technical session"
    assert not ed.needs_followup(out)


def test_in_a_reply_the_call_details_are_taken_as_given(monkeypatch):
    _fake_model(monkeypatch, {"recipient_name": "Rohan Mehta", "company": "Zenith Bank", "discussed": "fraud alerts", "is_answer": True, "skip": False})
    out = ed.extract_email_details("Rohan Mehta, Zenith Bank. Fraud alerts.", mode="reply")          # the answer to 'what did you discuss'
    assert out["discussed"] == "fraud alerts"


# ── the extraction prompt no longer takes a description for a name ───────────

def test_the_extraction_prompt_rejects_generic_descriptions_and_asks_for_the_new_details():
    s = ed._SYSTEM
    assert '"a bank"' in s and "NAME" in s and "job title only" in s
    for field in ("discussed", "next_step", "event_name", "event_when", "event_link", "topic"):
        assert f'"{field}"' in s
    assert "NEVER invent a name, role, company, date, link or ID" in s


# ── the email itself ─────────────────────────────────────────────────────────

class _Seen:
    system = user = ""


def _write(monkeypatch, details, template_text=""):
    def fake(system, user):
        _Seen.system, _Seen.user = system, user
        return {"subject": "S", "greeting": "Hi Sarah,", "body": "Body.", "cta": "C?", "sign_off": "Best,\nSomeone Else"}
    monkeypatch.setattr(ag, "_gemini_json", fake)
    token = ag._EMAIL_CTX.set({"details": details, "sender": {"name": "Asha Rao", "email": "asha@econz.net"}})
    try:
        template = ResolvedTemplate(template_type="email", is_available=bool(template_text), template_text=template_text)
        return ag._generate_email([], template, "", "BFSI", "fraud detection")
    finally:
        ag._EMAIL_CTX.reset(token)


def test_cold_outreach_and_an_unspecified_kind_use_the_original_prompt_unchanged(monkeypatch):
    for details in ({}, {"email_type": "cold_outreach"}):
        _write(monkeypatch, details)
        assert _Seen.system == ag._EMAIL_SYSTEM
        assert _Seen.user.startswith("Write a consultative sales outreach email for:")


def test_a_follow_up_has_its_own_shape_and_is_told_never_to_invent_an_attachment_or_other_clients(monkeypatch):
    out = _write(monkeypatch, {"email_type": "follow_up", "recipient_name": "Rohan Mehta", "company": "Zenith Bank",
                               "discussed": "real-time fraud alerts and the pilot scope", "next_step": "a technical session"},
                 template_text="## Template B: Follow-Up After Discovery Call or Demo ...")
    assert "THANKS AND RECAP" in _Seen.system and "HOW WE CAN HELP" in _Seen.system and "NEXT STEP" in _Seen.system
    assert "Never say anything is attached, enclosed or being sent" in _Seen.system and "similar organisations" in _Seen.system
    assert "Discussed: real-time fraud alerts and the pilot scope" in _Seen.user and "Agreed next step: a technical session" in _Seen.user
    assert _Seen.user.startswith("Write a follow-up email for:")
    assert 'Template B: Follow-Up After Discovery Call or Demo" in the guidance' in _Seen.user
    assert out["greeting"] == "Hi Rohan," and out["sign_off"] == "Best,\nAsha Rao\nasha@econz.net"      # the people are still the system's


def test_a_follow_up_without_the_call_details_is_told_not_to_make_them_up(monkeypatch):
    _write(monkeypatch, {"email_type": "follow_up", "company": "Zenith Bank"})
    assert "Discussed: not provided" in _Seen.user and "say nothing specific about what was said" in _Seen.user


def test_an_invite_carries_the_event_the_user_gave_and_is_short(monkeypatch):
    _write(monkeypatch, {"email_type": "event_invite", "recipient_name": "Meera Iyer", "company": "ShopNest",
                         "event_name": "AI Demand Forecasting for Retail", "event_when": "14 March, 3pm IST", "event_link": "https://example.com/reg"})
    assert "INVITATION email" in _Seen.system and "THE INVITE" in _Seen.system and "60-110 words" in _Seen.system
    assert "NEVER suggest, hint or ask whether they have been in touch before" in _Seen.system       # earlier contact is not made up
    for given in ("Event: AI Demand Forecasting for Retail", "Date and time: 14 March, 3pm IST", "Registration link: https://example.com/reg"):
        assert given in _Seen.user
    assert "Date, time and link: not provided" not in _Seen.user


def test_an_invite_without_a_date_or_link_is_told_not_to_guess_them(monkeypatch):
    _write(monkeypatch, {"email_type": "event_invite", "event_name": "Retail AI webinar"})
    assert "Date, time and link: not provided (do not guess them" in _Seen.user
    assert "never guessed" in _Seen.system and "reply for the details" in _Seen.system


def test_an_executive_note_is_a_point_of_view_with_a_soft_ask(monkeypatch):
    _write(monkeypatch, {"email_type": "exec_nurture", "recipient_role": "CIO", "company": "Zenith Bank", "topic": "cutting false positives in fraud alerts"})
    assert "EXECUTIVE-LEVEL NURTURE" in _Seen.system and "A POINT OF VIEW" in _Seen.system and "No pilot or sales-call push" in _Seen.system
    assert "Topic: cutting false positives in fraud alerts" in _Seen.user and "Role: CIO" in _Seen.user


# ── sentences the user never made true are removed, whatever the model wrote ─────────────────────────────────

def _drop(body, cta, kind, **details):
    out = ag._drop_unsupported_claims({"subject": "S", "greeting": "Hi,", "body": body, "cta": cta, "sign_off": "Best,"}, details, kind)
    return out["body"], out["cta"]


def test_an_invite_loses_the_earlier_conversation_the_model_made_up():
    body, cta = _drop("We're hosting a webinar on AI demand forecasting. I will send you the date and link.\n\n"
                      "Given our earlier conversation, I thought this would be relevant for you.", "Reply for the details.", "event_invite")
    assert body == "We're hosting a webinar on AI demand forecasting. I will send you the date and link." and "earlier" not in body
    assert cta == "Reply for the details."


def test_earlier_contact_the_user_mentioned_is_kept():
    body, _ = _drop("We're hosting a webinar.\n\nGiven our earlier conversation, this may help.", "Register.", "event_invite",
                    notes="we met at the Mumbai summit")
    assert "earlier conversation" in body


def test_a_follow_up_without_call_details_loses_the_agreement_and_the_promise_the_model_made_up():
    body, cta = _drop("Thank you for your time on our discovery call.\n\nEconz can help. As agreed, I will follow up with further information.",
                      "I will send a follow-up email shortly with additional details.", "follow_up", company="Zenith Bank")
    assert "As agreed" not in body and "Thank you for your time on our discovery call." in body
    assert cta == "Would a short call to agree the next step be useful?"


def test_a_follow_up_keeps_what_the_user_said_was_discussed_and_agreed():
    body, cta = _drop("Thanks for the call. As discussed, we will run the pilot scope session.", "Shall we confirm Thursday?", "follow_up",
                      discussed="the pilot scope", next_step="a scope session")
    assert "As discussed" in body and cta == "Shall we confirm Thursday?"


def test_an_attachment_or_other_clients_are_never_claimed_in_any_of_the_three():
    for kind in ("follow_up", "event_invite", "exec_nurture"):
        body, _ = _drop("Good to speak. I'm attaching a brief overview.\n\nSimilar institutions have approached this with Google Cloud. "
                        "Econz can help with real-time fraud analytics.", "Next step?", kind, discussed="fraud", next_step="x", event_name="e", topic="t")
        assert "attach" not in body and "Similar institutions" not in body and "real-time fraud analytics" in body


def test_a_cold_outreach_is_untouched_and_an_email_is_never_emptied():
    original = {"body": "I'm attaching an overview. Similar institutions agree.", "cta": "Call?"}
    assert ag._drop_unsupported_claims(dict(original), {}, "cold_outreach") == original
    assert ag._drop_unsupported_claims(dict(original), {}, "") == original
    only_bad = {"body": "I'm attaching an overview.", "cta": "Call?"}
    assert ag._drop_unsupported_claims(dict(only_bad), {}, "follow_up") == only_bad                # nothing left to send: keep, do not blank


def test_the_whole_generation_applies_the_guard_and_keeps_the_people_the_systems(monkeypatch):
    monkeypatch.setattr(ag, "_gemini_json", lambda s, u: {"subject": "S", "greeting": "Hi X,", "sign_off": "Best,\nNobody",
                        "body": "Thanks for the call.\n\nI'm attaching a brief overview of how similar institutions did this.", "cta": "As agreed, I will follow up."})
    token = ag._EMAIL_CTX.set({"details": {"email_type": "follow_up", "recipient_name": "Rohan Mehta"}, "sender": {"name": "Asha Rao"}})
    try:
        out = ag._generate_email([], ResolvedTemplate(template_type="email", is_available=False), "", "BFSI", "fraud")
    finally:
        ag._EMAIL_CTX.reset(token)
    assert out["body"] == "Thanks for the call." and out["cta"] == "Would a short call to agree the next step be useful?"
    assert out["greeting"] == "Hi Rohan," and "Asha Rao" in out["sign_off"]


def test_the_registration_link_the_user_gave_is_allowed_and_any_other_link_is_still_a_leak():
    from src.generation.content_agent.validator import check_content_for_citation_leaks as leaks
    mine = {"body": "Register here: https://example.com/reg.", "cta": "Register at https://example.com/reg"}
    assert leaks(mine) and not leaks(mine, allowed_urls=["https://example.com/reg"])                 # a trailing full stop is not part of the link
    assert not leaks(mine, allowed_urls=["HTTPS://EXAMPLE.COM/REG"])
    other = {"body": "Details at https://evil.example/x and https://example.com/reg"}
    assert leaks(other, allowed_urls=["https://example.com/reg"])                                    # a link the user did not give: still a leak
    assert leaks({"body": "see [FIN-001]"}, allowed_urls=["https://example.com/reg"])                # other artifacts are unaffected


def test_only_an_invite_with_a_link_lets_a_link_through(monkeypatch):
    seen = {}
    monkeypatch.setattr(ag, "_generate_with_retry", lambda kind, fn, args, industry, grounding_text="", allowed_urls=None, **kw: seen.update(u=allowed_urls) or {})
    for details, expected in (({"email_type": "event_invite", "event_link": "https://example.com/reg"}, ["https://example.com/reg"]),
                              ({"email_type": "event_invite"}, None), ({}, None)):
        token = ag._EMAIL_CTX.set({"details": details, "sender": {}})
        try:
            ag.ContentAgent._gen_email([], ResolvedTemplate(template_type="email", is_available=False), "q", "BFSI", "")
        finally:
            ag._EMAIL_CTX.reset(token)
        assert seen["u"] == expected


def test_what_the_user_typed_counts_as_a_source_for_the_figure_check(monkeypatch):
    seen = {}
    monkeypatch.setattr(ag, "_generate_with_retry", lambda kind, fn, args, industry, grounding_text="", **kw: seen.setdefault("g", grounding_text) or {})
    token = ag._EMAIL_CTX.set({"details": {"email_type": "event_invite", "event_name": "Webinar for 50 attendees", "skip": False}, "sender": {}})
    try:
        ag.ContentAgent._gen_email([], ResolvedTemplate(template_type="email", is_available=False), "q", "BFSI", "")
    finally:
        ag._EMAIL_CTX.reset(token)
    assert "Webinar for 50 attendees" in seen["g"]
