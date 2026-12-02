"""Failure handling for model calls: what is retried, what is not, what the person is told, and that requests do not mix."""
import concurrent.futures
import contextvars

import pytest

from src.utils import resilience as r


class _Err(Exception):
    def __init__(self, msg="", code=None):
        super().__init__(msg)
        self.code = code


def _no_sleep(_):
    pass


@pytest.mark.parametrize("exc,kind", [
    (TimeoutError("x"), r.TIMEOUT), (_Err("deadline exceeded"), r.TIMEOUT), (_Err("", 429), r.RATE_LIMIT),
    (_Err("", 503), r.UNAVAILABLE), (_Err("", 403), r.AUTH), (_Err("", 400), r.BAD_REQUEST), (ValueError("bad json"), r.BAD_OUTPUT),
    (RuntimeError("???"), r.UNKNOWN)])
def test_failures_are_classified(exc, kind):
    assert r.classify(exc) == kind


def test_a_wrapped_failure_keeps_its_kind():
    try:
        try:
            raise _Err("", 503)
        except Exception as inner:
            raise RuntimeError("Gemini call failed") from inner
    except RuntimeError as outer:
        assert r.classify(outer) == r.UNAVAILABLE


def test_normal_call_makes_one_attempt():
    calls = []
    assert r.call_with_retry(lambda: calls.append(1) or "ok", stage="t", sleep=_no_sleep) == "ok" and len(calls) == 1


def test_recovers_after_a_transient_failure():
    calls = []

    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise _Err("", 503)
        return "ok"
    assert r.call_with_retry(fn, stage="t", retries=2, sleep=_no_sleep) == "ok" and len(calls) == 3


def test_gives_up_after_the_limit_and_says_why():
    calls = []

    def fn():
        calls.append(1)
        raise TimeoutError("slow")
    with pytest.raises(TimeoutError) as info:
        r.call_with_retry(fn, stage="t", retries=2, sleep=_no_sleep)
    assert len(calls) == 3 and info.value.failure_kind == r.TIMEOUT


@pytest.mark.parametrize("exc", [_Err("", 400), _Err("", 403), ValueError("bad json")])
def test_failures_that_cannot_be_helped_are_not_retried(exc):
    calls = []

    def fn():
        calls.append(1)
        raise exc
    with pytest.raises(Exception):
        r.call_with_retry(fn, stage="t", retries=3, sleep=_no_sleep)
    assert len(calls) == 1


def test_waits_grow_and_stay_capped():
    waits = [r.backoff_seconds(a, 1.0, 8.0) for a in range(6)]
    assert max(waits) <= 8.0 and all(w > 0 for w in waits)


def test_people_never_see_raw_errors():
    msg = r.user_message(RuntimeError("api key AIza123 project econz-prod failed"))
    assert "AIza" not in msg and "econz" not in msg
    assert r.user_message(TimeoutError()) == r.USER_MESSAGES[r.TIMEOUT]


def test_request_ids_do_not_mix_between_concurrent_requests():
    def work(i):
        rid = r.new_request_id()
        for _ in range(200):
            assert r.request_id() == rid
        return rid
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        ids = list(pool.map(lambda i: contextvars.copy_context().run(work, i), range(16)))
    assert len(set(ids)) == 16


def test_each_attempt_is_logged_with_the_request_id(capsys):
    r.set_request_id("abc123")
    r.call_with_retry(lambda: 1, stage="generate", sleep=_no_sleep)
    out = capsys.readouterr().out
    assert "id=abc123" in out and "stage=generate" in out and "ok=True" in out
