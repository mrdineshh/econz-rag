import os

import pytest

# Two profiles. "offline" (the default) forces the keyword-rule understanding and switches off the model-driven features,
# so most tests need no model. "production" (ECONZ_TEST_PROFILE=production) leaves the settings the live service uses
# (model-first understanding, capability ideas, reviewed guidance), so the same tests show what changes under them.
# In BOTH profiles a real model call is an error: a test that needs a model must fake it, or it would silently depend
# on the network, a key and the model's mood.
PROFILE = os.environ.get("ECONZ_TEST_PROFILE", "offline").strip().lower()


class _NoModelClient:
    """Stands in for the shared Gemini client: any use is a test that forgot to fake the model."""

    class _Models:
        def __getattr__(self, name):
            def _refuse(*args, **kwargs):
                raise AssertionError(
                    f"a test called the real model (models.{name}) without faking it. Fake the call, or use the "
                    "`allow_real_model` marker only for a test that is meant to reach the model.")
            return _refuse

    models = _Models()


def pytest_configure(config):
    config.addinivalue_line("markers", "allow_real_model: the test is meant to reach the real model (needs a key and the network)")
    config.addinivalue_line("markers", "offline_profile_only: the test relies on the offline settings (keyword-rule understanding, "
                                       "no ideas search, no reviewed guidance) and is not meaningful under the production profile")


@pytest.fixture(autouse=True)
def _test_profile(monkeypatch, request):
    if PROFILE == "production":
        for name in ("UNDERSTANDING_MODE", "CAPABILITY_IDEAS", "REVIEW_GUIDANCE", "FEEDBACK_LEARNING"):
            monkeypatch.delenv(name, raising=False)        # the live service's defaults
        if request.node.get_closest_marker("offline_profile_only"):
            pytest.skip("relies on the offline test settings")
    else:
        # Tests run without a language model, so message understanding defaults to the keyword rules.
        # Tests of the model-first order set UNDERSTANDING_MODE=model themselves and fake the model.
        monkeypatch.setenv("UNDERSTANDING_MODE", "rules")
        # Looking for capabilities to suggest as ideas takes model calls; tests of it switch it on and fake them.
        monkeypatch.setenv("CAPABILITY_IDEAS", "false")
        # Looking up reviewed answers reads the database; tests of that turn it on and use a temporary one.
        monkeypatch.setenv("REVIEW_GUIDANCE", "false")
        # Checking a user's written expectation searches the library and asks a model; tests of that fake both.
        monkeypatch.setenv("FEEDBACK_LEARNING", "false")


@pytest.fixture(autouse=True)
def _no_real_model(monkeypatch, request):
    if request.node.get_closest_marker("allow_real_model"):
        return
    import src.utils.gemini_client as gc
    # Claim verification by meaning needs the embedding service; tests of it pass a fake embedder. Everything else measures by wording.
    monkeypatch.setenv("CLAIM_VERIFY_SEMANTIC", "false")
    monkeypatch.setenv("CLAIM_VERIFY_JUDGE", "false")
    monkeypatch.setattr(gc, "_cached_client", _NoModelClient())
    monkeypatch.setattr(gc, "_cached_vertex_client", _NoModelClient())
    monkeypatch.delenv("SMART_RETRIEVAL", raising=False)      # tests of smart retrieval switch it on and fake the model


@pytest.fixture()
def legacy_style(monkeypatch):
    """Runs a test under ANSWER_STYLE=legacy: the earlier fixed layout, sales voice, plain-language rewrite and trimming limits (kept for rollback)."""
    monkeypatch.setenv("ANSWER_STYLE", "legacy")
