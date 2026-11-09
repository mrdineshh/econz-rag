import pytest


@pytest.fixture(autouse=True)
def _offline_understanding(monkeypatch):
    """Tests run without a language model, so message understanding defaults to the keyword rules.
    Tests of the model-first order set UNDERSTANDING_MODE=model themselves and fake the model."""
    monkeypatch.setenv("UNDERSTANDING_MODE", "rules")
    # Looking for capabilities to suggest as ideas takes model calls; tests of it switch it on and fake them.
    monkeypatch.setenv("CAPABILITY_IDEAS", "false")
    # Looking up reviewed answers reads the database; tests of that turn it on and use a temporary one.
    monkeypatch.setenv("REVIEW_GUIDANCE", "false")
