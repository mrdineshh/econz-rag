"""
tests/test_test_profiles.py

The test profiles (tests/conftest.py): the offline profile forces the keyword rules, and in every profile a real model
call is an error, so no test can silently depend on the network, a key or the model's mood.
"""
import os

import pytest

from tests import conftest as profiles


def test_a_real_model_call_in_a_test_is_an_error():
    from src.utils.gemini_client import get_gemini_client
    with pytest.raises(AssertionError, match="called the real model"):
        get_gemini_client().models.generate_content(model="m", contents="hello")
    with pytest.raises(AssertionError, match="called the real model"):
        get_gemini_client().models.embed_content(model="m", contents=["hello"])


@pytest.mark.skipif(profiles.PROFILE == "production", reason="checks the offline settings")
def test_the_offline_profile_forces_the_keyword_rules_and_switches_the_model_features_off():
    assert os.environ["UNDERSTANDING_MODE"] == "rules"
    assert os.environ["CAPABILITY_IDEAS"] == "false" and os.environ["REVIEW_GUIDANCE"] == "false"


@pytest.mark.skipif(profiles.PROFILE != "production", reason="checks the production settings")
def test_the_production_profile_leaves_the_settings_the_live_service_uses():
    from src.config import cfg
    assert cfg.UNDERSTANDING_MODE == "model" and cfg.CAPABILITY_IDEAS and cfg.REVIEW_GUIDANCE
