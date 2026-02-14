"""Tests for the validator loader."""

import pytest

from src.validators.loader import (
    ON_FAIL_MAP,
    STREAMING_INCOMPATIBLE_ACTIONS,
    load_validators_from_config,
)


class TestLoadValidatorsFromConfig:
    def test_empty_config(self):
        config = {}
        specs = load_validators_from_config(config)
        assert specs == []

    def test_valid_validator_spec(self):
        config = {
            "validators": [
                {
                    "name": "toxic_language",
                    "hub_uri": "hub://guardrails/toxic_language",
                    "params": {"threshold": 0.5},
                    "on_fail": "fix",
                }
            ]
        }
        specs = load_validators_from_config(config)
        assert len(specs) == 1
        assert specs[0]["hub_uri"] == "hub://guardrails/toxic_language"
        assert specs[0]["on_fail"] == "fix"

    def test_missing_hub_uri(self):
        config = {
            "validators": [
                {"name": "test", "params": {}}
            ]
        }
        specs = load_validators_from_config(config)
        assert len(specs) == 0

    def test_reask_downgraded_to_noop(self):
        config = {
            "validators": [
                {
                    "hub_uri": "hub://guardrails/test",
                    "on_fail": "reask",
                }
            ]
        }
        specs = load_validators_from_config(config)
        assert len(specs) == 1
        assert specs[0]["on_fail"] == "noop"

    def test_default_on_fail_from_guard_config(self):
        config = {
            "guard": {"on_fail": "filter"},
            "validators": [
                {"hub_uri": "hub://guardrails/test"}
            ],
        }
        specs = load_validators_from_config(config)
        assert specs[0]["on_fail"] == "filter"


class TestOnFailMap:
    def test_all_expected_actions_present(self):
        expected = {"noop", "exception", "fix", "filter", "refrain"}
        assert set(ON_FAIL_MAP.keys()) == expected

    def test_streaming_incompatible(self):
        assert "reask" in STREAMING_INCOMPATIBLE_ACTIONS
