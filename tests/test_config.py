"""Tests for configuration loading."""

import pytest
import tempfile
from pathlib import Path

from src.utils.config import load_config, _deep_merge


class TestLoadConfig:
    def test_load_default_config(self):
        config = load_config()
        assert "llm" in config
        assert "guard" in config
        assert "streaming" in config
        assert config["llm"]["model"] == "gpt-4o-mini"

    def test_load_custom_config(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("llm:\n  model: gpt-4\n  temperature: 0.5\n")
            f.flush()

            config = load_config(f.name)
            assert config["llm"]["model"] == "gpt-4"
            assert config["llm"]["temperature"] == 0.5

    def test_missing_config_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path.yaml")


class TestDeepMerge:
    def test_simple_merge(self):
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        result = _deep_merge(base, override)
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self):
        base = {"a": {"x": 1, "y": 2}, "b": 3}
        override = {"a": {"y": 99, "z": 100}}
        result = _deep_merge(base, override)
        assert result == {"a": {"x": 1, "y": 99, "z": 100}, "b": 3}

    def test_override_non_dict_with_dict(self):
        base = {"a": 1}
        override = {"a": {"nested": True}}
        result = _deep_merge(base, override)
        assert result == {"a": {"nested": True}}
