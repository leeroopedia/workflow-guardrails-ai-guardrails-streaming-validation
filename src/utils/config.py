"""Configuration loading utilities.

Handles loading and merging YAML configuration files for the
streaming validation workflow.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "default.yaml"


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from a YAML file.

    Loads the default configuration and optionally merges with a
    user-provided configuration file.

    Args:
        config_path: Path to a YAML configuration file. If None,
            uses the default configuration.

    Returns:
        Merged configuration dictionary.

    Raises:
        FileNotFoundError: If the specified config file does not exist.
        yaml.YAMLError: If the config file is not valid YAML.
    """
    # Load defaults
    config = _load_yaml(DEFAULT_CONFIG_PATH)
    logger.debug("Loaded default config from %s", DEFAULT_CONFIG_PATH)

    # Merge with user config if provided
    if config_path is not None:
        user_path = Path(config_path)
        if not user_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        user_config = _load_yaml(user_path)
        config = _deep_merge(config, user_config)
        logger.info("Merged user config from %s", config_path)

    return config


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file and return its contents as a dictionary."""
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge two dictionaries. Values in override take precedence."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
