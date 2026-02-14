"""Guard creation and configuration for streaming validation.

Provides factory functions to create Guard instances configured for
streaming use cases, with validators attached and streaming-compatible
on-fail actions.
"""

import logging
from typing import Any, Dict, List, Optional

from guardrails import Guard
from guardrails.types import OnFailAction

from src.validators.loader import (
    ON_FAIL_MAP,
    load_validator,
    load_validators_from_config,
)

logger = logging.getLogger(__name__)


def create_streaming_guard(
    validators: Optional[List[Any]] = None,
    name: Optional[str] = None,
) -> Guard:
    """Create a Guard instance configured for streaming validation.

    Creates a Guard and attaches the provided validator instances.
    All validators should use streaming-compatible on-fail actions
    (not "reask").

    Args:
        validators: List of instantiated Validator objects to attach.
        name: Optional name for the Guard.

    Returns:
        A configured Guard ready for streaming calls.

    Example:
        >>> from guardrails.hub import ToxicLanguage
        >>> validator = ToxicLanguage(on_fail="fix")
        >>> guard = create_streaming_guard(validators=[validator])
    """
    guard = Guard(name=name)

    if validators:
        for validator in validators:
            guard = guard.use(validator, on="output")
            logger.info("Attached validator: %s", type(validator).__name__)

    logger.info(
        "Created streaming guard '%s' with %d validator(s)",
        name or "(unnamed)",
        len(validators or []),
    )
    return guard


def create_guard_from_config(config: Dict[str, Any]) -> Guard:
    """Create a Guard from a configuration dictionary.

    Reads the guard and validators sections of the config, loads
    validators from the Hub, and creates a fully configured Guard.

    Args:
        config: Configuration dictionary (loaded from YAML).

    Returns:
        A configured Guard ready for streaming calls.

    Raises:
        ImportError: If a required validator is not installed.
    """
    guard_config = config.get("guard", {})
    guard_name = guard_config.get("name", "streaming-guard")

    # Parse validator specifications from config
    validator_specs = load_validators_from_config(config)

    # Load and instantiate validators
    validators = []
    for spec in validator_specs:
        try:
            validator = load_validator(
                hub_uri=spec["hub_uri"],
                params=spec["params"],
                on_fail=spec["on_fail"],
            )
            validators.append(validator)
        except ImportError:
            logger.warning(
                "Skipping validator '%s' (not installed). "
                "Run: guardrails hub install %s",
                spec["hub_uri"],
                spec["hub_uri"],
            )

    return create_streaming_guard(validators=validators, name=guard_name)
