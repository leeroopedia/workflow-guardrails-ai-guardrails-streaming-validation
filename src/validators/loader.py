"""Validator loading and instantiation.

Loads validators from Guardrails Hub and instantiates them with
the specified parameters and on-fail actions.
"""

import logging
from typing import Any, Dict, List, Optional

from guardrails import Guard
from guardrails.types import OnFailAction

logger = logging.getLogger(__name__)

# Mapping from string names to OnFailAction enum values
ON_FAIL_MAP = {
    "noop": OnFailAction.NOOP,
    "exception": OnFailAction.EXCEPTION,
    "fix": OnFailAction.FIX,
    "filter": OnFailAction.FILTER,
    "refrain": OnFailAction.REFRAIN,
}

# On-fail actions that are NOT compatible with streaming
STREAMING_INCOMPATIBLE_ACTIONS = {"reask"}


def load_validator(
    hub_uri: str,
    params: Optional[Dict[str, Any]] = None,
    on_fail: str = "noop",
) -> Any:
    """Load and instantiate a single validator from Guardrails Hub.

    Args:
        hub_uri: The Hub URI for the validator
            (e.g. "hub://guardrails/toxic_language").
        params: Parameters to pass to the validator constructor.
        on_fail: The on-fail action. Must be one of: noop, exception,
            fix, filter, refrain. Note: "reask" is not supported with
            streaming validation.

    Returns:
        An instantiated Validator object.

    Raises:
        ValueError: If the on_fail action is incompatible with streaming.
        ImportError: If the validator cannot be loaded from the Hub.
    """
    if on_fail.lower() in STREAMING_INCOMPATIBLE_ACTIONS:
        raise ValueError(
            f"on_fail='{on_fail}' is not supported with streaming validation. "
            f"Supported actions: {', '.join(ON_FAIL_MAP.keys())}"
        )

    on_fail_action = ON_FAIL_MAP.get(on_fail.lower())
    if on_fail_action is None:
        raise ValueError(
            f"Unknown on_fail action: '{on_fail}'. "
            f"Supported: {', '.join(ON_FAIL_MAP.keys())}"
        )

    params = params or {}

    # Import validator from the hub
    # The hub install must have been done beforehand via:
    #   guardrails hub install <hub_uri>
    try:
        from guardrails.hub import install

        validator_module = install(hub_uri, quiet=True)
        # Get the validator class from the module exports
        export_name = validator_module.__validator_exports__[0]
        validator_cls = getattr(validator_module, export_name)
        validator = validator_cls(on_fail=on_fail_action, **params)
        logger.info("Loaded validator '%s' with on_fail=%s", hub_uri, on_fail)
        return validator
    except Exception as e:
        logger.warning(
            "Could not auto-load validator '%s': %s. "
            "Make sure it is installed via 'guardrails hub install %s'",
            hub_uri,
            e,
            hub_uri,
        )
        raise ImportError(
            f"Failed to load validator '{hub_uri}'. "
            f"Install it first: guardrails hub install {hub_uri}"
        ) from e


def load_validators_from_config(
    config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Load validators based on configuration.

    Parses the validators section of the config and returns a list of
    validator specifications that can be attached to a Guard.

    Args:
        config: The full configuration dictionary.

    Returns:
        A list of dicts, each with keys: 'hub_uri', 'params', 'on_fail'.
    """
    validators_config = config.get("validators", [])
    specs = []

    for v_config in validators_config:
        hub_uri = v_config.get("hub_uri")
        if not hub_uri:
            logger.warning("Validator config missing 'hub_uri', skipping: %s", v_config)
            continue

        on_fail = v_config.get("on_fail", config.get("guard", {}).get("on_fail", "noop"))

        if on_fail.lower() in STREAMING_INCOMPATIBLE_ACTIONS:
            logger.warning(
                "Validator '%s' has on_fail='%s' which is incompatible "
                "with streaming. Defaulting to 'noop'.",
                hub_uri,
                on_fail,
            )
            on_fail = "noop"

        specs.append(
            {
                "hub_uri": hub_uri,
                "params": v_config.get("params", {}),
                "on_fail": on_fail,
            }
        )

    return specs
