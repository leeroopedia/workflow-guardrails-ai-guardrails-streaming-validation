#!/usr/bin/env python3
"""Run streaming validation on an LLM response.

Executes the Guardrails streaming validation workflow: configures a
Guard with validators, invokes an LLM with stream=True, processes
validated chunks in real-time, and displays the results.

Usage:
    python scripts/run_streaming.py --model gpt-4o-mini --prompt "Write a short poem about nature"
    python scripts/run_streaming.py --config config/default.yaml --prompt "Explain quantum computing"
    python scripts/run_streaming.py --help

Environment:
    OPENAI_API_KEY: Required for OpenAI models.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from guardrails import Guard

from src.streaming.executor import StreamingValidationExecutor
from src.streaming.chunk_processor import ChunkResult
from src.utils.config import load_config
from src.utils.display import StreamDisplay

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model to use (e.g. gpt-4o-mini). Overrides config.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="The user prompt to send to the LLM.",
    )
    parser.add_argument(
        "--system",
        type=str,
        default=None,
        help="Optional system message for the LLM.",
    )
    parser.add_argument(
        "--no-status",
        action="store_true",
        help="Disable per-chunk validation status display.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Step 1: Load configuration
    config = load_config(args.config)
    llm_config = config.get("llm", {})
    streaming_config = config.get("streaming", {})

    model = args.model or llm_config.get("model", "gpt-4o-mini")

    # Step 2: Configure Guard with validators
    # For a simple run without Hub validators, create a plain Guard
    guard = Guard(name=config.get("guard", {}).get("name", "streaming-guard"))
    logger.info("Created guard (attach validators via config or programmatically)")

    # Step 3: Build messages
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})

    # Step 4: Execute streaming validation
    executor = StreamingValidationExecutor(guard)
    display = StreamDisplay(
        show_chunk_status=not args.no_status
        and streaming_config.get("show_chunk_status", True),
    )

    logger.info("Starting streaming validation with model=%s", model)

    all_passed = True
    for chunk in executor.run(model=model, messages=messages):
        display.display_chunk(
            text=chunk.validated_text,
            validation_passed=chunk.validation_passed,
            raw_text=chunk.raw_text,
        )
        if not chunk.validation_passed:
            all_passed = False

    # Step 5: Display summary
    result = executor.get_result()
    display.display_summary(
        total_passed=all_passed,
        raw_output=result.full_raw_output if result else None,
    )

    # Access guard history for detailed logs
    history = executor.get_guard_history()
    if history and len(history) > 0:
        logger.info("Guard history contains %d call(s)", len(history))

    if not all_passed:
        logger.warning("Some chunks failed validation")
        sys.exit(1)

    logger.info("Streaming validation completed successfully")


if __name__ == "__main__":
    main()
