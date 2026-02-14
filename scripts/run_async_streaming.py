#!/usr/bin/env python3
"""Run async streaming validation on an LLM response.

Demonstrates the async variant of streaming validation using
AsyncGuard. Suitable for integration into async web frameworks
(FastAPI, aiohttp) or other async applications.

Usage:
    python scripts/run_async_streaming.py --model gpt-4o-mini --prompt "Write a haiku"
    python scripts/run_async_streaming.py --help

Environment:
    OPENAI_API_KEY: Required for OpenAI models.
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from guardrails import AsyncGuard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def run_async_streaming(
    model: str, prompt: str, system: str | None = None
) -> None:
    """Execute async streaming validation.

    Args:
        model: The LLM model identifier.
        prompt: The user prompt.
        system: Optional system message.
    """
    # Step 1: Create an AsyncGuard
    guard = AsyncGuard(name="async-streaming-guard")
    logger.info("Created async guard")

    # Step 2: Build messages
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    # Step 3: Invoke with stream=True (async)
    logger.info("Starting async streaming validation with model=%s", model)

    stream = await guard(
        model=model,
        messages=messages,
        stream=True,
        num_reasks=0,
    )

    # Step 4: Process chunks asynchronously
    chunk_count = 0
    all_passed = True

    async for outcome in stream:
        chunk_count += 1
        text = outcome.validated_output or ""
        passed = outcome.validation_passed

        if not passed:
            all_passed = False

        # Display in real-time
        status = "PASS" if passed else "FAIL"
        sys.stdout.write(f"[chunk {chunk_count} {status}] {text}\n")
        sys.stdout.flush()

    # Step 5: Summary
    print(f"\n--- Async Stream Complete ---")
    print(f"  Chunks: {chunk_count}")
    print(f"  All passed: {all_passed}")

    # Access history
    if guard.history and len(guard.history) > 0:
        last_call = guard.history.last
        if last_call and last_call.iterations:
            last_iter = last_call.iterations.last
            if last_iter:
                logger.info(
                    "Full raw output length: %d",
                    len(last_iter.outputs.raw_output or ""),
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="LLM model to use (default: gpt-4o-mini)",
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
    args = parser.parse_args()

    asyncio.run(run_async_streaming(args.model, args.prompt, args.system))


if __name__ == "__main__":
    main()
