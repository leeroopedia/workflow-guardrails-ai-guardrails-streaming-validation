#!/usr/bin/env python3
"""Streaming validation with Hub validators example.

Demonstrates streaming validation using validators from Guardrails Hub.
Validators are applied incrementally as text chunks arrive, enabling
real-time detection of policy violations.

Prerequisites:
    pip install guardrails-ai openai
    guardrails hub install hub://guardrails/toxic_language
    export OPENAI_API_KEY="your-key"

Usage:
    python examples/streaming_with_validators.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from guardrails import Guard
from guardrails.types import OnFailAction


def main():
    # Step 1: Configure Guard with a streaming-compatible validator
    #
    # The ToxicLanguage validator supports streaming via its built-in
    # _chunking_function, which splits accumulated text at sentence
    # boundaries before validation.
    #
    # IMPORTANT: Do NOT use on_fail="reask" with streaming.
    # Supported on_fail actions: noop, exception, fix, filter, refrain

    guard = Guard(name="validated-streaming-guard")

    try:
        from guardrails.hub import ToxicLanguage

        guard.use(
            ToxicLanguage(
                threshold=0.5,
                validation_method="sentence",
                on_fail=OnFailAction.FIX,
            ),
            on="output",
        )
        print("Loaded ToxicLanguage validator from Hub")
    except ImportError:
        print(
            "ToxicLanguage validator not installed. "
            "Run: guardrails hub install hub://guardrails/toxic_language\n"
            "Continuing without validators for demonstration...\n"
        )

    # Step 2: Invoke with stream=True
    messages = [
        {"role": "system", "content": "You are a helpful writing assistant."},
        {
            "role": "user",
            "content": "Write a short, friendly message welcoming a new team member.",
        },
    ]

    stream = guard(
        model="gpt-4o-mini",
        messages=messages,
        stream=True,
        num_reasks=0,
    )

    # Step 3: Process validated chunks
    print("--- Streaming with Validation ---\n")
    chunk_count = 0
    failures = 0

    for outcome in stream:
        chunk_count += 1
        text = outcome.validated_output
        passed = outcome.validation_passed

        if not passed:
            failures += 1
            # The validator may have applied a fix action,
            # so validated_output could differ from raw_llm_output
            print(f"\n[VALIDATION FAILED on chunk {chunk_count}]")

        if text:
            sys.stdout.write(text)
            sys.stdout.flush()

    # Step 4: Handle results
    print(f"\n\n--- Summary ---")
    print(f"Total chunks: {chunk_count}")
    print(f"Validation failures: {failures}")
    print(f"Overall: {'PASSED' if failures == 0 else 'FAILED'}")

    # The full validated output is also available via guard history
    if guard.history and len(guard.history) > 0:
        last_call = guard.history.last
        if last_call.iterations:
            last_iter = last_call.iterations.last
            full_validated = last_iter.outputs.validation_response
            print(f"\nFull validated output:\n{full_validated}")


if __name__ == "__main__":
    main()
