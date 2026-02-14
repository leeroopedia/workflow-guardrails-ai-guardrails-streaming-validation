#!/usr/bin/env python3
"""Basic streaming validation example.

Demonstrates the simplest possible streaming validation workflow
with Guardrails. No Hub validators are required for this example.

Prerequisites:
    pip install guardrails-ai openai
    export OPENAI_API_KEY="your-key"

Usage:
    python examples/basic_streaming.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from guardrails import Guard


def main():
    # Step 1: Configure a Guard (no validators for basic demo)
    guard = Guard(name="basic-streaming-guard")

    # Step 2: Invoke with stream=True
    # The Guard wraps the LLM call and returns a streaming generator
    stream = guard(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Write a short paragraph about the ocean."},
        ],
        stream=True,
        num_reasks=0,  # Reasks not supported with streaming
    )

    # Step 3: Process each validated chunk as it arrives
    print("--- Streaming Output ---\n")
    for outcome in stream:
        text = outcome.validated_output
        if text:
            sys.stdout.write(text)
            sys.stdout.flush()

    # Step 4: Check results via guard history
    print("\n\n--- Results ---")
    if guard.history and len(guard.history) > 0:
        last_call = guard.history.last
        print(f"Call ID: {last_call.id}")
        if last_call.iterations:
            last_iter = last_call.iterations.last
            raw = last_iter.outputs.raw_output or ""
            validated = last_iter.outputs.validation_response or ""
            print(f"Raw output length: {len(raw)}")
            print(f"Validated output length: {len(str(validated))}")


if __name__ == "__main__":
    main()
