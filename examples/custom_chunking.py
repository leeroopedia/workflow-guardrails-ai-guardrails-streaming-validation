#!/usr/bin/env python3
"""Custom chunking strategy example.

Demonstrates how to create a validator with a custom _chunking_function
that controls how streaming text is split before validation. The default
strategy splits on sentence boundaries; this example shows how to
override it for paragraph-level validation.

Prerequisites:
    pip install guardrails-ai openai
    export OPENAI_API_KEY="your-key"

Usage:
    python examples/custom_chunking.py
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from guardrails import Guard
from guardrails.validator_base import (
    Validator,
    register_validator,
    PassResult,
    FailResult,
    ValidationResult,
)
from guardrails.types import OnFailAction


@register_validator(name="custom/paragraph_checker", data_type="string")
class ParagraphChecker(Validator):
    """A custom validator that validates text at paragraph boundaries.

    Instead of the default sentence-based chunking, this validator
    accumulates text until a paragraph break (double newline) is
    detected, then validates the complete paragraph.
    """

    def __init__(
        self,
        max_paragraph_length: int = 500,
        on_fail: OnFailAction = OnFailAction.NOOP,
        **kwargs: Any,
    ):
        super().__init__(
            on_fail=on_fail,
            max_paragraph_length=max_paragraph_length,
            **kwargs,
        )
        self._max_length = max_paragraph_length

    def _chunking_function(self, chunk: str) -> List[str]:
        """Custom chunking: split on paragraph boundaries.

        Returns an empty list if no complete paragraph is found yet,
        or [paragraph_text, remaining_text] when a paragraph boundary
        is detected.

        Args:
            chunk: Accumulated text from the stream so far.

        Returns:
            Empty list (need more text) or [validated_part, remainder].
        """
        # Look for double-newline paragraph boundaries
        if "\n\n" in chunk:
            parts = chunk.split("\n\n", 1)
            return [parts[0] + "\n\n", parts[1]]
        return []

    def _validate(self, value: Any, metadata: Dict[str, Any]) -> ValidationResult:
        """Validate a paragraph chunk.

        Checks that the paragraph does not exceed the maximum length.

        Args:
            value: The paragraph text to validate.
            metadata: Runtime metadata from the Guard call.

        Returns:
            PassResult or FailResult.
        """
        if isinstance(value, str) and len(value) > self._max_length:
            return FailResult(
                error_message=(
                    f"Paragraph exceeds {self._max_length} characters "
                    f"(got {len(value)})"
                ),
                fix_value=value[: self._max_length] + "...",
            )
        return PassResult()


def main():
    # Create a Guard with the custom paragraph-level validator
    guard = Guard(name="custom-chunking-guard")
    guard.use(
        ParagraphChecker(max_paragraph_length=300, on_fail=OnFailAction.FIX),
        on="output",
    )

    print("--- Streaming with Custom Paragraph-Level Chunking ---\n")

    stream = guard(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": (
                    "Write three short paragraphs about different planets. "
                    "Separate each paragraph with a blank line."
                ),
            },
        ],
        stream=True,
        num_reasks=0,
    )

    chunk_count = 0
    for outcome in stream:
        chunk_count += 1
        text = outcome.validated_output
        if text:
            sys.stdout.write(text)
            sys.stdout.flush()

    print(f"\n\n--- Done: {chunk_count} chunks processed ---")


if __name__ == "__main__":
    main()
