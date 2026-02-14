"""Real-time streaming display utilities.

Provides formatted console output for streaming validation results,
showing validated chunks as they arrive.
"""

import logging
import sys
from typing import Optional

from rich.console import Console
from rich.text import Text

logger = logging.getLogger(__name__)


class StreamDisplay:
    """Displays streaming validation output in the terminal.

    Renders validated text chunks to the console in real-time,
    with optional status indicators for validation results.

    Args:
        show_chunk_status: Whether to display validation pass/fail
            indicators alongside each chunk.
        use_color: Whether to use colored output. Defaults to True.
    """

    def __init__(
        self, show_chunk_status: bool = True, use_color: bool = True
    ) -> None:
        self._show_chunk_status = show_chunk_status
        self._console = Console(force_terminal=use_color)
        self._chunk_count = 0
        self._total_chars = 0

    def display_chunk(
        self,
        text: str,
        validation_passed: bool,
        raw_text: Optional[str] = None,
    ) -> None:
        """Display a single validated chunk.

        Args:
            text: The validated output text to display.
            validation_passed: Whether the chunk passed validation.
            raw_text: The original raw text before validation (for comparison).
        """
        self._chunk_count += 1
        self._total_chars += len(text) if text else 0

        if text is None:
            return

        if self._show_chunk_status:
            status = "[green]PASS[/green]" if validation_passed else "[red]FAIL[/red]"
            self._console.print(
                f"[dim]chunk {self._chunk_count}[/dim] [{status}] ",
                end="",
            )

        # Write the validated text directly for streaming feel
        sys.stdout.write(text)
        sys.stdout.flush()

        if self._show_chunk_status:
            sys.stdout.write("\n")
            sys.stdout.flush()

    def display_summary(
        self, total_passed: bool, raw_output: Optional[str] = None
    ) -> None:
        """Display a summary after the stream completes.

        Args:
            total_passed: Whether overall validation passed.
            raw_output: The complete raw LLM output.
        """
        self._console.print()
        self._console.print("[bold]--- Stream Complete ---[/bold]")
        self._console.print(f"  Chunks processed: {self._chunk_count}")
        self._console.print(f"  Total characters: {self._total_chars}")

        status_text = (
            "[bold green]PASSED[/bold green]"
            if total_passed
            else "[bold red]FAILED[/bold red]"
        )
        self._console.print(f"  Validation status: {status_text}")

    def reset(self) -> None:
        """Reset display counters for a new stream."""
        self._chunk_count = 0
        self._total_chars = 0
