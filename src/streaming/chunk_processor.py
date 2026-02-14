"""Chunk processing for streaming validation results.

Processes individual ValidationOutcome chunks yielded by the Guard
streaming pipeline, tracking validation state and accumulating results.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Iterator, List, Optional

from guardrails.classes.validation_outcome import ValidationOutcome

logger = logging.getLogger(__name__)


@dataclass
class ChunkResult:
    """A processed chunk from the streaming validation pipeline.

    Attributes:
        index: The chunk sequence number.
        validated_text: The validated output text for this chunk.
        raw_text: The raw LLM output text for this chunk.
        validation_passed: Whether validation passed for this chunk.
    """

    index: int
    validated_text: Optional[str]
    raw_text: Optional[str]
    validation_passed: bool


@dataclass
class StreamResult:
    """Aggregated result from a complete streaming validation run.

    Attributes:
        chunks: All processed chunks from the stream.
        full_validated_output: The complete validated output text.
        full_raw_output: The complete raw LLM output text.
        all_passed: Whether all chunks passed validation.
        total_chunks: Total number of chunks processed.
    """

    chunks: List[ChunkResult] = field(default_factory=list)
    full_validated_output: str = ""
    full_raw_output: str = ""
    all_passed: bool = True
    total_chunks: int = 0


class ChunkProcessor:
    """Processes streaming validation chunks into structured results.

    Iterates over the ValidationOutcome generator from Guard streaming,
    tracking each chunk's validation status and accumulating the full
    validated output.

    Example:
        >>> processor = ChunkProcessor()
        >>> for chunk_result in processor.process(stream_generator):
        ...     print(chunk_result.validated_text, chunk_result.validation_passed)
        >>> summary = processor.get_result()
        >>> print(summary.all_passed)
    """

    def __init__(self) -> None:
        self._result = StreamResult()
        self._chunk_index = 0

    def process(
        self, stream: Iterator[ValidationOutcome]
    ) -> Iterator[ChunkResult]:
        """Process a stream of ValidationOutcome objects.

        Yields ChunkResult objects for each chunk, and accumulates
        the full result for later retrieval via get_result().

        Args:
            stream: An iterator of ValidationOutcome objects from
                Guard.__call__(stream=True).

        Yields:
            ChunkResult for each processed chunk.
        """
        for outcome in stream:
            chunk_result = ChunkResult(
                index=self._chunk_index,
                validated_text=outcome.validated_output,
                raw_text=outcome.raw_llm_output,
                validation_passed=outcome.validation_passed,
            )

            # Track overall state
            if not outcome.validation_passed:
                self._result.all_passed = False

            self._result.chunks.append(chunk_result)
            self._chunk_index += 1

            logger.debug(
                "Chunk %d: passed=%s, text_len=%d",
                chunk_result.index,
                chunk_result.validation_passed,
                len(chunk_result.validated_text) if chunk_result.validated_text else 0,
            )

            yield chunk_result

        # Assemble the full output from all chunks
        validated_parts = [
            c.validated_text for c in self._result.chunks if c.validated_text
        ]
        raw_parts = [c.raw_text for c in self._result.chunks if c.raw_text]

        self._result.full_validated_output = "".join(validated_parts)
        self._result.full_raw_output = raw_parts[-1] if raw_parts else ""
        self._result.total_chunks = self._chunk_index

        logger.info(
            "Stream complete: %d chunks, all_passed=%s",
            self._result.total_chunks,
            self._result.all_passed,
        )

    def get_result(self) -> StreamResult:
        """Get the aggregated result after processing completes.

        Returns:
            StreamResult with the full validated output and metadata.
        """
        return self._result

    def reset(self) -> None:
        """Reset the processor for a new stream."""
        self._result = StreamResult()
        self._chunk_index = 0
