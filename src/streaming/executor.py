"""Streaming validation executor.

Orchestrates the end-to-end streaming validation workflow:
configuring a Guard, invoking the LLM with stream=True,
processing chunks, and collecting results.
"""

import logging
from typing import Any, Callable, Dict, Iterator, List, Optional

from guardrails import Guard
from guardrails.classes.validation_outcome import ValidationOutcome

from src.streaming.chunk_processor import ChunkProcessor, ChunkResult, StreamResult

logger = logging.getLogger(__name__)


class StreamingValidationExecutor:
    """Executes the full streaming validation pipeline.

    Wraps the Guard streaming call and chunk processing into a single
    interface. Handles LLM invocation with stream=True, iterates over
    ValidationOutcome chunks, and provides aggregated results.

    Args:
        guard: A configured Guard instance with validators attached.

    Example:
        >>> executor = StreamingValidationExecutor(guard)
        >>> for chunk in executor.run(
        ...     model="gpt-4o-mini",
        ...     messages=[{"role": "user", "content": "Write a poem"}],
        ... ):
        ...     print(chunk.validated_text)
        >>> result = executor.get_result()
    """

    def __init__(self, guard: Guard) -> None:
        self._guard = guard
        self._processor = ChunkProcessor()
        self._last_result: Optional[StreamResult] = None

    def run(
        self,
        model: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        llm_api: Optional[Callable] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Iterator[ChunkResult]:
        """Execute streaming validation and yield processed chunks.

        Calls the Guard with stream=True, which returns an iterator of
        ValidationOutcome objects. Each outcome is processed into a
        ChunkResult and yielded for real-time consumption.

        Args:
            model: The LLM model identifier (e.g. "gpt-4o-mini").
                Used if llm_api is not provided.
            messages: Chat messages to send to the LLM.
            llm_api: Optional LLM callable (e.g. litellm.completion).
                If not provided, the model string is used directly.
            metadata: Optional metadata dict passed to validators.
            **kwargs: Additional keyword arguments passed to the Guard call.

        Yields:
            ChunkResult for each validated chunk.

        Raises:
            ValueError: If neither model nor llm_api is provided.
            RuntimeError: If the LLM does not return a stream.
        """
        if model is None and llm_api is None:
            raise ValueError("Either 'model' or 'llm_api' must be provided.")

        if messages is None:
            raise ValueError("'messages' must be provided.")

        self._processor.reset()

        logger.info(
            "Starting streaming validation with model=%s, %d message(s)",
            model or "(custom llm_api)",
            len(messages),
        )

        # Invoke the Guard with stream=True
        # The Guard returns an Iterator[ValidationOutcome] when streaming
        stream: Iterator[ValidationOutcome] = self._guard(
            llm_api=llm_api,
            model=model,
            messages=messages,
            metadata=metadata or {},
            stream=True,
            num_reasks=0,  # Reasks not supported with streaming
            **kwargs,
        )

        # Process chunks through the ChunkProcessor
        yield from self._processor.process(stream)

        self._last_result = self._processor.get_result()

    def get_result(self) -> Optional[StreamResult]:
        """Get the result from the last streaming run.

        Returns:
            StreamResult from the most recent run, or None if
            run() has not been called.
        """
        return self._last_result

    def get_guard_history(self) -> Any:
        """Access the Guard's call history after streaming completes.

        The Guard maintains a history stack of all calls. After a
        streaming run completes, the last entry contains the full
        raw output, parsed output, and validation response.

        Returns:
            The Guard's history object.
        """
        return self._guard.history
