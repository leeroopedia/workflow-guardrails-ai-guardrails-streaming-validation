"""Tests for the ChunkProcessor."""

from unittest.mock import MagicMock

import pytest

from src.streaming.chunk_processor import ChunkProcessor, ChunkResult, StreamResult


def _make_outcome(validated_output: str, raw_llm_output: str, passed: bool):
    """Create a mock ValidationOutcome."""
    outcome = MagicMock()
    outcome.validated_output = validated_output
    outcome.raw_llm_output = raw_llm_output
    outcome.validation_passed = passed
    return outcome


class TestChunkProcessor:
    def test_process_single_chunk(self):
        processor = ChunkProcessor()
        outcomes = [_make_outcome("Hello ", "Hello ", True)]

        results = list(processor.process(iter(outcomes)))

        assert len(results) == 1
        assert results[0].validated_text == "Hello "
        assert results[0].validation_passed is True
        assert results[0].index == 0

    def test_process_multiple_chunks(self):
        processor = ChunkProcessor()
        outcomes = [
            _make_outcome("Hello ", "Hello ", True),
            _make_outcome("world!", "world!", True),
        ]

        results = list(processor.process(iter(outcomes)))

        assert len(results) == 2
        result = processor.get_result()
        assert result.full_validated_output == "Hello world!"
        assert result.all_passed is True
        assert result.total_chunks == 2

    def test_process_with_failure(self):
        processor = ChunkProcessor()
        outcomes = [
            _make_outcome("Good ", "Good ", True),
            _make_outcome("[filtered]", "Bad content", False),
            _make_outcome(" text.", " text.", True),
        ]

        results = list(processor.process(iter(outcomes)))

        assert len(results) == 3
        result = processor.get_result()
        assert result.all_passed is False
        assert results[1].validation_passed is False

    def test_empty_stream(self):
        processor = ChunkProcessor()
        results = list(processor.process(iter([])))

        assert len(results) == 0
        result = processor.get_result()
        assert result.total_chunks == 0
        assert result.all_passed is True

    def test_reset(self):
        processor = ChunkProcessor()
        outcomes = [_make_outcome("Hello", "Hello", True)]
        list(processor.process(iter(outcomes)))

        processor.reset()
        result = processor.get_result()

        assert result.total_chunks == 0
        assert result.full_validated_output == ""


class TestChunkResult:
    def test_attributes(self):
        result = ChunkResult(
            index=0,
            validated_text="test",
            raw_text="test",
            validation_passed=True,
        )
        assert result.index == 0
        assert result.validated_text == "test"
        assert result.validation_passed is True


class TestStreamResult:
    def test_defaults(self):
        result = StreamResult()
        assert result.chunks == []
        assert result.full_validated_output == ""
        assert result.all_passed is True
        assert result.total_chunks == 0
