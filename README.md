# Guardrails Streaming Validation

> Validate LLM output in real-time as it streams, catching policy violations as they appear rather than after the full response completes.

## Overview

### What is this?

A workflow for applying Guardrails validation to streaming LLM responses. Instead of waiting for the entire LLM response to finish before checking it, this pipeline validates output incrementally as text chunks arrive. Text is accumulated and validated at sentence boundaries (or custom boundaries you define), enabling early detection of issues while maintaining the low-latency feel of streaming.

### Why use this?

When building applications that display LLM output progressively (chatbots, writing tools, code assistants), you typically face a choice: stream output for fast UX, or wait for the full response to validate it. This workflow removes that trade-off by validating chunks as they arrive. Toxic content, PII, or policy violations get caught mid-stream rather than after users have already seen the full response.

### When to use this?

Use this workflow when you need:

- Real-time validation of streaming LLM responses
- Low-latency user experiences that still enforce content policies
- Incremental detection of toxic language, PII, or custom rules
- Long-form content generation where waiting for completion would be too slow

**Example use cases:**
- Chatbots that filter harmful content as responses stream to users
- Writing assistants that enforce style guidelines on-the-fly
- Customer support bots with real-time PII detection
- Content generation pipelines with streaming quality checks

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (or any LiteLLM-supported provider)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-guardrails-ai-guardrails-streaming-validation.git
cd workflow-guardrails-ai-guardrails-streaming-validation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Set your LLM API key
export OPENAI_API_KEY="your-key-here"

# Run the simplest streaming example
python examples/basic_streaming.py

# Run with a custom prompt
python scripts/run_streaming.py --model gpt-4o-mini --prompt "Write a short poem about nature"
```

---

## Project Structure

```
workflow-guardrails-ai-guardrails-streaming-validation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default LLM, guard, and streaming settings
├── src/
│   ├── __init__.py
│   ├── guards/
│   │   ├── __init__.py
│   │   └── guard_factory.py      # Guard creation and configuration
│   ├── validators/
│   │   ├── __init__.py
│   │   └── loader.py             # Validator loading from Guardrails Hub
│   ├── streaming/
│   │   ├── __init__.py
│   │   ├── executor.py           # Streaming validation orchestrator
│   │   └── chunk_processor.py    # Chunk-level result processing
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML configuration loading
│       └── display.py            # Real-time console display
├── scripts/
│   ├── run_streaming.py          # Main CLI entry point (sync)
│   └── run_async_streaming.py    # Async streaming entry point
├── examples/
│   ├── basic_streaming.py        # Minimal streaming example
│   ├── streaming_with_validators.py  # Streaming with Hub validators
│   └── custom_chunking.py        # Custom chunking strategy example
└── tests/
    ├── __init__.py
    ├── test_chunk_processor.py
    ├── test_config.py
    └── test_validator_loader.py
```

**Why this structure?** The workflow is organized around its core responsibilities: guard configuration (`guards/`), validator management (`validators/`), and streaming execution (`streaming/`). This separation allows each concern to evolve independently — you can add new validators without touching the streaming logic, or swap the display layer without affecting validation. The `examples/` directory provides graduated learning from basic to advanced usage.

---

## Configuration

The workflow is configured via YAML files in `config/`. The default configuration is at `config/default.yaml`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `llm.model` | LLM model identifier | `gpt-4o-mini` |
| `llm.temperature` | LLM sampling temperature | `0.7` |
| `llm.max_tokens` | Maximum tokens to generate | `1024` |
| `guard.name` | Name for the Guard instance | `streaming-guard` |
| `guard.on_fail` | Default on-fail action for validators | `noop` |
| `streaming.show_chunk_status` | Show per-chunk pass/fail in output | `true` |
| `validators` | List of Hub validators to attach | See config file |

### On-Fail Actions

Streaming validation supports these on-fail actions:

| Action | Behavior | Streaming Compatible |
|--------|----------|---------------------|
| `noop` | Log failure, pass through unchanged | Yes |
| `fix` | Replace with validator-suggested fix | Yes |
| `filter` | Remove the failing content | Yes |
| `refrain` | Return empty output | Yes |
| `exception` | Raise an exception | Yes |
| `reask` | Re-prompt the LLM | **No** |

---

## Detailed Usage

### Step-by-Step Guide

The streaming validation workflow has four steps:

#### 1. Configure Guard with Validators

```python
from guardrails import Guard
from guardrails.hub import ToxicLanguage
from guardrails.types import OnFailAction

guard = Guard(name="my-guard")
guard.use(
    ToxicLanguage(threshold=0.5, on_fail=OnFailAction.FIX),
    on="output",
)
```

Install validators from the Hub first:
```bash
guardrails hub install hub://guardrails/toxic_language
```

#### 2. Invoke Guard with stream=True

```python
stream = guard(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Write a story"}],
    stream=True,
    num_reasks=0,  # Required: reasks not supported with streaming
)
```

The Guard returns an `Iterator[ValidationOutcome]` instead of a single result.

#### 3. Process Streamed Chunks

```python
for outcome in stream:
    print(outcome.validated_output, end="", flush=True)
```

Each `ValidationOutcome` chunk contains:
- `validated_output` — the validated text (may differ from raw if fix action applied)
- `raw_llm_output` — the original LLM text
- `validation_passed` — whether the chunk passed all validators

#### 4. Handle Results

```python
# After the stream completes, access the full history
last_call = guard.history.last
last_iter = last_call.iterations.last
full_output = last_iter.outputs.validation_response
```

### Advanced Options

```bash
# Use a custom config file
python scripts/run_streaming.py --config config/my_config.yaml --prompt "Hello"

# Disable per-chunk status indicators
python scripts/run_streaming.py --no-status --prompt "Write a poem"

# Run with async streaming
python scripts/run_async_streaming.py --model gpt-4o-mini --prompt "Hello"

# Enable debug logging
python scripts/run_streaming.py --verbose --prompt "Test prompt"
```

### Custom Chunking Strategy

By default, validators split text at sentence boundaries. Override `_chunking_function` for custom behavior:

```python
from guardrails.validator_base import Validator, register_validator

@register_validator(name="custom/my_validator", data_type="string")
class MyValidator(Validator):
    def _chunking_function(self, chunk: str) -> list[str]:
        # Split on paragraph boundaries instead of sentences
        if "\n\n" in chunk:
            parts = chunk.split("\n\n", 1)
            return [parts[0] + "\n\n", parts[1]]
        return []  # Not enough text accumulated yet
```

See `examples/custom_chunking.py` for a full working example.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all public function signatures.

---

## References

- [Guardrails AI Documentation](https://www.guardrailsai.com/docs)
- [Guardrails GitHub Repository](https://github.com/guardrails-ai/guardrails)
- [Guardrails Hub — Validator Registry](https://hub.guardrailsai.com)
- [LiteLLM — LLM Provider Abstraction](https://github.com/BerriAI/litellm)

---

## License

MIT
