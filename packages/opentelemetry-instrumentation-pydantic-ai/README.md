# OpenTelemetry Pydantic AI Instrumentation

<a href="https://pypi.org/project/opentelemetry-instrumentation-pydantic-ai/">
    <img src="https://badge.fury.io/py/opentelemetry-instrumentation-pydantic-ai.svg">
</a>

This library integrates [Pydantic AI](https://ai.pydantic.dev/)'s native OpenTelemetry instrumentation (`Agent.instrument_all()`) with OpenLLMetry's tracer configuration and semantic conventions.

It does **not** wrap `Agent.run`, `run_sync`, `run_stream`, or `iter`, avoiding duplicate lifecycle spans. Instead, it configures Pydantic AI's built-in attribute-mode instrumentation with your configured `TracerProvider` and attaches a lightweight `SpanProcessor` to fill in missing OpenLLMetry semantic-convention attributes.

## Installation

```bash
pip install opentelemetry-instrumentation-pydantic-ai
```

## Example usage

```python
from opentelemetry.instrumentation.pydantic_ai import PydanticAIInstrumentor

PydanticAIInstrumentor().instrument()
```

Or via `traceloop-sdk`:

```python
from traceloop.sdk import Traceloop
from traceloop.sdk.instruments import Instruments

Traceloop.init(instruments={Instruments.PYDANTIC_AI})
```

## Privacy

**By default, this instrumentation logs prompts, completions, and tool call arguments/results to span attributes.**

To disable content logging, export the `TRACELOOP_TRACE_CONTENT` environment variable before starting Python:

```bash
export TRACELOOP_TRACE_CONTENT=false
```

## Uninstrumentation

Calling `PydanticAIInstrumentor().uninstrument()` deactivates and removes the OpenLLMetry `SpanProcessor` and restores the previous `Agent.instrument_all(...)` setting (default `False`).
