# OpenTelemetry Anthropic Instrumentation

<a href="https://pypi.org/project/opentelemetry-instrumentation-anthropic/">
    <img src="https://badge.fury.io/py/opentelemetry-instrumentation-anthropic.svg">
</a>

This library allows tracing Anthropic prompts and completions sent with the official [Anthropic library](https://github.com/anthropics/anthropic-sdk-python).

## Installation

```bash
pip install opentelemetry-instrumentation-anthropic
```

## Example usage

```python
from opentelemetry.instrumentation.anthropic import AnthropicInstrumentor

AnthropicInstrumentor().instrument()
```

## Anthropic SDK native tracing

anthropic >= 1.14 can emit its own span for every API request. Those spans carry the same token usage as the spans this instrumentation creates, so leaving both on counts each messages call twice.

`instrument()` therefore sets `ANTHROPIC_OPEN_TELEMETRY=false` if the variable is not already set, and removes it again on `uninstrument()`. The SDK reads it when a client is constructed, so call `instrument()` before creating clients.

What this means in practice:

- With native tracing off, the SDK emits no spans at all, not even for the endpoints this package doesn't instrument (`messages.batches`, `files`, `models`, `messages.count_tokens`, beta resources other than `beta.messages`, and the SDK's own tool and work spans). To keep them, set `ANTHROPIC_OPEN_TELEMETRY=true` and dedupe the messages spans downstream.
- A client created with an explicit `open_telemetry` option (`Anthropic(open_telemetry=...)` or `with_options(open_telemetry=...)`), even `{}`, ignores every `ANTHROPIC_OPEN_TELEMETRY*` variable. Such clients keep native tracing on unless you pass `open_telemetry=False` yourself.

## Privacy

**By default, this instrumentation logs prompts, completions, and embeddings to span attributes**. This gives you a clear visibility into how your LLM application is working, and can make it easy to debug and evaluate the quality of the outputs.

However, you may want to disable this logging for privacy reasons, as they may contain highly sensitive data from your users. You may also simply want to reduce the size of your traces.

To disable logging, set the `TRACELOOP_TRACE_CONTENT` environment variable to `false`.

```bash
TRACELOOP_TRACE_CONTENT=false
```
