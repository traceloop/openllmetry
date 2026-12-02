"""together 2.x/3.x accepts any iterable for `messages`, `tools`, a message's
`content` and `tool_calls`. Recording the request must not exhaust a single-pass
iterator before the SDK reads it."""

import asyncio
import json

import pytest
from opentelemetry.instrumentation.together import WRAPPED_METHODS, _awrap, _Telemetry, _wrap
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

CHAT_METHOD = next(m for m in WRAPPED_METHODS if m["object"] == "ChatCompletions")
RESPONSE = {
    "id": "r",
    "model": "m",
    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "sunny"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
WEATHER_TOOL = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
}
TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
USER_CONTENT = [{"type": "text", "text": "Weather in Paris?"}]

EXPECTED_MESSAGES = [
    {"role": "user", "content": USER_CONTENT},
    {"role": "assistant", "content": None, "tool_calls": [TOOL_CALL]},
    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
]


def _single_pass_kwargs():
    """The request with every iterable field passed as a generator."""

    def messages():
        yield {"role": "user", "content": (part for part in USER_CONTENT)}
        yield {"role": "assistant", "content": None, "tool_calls": iter([TOOL_CALL])}
        yield {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}

    return {"model": "m", "messages": messages(), "tools": iter([WEATHER_TOOL])}


@pytest.fixture(params=["sync", "async"])
def is_async(request):
    return request.param == "async"


def _call(is_async, kwargs):
    """Runs the wrapper with content capture on and returns (what the SDK received,
    the finished span)."""
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    telemetry = _Telemetry(tracer_provider.get_tracer(__name__), None, None, None, None)
    received = []

    def provider_call(*args, **kwargs):
        # Read the inputs the way the SDK does: iterate everything.
        received.append(
            {
                "messages": [
                    {key: list(value) if key in ("content", "tool_calls") and value and not isinstance(value, str)
                     else value for key, value in message.items()}
                    for message in kwargs["messages"]
                ],
                "tools": list(kwargs.get("tools") or []),
            }
        )
        return RESPONSE

    if is_async:
        async def async_provider_call(*args, **kwargs):
            return provider_call(*args, **kwargs)

        asyncio.run(_awrap(telemetry, CHAT_METHOD)(async_provider_call, None, (), kwargs))
    else:
        _wrap(telemetry, CHAT_METHOD)(provider_call, None, (), kwargs)

    [span] = exporter.get_finished_spans()
    return received[0], span


def test_single_pass_inputs_reach_the_sdk_intact(is_async, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")

    received, span = _call(is_async, _single_pass_kwargs())

    assert received == {"messages": EXPECTED_MESSAGES, "tools": [WEATHER_TOOL]}
    # ...and telemetry recorded the same values.
    input_messages = json.loads(span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    assert input_messages == [
        {"role": "user", "parts": [{"type": "text", "content": "Weather in Paris?"}]},
        {"role": "assistant", "parts": [{"type": "tool_call", "name": "get_weather", "id": "call_1", "arguments": {}}]},
        {"role": "tool", "parts": [{"type": "tool_call_response", "id": "call_1", "response": "sunny"}]},
    ]
    assert json.loads(span.attributes[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS]) == [WEATHER_TOOL]


def test_list_inputs_are_passed_through_unchanged(is_async):
    messages = [{"role": "user", "content": USER_CONTENT}]
    tools = [WEATHER_TOOL]
    seen = []

    def provider_call(*args, **kwargs):
        seen.append(kwargs)
        return RESPONSE

    tracer_provider = TracerProvider()
    telemetry = _Telemetry(tracer_provider.get_tracer(__name__), None, None, None, None)
    kwargs = {"model": "m", "messages": messages, "tools": tools}
    if is_async:
        async def async_provider_call(*args, **kwargs):
            return provider_call(*args, **kwargs)

        asyncio.run(_awrap(telemetry, CHAT_METHOD)(async_provider_call, None, (), kwargs))
    else:
        _wrap(telemetry, CHAT_METHOD)(provider_call, None, (), kwargs)

    assert seen[0]["messages"] is messages
    assert seen[0]["messages"][0] is messages[0]
    assert seen[0]["tools"] is tools


def test_a_raising_input_generator_propagates_without_leaving_a_span_open(is_async):
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    telemetry = _Telemetry(tracer_provider.get_tracer(__name__), None, None, None, None)

    def messages():
        yield {"role": "user", "content": "hi"}
        raise ValueError("app generator failed")

    kwargs = {"model": "m", "messages": messages()}
    with pytest.raises(ValueError, match="app generator failed"):
        if is_async:
            async def async_provider_call(*args, **kwargs):
                return RESPONSE

            asyncio.run(_awrap(telemetry, CHAT_METHOD)(async_provider_call, None, (), kwargs))
        else:
            _wrap(telemetry, CHAT_METHOD)(lambda *args, **kwargs: RESPONSE, None, (), kwargs)

    assert exporter.get_finished_spans() == ()
