"""Recorded `stream=True` calls: the span covers the whole stream and gets the same
attributes, events and metrics as a non-streaming call."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics as GenAIMetrics
from opentelemetry.semconv_ai import Meters, SpanAttributes

from .conftest import TOGETHER_MAJOR, include_usage
from .helpers import (
    MODEL,
    PROMPT,
    _data_points,
    assert_common_span_attributes,
    assert_logs_in_span_context,
    assert_message_in_logs,
    assert_metrics,
    assert_no_content_attributes,
    get_single_span,
    input_messages,
    otel_finish_reason,
    output_messages,
)

CHAT = GenAIAttributes.GenAiOperationNameValues.CHAT.value
TEXT_COMPLETION = GenAIAttributes.GenAiOperationNameValues.TEXT_COMPLETION.value

requires_stream_object = pytest.mark.skipif(
    TOGETHER_MAJOR < 2, reason="together 1.x streams are plain generators"
)

# gpt-oss tool calls fail intermittently on Together, and always with
# tool_choice="required" ("Failed to process token 200012: Unexpected token
# 200012 while expecting start token 200006"), streaming or not: a Harmony
# format parsing error on Together's side. GLM calls the tool reliably.
TOOL_MODEL = "zai-org/GLM-5.3-Flash"

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def _joined(values):
    return "".join(value for value in values if value) or None


def streamed(chunks):
    """What the chunks of a single-choice stream add up to, in the shape of a
    non-streaming response, for the shared assertions."""
    choices = [choice for chunk in chunks for choice in chunk.choices or []]
    deltas = [choice.delta for choice in choices if getattr(choice, "delta", None)]
    finish_reasons = [choice.finish_reason for choice in choices if choice.finish_reason]
    # together 2.x/3.x text completion chunks may carry it on the chunk.
    finish_reasons += [chunk.finish_reason for chunk in chunks if getattr(chunk, "finish_reason", None)]
    usages = [chunk.usage for chunk in chunks if chunk.usage]
    choice = SimpleNamespace(
        finish_reason=finish_reasons[-1],
        text=_joined(getattr(choice, "text", None) for choice in choices),
        content=_joined(delta.content for delta in deltas),
        reasoning=_joined(
            getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None) for delta in deltas
        ),
    )
    return SimpleNamespace(
        id=chunks[0].id,
        model=chunks[0].model,
        choices=[choice],
        usage=usages[-1] if usages else None,
    )


def _chat_output_parts(choice):
    parts = []
    if choice.reasoning:
        parts.append({"type": "reasoning", "content": choice.reasoning})
    parts.append({"type": "text", "content": choice.content})
    return parts


def _completion_text(choice):
    # together 2.x/3.x sends the text in `text`; 1.x in `delta.content`.
    return choice.text or choice.content


# Chat


@pytest.mark.vcr
@pytest.mark.smoke
def test_together_chat_stream_legacy(instrument_legacy, caller, span_exporter, log_exporter, reader):
    chunks = caller.chat_stream(model=MODEL, messages=[{"role": "user", "content": PROMPT}], **include_usage())
    response = streamed(chunks)

    together_span = get_single_span(span_exporter, CHAT)
    assert_common_span_attributes(together_span, CHAT, response, streaming=True)
    assert input_messages(together_span) == [{"role": "user", "parts": [{"type": "text", "content": PROMPT}]}]
    choice = response.choices[0]
    assert output_messages(together_span) == [
        {"role": "assistant", "parts": _chat_output_parts(choice), "finish_reason": otel_finish_reason(choice)}
    ]
    assert_metrics(reader, CHAT, response)
    assert not log_exporter.get_finished_logs()


@pytest.mark.vcr
def test_together_chat_stream_with_events_with_content(
    instrument_with_content, caller, span_exporter, log_exporter, reader
):
    chunks = caller.chat_stream(model=MODEL, messages=[{"role": "user", "content": PROMPT}], **include_usage())
    response = streamed(chunks)

    together_span = get_single_span(span_exporter, CHAT)
    assert_common_span_attributes(together_span, CHAT, response, streaming=True)
    assert_no_content_attributes(together_span)
    assert_metrics(reader, CHAT, response)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2
    assert_logs_in_span_context(logs, together_span)
    assert_message_in_logs(logs[0], "gen_ai.user.message", {"content": PROMPT})
    assert_message_in_logs(
        logs[1],
        "gen_ai.choice",
        {
            "index": 0,
            "finish_reason": otel_finish_reason(response.choices[0]),
            "message": {"content": response.choices[0].content},
        },
    )


@pytest.mark.vcr
def test_together_chat_stream_with_events_with_no_content(
    instrument_with_no_content, caller, span_exporter, log_exporter, reader
):
    chunks = caller.chat_stream(model=MODEL, messages=[{"role": "user", "content": PROMPT}], **include_usage())
    response = streamed(chunks)

    together_span = get_single_span(span_exporter, CHAT)
    assert_common_span_attributes(together_span, CHAT, response, streaming=True)
    assert_no_content_attributes(together_span)
    assert_metrics(reader, CHAT, response)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2
    assert_logs_in_span_context(logs, together_span)
    assert_message_in_logs(logs[0], "gen_ai.user.message", {})
    assert_message_in_logs(
        logs[1],
        "gen_ai.choice",
        {"index": 0, "finish_reason": otel_finish_reason(response.choices[0]), "message": {}},
    )


@pytest.mark.vcr
def test_together_chat_stream_without_usage(instrument_legacy, caller, span_exporter, reader):
    # Together sends usage only when the request asks for it, and the
    # instrumentation doesn't change the request: the span and metrics get
    # everything but the token counts.
    chunks = caller.chat_stream(model=MODEL, messages=[{"role": "user", "content": PROMPT}])
    response = streamed(chunks)
    assert response.usage is None

    together_span = get_single_span(span_exporter, CHAT)
    attributes = together_span.attributes
    assert attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == response.id
    assert attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == response.model
    assert attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (otel_finish_reason(response.choices[0]),)
    assert attributes[SpanAttributes.GEN_AI_IS_STREAMING] is True
    assert output_messages(together_span)[0]["parts"] == _chat_output_parts(response.choices[0])
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS not in attributes
    assert GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS not in attributes

    assert not _data_points(reader, GenAIMetrics.GEN_AI_CLIENT_TOKEN_USAGE)
    assert len(_data_points(reader, GenAIMetrics.GEN_AI_CLIENT_OPERATION_DURATION)) == 1
    assert sum(point.value for point in _data_points(reader, Meters.LLM_GENERATION_CHOICES)) == 1


@pytest.mark.vcr
def test_together_chat_stream_tool_calls(instrument_legacy, caller, span_exporter, reader):
    chunks = caller.chat_stream(
        model=TOOL_MODEL,
        messages=[{"role": "user", "content": "What's the weather in Paris? Use the tool."}],
        tools=[WEATHER_TOOL],
        tool_choice="required",
        **include_usage(),
    )
    response = streamed(chunks)

    # The tool call arrives in deltas: the name once, the arguments in fragments.
    deltas = [
        tool_call
        for chunk in chunks
        for choice in chunk.choices or []
        for tool_call in getattr(choice.delta, "tool_calls", None) or []
    ]
    assert deltas
    name = next(_field(delta, "function")["name"] for delta in deltas if _field(delta, "function").get("name"))
    arguments = "".join(_field(delta, "function").get("arguments") or "" for delta in deltas)
    tool_call_id = next(_field_value(delta, "id") for delta in deltas if _field_value(delta, "id"))

    together_span = get_single_span(span_exporter, CHAT, model=TOOL_MODEL)
    assert_common_span_attributes(together_span, CHAT, response, streaming=True, model=TOOL_MODEL)
    assert otel_finish_reason(response.choices[0]) == "tool_call"
    [message] = output_messages(together_span)
    assert message["finish_reason"] == "tool_call"
    # GLM streams its reasoning before the tool call.
    assert message["parts"][0] == {"type": "reasoning", "content": response.choices[0].reasoning}
    assert [part for part in message["parts"] if part["type"] == "tool_call"] == [
        {"type": "tool_call", "id": tool_call_id, "name": name, "arguments": json.loads(arguments)}
    ]
    assert_metrics(reader, CHAT, response, model=TOOL_MODEL)


def _field_value(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _field(obj, key):
    value = _field_value(obj, key)
    if value is None:
        return {}
    return value if isinstance(value, dict) else value.model_dump()


@pytest.mark.vcr
def test_together_chat_stream_closed_early(instrument_legacy, caller, span_exporter, reader):
    # The app stops reading after the first chunk and closes the stream.
    create = caller.client.chat.completions.create
    kwargs = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT}], "stream": True}
    if caller.is_async:

        async def read_first_chunk():
            stream = await create(**kwargs)
            first = await stream.__anext__()
            await (stream.close() if TOGETHER_MAJOR >= 2 else stream.aclose())
            return first

        first = asyncio.run(read_first_chunk())
    else:
        stream = create(**kwargs)
        first = next(stream)
        stream.close()

    together_span = get_single_span(span_exporter, CHAT)
    assert together_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == first.id
    assert together_span.attributes[SpanAttributes.GEN_AI_IS_STREAMING] is True
    assert GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS not in together_span.attributes
    assert len(_data_points(reader, GenAIMetrics.GEN_AI_CLIENT_OPERATION_DURATION)) == 1


@requires_stream_object
@pytest.mark.vcr
def test_together_chat_stream_keeps_the_sdk_stream_interface(instrument_legacy, caller, span_exporter, reader):
    from together import AsyncStream, Stream

    create = caller.client.chat.completions.create
    kwargs = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT}], "stream": True}
    if caller.is_async:

        async def read():
            async with await create(**kwargs) as stream:
                assert isinstance(stream, AsyncStream)
                assert stream.response.status_code == 200
                return [chunk async for chunk in stream]

        chunks = asyncio.run(read())
    else:
        with create(**kwargs) as stream:
            assert isinstance(stream, Stream)
            assert stream.response.status_code == 200
            chunks = list(stream)

    together_span = get_single_span(span_exporter, CHAT)
    response = streamed(chunks)
    assert together_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == (
        otel_finish_reason(response.choices[0]),
    )
    assert output_messages(together_span)[0]["parts"] == _chat_output_parts(response.choices[0])


# Text completion


def _completion_output(response):
    choice = response.choices[0]
    return [
        {
            "role": "assistant",
            "parts": [{"type": "text", "content": _completion_text(choice)}],
            "finish_reason": otel_finish_reason(choice),
        }
    ]


@pytest.mark.vcr
def test_together_completion_stream_legacy(instrument_legacy, caller, span_exporter, log_exporter, reader):
    chunks = caller.completion_stream(model=MODEL, prompt=PROMPT, max_tokens=100, **include_usage())
    response = streamed(chunks)

    together_span = get_single_span(span_exporter, TEXT_COMPLETION)
    assert_common_span_attributes(together_span, TEXT_COMPLETION, response, streaming=True)
    assert input_messages(together_span) == [{"role": "user", "parts": [{"type": "text", "content": PROMPT}]}]
    assert output_messages(together_span) == _completion_output(response)
    assert_metrics(reader, TEXT_COMPLETION, response)
    assert not log_exporter.get_finished_logs()


@pytest.mark.vcr
def test_together_completion_stream_with_events_with_content(
    instrument_with_content, caller, span_exporter, log_exporter, reader
):
    chunks = caller.completion_stream(model=MODEL, prompt=PROMPT, max_tokens=100, **include_usage())
    response = streamed(chunks)

    together_span = get_single_span(span_exporter, TEXT_COMPLETION)
    assert_common_span_attributes(together_span, TEXT_COMPLETION, response, streaming=True)
    assert_no_content_attributes(together_span)
    assert_metrics(reader, TEXT_COMPLETION, response)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2
    assert_logs_in_span_context(logs, together_span)
    assert_message_in_logs(logs[0], "gen_ai.user.message", {"content": PROMPT})
    assert_message_in_logs(
        logs[1],
        "gen_ai.choice",
        {
            "index": 0,
            "finish_reason": otel_finish_reason(response.choices[0]),
            "message": {"content": _completion_text(response.choices[0])},
        },
    )


@pytest.mark.vcr
def test_together_completion_stream_with_events_with_no_content(
    instrument_with_no_content, caller, span_exporter, log_exporter, reader
):
    chunks = caller.completion_stream(model=MODEL, prompt=PROMPT, max_tokens=100, **include_usage())
    response = streamed(chunks)

    together_span = get_single_span(span_exporter, TEXT_COMPLETION)
    assert_common_span_attributes(together_span, TEXT_COMPLETION, response, streaming=True)
    assert_no_content_attributes(together_span)
    assert_metrics(reader, TEXT_COMPLETION, response)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2
    assert_logs_in_span_context(logs, together_span)
    assert_message_in_logs(logs[0], "gen_ai.user.message", {})
    assert_message_in_logs(
        logs[1],
        "gen_ai.choice",
        {"index": 0, "finish_reason": otel_finish_reason(response.choices[0]), "message": {}},
    )
