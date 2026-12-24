import json
import os

import httpx
import pytest
from groq import AsyncGroq, Groq
from opentelemetry.sdk.logs import ReadableLogRecord
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import Meters, SpanAttributes
from opentelemetry.trace import StatusCode

GEN_AI_IS_STREAMING = SpanAttributes.GEN_AI_IS_STREAMING
GEN_AI_USAGE_TOTAL_TOKENS = SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS

MODEL = "llama3-8b-8192"
EXPECTED_SPAN_NAME = f"chat {MODEL}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_groq_span(spans):
    span = next((s for s in spans if s.name.startswith("chat ")), None)
    assert span is not None, f"No 'chat <model>' span found. Got: {[s.name for s in spans]}"
    return span


def _assert_otel_v2_span_attributes(span):
    """Assert the three core OTel 1.40 attributes are present on every span."""
    assert span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAIAttributes.GenAiProviderNameValues.GROQ.value
    assert span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == MODEL


# Attribute keys every gen_ai.client.token.usage data point must carry, whether
# the call was streamed or not. semconv marks gen_ai.operation.name required, and
# dashboards grouping by operation/request model silently drop streaming calls
# when those two keys are missing (the bug behind #4419's follow-up review).
EXPECTED_TOKEN_ATTRIBUTE_KEYS = frozenset(
    {
        GenAIAttributes.GEN_AI_PROVIDER_NAME,
        GenAIAttributes.GEN_AI_OPERATION_NAME,
        GenAIAttributes.GEN_AI_REQUEST_MODEL,
        GenAIAttributes.GEN_AI_RESPONSE_MODEL,
        GenAIAttributes.GEN_AI_TOKEN_TYPE,
    }
)


def _data_points(metrics_data, name):
    """All data points recorded so far for the named metric."""
    if metrics_data is None:
        return []
    for resource_metric in metrics_data.resource_metrics:
        for scope_metric in resource_metric.scope_metrics:
            for metric in scope_metric.metrics:
                if metric.name == name:
                    return list(metric.data.data_points)
    return []


def _assert_token_usage_attribute_parity(token_points):
    """Streaming and non-streaming token points must expose the same attribute keys."""
    assert token_points, "expected token usage data points"
    assert {frozenset(dict(p.attributes)) for p in token_points} == {EXPECTED_TOKEN_ATTRIBUTE_KEYS}


def assert_message_in_logs(log: ReadableLogRecord, event_name: str, expected_content: dict):
    assert log.log_record.event_name == event_name
    assert (
        log.log_record.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME)
        == GenAIAttributes.GenAiProviderNameValues.GROQ.value
    )

    if not expected_content:
        assert not log.log_record.body
    else:
        assert log.log_record.body
        assert dict(log.log_record.body) == expected_content


# ---------------------------------------------------------------------------
# Legacy mode (use_legacy_attributes=True)
# ---------------------------------------------------------------------------


@pytest.mark.vcr
def test_chat_legacy(instrument_legacy, groq_client, span_exporter, log_exporter, reader):
    groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
    )

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [EXPECTED_SPAN_NAME]
    groq_span = _get_groq_span(spans)

    _assert_otel_v2_span_attributes(groq_span)

    input_messages = json.loads(groq_span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["type"] == "text"
    assert input_messages[0]["parts"][0]["content"] == "Tell me a joke about opentelemetry"

    output_messages = json.loads(groq_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["finish_reason"] == "stop"
    assert output_messages[0]["parts"][0]["type"] == "text"
    assert output_messages[0]["parts"][0]["content"]

    assert groq_span.attributes.get(GEN_AI_IS_STREAMING) is False
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) > 0
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) > 0
    assert groq_span.attributes.get(GEN_AI_USAGE_TOTAL_TOKENS) > 0
    assert groq_span.attributes.get("gen_ai.response.id") == "chatcmpl-645691ff-34af-4d0f-a1c1-fe888f8685cc"

    metrics_data = reader.get_metrics_data()
    token_points = _data_points(metrics_data, Meters.LLM_TOKEN_USAGE)
    _assert_token_usage_attribute_parity(token_points)
    assert all(p.sum > 0 for p in token_points)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 0, "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_chat_with_events_with_content(instrument_with_content, groq_client, span_exporter, log_exporter):
    groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
    )

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [EXPECTED_SPAN_NAME]
    groq_span = _get_groq_span(spans)

    _assert_otel_v2_span_attributes(groq_span)

    assert groq_span.attributes.get(GEN_AI_IS_STREAMING) is False
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) > 0
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) > 0
    assert groq_span.attributes.get(GEN_AI_USAGE_TOTAL_TOKENS) > 0
    assert groq_span.attributes.get("gen_ai.response.id") == "chatcmpl-645691ff-34af-4d0f-a1c1-fe888f8685cc"

    finish_reasons = groq_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS)
    assert finish_reasons is not None
    assert "stop" in finish_reasons

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {"content": "Tell me a joke about opentelemetry"},
    )

    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {
            "content": "Here's a joke about OpenTelemetry:\n\nWhy did OpenTelemetry go to the doctor?\n\nBecause it "
            'was feeling a little "lost in the traces"!\n\nI hope that brings a trace to your eye!'
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_chat_with_events_with_no_content(instrument_with_no_content, groq_client, span_exporter, log_exporter):
    groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
    )

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [EXPECTED_SPAN_NAME]
    groq_span = _get_groq_span(spans)

    _assert_otel_v2_span_attributes(groq_span)

    assert groq_span.attributes.get(GEN_AI_IS_STREAMING) is False
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) > 0
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) > 0
    assert groq_span.attributes.get(GEN_AI_USAGE_TOTAL_TOKENS) > 0
    assert groq_span.attributes.get("gen_ai.response.id") == "chatcmpl-645691ff-34af-4d0f-a1c1-fe888f8685cc"

    finish_reasons = groq_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS)
    assert finish_reasons is not None
    assert "stop" in finish_reasons

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


# ---------------------------------------------------------------------------
# Async
# ---------------------------------------------------------------------------


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_chat_legacy(instrument_legacy, async_groq_client, span_exporter, log_exporter):
    await async_groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
    )

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [EXPECTED_SPAN_NAME]
    groq_span = _get_groq_span(spans)

    _assert_otel_v2_span_attributes(groq_span)

    input_messages = json.loads(groq_span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["type"] == "text"
    assert input_messages[0]["parts"][0]["content"] == "Tell me a joke about opentelemetry"

    output_messages = json.loads(groq_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["finish_reason"] == "stop"
    assert output_messages[0]["parts"][0]["type"] == "text"
    assert output_messages[0]["parts"][0]["content"]

    assert groq_span.attributes.get(GEN_AI_IS_STREAMING) is False
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) > 0
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) > 0
    assert groq_span.attributes.get(GEN_AI_USAGE_TOTAL_TOKENS) > 0
    assert groq_span.attributes.get("gen_ai.response.id") == "chatcmpl-ec0a74e9-df7f-4e91-aa09-e9618451f5c9"

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 0, "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_chat_with_events_with_content(
    instrument_with_content, async_groq_client, span_exporter, log_exporter
):
    await async_groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
    )

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [EXPECTED_SPAN_NAME]
    groq_span = _get_groq_span(spans)

    _assert_otel_v2_span_attributes(groq_span)

    assert groq_span.attributes.get(GEN_AI_IS_STREAMING) is False
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) > 0
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) > 0
    assert groq_span.attributes.get(GEN_AI_USAGE_TOTAL_TOKENS) > 0
    assert groq_span.attributes.get("gen_ai.response.id") == "chatcmpl-ec0a74e9-df7f-4e91-aa09-e9618451f5c9"

    finish_reasons = groq_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS)
    assert finish_reasons is not None
    assert "stop" in finish_reasons

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {"content": "Tell me a joke about opentelemetry"},
    )

    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {
            "content": "A joke about OpenTelemetry! Here's one:\n\nWhy did the OpenTelemetry agent go to therapy?\n\n"
            'Because it was struggling to "trace" its emotions and "span" its feelings of frustration!\n\n(Sorry, '
            'it\'s a bit of a " metrics"-al pun, but I hope it "counted" as a good joke!)'
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_chat_with_events_with_no_content(
    instrument_with_no_content, async_groq_client, span_exporter, log_exporter
):
    await async_groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
    )

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [EXPECTED_SPAN_NAME]
    groq_span = _get_groq_span(spans)

    _assert_otel_v2_span_attributes(groq_span)

    assert groq_span.attributes.get(GEN_AI_IS_STREAMING) is False
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) > 0
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) > 0
    assert groq_span.attributes.get(GEN_AI_USAGE_TOTAL_TOKENS) > 0
    assert groq_span.attributes.get("gen_ai.response.id") == "chatcmpl-ec0a74e9-df7f-4e91-aa09-e9618451f5c9"

    finish_reasons = groq_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS)
    assert finish_reasons is not None
    assert "stop" in finish_reasons

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


@pytest.mark.vcr
def test_chat_streaming_legacy(instrument_legacy, groq_client, span_exporter, log_exporter, reader):
    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        stream=True,
    )

    content = ""
    for chunk in response:
        if chunk.choices[0].delta.content is not None:
            content += chunk.choices[0].delta.content

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [EXPECTED_SPAN_NAME]
    groq_span = _get_groq_span(spans)

    _assert_otel_v2_span_attributes(groq_span)

    input_messages = json.loads(groq_span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    assert input_messages[0]["parts"][0]["content"] == "Tell me a joke about opentelemetry"

    output_messages = json.loads(groq_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["finish_reason"] == "stop"
    assert output_messages[0]["parts"][0]["content"] == content

    assert groq_span.attributes.get(GEN_AI_IS_STREAMING) is True
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 18
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 73
    assert groq_span.attributes.get(GEN_AI_USAGE_TOTAL_TOKENS) == 91

    # End-to-end regression for #4419: the instrumentor must actually hand the
    # histograms to the stream processors, so metrics come out of a real
    # instrumented call rather than out of processors built by the test itself.
    metrics_data = reader.get_metrics_data()
    token_points = _data_points(metrics_data, Meters.LLM_TOKEN_USAGE)
    _assert_token_usage_attribute_parity(token_points)
    assert {p.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE]: p.sum for p in token_points} == {
        "input": 18,
        "output": 73,
    }
    assert _data_points(metrics_data, Meters.LLM_OPERATION_DURATION), "expected a duration data point"

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 0, "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_chat_streaming_with_events_with_content(instrument_with_content, groq_client, span_exporter, log_exporter):
    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        stream=True,
    )

    content = ""
    for chunk in response:
        if chunk.choices[0].delta.content is not None:
            content += chunk.choices[0].delta.content

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [EXPECTED_SPAN_NAME]
    groq_span = _get_groq_span(spans)

    _assert_otel_v2_span_attributes(groq_span)

    assert groq_span.attributes.get(GEN_AI_IS_STREAMING) is True
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 18
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 73
    assert groq_span.attributes.get(GEN_AI_USAGE_TOTAL_TOKENS) == 91

    finish_reasons = groq_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS)
    assert finish_reasons is not None
    assert "stop" in finish_reasons

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {"content": "Tell me a joke about opentelemetry"},
    )

    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {
            "content": "A joke about OpenTelemetry!\n\nWhy did the OpenTelemetry Span go to therapy?\n\nBecause it "
            'was feeling "traced" out and needed to "inject" some self-care into its life!\n\n(Sorry, it\'s a bit of '
            'a " instrumentation"-ally-challenged joke, but I hope it "exposes" a smile on your face!)'
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_chat_streaming_with_events_with_no_content(
    instrument_with_no_content, groq_client, span_exporter, log_exporter
):
    response = groq_client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
        stream=True,
    )

    content = ""
    for chunk in response:
        if chunk.choices[0].delta.content is not None:
            content += chunk.choices[0].delta.content

    spans = span_exporter.get_finished_spans()

    assert [span.name for span in spans] == [EXPECTED_SPAN_NAME]
    groq_span = _get_groq_span(spans)

    _assert_otel_v2_span_attributes(groq_span)

    assert groq_span.attributes.get(GEN_AI_IS_STREAMING) is True
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 18
    assert groq_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 73
    assert groq_span.attributes.get(GEN_AI_USAGE_TOTAL_TOKENS) == 91

    finish_reasons = groq_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS)
    assert finish_reasons is not None
    assert "stop" in finish_reasons

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


# ---------------------------------------------------------------------------
# One-shot iterables: telemetry must not empty them before the SDK sends them.
# The recorded response is replayed; the assertion is on the outgoing request.
# ---------------------------------------------------------------------------

TEXT = {"type": "text", "text": "hi"}
TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
SENT_MESSAGES = [
    {"role": "user", "content": [TEXT]},
    {"role": "assistant", "tool_calls": [TOOL_CALL]},
]


def _one_shot_messages():
    messages = [
        {"role": "user", "content": (part for part in [TEXT])},
        {"role": "assistant", "tool_calls": (call for call in [TOOL_CALL])},
    ]
    return (message for message in messages)


@pytest.mark.vcr
@pytest.mark.default_cassette("test_chat_legacy.yaml")
@pytest.mark.parametrize("instrumentation", ["instrument_legacy", "instrument_with_content"])
def test_one_shot_iterables_are_sent(request, instrumentation):
    request.getfixturevalue(instrumentation)
    sent = []
    http_client = httpx.Client(event_hooks={"request": [lambda r: sent.append(json.loads(r.content))]})
    client = Groq(api_key=os.environ["GROQ_API_KEY"], http_client=http_client)

    client.chat.completions.create(model=MODEL, messages=_one_shot_messages())

    assert sent[0]["messages"] == SENT_MESSAGES


def _late_bound_messages():
    for text in ("first", "second"):
        yield {"role": "user", "content": ({"type": "text", "text": text} for _ in range(1))}


def _reused_content_list():
    content = []
    for text in ("first", "second"):
        content[:] = [{"type": "text", "text": text}]
        yield {"role": "user", "content": content}


class _SharedIterator:
    """Iterable, but no iterator itself: every loop continues the same one."""

    def __init__(self, items):
        self._items = iter(items)

    def __iter__(self):
        return self._items


def _shared_iterator_messages():
    contents = [_SharedIterator([{"type": "text", "text": text}]) for text in ("first", "second")]
    return _SharedIterator([{"role": "user", "content": content} for content in contents])


def _reused_part_message():
    def parts():
        part = {"type": "text"}
        for text in ("first", "second"):
            part["text"] = text
            yield part

    return [{"role": "user", "content": parts()}]


@pytest.mark.vcr
@pytest.mark.default_cassette("test_chat_legacy.yaml")
@pytest.mark.parametrize(
    "make_messages", [_late_bound_messages, _reused_part_message, _reused_content_list, _shared_iterator_messages]
)
def test_one_shot_iterables_are_read_in_order(instrument_with_content, make_messages):
    sent = []
    http_client = httpx.Client(event_hooks={"request": [lambda r: sent.append(json.loads(r.content))]})
    client = Groq(api_key=os.environ["GROQ_API_KEY"], http_client=http_client)

    client.chat.completions.create(model=MODEL, messages=make_messages())

    texts = [part["text"] for message in sent[0]["messages"] for part in message["content"]]
    assert texts == ["first", "second"]


def _failing_messages():
    yield {"role": "user", "content": "hi"}
    raise ValueError("no more messages")


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_failing_iterable_is_recorded_on_the_span(instrument_legacy, span_exporter, is_async):
    with pytest.raises(ValueError, match="no more messages"):
        if is_async:
            await AsyncGroq(api_key="test").chat.completions.create(model=MODEL, messages=_failing_messages())
        else:
            Groq(api_key="test").chat.completions.create(model=MODEL, messages=_failing_messages())

    span = _get_groq_span(span_exporter.get_finished_spans())
    assert span.status.status_code == StatusCode.ERROR


@pytest.mark.vcr
@pytest.mark.default_cassette("test_async_chat_legacy.yaml")
@pytest.mark.asyncio
async def test_one_shot_iterables_are_sent_async(instrument_legacy, span_exporter):
    sent = []

    async def capture(r):
        sent.append(json.loads(r.content))

    http_client = httpx.AsyncClient(event_hooks={"request": [capture]})
    client = AsyncGroq(api_key=os.environ["GROQ_API_KEY"], http_client=http_client)

    await client.chat.completions.create(model=MODEL, messages=_one_shot_messages())

    assert sent[0]["messages"] == SENT_MESSAGES
    span = _get_groq_span(span_exporter.get_finished_spans())
    messages = json.loads(span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    assert [part["type"] for message in messages for part in message["parts"]] == ["text", "tool_call"]
