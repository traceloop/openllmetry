import json

import pytest
from opentelemetry.instrumentation.mistralai import _parse_tool_calls
from opentelemetry.instrumentation.mistralai.utils import TRACELOOP_TRACE_CONTENT


@pytest.fixture
def trace_content(monkeypatch):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, "true")


class FakeToolCall:
    def __init__(self, payload):
        self._payload = payload

    def model_dump(self, mode="json"):
        return self._payload


def test_parse_tool_calls_from_models():
    calls = [
        FakeToolCall(
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
            }
        )
    ]

    parsed = _parse_tool_calls(calls)

    assert parsed == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
        }
    ]


def test_parse_tool_calls_from_dicts_fills_defaults():
    parsed = _parse_tool_calls([{"id": "call_2", "function": {"name": "lookup"}}])

    assert parsed == [{"id": "call_2", "type": "function", "function": {"name": "lookup", "arguments": ""}}]


def test_parse_tool_calls_empty():
    assert _parse_tool_calls(None) is None
    assert _parse_tool_calls([]) is None


class FakeDeltaFunction:
    def __init__(self, name=None, arguments=None):
        self.name = name
        self.arguments = arguments


class FakeDeltaToolCall:
    def __init__(self, index, id=None, name=None, arguments=None):
        self.index = index
        self.id = id
        self.function = FakeDeltaFunction(name, arguments)


def test_merge_streaming_tool_calls_builds_one_call_from_deltas():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(
        None,
        [FakeDeltaToolCall(0, id="call_1", name="get_weather", arguments='{"city"')],
    )
    merged = _merge_streaming_tool_calls(merged, [FakeDeltaToolCall(0, arguments=': "Paris"}')])

    assert merged == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
    ]


def test_merge_streaming_tool_calls_keeps_parallel_calls_separate():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(
        None,
        [
            FakeDeltaToolCall(0, id="call_1", name="first", arguments="{}"),
            FakeDeltaToolCall(1, id="call_2", name="second", arguments="{}"),
        ],
    )

    assert [call["id"] for call in merged] == ["call_1", "call_2"]


def test_merge_streaming_tool_calls_ignores_sdk_null_id():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(None, [FakeDeltaToolCall(0, id="call_1", name="f", arguments="{}")])
    # mistralai 1.9.x defaults an omitted id to the string "null".
    merged = _merge_streaming_tool_calls(merged, [FakeDeltaToolCall(0, id="null", arguments='{"a"')])

    assert merged[0]["id"] == "call_1"
    assert merged[0]["function"]["arguments"] == "{}" + '{"a"'


def test_merge_streaming_tool_calls_keeps_object_arguments():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(
        None, [FakeDeltaToolCall(0, id="call_1", name="f", arguments={"city": "Paris"})]
    )

    assert merged[0]["function"]["arguments"] == {"city": "Paris"}


def test_merge_streaming_tool_calls_keeps_object_against_later_fragment():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(
        None, [FakeDeltaToolCall(0, id="call_1", name="f", arguments={"city": "Paris"})]
    )
    # An object followed by a string fragment must keep the complete object,
    # not replace it with the fragment.
    merged = _merge_streaming_tool_calls(merged, [FakeDeltaToolCall(0, arguments='"}}')])

    assert merged[0]["function"]["arguments"] == {"city": "Paris"}


def test_merge_streaming_tool_calls_merges_object_deltas():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(
        None, [FakeDeltaToolCall(0, id="call_1", name="f", arguments={"city": "Paris"})]
    )
    merged = _merge_streaming_tool_calls(merged, [FakeDeltaToolCall(0, arguments={"unit": "celsius"})])

    assert merged[0]["function"]["arguments"] == {"city": "Paris", "unit": "celsius"}


def test_parse_tool_calls_keeps_empty_object_arguments():
    parsed = _parse_tool_calls([{"id": "call_3", "function": {"name": "lookup", "arguments": {}}}])

    assert parsed[0]["function"]["arguments"] == {}


def test_merge_streaming_tool_calls_keeps_empty_object_delta():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(None, [FakeDeltaToolCall(0, id="call_1", name="f", arguments={})])

    assert merged[0]["function"]["arguments"] == {}


# ---------------------------------------------------------------------------
# Regression tests for the streaming wrappers: the accumulators must keep
# calling _merge_streaming_tool_calls. If they stopped, these tests would fail,
# whereas calling the merge helper directly would not notice.
# ---------------------------------------------------------------------------

EXPECTED_MERGED_TOOL_CALLS = [
    {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    },
    {
        "id": "call_2",
        "type": "function",
        "function": {"name": "get_time", "arguments": '{"loc": "Berlin"}'},
    },
]


def _stream_with_split_tool_calls():
    """Two parallel tool calls, each with its arguments split mid-string."""
    from mistralai.models import (
        CompletionChunk,
        CompletionEvent,
        CompletionResponseStreamChoice,
        DeltaMessage,
        FunctionCall,
        ToolCall,
    )

    # Only the first delta carries role; later deltas omit it, as Mistral
    # streams do, so the accumulator must keep the first role.
    def event(tool_calls, finish_reason=None, role=None):
        delta_kwargs = {"tool_calls": tool_calls}
        if role is not None:
            delta_kwargs["role"] = role
        return CompletionEvent(
            data=CompletionChunk(
                id="tool-stream-id",
                model="mistral-large-latest",
                choices=[
                    CompletionResponseStreamChoice(
                        index=0,
                        delta=DeltaMessage(**delta_kwargs),
                        finish_reason=finish_reason,
                    )
                ],
            )
        )

    return [
        event(
            role="assistant",
            tool_calls=[
                ToolCall(
                    index=0,
                    id="call_1",
                    function=FunctionCall(name="get_weather", arguments='{"city"'),
                ),
                ToolCall(
                    index=1,
                    id="call_2",
                    function=FunctionCall(name="get_time", arguments='{"loc"'),
                ),
            ],
        ),
        event(
            [
                # Continuation deltas carry no name; the SDK model requires the
                # field, so an empty string stands in for the omitted value.
                ToolCall(index=0, function=FunctionCall(name="", arguments=': "Paris"}')),
                ToolCall(index=1, function=FunctionCall(name="", arguments=': "Berlin"}')),
            ]
        ),
        event(None, finish_reason="tool_calls"),
    ]


def _assert_legacy_tool_call_attributes(span_exporter):
    from opentelemetry.semconv._incubating.attributes import (
        gen_ai_attributes as GenAIAttributes,
    )

    attributes = span_exporter.get_finished_spans()[0].attributes
    # role arrives only on the first delta; the accumulator must keep it.
    assert attributes.get(f"{GenAIAttributes.GEN_AI_COMPLETION}.0.role") == "assistant"
    for call_index, expected in enumerate(EXPECTED_MERGED_TOOL_CALLS):
        call_prefix = f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.{call_index}"
        assert attributes.get(f"{call_prefix}.id") == expected["id"]
        assert attributes.get(f"{call_prefix}.name") == expected["function"]["name"]
        assert attributes.get(f"{call_prefix}.arguments") == expected["function"]["arguments"]


def _assert_choice_event_tool_calls(log_exporter):
    logs = log_exporter.get_finished_logs()
    assert len(logs) == 1, "the choice event was dropped"
    body = logs[0].log_record.body
    assert body["finish_reason"] == "tool_calls"
    assert body["tool_calls"] == EXPECTED_MERGED_TOOL_CALLS


def _stream_with_object_tool_call_arguments():
    """Two tool calls whose arguments arrive as dicts in a single delta."""
    from mistralai.models import (
        CompletionChunk,
        CompletionEvent,
        CompletionResponseStreamChoice,
        DeltaMessage,
        FunctionCall,
        ToolCall,
    )

    def event(tool_calls, finish_reason=None):
        return CompletionEvent(
            data=CompletionChunk(
                id="tool-stream-id",
                model="mistral-large-latest",
                choices=[
                    CompletionResponseStreamChoice(
                        index=0,
                        delta=DeltaMessage(tool_calls=tool_calls),
                        finish_reason=finish_reason,
                    )
                ],
            )
        )

    return [
        event(
            [
                ToolCall(
                    index=0,
                    id="call_1",
                    function=FunctionCall(name="get_weather", arguments={"city": "Paris"}),
                ),
                ToolCall(
                    index=1,
                    id="call_2",
                    function=FunctionCall(name="ping", arguments={}),
                ),
            ]
        ),
        event(None, finish_reason="tool_calls"),
    ]


def _assert_legacy_json_argument_attributes(span_exporter):
    from opentelemetry.semconv._incubating.attributes import (
        gen_ai_attributes as GenAIAttributes,
    )

    attributes = span_exporter.get_finished_spans()[0].attributes
    prefix = f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls"
    # The serializer must JSON-encode dict arguments for the legacy attribute.
    assert attributes.get(f"{prefix}.0.arguments") == json.dumps({"city": "Paris"})
    assert attributes.get(f"{prefix}.1.arguments") == json.dumps({})


def test_sync_streaming_wrapper_serialises_dict_tool_call_arguments(tracer_provider, span_exporter, trace_content):
    from opentelemetry.instrumentation.mistralai import _accumulate_streaming_response
    from opentelemetry.semconv_ai import LLMRequestTypeValues

    stream = _stream_with_object_tool_call_arguments()
    span = tracer_provider.get_tracer("test").start_span("mistralai.chat")
    events = list(_accumulate_streaming_response(span, None, LLMRequestTypeValues.CHAT, iter(stream)))
    assert len(events) == 2, "every event must still reach the caller"
    _assert_legacy_json_argument_attributes(span_exporter)


@pytest.mark.asyncio
async def test_async_streaming_wrapper_serialises_dict_tool_call_arguments(
    tracer_provider, span_exporter, trace_content
):
    from opentelemetry.instrumentation.mistralai import _aaccumulate_streaming_response
    from opentelemetry.semconv_ai import LLMRequestTypeValues

    async def stream():
        for event in _stream_with_object_tool_call_arguments():
            yield event

    span = tracer_provider.get_tracer("test").start_span("mistralai.chat")
    events = [e async for e in _aaccumulate_streaming_response(span, None, LLMRequestTypeValues.CHAT, stream())]
    assert len(events) == 2, "every event must still reach the caller"
    _assert_legacy_json_argument_attributes(span_exporter)


def test_sync_streaming_wrapper_merges_split_tool_calls_into_span_attributes(
    tracer_provider, span_exporter, trace_content
):
    from opentelemetry.instrumentation.mistralai import _accumulate_streaming_response
    from opentelemetry.semconv_ai import LLMRequestTypeValues

    stream = _stream_with_split_tool_calls()
    span = tracer_provider.get_tracer("test").start_span("mistralai.chat")
    events = list(_accumulate_streaming_response(span, None, LLMRequestTypeValues.CHAT, iter(stream)))
    assert len(events) == 3, "every event must still reach the caller"
    _assert_legacy_tool_call_attributes(span_exporter)


@pytest.mark.asyncio
async def test_async_streaming_wrapper_merges_split_tool_calls_into_span_attributes(
    tracer_provider, span_exporter, trace_content
):
    from opentelemetry.instrumentation.mistralai import _aaccumulate_streaming_response
    from opentelemetry.semconv_ai import LLMRequestTypeValues

    async def stream():
        for event in _stream_with_split_tool_calls():
            yield event

    span = tracer_provider.get_tracer("test").start_span("mistralai.chat")
    events = [e async for e in _aaccumulate_streaming_response(span, None, LLMRequestTypeValues.CHAT, stream())]
    assert len(events) == 3, "every event must still reach the caller"
    _assert_legacy_tool_call_attributes(span_exporter)


def test_sync_streaming_wrapper_emits_merged_tool_calls_in_choice_events(
    tracer_provider, log_exporter, logger_provider, trace_content, monkeypatch
):
    from opentelemetry.instrumentation.mistralai import _accumulate_streaming_response
    from opentelemetry.instrumentation.mistralai.config import Config
    from opentelemetry.semconv_ai import LLMRequestTypeValues

    monkeypatch.setattr(Config, "use_legacy_attributes", False)
    stream = _stream_with_split_tool_calls()
    span = tracer_provider.get_tracer("test").start_span("mistralai.chat")
    events = list(
        _accumulate_streaming_response(
            span,
            logger_provider.get_logger("test"),
            LLMRequestTypeValues.CHAT,
            iter(stream),
        )
    )
    assert len(events) == 3, "every event must still reach the caller"
    _assert_choice_event_tool_calls(log_exporter)


@pytest.mark.asyncio
async def test_async_streaming_wrapper_emits_merged_tool_calls_in_choice_events(
    tracer_provider, log_exporter, logger_provider, trace_content, monkeypatch
):
    from opentelemetry.instrumentation.mistralai import _aaccumulate_streaming_response
    from opentelemetry.instrumentation.mistralai.config import Config
    from opentelemetry.semconv_ai import LLMRequestTypeValues

    monkeypatch.setattr(Config, "use_legacy_attributes", False)

    async def stream():
        for event in _stream_with_split_tool_calls():
            yield event

    span = tracer_provider.get_tracer("test").start_span("mistralai.chat")
    events = [
        e
        async for e in _aaccumulate_streaming_response(
            span,
            logger_provider.get_logger("test"),
            LLMRequestTypeValues.CHAT,
            stream(),
        )
    ]
    assert len(events) == 3, "every event must still reach the caller"
    _assert_choice_event_tool_calls(log_exporter)
