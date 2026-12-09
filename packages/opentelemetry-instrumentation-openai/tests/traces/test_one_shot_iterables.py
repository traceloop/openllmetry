"""Regression tests for #4537: generator/map messages and tools must reach the API intact."""

import json

import httpx
import openai
import pytest

from opentelemetry.instrumentation.openai.utils import TRACELOOP_TRACE_CONTENT
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as GenAIAttributes

MESSAGES = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "hi"},
]

TOOLS = [
    {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object"}},
    }
]

CHAT_RESPONSE = {
    "id": "chatcmpl-one-shot",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok"},
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

STREAM_BODY = (
    "".join(
        f"data: {json.dumps(chunk)}\n\n"
        for chunk in [
            {
                "id": "chatcmpl-one-shot",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}
                ],
            },
            {
                "id": "chatcmpl-one-shot",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
        ]
    )
    + "data: [DONE]\n\n"
).encode("utf-8")

ONE_SHOT = [
    pytest.param(lambda items: (item for item in items), id="generator"),
    pytest.param(lambda items: map(dict, items), id="map"),
]


@pytest.fixture
def received():
    return []


def _handler(received):
    def handler(request):
        body = json.loads(request.content)
        received.append(body)
        if body.get("stream"):
            return httpx.Response(200, content=STREAM_BODY, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=CHAT_RESPONSE)

    return handler


@pytest.fixture
def client(received):
    # No network and no API key: only the outgoing request body is under test.
    return openai.OpenAI(
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler(received))),
    )


@pytest.fixture
def async_client(received):
    return openai.AsyncOpenAI(
        api_key="test-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler(received))),
    )


def _input_messages(span_exporter):
    span = span_exporter.get_finished_spans()[-1]
    assert span.name == "openai.chat"
    return json.loads(span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])


def _assert_messages_sent_and_recorded(received, span_exporter):
    assert received[-1]["messages"] == MESSAGES
    assert [m["role"] for m in _input_messages(span_exporter)] == ["system", "user"]


def _assert_tools_sent_and_recorded(received, span_exporter):
    assert received[-1]["messages"] == MESSAGES
    assert received[-1]["tools"] == TOOLS
    span = span_exporter.get_finished_spans()[-1]
    assert "get_weather" in span.attributes[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS]


def _assert_message_events(received, log_exporter):
    assert received[-1]["messages"] == MESSAGES
    events = [log.log_record.event_name for log in log_exporter.get_finished_logs()]
    assert events[:2] == ["gen_ai.system.message", "gen_ai.user.message"]


TOOL_CALLS = [
    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
]

TOOL_CALL_MESSAGES = [
    {"role": "user", "content": "weather?"},
    {"role": "assistant", "tool_calls": TOOL_CALLS},
    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
]


def _tool_call_messages_with_generator():
    return [
        TOOL_CALL_MESSAGES[0],
        {"role": "assistant", "tool_calls": (t for t in TOOL_CALLS)},
        TOOL_CALL_MESSAGES[2],
    ]


def _reused_dict_messages():
    # Yields the same dict twice, changing it in between. Without instrumentation the
    # SDK copies each message as it reads it, so both states reach the API.
    message = {"role": "user", "content": "first"}
    yield message
    message["content"] = "second"
    yield message


def _raising_messages():
    yield MESSAGES[0]
    raise ValueError("user generator failed")


@pytest.mark.parametrize("one_shot", ONE_SHOT)
def test_chat_generator_messages_sent_intact(instrument_legacy, span_exporter, client, received, one_shot):
    client.chat.completions.create(model="gpt-4o-mini", messages=one_shot(MESSAGES))

    _assert_messages_sent_and_recorded(received, span_exporter)


@pytest.mark.asyncio
@pytest.mark.parametrize("one_shot", ONE_SHOT)
async def test_chat_generator_messages_sent_intact_async(
    instrument_legacy, span_exporter, async_client, received, one_shot
):
    await async_client.chat.completions.create(model="gpt-4o-mini", messages=one_shot(MESSAGES))

    _assert_messages_sent_and_recorded(received, span_exporter)


@pytest.mark.parametrize("one_shot", ONE_SHOT)
def test_chat_generator_tools_sent_intact(instrument_legacy, span_exporter, client, received, one_shot):
    client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES, tools=one_shot(TOOLS))

    _assert_tools_sent_and_recorded(received, span_exporter)


@pytest.mark.asyncio
@pytest.mark.parametrize("one_shot", ONE_SHOT)
async def test_chat_generator_tools_sent_intact_async(
    instrument_legacy, span_exporter, async_client, received, one_shot
):
    await async_client.chat.completions.create(model="gpt-4o-mini", messages=MESSAGES, tools=one_shot(TOOLS))

    _assert_tools_sent_and_recorded(received, span_exporter)


def test_chat_streaming_generator_messages_sent_intact(instrument_legacy, span_exporter, client, received):
    stream = client.chat.completions.create(
        model="gpt-4o-mini", messages=(m for m in MESSAGES), stream=True
    )
    for _ in stream:
        pass

    _assert_messages_sent_and_recorded(received, span_exporter)


@pytest.mark.asyncio
async def test_chat_streaming_generator_messages_sent_intact_async(
    instrument_legacy, span_exporter, async_client, received
):
    stream = await async_client.chat.completions.create(
        model="gpt-4o-mini", messages=(m for m in MESSAGES), stream=True
    )
    async for _ in stream:
        pass

    _assert_messages_sent_and_recorded(received, span_exporter)


def test_chat_parse_generator_messages_sent_intact(instrument_legacy, span_exporter, client, received):
    client.chat.completions.parse(model="gpt-4o-mini", messages=(m for m in MESSAGES))

    _assert_messages_sent_and_recorded(received, span_exporter)


@pytest.mark.asyncio
async def test_chat_parse_generator_messages_sent_intact_async(
    instrument_legacy, span_exporter, async_client, received
):
    await async_client.chat.completions.parse(model="gpt-4o-mini", messages=(m for m in MESSAGES))

    _assert_messages_sent_and_recorded(received, span_exporter)


def test_chat_raising_messages_generator_propagates(instrument_legacy, span_exporter, client, received):
    with pytest.raises(ValueError, match="user generator failed"):
        client.chat.completions.create(model="gpt-4o-mini", messages=_raising_messages())

    assert received == []
    assert span_exporter.get_finished_spans() == ()


@pytest.mark.asyncio
async def test_chat_raising_messages_generator_propagates_async(
    instrument_legacy, span_exporter, async_client, received
):
    with pytest.raises(ValueError, match="user generator failed"):
        await async_client.chat.completions.create(model="gpt-4o-mini", messages=_raising_messages())

    assert received == []
    assert span_exporter.get_finished_spans() == ()


def test_chat_list_messages_passed_through_unchanged(instrument_legacy, span_exporter, client, received):
    client.chat.completions.create(
        model="gpt-4o-mini", messages=MESSAGES, tools=tuple(TOOLS), functions=openai.NOT_GIVEN
    )
    assert "functions" not in received[-1]
    _assert_tools_sent_and_recorded(received, span_exporter)


def test_chat_generator_messages_sent_intact_content_off(
    instrument_legacy, span_exporter, client, received, monkeypatch
):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, "false")
    client.chat.completions.create(model="gpt-4o-mini", messages=(m for m in MESSAGES))
    assert received[-1]["messages"] == MESSAGES


@pytest.mark.parametrize("trace_content", ["true", "false"])
def test_chat_reused_dict_generator_keeps_each_yielded_state(
    instrument_legacy, span_exporter, client, received, monkeypatch, trace_content
):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, trace_content)
    client.chat.completions.create(model="gpt-4o-mini", messages=_reused_dict_messages())
    assert [m["content"] for m in received[-1]["messages"]] == ["first", "second"]


def test_chat_generator_tool_calls_sent_intact(instrument_legacy, span_exporter, client, received):
    client.chat.completions.create(model="gpt-4o-mini", messages=_tool_call_messages_with_generator())
    assert received[-1]["messages"] == TOOL_CALL_MESSAGES
    assert [m["role"] for m in _input_messages(span_exporter)] == ["user", "assistant", "tool"]


def test_chat_generator_tool_calls_sent_intact_with_events(instrument_with_content, log_exporter, client, received):
    client.chat.completions.create(model="gpt-4o-mini", messages=_tool_call_messages_with_generator())
    assert received[-1]["messages"] == TOOL_CALL_MESSAGES


@pytest.mark.asyncio
async def test_chat_list_messages_passed_through_unchanged_async(
    instrument_legacy, span_exporter, async_client, received
):
    await async_client.chat.completions.create(
        model="gpt-4o-mini", messages=MESSAGES, tools=tuple(TOOLS), functions=openai.NOT_GIVEN
    )
    assert "functions" not in received[-1]
    _assert_tools_sent_and_recorded(received, span_exporter)


@pytest.mark.asyncio
async def test_chat_generator_messages_sent_intact_content_off_async(
    instrument_legacy, span_exporter, async_client, received, monkeypatch
):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, "false")
    await async_client.chat.completions.create(model="gpt-4o-mini", messages=(m for m in MESSAGES))
    assert received[-1]["messages"] == MESSAGES


@pytest.mark.asyncio
@pytest.mark.parametrize("trace_content", ["true", "false"])
async def test_chat_reused_dict_generator_keeps_each_yielded_state_async(
    instrument_legacy, span_exporter, async_client, received, monkeypatch, trace_content
):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, trace_content)
    await async_client.chat.completions.create(model="gpt-4o-mini", messages=_reused_dict_messages())
    assert [m["content"] for m in received[-1]["messages"]] == ["first", "second"]


@pytest.mark.asyncio
async def test_chat_generator_tool_calls_sent_intact_async(instrument_legacy, span_exporter, async_client, received):
    await async_client.chat.completions.create(model="gpt-4o-mini", messages=_tool_call_messages_with_generator())
    assert received[-1]["messages"] == TOOL_CALL_MESSAGES
    assert [m["role"] for m in _input_messages(span_exporter)] == ["user", "assistant", "tool"]


@pytest.mark.asyncio
async def test_chat_generator_tool_calls_sent_intact_with_events_async(
    instrument_with_content, log_exporter, async_client, received
):
    await async_client.chat.completions.create(model="gpt-4o-mini", messages=_tool_call_messages_with_generator())
    assert received[-1]["messages"] == TOOL_CALL_MESSAGES


def test_chat_generator_messages_sent_intact_with_events(instrument_with_content, log_exporter, client, received):
    client.chat.completions.create(model="gpt-4o-mini", messages=(m for m in MESSAGES))

    _assert_message_events(received, log_exporter)


@pytest.mark.asyncio
async def test_chat_generator_messages_sent_intact_with_events_async(
    instrument_with_content, log_exporter, async_client, received
):
    await async_client.chat.completions.create(model="gpt-4o-mini", messages=(m for m in MESSAGES))

    _assert_message_events(received, log_exporter)
