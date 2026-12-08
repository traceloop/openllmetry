import json

import httpx
import ollama
import pytest
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


def _mock_chat_client(chunks):
    wire = "\n".join(json.dumps(chunk) for chunk in chunks)

    def reply(request):
        assert request.url.path == "/api/chat"
        return httpx.Response(
            200,
            headers={"content-type": "application/x-ndjson"},
            text=wire,
        )

    return ollama.Client(
        host="http://ollama.test",
        transport=httpx.MockTransport(reply),
        trust_env=False,
    )


def _tool_then_text_chunks():
    message = {
        "role": "assistant",
        "tool_calls": [
            {"function": {"name": "get_weather", "arguments": {"city": "London"}}}
        ],
    }
    return [
        {"model": "qwen3", "message": message, "done": False},
        {
            "model": "qwen3",
            "message": {"role": "assistant", "content": "Sunny"},
            "done": True,
        },
    ]


@pytest.mark.parametrize("explicit_null", [False, True])
def test_streaming_chat_tool_chunk_without_content(
    instrument_legacy, span_exporter, explicit_null
):
    chunks = _tool_then_text_chunks()
    if explicit_null:
        chunks[0]["message"]["content"] = None

    client = _mock_chat_client(chunks)
    contents = [
        chunk.message.content for chunk in client.chat(model="qwen3", stream=True)
    ]

    assert contents == [None, "Sunny"]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes.get(f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content")
        == "Sunny"
    )
    assert (
        spans[0].attributes.get(f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.0.name")
        == "get_weather"
    )
    assert (
        spans[0].attributes.get(
            f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.0.arguments"
        )
        == '{"city": "London"}'
    )


@pytest.mark.asyncio
async def test_async_streaming_chat_tool_chunk_without_content(
    instrument_legacy, span_exporter
):
    client = ollama.AsyncClient(
        host="http://ollama.test",
        transport=httpx.MockTransport(lambda request: httpx.Response(
            200,
            headers={"content-type": "application/x-ndjson"},
            text="\n".join(json.dumps(c) for c in _tool_then_text_chunks()),
        )),
        trust_env=False,
    )

    gen = await client.chat(model="qwen3", stream=True)
    contents = []
    async for chunk in gen:
        contents.append(chunk.message.content)

    assert contents == [None, "Sunny"]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert (
        spans[0].attributes.get(f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content")
        == "Sunny"
    )
    assert (
        spans[0].attributes.get(f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.0.name")
        == "get_weather"
    )
    assert (
        spans[0].attributes.get(
            f"{GenAIAttributes.GEN_AI_COMPLETION}.0.tool_calls.0.arguments"
        )
        == '{"city": "London"}'
    )


def test_streaming_chat_tool_chunk_emits_choice_event_with_tool_calls(
    instrument_with_content, log_exporter
):
    client = _mock_chat_client(_tool_then_text_chunks())
    contents = [
        chunk.message.content for chunk in client.chat(model="qwen3", stream=True)
    ]

    assert contents == [None, "Sunny"]

    logs = log_exporter.get_finished_logs()
    choice_events = [
        log.log_record for log in logs if log.log_record.event_name == "gen_ai.choice"
    ]
    assert len(choice_events) == 1
    assert choice_events[0].body["message"] == {"content": "Sunny"}
    assert choice_events[0].body["tool_calls"] == [
        {
            "id": "",
            "function": {
                "name": "get_weather",
                "arguments": {"city": "London"},
            },
            "type": "function",
        }
    ]
