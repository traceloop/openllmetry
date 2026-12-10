"""Streamed model and id must not be overwritten by empty values from later chunks."""

import json

import httpx
import openai
import pytest
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as GenAIAttributes

USAGE = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}


def _sse(chunks):
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return (body + "data: [DONE]\n\n").encode("utf-8")


# Some OpenAI-compatible providers send model and id only on the first chunk
# and leave them empty on the final usage-only chunk.
CHAT_STREAM = _sse(
    [
        {
            "id": "chatcmpl-first",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}],
        },
        {
            "id": "",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
        {"id": "", "object": "chat.completion.chunk", "created": 1, "model": "", "choices": [], "usage": USAGE},
    ]
)

COMPLETION_STREAM = _sse(
    [
        {
            "id": "cmpl-first",
            "object": "text_completion",
            "created": 1,
            "model": "gpt-3.5-turbo-instruct",
            "choices": [{"index": 0, "text": "ok", "finish_reason": None, "logprobs": None}],
        },
        {
            "id": "",
            "object": "text_completion",
            "created": 1,
            "model": "",
            "choices": [{"index": 0, "text": "", "finish_reason": "stop", "logprobs": None}],
        },
        {"id": "", "object": "text_completion", "created": 1, "model": "", "choices": [], "usage": USAGE},
    ]
)


def _handler(request):
    if request.url.path.endswith("/chat/completions"):
        body = CHAT_STREAM
    else:
        body = COMPLETION_STREAM
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


@pytest.fixture
def client():
    return openai.OpenAI(api_key="test-key", http_client=httpx.Client(transport=httpx.MockTransport(_handler)))


@pytest.fixture
def async_client():
    return openai.AsyncOpenAI(
        api_key="test-key", http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    )


def _assert_response_model_and_id(span_exporter, span_name, model, response_id):
    span = span_exporter.get_finished_spans()[-1]
    assert span.name == span_name
    assert span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_MODEL) == model
    assert span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_ID) == response_id


def test_chat_streaming_keeps_model_and_id(instrument_legacy, span_exporter, client):
    stream = client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], stream=True
    )
    for _ in stream:
        pass

    _assert_response_model_and_id(span_exporter, "openai.chat", "gpt-4o-mini", "chatcmpl-first")


@pytest.mark.asyncio
async def test_chat_streaming_keeps_model_and_id_async(instrument_legacy, span_exporter, async_client):
    stream = await async_client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], stream=True
    )
    async for _ in stream:
        pass

    _assert_response_model_and_id(span_exporter, "openai.chat", "gpt-4o-mini", "chatcmpl-first")


def test_completion_streaming_keeps_model_and_id(instrument_legacy, span_exporter, client):
    stream = client.completions.create(model="gpt-3.5-turbo-instruct", prompt="hi", stream=True)
    for _ in stream:
        pass

    _assert_response_model_and_id(span_exporter, "openai.completion", "gpt-3.5-turbo-instruct", "cmpl-first")


@pytest.mark.asyncio
async def test_completion_streaming_keeps_model_and_id_async(instrument_legacy, span_exporter, async_client):
    stream = await async_client.completions.create(model="gpt-3.5-turbo-instruct", prompt="hi", stream=True)
    async for _ in stream:
        pass

    _assert_response_model_and_id(span_exporter, "openai.completion", "gpt-3.5-turbo-instruct", "cmpl-first")
