"""The instrumented stream must keep the groq ``Stream`` / ``AsyncStream`` interface.

Frameworks such as Pydantic AI use the returned stream as a context manager
(``async with response:``), which failed once instrumented because the
instrumentor returned a plain generator.
"""

import json

import httpx
import pytest
from groq import AsyncGroq, AsyncStream, Groq, Stream
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as GenAIAttributes
from opentelemetry.trace import StatusCode

MESSAGES = [{"role": "user", "content": "hi"}]


def _chunk(content, finish_reason=None):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "llama-3.1-8b-instant",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": finish_reason}],
    }


SSE_BODY = (
    "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in [_chunk("Hel"), _chunk("lo"), _chunk("", "stop")])
    + "data: [DONE]\n\n"
)


class _SSEStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Streamed body, so the response stays open until the stream is closed (``text=`` would close it at once)."""

    def __iter__(self):
        yield SSE_BODY.encode()

    async def __aiter__(self):
        yield SSE_BODY.encode()


def _handler(request):
    return httpx.Response(200, stream=_SSEStream(), headers={"content-type": "text/event-stream"})


@pytest.fixture
def mock_groq_client():
    return Groq(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(_handler)))


@pytest.fixture
def mock_async_groq_client():
    return AsyncGroq(api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)))


def _create(client):
    return client.chat.completions.create(model="llama-3.1-8b-instant", messages=MESSAGES, stream=True)


def _single_span(span_exporter):
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    return spans[0]


def test_stream_used_as_context_manager(instrument_legacy, mock_groq_client, span_exporter):
    with _create(mock_groq_client) as stream:
        assert isinstance(stream, Stream)
        content = "".join(chunk.choices[0].delta.content for chunk in stream)

    assert content == "Hello"
    assert stream.response.is_closed
    span = _single_span(span_exporter)
    assert span.status.status_code == StatusCode.OK
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)


def test_stream_context_manager_exited_early(instrument_legacy, mock_groq_client, span_exporter):
    with _create(mock_groq_client) as stream:
        for _ in stream:
            break
        assert not stream.response.is_closed

    assert stream.response.is_closed
    span = _single_span(span_exporter)
    assert span.status.status_code == StatusCode.UNSET


def test_stream_closed_before_iteration(instrument_legacy, mock_groq_client, span_exporter):
    stream = _create(mock_groq_client)
    assert not stream.response.is_closed
    stream.close()

    assert stream.response.is_closed
    _single_span(span_exporter)


@pytest.mark.asyncio
async def test_async_stream_used_as_context_manager(instrument_legacy, mock_async_groq_client, span_exporter):
    async with await _create(mock_async_groq_client) as stream:
        assert isinstance(stream, AsyncStream)
        content = "".join([chunk.choices[0].delta.content async for chunk in stream])

    assert content == "Hello"
    assert stream.response.is_closed
    span = _single_span(span_exporter)
    assert span.status.status_code == StatusCode.OK
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)


@pytest.mark.asyncio
async def test_async_stream_context_manager_exited_early(instrument_legacy, mock_async_groq_client, span_exporter):
    async with await _create(mock_async_groq_client) as stream:
        async for _ in stream:
            break
        assert not stream.response.is_closed

    assert stream.response.is_closed
    span = _single_span(span_exporter)
    assert span.status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
async def test_async_stream_closed_before_iteration(instrument_legacy, mock_async_groq_client, span_exporter):
    stream = await _create(mock_async_groq_client)
    assert not stream.response.is_closed
    await stream.close()

    assert stream.response.is_closed
    _single_span(span_exporter)
