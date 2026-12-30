"""The instrumented stream must keep the groq ``Stream`` / ``AsyncStream`` interface.

Frameworks such as Pydantic AI use the returned stream as a context manager
(``async with response:``), which failed once instrumented because the
instrumentor returned a plain generator.
"""

import asyncio
import json
import threading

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


class _BlockingSSEStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Sends the first chunk, then blocks until released, so a second read stays pending."""

    def __init__(self):
        self.waiting = threading.Event()
        self.release = threading.Event()
        self.async_waiting = asyncio.Event()
        self.async_release = asyncio.Event()

    def __iter__(self):
        yield f"data: {json.dumps(_chunk('Hel'))}\n\n".encode()
        self.waiting.set()
        self.release.wait(timeout=5)
        yield SSE_BODY.encode()

    async def __aiter__(self):
        yield f"data: {json.dumps(_chunk('Hel'))}\n\n".encode()
        self.async_waiting.set()
        await self.async_release.wait()
        yield SSE_BODY.encode()


def _blocking_client(client_cls, http_client_cls):
    body = _BlockingSSEStream()
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, stream=body, headers={"content-type": "text/event-stream"})
    )
    return client_cls(api_key="test", http_client=http_client_cls(transport=transport)), body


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
    assert span.status.status_code == StatusCode.UNSET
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
    assert span.status.status_code == StatusCode.UNSET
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


def test_stream_closed_during_pending_read(instrument_legacy, span_exporter):
    client, body = _blocking_client(Groq, httpx.Client)
    stream = _create(client)
    next(stream)

    reader = threading.Thread(target=lambda: next(stream, None))
    reader.start()
    try:
        assert body.waiting.wait(timeout=5)
        assert not stream.response.is_closed
        stream.close()  # must not raise while the reader thread is inside the generator
        assert stream.response.is_closed
    finally:
        body.release.set()
        reader.join(timeout=5)

    _single_span(span_exporter)


@pytest.mark.asyncio
async def test_async_stream_closed_during_pending_read(instrument_legacy, span_exporter):
    client, body = _blocking_client(AsyncGroq, httpx.AsyncClient)
    stream = await _create(client)
    await stream.__anext__()

    reader = asyncio.ensure_future(stream.__anext__())
    try:
        await asyncio.wait_for(body.async_waiting.wait(), timeout=5)
        assert not stream.response.is_closed
        await stream.close()  # must not raise while the reader task is awaiting the next chunk
        assert stream.response.is_closed
    finally:
        body.async_release.set()
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)

    _single_span(span_exporter)
