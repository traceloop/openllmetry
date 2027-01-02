"""The v2 chat stream ends its span when the stream fails or is closed early."""

import json

import cohere
import httpx
import pytest
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

MESSAGE_START = {
    "type": "message-start",
    "id": "1",
    "delta": {"message": {"role": "assistant"}},
}
CONTENT_DELTA = {
    "type": "content-delta",
    "index": 0,
    "delta": {"message": {"content": {"text": "Hello"}}},
}


def _sse(event):
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


class _DroppedStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Sends one event, then the connection drops."""

    def __iter__(self):
        yield _sse(MESSAGE_START)
        raise httpx.ReadError("connection lost")

    async def __aiter__(self):
        yield _sse(MESSAGE_START)
        raise httpx.ReadError("connection lost")


class _OpenStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Sends events and never sends message-end."""

    def __iter__(self):
        yield _sse(MESSAGE_START)
        yield _sse(CONTENT_DELTA)
        yield _sse(CONTENT_DELTA)

    async def __aiter__(self):
        yield _sse(MESSAGE_START)
        yield _sse(CONTENT_DELTA)
        yield _sse(CONTENT_DELTA)


def _transport(stream):
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=stream
        )
    )


def _client(stream):
    return httpx.AsyncClient(transport=_transport(stream))


def test_v2_chat_stream_ends_span_when_connection_drops(instrument_legacy, span_exporter):
    with httpx.Client(transport=_transport(_DroppedStream())) as http_client:
        client = cohere.ClientV2(api_key="test_api_key", httpx_client=http_client)
        stream = client.chat_stream(
            model="command-r", messages=[{"role": "user", "content": "hi"}]
        )
        with pytest.raises(httpx.ReadError):
            for _ in stream:
                pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["cohere.chat"]


def test_v2_chat_stream_ends_span_when_closed_early(instrument_legacy, span_exporter):
    with httpx.Client(transport=_transport(_OpenStream())) as http_client:
        client = cohere.ClientV2(api_key="test_api_key", httpx_client=http_client)
        stream = client.chat_stream(
            model="command-r", messages=[{"role": "user", "content": "hi"}]
        )
        for _ in stream:
            break
        stream.close()

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "cohere.chat"
    assert span.status.status_code is StatusCode.UNSET
    assert not [event for event in span.events if event.name == "exception"]


@pytest.mark.asyncio
async def test_async_v2_chat_stream_ends_span_when_connection_drops(
    instrument_legacy, span_exporter
):
    async with _client(_DroppedStream()) as http_client:
        client = cohere.AsyncClientV2(api_key="test_api_key", httpx_client=http_client)
        stream = client.chat_stream(
            model="command-r", messages=[{"role": "user", "content": "hi"}]
        )
        with pytest.raises(httpx.ReadError):
            async for _ in stream:
                pass

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "cohere.chat"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "ReadError"
    assert [event.name for event in span.events if event.name == "exception"] == ["exception"]


@pytest.mark.asyncio
async def test_async_v2_chat_stream_ends_span_when_closed_early(
    instrument_legacy, span_exporter
):
    async with _client(_OpenStream()) as http_client:
        client = cohere.AsyncClientV2(api_key="test_api_key", httpx_client=http_client)
        stream = client.chat_stream(
            model="command-r", messages=[{"role": "user", "content": "hi"}]
        )
        async for _ in stream:
            break
        await stream.aclose()

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "cohere.chat"
    assert span.status.status_code is StatusCode.UNSET
    assert not [event for event in span.events if event.name == "exception"]
