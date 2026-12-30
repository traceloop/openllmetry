"""Regression tests for spans on cancelled or interrupted Writer calls."""

import asyncio

import httpx
import pytest
from opentelemetry.sdk.trace import Span as SdkSpan
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode
from writerai import AsyncWriter, InternalServerError, Writer


CHAT_KWARGS = {
    "model": "palmyra-x4",
    "messages": [{"role": "user", "content": "Hello"}],
}


def _error_response(_request):
    return httpx.Response(500, json={"error": {"message": "internal server error"}})


@pytest.fixture
def span_end_calls(monkeypatch):
    calls = []
    original_end = SdkSpan.end

    def counting_end(self, end_time=None):
        calls.append(self.name)
        return original_end(self, end_time=end_time)

    monkeypatch.setattr(SdkSpan, "end", counting_end)
    return calls


def test_interrupted_sync_chat_ends_span_once(
    instrument_legacy, span_exporter, span_end_calls
):
    def interrupt(_request):
        raise KeyboardInterrupt("interrupted")

    with Writer(
        api_key="test_api_key",
        http_client=httpx.Client(transport=httpx.MockTransport(interrupt)),
        max_retries=0,
    ) as client:
        with pytest.raises(KeyboardInterrupt, match="interrupted"):
            client.chat.chat(**CHAT_KWARGS)

    assert span_end_calls == ["writerai.chat"]
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes.get(ERROR_TYPE) is None
    assert [event.name for event in span.events] == []


@pytest.mark.asyncio
async def test_cancelled_async_chat_ends_span_once(
    instrument_legacy, span_exporter, span_end_calls
):
    started = asyncio.Event()

    async def wait_forever(_request):
        started.set()
        await asyncio.sleep(60)
        return httpx.Response(200, json={})

    async with AsyncWriter(
        api_key="test_api_key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(wait_forever)),
        max_retries=0,
    ) as client:
        task = asyncio.create_task(client.chat.chat(**CHAT_KWARGS))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert span_end_calls == ["writerai.chat"]
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes.get(ERROR_TYPE) is None
    assert [event.name for event in span.events] == []


def test_failed_sync_chat_records_error_and_ends_span_once(
    instrument_legacy, span_exporter, span_end_calls
):
    with Writer(
        api_key="test_api_key",
        http_client=httpx.Client(transport=httpx.MockTransport(_error_response)),
        max_retries=0,
    ) as client:
        with pytest.raises(InternalServerError, match="internal server error"):
            client.chat.chat(**CHAT_KWARGS)

    assert span_end_calls == ["writerai.chat"]
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ERROR_TYPE) == "InternalServerError"
    assert [event.name for event in span.events].count("exception") == 1


@pytest.mark.asyncio
async def test_failed_async_chat_records_error_and_ends_span_once(
    instrument_legacy, span_exporter, span_end_calls
):
    async with AsyncWriter(
        api_key="test_api_key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_error_response)),
        max_retries=0,
    ) as client:
        with pytest.raises(InternalServerError, match="internal server error"):
            await client.chat.chat(**CHAT_KWARGS)

    assert span_end_calls == ["writerai.chat"]
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ERROR_TYPE) == "InternalServerError"
    assert [event.name for event in span.events].count("exception") == 1
