"""Regression tests for error.type and exception events on failed Writer calls."""

import httpx
import pytest
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv.attributes.exception_attributes import (
    EXCEPTION_MESSAGE,
    EXCEPTION_TYPE,
)
from opentelemetry.trace import StatusCode
from writerai import AsyncWriter, InternalServerError, Writer


CHAT_KWARGS = {
    "model": "palmyra-x4",
    "messages": [{"role": "user", "content": "Hello"}],
}


def _error_response(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, json={"error": {"message": "internal server error"}})


def _assert_failed_span(span_exporter):
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "writerai.chat"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ERROR_TYPE) == "InternalServerError"
    exception_events = [event for event in span.events if event.name == "exception"]
    assert len(exception_events) == 1
    assert exception_events[0].attributes[EXCEPTION_TYPE] == "writerai.InternalServerError"
    assert "internal server error" in exception_events[0].attributes[EXCEPTION_MESSAGE]


def test_failed_sync_chat_sets_error_type(instrument_legacy, span_exporter):
    with Writer(
        api_key="test_api_key",
        http_client=httpx.Client(transport=httpx.MockTransport(_error_response)),
        max_retries=0,
    ) as client:
        with pytest.raises(InternalServerError, match="internal server error"):
            client.chat.chat(**CHAT_KWARGS)

    _assert_failed_span(span_exporter)


@pytest.mark.asyncio
async def test_failed_async_chat_sets_error_type(instrument_legacy, span_exporter):
    async with AsyncWriter(
        api_key="test_api_key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_error_response)),
        max_retries=0,
    ) as client:
        with pytest.raises(InternalServerError, match="internal server error"):
            await client.chat.chat(**CHAT_KWARGS)

    _assert_failed_span(span_exporter)
