"""Regression tests: a failed non-streaming writer call must leave a usable error signal.

``chat``/``completions`` errors only set ``StatusCode.ERROR`` on the span. The
exception event and the ``error.type`` attribute were missing, so the failure
looked like a generic errored call and the exception itself was lost.
"""

import httpx
import pytest
from opentelemetry.trace import StatusCode
from writerai import AsyncWriter, Writer

ERROR_TYPE = "error.type"


def _chat_kwargs() -> dict:
    return {
        "model": "palmyra-x4",
        "messages": [{"role": "user", "content": "Tell me a joke"}],
    }


def _error_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        500,
        headers={"content-type": "application/json"},
        json={"error": {"message": "internal server error"}},
    )


def _assert_error_span(span_exporter, expected_error_type: str) -> None:
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.name == "writerai.chat"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ERROR_TYPE) == expected_error_type

    exception_events = [event for event in span.events if event.name == "exception"]
    assert len(exception_events) == 1

    event = exception_events[0]
    # The exception event carries the fully qualified type name.
    assert event.attributes["exception.type"].rsplit(".", 1)[-1] == expected_error_type
    # Errors propagate to the caller, so the event is marked as escaped
    # (the exporter stringifies it).
    assert event.attributes["exception.escaped"] in (True, "True")


def test_chat_error_records_exception_and_error_type(
    instrument_legacy, span_exporter
):
    client = Writer(
        api_key="test_api_key",
        http_client=httpx.Client(transport=httpx.MockTransport(_error_response)),
        max_retries=0,
    )

    with pytest.raises(Exception) as exc_info:
        client.chat.chat(**_chat_kwargs())

    _assert_error_span(span_exporter, type(exc_info.value).__name__)


@pytest.mark.asyncio
async def test_async_chat_error_records_exception_and_error_type(
    instrument_legacy, span_exporter
):
    client = AsyncWriter(
        api_key="test_api_key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_error_response)),
        max_retries=0,
    )

    with pytest.raises(Exception) as exc_info:
        await client.chat.chat(**_chat_kwargs())

    _assert_error_span(span_exporter, type(exc_info.value).__name__)
