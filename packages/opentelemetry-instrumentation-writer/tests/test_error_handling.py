"""Regression tests: a failed non-streaming writer call must leave a usable error signal.

``chat``/``completions`` errors only set ``StatusCode.ERROR`` on the span. The
exception event and the ``error.type`` attribute were missing, so the failure
looked like a generic errored call and the exception itself was lost.
"""

import contextlib
import logging

import httpx
import pytest
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.trace import StatusCode
from writerai import AsyncWriter, InternalServerError, Writer

from opentelemetry.instrumentation import writer as writer_instr
from opentelemetry.instrumentation.writer import WriterInstrumentor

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


def test_chat_error_withholds_exception_content_when_capture_is_off(
    monkeypatch, instrument_legacy, span_exporter
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "False")
    client = Writer(
        api_key="test_api_key",
        http_client=httpx.Client(transport=httpx.MockTransport(_error_response)),
        max_retries=0,
    )

    with pytest.raises(Exception):
        client.chat.chat(**_chat_kwargs())

    span = span_exporter.get_finished_spans()[0]
    event = [e for e in span.events if e.name == "exception"][0]
    # The provider's error text can quote the request back, so it is withheld...
    assert event.attributes["exception.message"] == ""
    assert "Error code: 500" not in event.attributes["exception.stacktrace"]
    # ...while the parts needed to debug stay: type, frames, error.type, ERROR.
    assert event.attributes["exception.type"].rsplit(".", 1)[-1] == "InternalServerError"
    assert 'File "' in event.attributes["exception.stacktrace"]
    assert span.attributes.get(ERROR_TYPE) == "InternalServerError"
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None


class _FailingSpanProcessor(SpanProcessor):
    def on_end(self, span):
        raise ValueError("span processor failed")


@contextlib.contextmanager
def _instrument_with_failing_processor():
    provider = TracerProvider()
    provider.add_span_processor(_FailingSpanProcessor())
    instrumentor = WriterInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    try:
        yield
    finally:
        instrumentor.uninstrument()


def test_failing_span_processor_does_not_mask_the_provider_error():
    client = Writer(
        api_key="test_api_key",
        http_client=httpx.Client(transport=httpx.MockTransport(_error_response)),
        max_retries=0,
    )

    with _instrument_with_failing_processor():
        with pytest.raises(InternalServerError):
            client.chat.chat(**_chat_kwargs())


@pytest.mark.asyncio
async def test_failing_span_processor_does_not_mask_the_provider_error_async():
    client = AsyncWriter(
        api_key="test_api_key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_error_response)),
        max_retries=0,
    )

    with _instrument_with_failing_processor():
        with pytest.raises(InternalServerError):
            await client.chat.chat(**_chat_kwargs())

def test_dont_throw_survives_a_failing_exception_logger(monkeypatch):
    """`Config.exception_logger` is user code: a raise from it must stay swallowed."""
    from opentelemetry.instrumentation.writer import Config

    def raise_from_hook(exc):
        raise ValueError("exception logger failed")

    monkeypatch.setattr(Config, "exception_logger", raise_from_hook)

    @writer_instr.utils.dont_throw
    def traced_but_failing():
        raise RuntimeError("instrumentation failed")

    traced_but_failing()


def test_dont_throw_withholds_exception_text_from_the_log_when_capture_is_off(
    monkeypatch, caplog
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "False")

    @writer_instr.utils.dont_throw
    def traced_but_failing():
        raise RuntimeError("provider error text")

    with caplog.at_level(logging.DEBUG):
        traced_but_failing()

    assert "provider error text" not in caplog.text
