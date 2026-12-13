"""Error-path tests for the Cohere instrumentation.

A failed ``chat`` call must export a span with ERROR status, an ``exception``
event and the ``error.type`` attribute required by the semantic conventions, and
the provider's exception must still reach the caller unchanged.

``httpx.MockTransport`` serves the error, so no cassette and no API key are
needed.
"""

import logging

import httpx
import pytest
from cohere import AsyncClient, Client
from cohere.errors import InternalServerError
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.trace import StatusCode

from opentelemetry.instrumentation import cohere as cohere_instr

ERROR_TYPE = "error.type"

# The provider's error text can quote the request back, so both halves of these
# tests exist: with content capture on it is recorded, with it off it is not.
ERROR_TEXT = "internal server error"

CHAT_KWARGS = {"model": "command", "message": "Tell me a joke"}


def _error_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        500,
        headers={"content-type": "application/json"},
        json={"message": ERROR_TEXT},
    )


def _sync_client() -> Client:
    return Client(
        api_key="test_api_key",
        httpx_client=httpx.Client(transport=httpx.MockTransport(_error_response)),
    )


def _async_client() -> AsyncClient:
    return AsyncClient(
        api_key="test_api_key",
        httpx_client=httpx.AsyncClient(transport=httpx.MockTransport(_error_response)),
    )


def _error_span(span_exporter):
    spans = [span for span in span_exporter.get_finished_spans() if span.name == "cohere.chat"]
    assert len(spans) == 1
    return spans[0]


def _exception_event(span):
    events = [event for event in span.events if event.name == "exception"]
    assert len(events) == 1
    return events[0]


def test_chat_error_sets_error_type(exporter_and_client):
    span_exporter, client = exporter_and_client

    with pytest.raises(InternalServerError):
        client.chat(**CHAT_KWARGS)

    span = _error_span(span_exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ERROR_TYPE) == "InternalServerError"

    event = _exception_event(span)
    assert event.attributes["exception.type"].rsplit(".", 1)[-1] == "InternalServerError"
    assert event.attributes["exception.escaped"] in (True, "True")


@pytest.mark.asyncio
async def test_async_chat_error_sets_error_type(exporter_and_async_client):
    span_exporter, client = exporter_and_async_client

    with pytest.raises(InternalServerError):
        await client.chat(**CHAT_KWARGS)

    span = _error_span(span_exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ERROR_TYPE) == "InternalServerError"


def test_chat_error_withholds_exception_content_when_capture_is_off(
    exporter_and_client, monkeypatch
):
    span_exporter, client = exporter_and_client
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "False")

    with pytest.raises(InternalServerError):
        client.chat(**CHAT_KWARGS)

    span = _error_span(span_exporter)
    event = _exception_event(span)
    # The provider's error text is withheld when content capture is off...
    assert event.attributes["exception.message"] == ""
    assert ERROR_TEXT not in event.attributes["exception.stacktrace"]
    # ...while the debugging essentials stay.
    assert event.attributes["exception.type"].rsplit(".", 1)[-1] == "InternalServerError"
    assert 'File "' in event.attributes["exception.stacktrace"]
    assert span.attributes.get(ERROR_TYPE) == "InternalServerError"
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None


class _FailingSpanProcessor(SpanProcessor):
    def on_end(self, span):
        raise ValueError("span processor failed")


def test_end_span_survives_a_failing_span_processor():
    # The error branch ends the span while a provider exception is in flight, so a
    # processor that raises on end() would otherwise replace that exception.
    provider = TracerProvider()
    provider.add_span_processor(_FailingSpanProcessor())
    span = provider.get_tracer("test").start_span("test")

    cohere_instr._end_span(span)


def test_error_path_ends_the_span_through_the_guard(
    instrument_legacy, span_exporter, monkeypatch
):
    ended = []
    monkeypatch.setattr(cohere_instr, "_end_span", ended.append)

    with pytest.raises(InternalServerError):
        _sync_client().chat(**CHAT_KWARGS)

    assert len(ended) == 1
    assert ended[0].name == "cohere.chat"


@pytest.fixture
def exporter_and_client(instrument_legacy, span_exporter):
    yield span_exporter, _sync_client()


@pytest.fixture
def exporter_and_async_client(instrument_legacy, span_exporter):
    yield span_exporter, _async_client()


def test_dont_throw_survives_a_failing_exception_logger(monkeypatch):
    """`Config.exception_logger` is user code: a raise from it must stay swallowed."""
    from opentelemetry.instrumentation.cohere.config import Config

    def raise_from_hook(exc):
        raise ValueError("exception logger failed")

    monkeypatch.setattr(Config, "exception_logger", raise_from_hook)

    @cohere_instr.dont_throw
    def traced_but_failing():
        raise RuntimeError("instrumentation failed")

    traced_but_failing()


def test_dont_throw_withholds_exception_text_from_the_log_when_capture_is_off(
    monkeypatch, caplog
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "False")

    @cohere_instr.dont_throw
    def traced_but_failing():
        raise RuntimeError(ERROR_TEXT)

    with caplog.at_level(logging.DEBUG):
        traced_but_failing()

    # The traceback would quote the provider's error text back into the log.
    assert ERROR_TEXT not in caplog.text
