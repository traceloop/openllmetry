"""Regression tests for error recording on failed Qdrant spans."""

import asyncio
import logging

import pytest
from opentelemetry import trace
from opentelemetry.instrumentation.qdrant import _awrap, _wrap
from opentelemetry.instrumentation.qdrant.config import Config
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

TO_WRAP = {"span_name": "qdrant.search", "method": "search"}


class _FailingSpan:
    def set_attribute(self, name, value):
        if name == ERROR_TYPE:
            raise RuntimeError("span failure")

    def set_status(self, status):
        pass


class _FailingSpanContext:
    def __enter__(self):
        return _FailingSpan()

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


class _FailingTracer:
    def start_as_current_span(self, name, **kwargs):
        return _FailingSpanContext()


def test_failed_call_records_error_type(exporter):
    error = ValueError("search failed")

    def fail(*args, **kwargs):
        raise error

    tracer = trace.get_tracer(__name__)
    with pytest.raises(ValueError) as raised:
        _wrap(tracer, TO_WRAP)(fail, None, ("test_collection",), {"limit": 1})

    assert raised.value is error
    (span,) = exporter.get_finished_spans()
    assert span.name == "qdrant.search"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "ValueError"
    assert any(event.name == "exception" for event in span.events)


def test_failed_async_call_records_error_type(exporter):
    error = ValueError("search failed")

    async def fail(*args, **kwargs):
        raise error

    tracer = trace.get_tracer(__name__)
    with pytest.raises(ValueError) as raised:
        asyncio.run(
            _awrap(tracer, TO_WRAP)(fail, None, ("test_collection",), {"limit": 1})
        )

    assert raised.value is error
    (span,) = exporter.get_finished_spans()
    assert span.name == "qdrant.search"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "ValueError"
    assert any(event.name == "exception" for event in span.events)


def test_cancelled_async_call_records_error_type(exporter):
    error = asyncio.CancelledError()

    async def cancel(*args, **kwargs):
        raise error

    tracer = trace.get_tracer(__name__)
    with pytest.raises(asyncio.CancelledError) as raised:
        asyncio.run(
            _awrap(tracer, TO_WRAP)(cancel, None, ("test_collection",), {"limit": 1})
        )

    assert raised.value is error
    (span,) = exporter.get_finished_spans()
    assert span.name == "qdrant.search"
    assert span.attributes[ERROR_TYPE] == "CancelledError"


def test_failed_call_keeps_original_error_when_exception_logger_fails(monkeypatch):
    def raise_logger(error):
        raise RuntimeError("exception_logger failed")

    monkeypatch.setattr(Config, "exception_logger", raise_logger)
    error = ValueError("search failed")

    def fail(*args, **kwargs):
        raise error

    with pytest.raises(ValueError) as raised:
        _wrap(_FailingTracer(), TO_WRAP)(
            fail, None, ("test_collection",), {"limit": 1}
        )

    assert raised.value is error


def test_failed_async_call_keeps_original_error_when_exception_logger_fails(
    monkeypatch,
):
    def raise_logger(error):
        raise RuntimeError("exception_logger failed")

    monkeypatch.setattr(Config, "exception_logger", raise_logger)
    error = ValueError("search failed")

    async def fail(*args, **kwargs):
        raise error

    with pytest.raises(ValueError) as raised:
        asyncio.run(
            _awrap(_FailingTracer(), TO_WRAP)(
                fail, None, ("test_collection",), {"limit": 1}
            )
        )

    assert raised.value is error


def test_error_type_failure_does_not_log_provider_exception(caplog):
    error = ValueError("secret provider detail")

    def fail(*args, **kwargs):
        raise error

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ValueError) as raised:
            _wrap(_FailingTracer(), TO_WRAP)(
                fail, None, ("test_collection",), {"limit": 1}
            )

    assert raised.value is error
    assert "OpenLLMetry failed to trace in _record_error_type" in caplog.text
    assert "secret provider detail" not in caplog.text


def test_failed_instrumented_async_client_records_error_type(exporter):
    from qdrant_client import AsyncQdrantClient

    async def call():
        client = AsyncQdrantClient(location=":memory:")
        try:
            await client.search(
                collection_name="missing", query_vector=[0.1] * 4, limit=1
            )
        finally:
            await client.close()

    with pytest.raises(ValueError):
        asyncio.run(call())

    span = next(
        s for s in exporter.get_finished_spans() if s.name == "qdrant.search"
    )
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "ValueError"
    assert any(event.name == "exception" for event in span.events)
