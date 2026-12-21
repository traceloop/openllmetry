"""Regression tests for error recording on failed Qdrant spans."""

import asyncio

import pytest
from opentelemetry import trace
from opentelemetry.instrumentation.qdrant import _awrap, _wrap
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

TO_WRAP = {"span_name": "qdrant.search", "method": "search"}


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
