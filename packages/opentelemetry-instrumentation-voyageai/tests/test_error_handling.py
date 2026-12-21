"""Regression tests for the error type on failed Voyage AI spans."""

import asyncio

import pytest
from opentelemetry.instrumentation.voyageai import _awrap, _wrap
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

TO_WRAP = {"span_name": "voyageai.embed", "operation_name": "embeddings"}


def test_sync_failure_records_error_type(tracer_provider, span_exporter):
    error = ValueError("embedding failed")

    def fail(**kwargs):
        raise error

    tracer = tracer_provider.get_tracer(__name__)
    with pytest.raises(ValueError) as raised:
        _wrap(tracer, TO_WRAP)(fail, None, (), {"texts": ["test"]})

    assert raised.value is error
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "ValueError"


def test_async_failure_records_error_type(tracer_provider, span_exporter):
    error = RuntimeError("embedding failed")

    async def fail(**kwargs):
        raise error

    tracer = tracer_provider.get_tracer(__name__)
    with pytest.raises(RuntimeError) as raised:
        asyncio.run(_awrap(tracer, TO_WRAP)(fail, None, (), {"texts": ["test"]}))

    assert raised.value is error
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "RuntimeError"
