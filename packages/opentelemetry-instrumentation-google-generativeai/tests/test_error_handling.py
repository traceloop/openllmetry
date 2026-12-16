"""Test error type recording on failed Google GenAI calls."""

import asyncio

import pytest
from opentelemetry.instrumentation.google_generativeai import _awrap, _wrap
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode


@pytest.fixture
def recording_tracer():
    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=ALWAYS_ON)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    yield provider.get_tracer(__name__), exporter
    provider.shutdown()


def test_sync_failure_records_error_type(recording_tracer):
    tracer, exporter = recording_tracer
    error = ValueError("request failed")

    def fail():
        raise error

    with pytest.raises(ValueError) as raised:
        _wrap(tracer, None, {}, None, None)(fail, None, (), {})

    assert raised.value is error
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "ValueError"


def test_async_failure_records_error_type(recording_tracer):
    tracer, exporter = recording_tracer
    error = RuntimeError("request failed")

    async def fail():
        raise error

    with pytest.raises(RuntimeError) as raised:
        asyncio.run(_awrap(tracer, None, {}, None, None)(fail, None, (), {}))

    assert raised.value is error
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "RuntimeError"
