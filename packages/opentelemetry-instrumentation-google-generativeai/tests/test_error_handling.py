"""Test error type recording on failed Google GenAI calls."""

import asyncio

import pytest
from opentelemetry.instrumentation.google_generativeai import (
    _awrap,
    _create_metrics,
    _wrap,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import Meters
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


@pytest.fixture
def recording_metrics():
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    yield reader, _create_metrics(provider.get_meter(__name__))
    provider.shutdown()


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_failed_request_records_operation_duration(recording_tracer, recording_metrics, is_async):
    tracer, _ = recording_tracer
    reader, (token_histogram, duration_histogram) = recording_metrics
    error = ValueError("request failed")

    def fail(**kwargs):
        raise error

    async def async_fail(**kwargs):
        fail(**kwargs)

    kwargs = {"model": "gemini-2.5-flash"}
    with pytest.raises(ValueError) as raised:
        if is_async:
            wrapper = _awrap(tracer, None, {}, token_histogram, duration_histogram)
            asyncio.run(wrapper(async_fail, None, (), kwargs))
        else:
            wrapper = _wrap(tracer, None, {}, token_histogram, duration_histogram)
            wrapper(fail, None, (), kwargs)

    assert raised.value is error
    data = reader.get_metrics_data()
    assert data is not None, "The failed request did not record any metrics"
    (metric,) = [
        metric
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    ]
    assert metric.name == Meters.LLM_OPERATION_DURATION
    (point,) = metric.data.data_points
    assert point.count == 1
    assert point.sum >= 0
    assert point.attributes == {
        GenAIAttributes.GEN_AI_PROVIDER_NAME: GenAIAttributes.GenAiProviderNameValues.GCP_GEN_AI.value,
        GenAIAttributes.GEN_AI_OPERATION_NAME: GenAIAttributes.GenAiOperationNameValues.GENERATE_CONTENT.value,
        GenAIAttributes.GEN_AI_REQUEST_MODEL: "gemini-2.5-flash",
        ERROR_TYPE: "ValueError",
    }
