"""Errors raised while iterating a chat stream must be recorded on the span."""

import time

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import Meters
from opentelemetry.trace import StatusCode

from opentelemetry.instrumentation.openai.shared.chat_wrappers import ChatStream

_FIRST_CHUNK = {
    "id": "chatcmpl-partial",
    "model": "gpt-4o",
    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}],
}


class _FailingStream:
    """Mimics an SDK stream whose next read raises mid-response.

    Mocked: a recorded cassette cannot reproduce a connection that drops
    halfway through an already-open stream.
    """

    def __init__(self, error):
        self._error = error
        self._sent_first = False

    def __iter__(self):
        return self

    def __next__(self):
        if not self._sent_first:
            self._sent_first = True
            return _FIRST_CHUNK
        raise self._error

    def close(self):
        pass


class _FailingAsyncStream:
    def __init__(self, error):
        self._error = error
        self._sent_first = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._sent_first:
            self._sent_first = True
            return _FIRST_CHUNK
        raise self._error

    async def aclose(self):
        pass


def _make_span():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    span = provider.get_tracer(__name__).start_span("openai.chat")
    return span, exporter


def test_chat_stream_mid_stream_error_records_error():
    error = ConnectionError("stream interrupted")
    span, exporter = _make_span()
    stream = ChatStream(
        span=span,
        response=_FailingStream(error),
        start_time=time.time(),
        request_kwargs={"model": "gpt-4o"},
    )

    with pytest.raises(ConnectionError) as raised:
        for _ in stream:
            pass

    assert raised.value is error
    (finished_span,) = exporter.get_finished_spans()
    assert finished_span.status.status_code is StatusCode.ERROR
    assert finished_span.status.description == "stream interrupted"
    assert finished_span.attributes[ERROR_TYPE] == "ConnectionError"
    assert any(event.name == "exception" for event in finished_span.events)


async def test_async_chat_stream_mid_stream_error_records_error():
    error = ConnectionError("stream interrupted")
    span, exporter = _make_span()
    stream = ChatStream(
        span=span,
        response=_FailingAsyncStream(error),
        start_time=time.time(),
        request_kwargs={"model": "gpt-4o"},
    )

    with pytest.raises(ConnectionError) as raised:
        async for _ in stream:
            pass

    assert raised.value is error
    (finished_span,) = exporter.get_finished_spans()
    assert finished_span.status.status_code is StatusCode.ERROR
    assert finished_span.status.description == "stream interrupted"
    assert finished_span.attributes[ERROR_TYPE] == "ConnectionError"
    assert any(event.name == "exception" for event in finished_span.events)


def test_chat_stream_mid_stream_error_records_duration_error_type():
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    histogram = meter_provider.get_meter(__name__).create_histogram(Meters.LLM_OPERATION_DURATION)
    span, _ = _make_span()
    stream = ChatStream(
        span=span,
        response=_FailingStream(TimeoutError("read timed out")),
        duration_histogram=histogram,
        start_time=time.time(),
        request_kwargs={"model": "gpt-4o"},
    )

    with pytest.raises(TimeoutError):
        for _ in stream:
            pass

    metrics_data = reader.get_metrics_data()
    (resource_metric,) = metrics_data.resource_metrics
    (scope_metric,) = resource_metric.scope_metrics
    (metric,) = scope_metric.metrics
    (data_point,) = metric.data.data_points
    assert data_point.attributes[ERROR_TYPE] == "TimeoutError"
    meter_provider.shutdown()
