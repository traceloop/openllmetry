import types

import pytest
from opentelemetry.instrumentation.replicate import (
    _build_from_streaming_response,
    _wrap,
)


def _failing_stream():
    yield "Hello"
    raise ConnectionError("stream dropped")


def _long_stream():
    yield "Hello"
    yield " world"


def test_stream_ends_span_when_stream_fails(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("replicate.stream")

    with pytest.raises(ConnectionError):
        list(_build_from_streaming_response(span, None, _failing_stream()))

    (finished,) = span_exporter.get_finished_spans()
    assert finished.name == "replicate.stream"
    assert finished.status.status_code.name == "ERROR"
    assert [e.name for e in finished.events] == ["exception"]


def test_stream_ends_span_when_abandoned(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("replicate.stream")

    stream = _build_from_streaming_response(span, None, _long_stream())
    assert next(stream) == "Hello"
    stream.close()

    assert [s.name for s in span_exporter.get_finished_spans()] == ["replicate.stream"]


def test_stream_ends_span_once_when_closed_before_first_item(tracer_provider, span_exporter):
    wrapper = _wrap(tracer_provider.get_tracer(__name__), None, {"span_name": "replicate.stream"})
    stream = wrapper(lambda *a, **kw: _long_stream(), None, ("owner/model",), {"input": {"prompt": "hi"}})

    assert isinstance(stream, types.GeneratorType)
    stream.close()
    stream.close()

    assert [s.name for s in span_exporter.get_finished_spans()] == ["replicate.stream"]
    assert list(stream) == []


def test_wrapped_stream_yields_items_and_ends_span(tracer_provider, span_exporter):
    wrapper = _wrap(tracer_provider.get_tracer(__name__), None, {"span_name": "replicate.stream"})
    stream = wrapper(lambda *a, **kw: _long_stream(), None, ("owner/model",), {"input": {"prompt": "hi"}})

    assert list(stream) == ["Hello", " world"]
    stream.close()

    (finished,) = span_exporter.get_finished_spans()
    assert finished.status.status_code.name == "UNSET"
