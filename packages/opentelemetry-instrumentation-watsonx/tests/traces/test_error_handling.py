"""Regression tests for Watsonx instrumentation error handling.

When a wrapped Watsonx call raises, the instrumentation must still finish the
span and mark it as an error (status ERROR, exception event, error.type), while
letting the original exception propagate unchanged. Previously the except
branch only recorded metrics and re-raised, leaving the span unended so no
trace was exported for the failed call.
"""

from unittest.mock import Mock

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace.status import StatusCode

from opentelemetry.instrumentation.watsonx import _wrap


@pytest.fixture
def span_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter, provider.get_tracer(__name__)


def _invoke_wrap(tracer, failing_call):
    """Call the decorated `_wrap` with a wrapped function that always raises."""
    to_wrap = {"span_name": "watsonx.generate", "method": "generate"}
    wrapper = _wrap(
        tracer,
        to_wrap,
        Mock(),  # token_histogram
        Mock(),  # response_counter
        Mock(),  # duration_histogram
        Mock(),  # exception_counter
        None,  # event_logger
    )
    # The decorator returns wrapper(wrapped, instance, args, kwargs).
    return wrapper(failing_call, Mock(), (), {})


def test_wrap_error_records_exception_and_ends_span(span_exporter):
    """A failing call ends its span with ERROR status instead of leaking it."""
    exporter, tracer = span_exporter

    def failing_call(*args, **kwargs):
        raise ValueError("bad credentials")

    with pytest.raises(ValueError, match="bad credentials"):
        _invoke_wrap(tracer, failing_call)

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "watsonx.generate"
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get("error.type") == "ValueError"
    events = [event for event in span.events if event.name == "exception"]
    assert len(events) == 1
    assert "bad credentials" in events[0].attributes["exception.message"]


def test_wrap_error_records_metrics_and_reraises(span_exporter):
    """Error metrics are still recorded and the original exception propagates."""
    exporter, tracer = span_exporter
    token_histogram = Mock()
    response_counter = Mock()
    duration_histogram = Mock()
    exception_counter = Mock()

    def failing_call(*args, **kwargs):
        raise RuntimeError("upstream failure")

    to_wrap = {"span_name": "watsonx.generate", "method": "generate"}
    wrapper = _wrap(
        tracer,
        to_wrap,
        token_histogram,
        response_counter,
        duration_histogram,
        exception_counter,
        None,
    )
    with pytest.raises(RuntimeError, match="upstream failure"):
        wrapper(failing_call, Mock(), (), {})

    exception_counter.add.assert_called_once()
    assert exception_counter.add.call_args.kwargs["attributes"]["error.type"] == "RuntimeError"
    assert len(exporter.get_finished_spans()) == 1
