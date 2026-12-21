"""Regression tests for error recording on failed Marqo spans."""

import pytest
from opentelemetry import trace
from opentelemetry.instrumentation.marqo import _wrap
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

TO_WRAP = {"span_name": "marqo.search", "method": "search"}


def test_failed_call_records_error_type(exporter):
    error = ValueError("search failed")

    def fail(**kwargs):
        raise error

    tracer = trace.get_tracer(__name__)
    with pytest.raises(ValueError) as raised:
        _wrap(tracer, TO_WRAP)(fail, None, (), {"q": "shoes"})

    assert raised.value is error
    (span,) = exporter.get_finished_spans()
    assert span.name == "marqo.search"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "ValueError"
    assert any(event.name == "exception" for event in span.events)
