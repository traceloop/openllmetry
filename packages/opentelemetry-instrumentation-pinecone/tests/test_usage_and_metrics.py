"""Tests for usage parsing across pinecone versions and for disabled metrics."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import opentelemetry.instrumentation.pinecone as pinecone_instrumentation
import pytest
from opentelemetry.instrumentation.pinecone import (
    PineconeInstrumentor,
    _set_response_attributes,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv_ai import SpanAttributes


@pytest.mark.parametrize(
    "usage",
    [
        # pinecone < 9: usage is dict-like
        {"read_units": 5},
        # pinecone >= 9: usage is a struct exposing read_units / write_units attributes only
        SimpleNamespace(read_units=5, write_units=None),
    ],
    ids=["dict-usage", "struct-usage"],
)
def test_usage_units_recorded(usage):
    span = MagicMock()
    read_units_metric = MagicMock()
    write_units_metric = MagicMock()

    _set_response_attributes(span, read_units_metric, write_units_metric, {}, {"usage": usage})

    span.set_attribute.assert_any_call(SpanAttributes.PINECONE_USAGE_READ_UNITS, 5)
    span.set_attribute.assert_any_call(SpanAttributes.PINECONE_USAGE_WRITE_UNITS, 0)
    read_units_metric.add.assert_called_once_with(5, {})
    write_units_metric.add.assert_called_once_with(0, {})


def test_usage_span_attributes_without_metrics():
    span = MagicMock()

    _set_response_attributes(span, None, None, {}, {"usage": {"read_units": 3}})

    span.set_attribute.assert_any_call(SpanAttributes.PINECONE_USAGE_READ_UNITS, 3)
    span.set_attribute.assert_any_call(SpanAttributes.PINECONE_USAGE_WRITE_UNITS, 0)


def test_instrument_with_metrics_disabled(monkeypatch):
    wrap_function_wrapper = MagicMock()
    monkeypatch.setattr(pinecone_instrumentation, "is_metrics_enabled", lambda: False)
    monkeypatch.setattr(pinecone_instrumentation, "wrap_function_wrapper", wrap_function_wrapper)

    PineconeInstrumentor()._instrument(tracer_provider=TracerProvider())

    assert wrap_function_wrapper.called
