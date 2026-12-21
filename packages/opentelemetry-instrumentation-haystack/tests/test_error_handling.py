"""Regression tests for error recording on failed Haystack spans."""

from types import SimpleNamespace

import pytest
from opentelemetry import trace
from opentelemetry.instrumentation.haystack import wrap_node, wrap_openai, wrap_pipeline
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode


def _failing_call():
    error = ValueError("call failed")

    def fail(*args, **kwargs):
        raise error

    return error, fail


def _assert_error_span(exporter, name):
    (span,) = exporter.get_finished_spans()
    assert span.name == name
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "ValueError"
    assert any(event.name == "exception" for event in span.events)


def test_failed_node_records_error_type(exporter):
    tracer = trace.get_tracer(__name__)
    error, fail = _failing_call()

    with pytest.raises(ValueError) as raised:
        wrap_node.wrap(tracer, {})(fail, SimpleNamespace(name="node"), (), {})

    assert raised.value is error
    _assert_error_span(exporter, "node.task")


def test_failed_pipeline_records_error_type(exporter):
    tracer = trace.get_tracer(__name__)
    error, fail = _failing_call()

    with pytest.raises(ValueError) as raised:
        wrap_pipeline.wrap(tracer, {})(fail, None, (), {})

    assert raised.value is error
    _assert_error_span(exporter, "haystack_pipeline.workflow")


def test_failed_openai_call_records_error_type(exporter):
    tracer = trace.get_tracer(__name__)
    error, fail = _failing_call()

    with pytest.raises(ValueError) as raised:
        wrap_openai.wrap(tracer, {"object": "OpenAIChatGenerator"})(
            fail, None, (), {"messages": []}
        )

    assert raised.value is error
    _assert_error_span(exporter, "haystack.openai.chat")
