"""Failed CrewAI operations record the exception type on their spans."""

from types import SimpleNamespace

import pytest
from opentelemetry.instrumentation.crewai.instrumentation import (
    wrap_agent_execute_task,
    wrap_kickoff,
    wrap_llm_call,
    wrap_task_execute,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode


def _tracer_and_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer(__name__), exporter


def _failing(error):
    def call(*args, **kwargs):
        raise error

    return call


def _assert_error_span(exporter, name, error_type):
    (span,) = exporter.get_finished_spans()
    assert span.name == name
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == error_type


def test_failed_kickoff_records_error_type():
    tracer, exporter = _tracer_and_exporter()
    wrapper = wrap_kickoff(tracer, None, None)
    with pytest.raises(RuntimeError):
        wrapper(_failing(RuntimeError("boom")), SimpleNamespace(), (), {})
    _assert_error_span(exporter, "crewai.workflow", "RuntimeError")


def test_failed_agent_execute_task_records_error_type():
    tracer, exporter = _tracer_and_exporter()
    wrapper = wrap_agent_execute_task(tracer, None, None)
    with pytest.raises(RuntimeError):
        wrapper(_failing(RuntimeError("boom")), SimpleNamespace(), (), {})
    _assert_error_span(exporter, "agent.agent", "RuntimeError")


def test_failed_task_execute_records_error_type():
    tracer, exporter = _tracer_and_exporter()
    wrapper = wrap_task_execute(tracer, None, None)
    with pytest.raises(RuntimeError):
        wrapper(_failing(RuntimeError("boom")), SimpleNamespace(), (), {})
    _assert_error_span(exporter, "task.task", "RuntimeError")


def test_failed_llm_call_records_error_type():
    tracer, exporter = _tracer_and_exporter()
    wrapper = wrap_llm_call(tracer, None, None)
    with pytest.raises(RuntimeError):
        wrapper(_failing(RuntimeError("boom")), SimpleNamespace(), (), {})
    _assert_error_span(exporter, "llm.llm", "RuntimeError")
