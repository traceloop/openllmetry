"""Regression tests for error.type on failed OpenAI Agents spans."""

import asyncio
from unittest.mock import MagicMock

import pytest

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

from opentelemetry.instrumentation.openai_agents._hooks import (
    OpenTelemetryTracingProcessor,
)
from opentelemetry.instrumentation.openai_agents._realtime_wrappers import (
    RealtimeTracingState,
)


class MockAgentSpan:
    def __init__(self, span_data, trace_id="err-trace", error=None):
        self.span_data = span_data
        self.trace_id = trace_id
        self.error = error


def _tracer_and_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer(__name__), exporter


def test_failed_span_records_error_type():
    from agents import FunctionSpanData

    tracer, exporter = _tracer_and_exporter()
    processor = OpenTelemetryTracingProcessor(tracer)

    mock_trace = MagicMock()
    mock_trace.trace_id = "err-trace"
    processor.on_trace_start(mock_trace)

    span_data = FunctionSpanData(name="fail_tool", input="", output="")
    span = MockAgentSpan(span_data, error=RuntimeError("boom"))
    processor.on_span_start(span)
    processor.on_span_end(span)
    processor.on_trace_end(mock_trace)

    spans = exporter.get_finished_spans()
    tool_span = next(s for s in spans if s.name == "fail_tool.tool")
    assert tool_span.status.status_code is StatusCode.ERROR
    assert tool_span.attributes[ERROR_TYPE] == "RuntimeError"


def test_failed_span_with_sdk_span_error_records_error_type():
    from agents import FunctionSpanData
    from agents.tracing import SpanError

    tracer, exporter = _tracer_and_exporter()
    processor = OpenTelemetryTracingProcessor(tracer)

    mock_trace = MagicMock()
    mock_trace.trace_id = "err-trace"
    processor.on_trace_start(mock_trace)

    span_data = FunctionSpanData(name="fail_tool", input="", output="")
    span = MockAgentSpan(
        span_data,
        error=SpanError(
            message="Error getting response",
            data={"error": "APIConnectionError"},
        ),
    )
    processor.on_span_start(span)
    processor.on_span_end(span)
    processor.on_trace_end(mock_trace)

    spans = exporter.get_finished_spans()
    tool_span = next(s for s in spans if s.name == "fail_tool.tool")
    assert tool_span.status.status_code is StatusCode.ERROR
    assert tool_span.attributes[ERROR_TYPE] == "SpanError"


class FalsyError(Exception):
    def __bool__(self):
        return False


class UnprintableError(Exception):
    def __str__(self):
        raise ValueError("cannot format")


def test_failed_span_with_falsy_exception_records_error_type():
    tracer, exporter = _tracer_and_exporter()
    state = RealtimeTracingState(tracer)
    state.start_workflow_span("Test Agent")

    state.end_workflow_span(error=FalsyError("boom"))

    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "FalsyError"


def test_cleanup_handles_unprintable_exception():
    tracer, exporter = _tracer_and_exporter()
    state = RealtimeTracingState(tracer)
    state.start_workflow_span("Test Agent")

    state.cleanup(error=UnprintableError("boom"))

    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "UnprintableError"
    assert span.status.description == "UnprintableError"
    assert state.workflow_span is None


def test_cleanup_removes_state_when_finalization_raises(monkeypatch):
    from agents.realtime.session import RealtimeSession

    from opentelemetry.instrumentation.openai_agents import _realtime_wrappers as rw

    tracer, _ = _tracer_and_exporter()
    rw.unwrap_realtime_session()
    rw.wrap_realtime_session(tracer)
    try:
        class FakeSession:
            pass

        session = FakeSession()
        state = RealtimeTracingState(tracer)
        state.start_workflow_span("Test Agent")
        monkeypatch.setattr(
            state,
            "cleanup",
            lambda **kwargs: (_ for _ in ()).throw(RuntimeError("cleanup failed")),
        )
        rw._tracing_states[id(session)] = state

        async def fake_aexit(self, exc_type, exc_val, exc_tb):
            return False

        original_aexit = rw._original_methods["__aexit__"]
        rw._original_methods["__aexit__"] = fake_aexit
        try:
            asyncio.run(RealtimeSession.__aexit__(session, None, None, None))
            assert id(session) not in rw._tracing_states
        finally:
            rw._original_methods["__aexit__"] = original_aexit
    finally:
        rw.unwrap_realtime_session()


def test_failed_tool_span_records_error_type():
    tracer, exporter = _tracer_and_exporter()
    state = RealtimeTracingState(tracer)
    state.start_workflow_span("Test Agent")
    state.start_tool_span("get_weather")

    state.end_tool_span("get_weather", error=RuntimeError("boom"))

    spans = exporter.get_finished_spans()
    tool_span = next(s for s in spans if s.name == "get_weather.tool")
    assert tool_span.status.status_code is StatusCode.ERROR
    assert tool_span.attributes[ERROR_TYPE] == "RuntimeError"


def test_failed_workflow_span_records_error_type():
    tracer, exporter = _tracer_and_exporter()
    state = RealtimeTracingState(tracer)
    state.start_workflow_span("Test Agent")

    state.end_workflow_span(error=RuntimeError("boom"))

    (span,) = exporter.get_finished_spans()
    assert span.name == "Realtime Session"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "RuntimeError"


def test_recorded_error_sets_error_type():
    tracer, _ = _tracer_and_exporter()
    state = RealtimeTracingState(tracer)
    state.start_workflow_span("Test Agent")
    state.start_agent_span("Voice Assistant")

    state.record_error(RuntimeError("Connection timeout"))

    attrs = state.agent_spans["Voice Assistant"].attributes
    assert attrs[ERROR_TYPE] == "RuntimeError"


def test_failed_session_records_workflow_error_type():
    from agents.realtime.session import RealtimeSession

    from opentelemetry.instrumentation.openai_agents import _realtime_wrappers as rw

    tracer, exporter = _tracer_and_exporter()
    rw.unwrap_realtime_session()
    rw.wrap_realtime_session(tracer)
    try:
        class FakeSession:
            pass

        session = FakeSession()
        state = RealtimeTracingState(tracer)
        state.start_workflow_span("Test Agent")
        rw._tracing_states[id(session)] = state

        async def fake_aexit(self, exc_type, exc_val, exc_tb):
            return False

        original_aexit = rw._original_methods["__aexit__"]
        rw._original_methods["__aexit__"] = fake_aexit
        try:
            error = RuntimeError("boom")
            asyncio.run(
                RealtimeSession.__aexit__(session, RuntimeError, error, None)
            )
        finally:
            rw._original_methods["__aexit__"] = original_aexit
    finally:
        rw.unwrap_realtime_session()

    (span,) = exporter.get_finished_spans()
    assert span.name == "Realtime Session"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "RuntimeError"


def test_cleanup_runs_when_sdk_exit_raises():
    from agents.realtime.session import RealtimeSession

    from opentelemetry.instrumentation.openai_agents import _realtime_wrappers as rw

    tracer, exporter = _tracer_and_exporter()
    rw.unwrap_realtime_session()
    rw.wrap_realtime_session(tracer)
    try:
        class FakeSession:
            pass

        session = FakeSession()
        state = RealtimeTracingState(tracer)
        state.start_workflow_span("Test Agent")
        rw._tracing_states[id(session)] = state

        async def fake_aexit(self, exc_type, exc_val, exc_tb):
            raise RuntimeError("exit failed")

        original_aexit = rw._original_methods["__aexit__"]
        rw._original_methods["__aexit__"] = fake_aexit
        try:
            with pytest.raises(RuntimeError, match="exit failed"):
                asyncio.run(RealtimeSession.__aexit__(session, None, None, None))
            assert id(session) not in rw._tracing_states
        finally:
            rw._original_methods["__aexit__"] = original_aexit
    finally:
        rw.unwrap_realtime_session()

    (span,) = exporter.get_finished_spans()
    assert span.name == "Realtime Session"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "RuntimeError"
