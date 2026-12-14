"""Regression tests: failed generate_content calls must produce a failed span.

The wrappers are exercised directly with a raising callable so the tests need no
API key, no cassette and no network.
"""

import asyncio

import pytest
from opentelemetry.instrumentation import google_generativeai as instrumentation
from opentelemetry.instrumentation.google_generativeai import (
    _awrap,
    _end_span,
    _set_span_error,
    _wrap,
)
from opentelemetry.instrumentation.google_generativeai.config import Config
from opentelemetry.instrumentation.google_generativeai.utils import dont_throw
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode


class _RaisingSpanProcessor:
    """A SpanProcessor whose ``on_end`` blows up, as user processors can."""

    def __init__(self):
        self.calls = 0

    def on_start(self, span, parent_context=None):
        pass

    def _on_ending(self, span):
        pass

    def on_end(self, span):
        self.calls += 1
        raise RuntimeError("span processor failed")

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=30000):
        return True


def _tracer(processor=None):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    if processor:
        provider.add_span_processor(processor)
    return provider.get_tracer("test"), exporter


def _call_wrapped(tracer, exc):
    def boom(*args, **kwargs):
        raise exc

    return _wrap(tracer, None, {}, None, None)(boom, None, (), {})


def _call_wrapped_async(tracer, exc):
    async def boom(*args, **kwargs):
        raise exc

    wrapper = _awrap(tracer, None, {}, None, None)
    return asyncio.run(wrapper(boom, None, (), {}))


def _exception_events(span):
    return [e for e in span.events if e.name == "exception"]


def test_sync_failure_sets_error_type_and_error_status(monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    tracer, exporter = _tracer()

    with pytest.raises(ValueError, match="boom"):
        _call_wrapped(tracer, ValueError("boom"))

    span = exporter.get_finished_spans()[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "ValueError"
    events = _exception_events(span)
    assert len(events) == 1
    assert events[0].attributes["exception.type"] == "ValueError"
    assert "boom" in events[0].attributes["exception.message"]
    stack = events[0].attributes["exception.stacktrace"]
    assert "  File " in stack and "in boom" in stack


def test_async_failure_sets_error_type_and_error_status(monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    tracer, exporter = _tracer()

    with pytest.raises(ValueError, match="boom"):
        _call_wrapped_async(tracer, ValueError("boom"))

    span = exporter.get_finished_spans()[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "ValueError"
    assert _exception_events(span)[0].attributes["exception.type"] == "ValueError"


def test_sync_failure_hides_content_when_disabled(monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    tracer, exporter = _tracer()

    with pytest.raises(ValueError):
        _call_wrapped(tracer, ValueError("prompt and answer leaked here"))

    span = exporter.get_finished_spans()[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "ValueError"
    assert span.status.description is None
    event = _exception_events(span)[0]
    assert event.attributes["exception.type"] == "ValueError"
    assert event.attributes["exception.message"] == ""
    stack = event.attributes["exception.stacktrace"]
    assert "in boom" in stack
    assert "raise exc" not in stack
    assert "prompt and answer leaked here" not in stack


def test_async_failure_hides_content_when_disabled(monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    tracer, exporter = _tracer()

    with pytest.raises(ValueError):
        _call_wrapped_async(tracer, ValueError("prompt and answer leaked here"))

    span = exporter.get_finished_spans()[0]
    event = _exception_events(span)[0]
    assert span.status.description is None
    assert event.attributes["exception.message"] == ""
    assert "prompt and answer leaked here" not in event.attributes["exception.stacktrace"]


@pytest.mark.parametrize(
    "call", [_call_wrapped, _call_wrapped_async], ids=["sync", "async"]
)
def test_original_exception_survives_a_failing_span_processor(call):
    raising = _RaisingSpanProcessor()
    tracer, _ = _tracer(raising)

    with pytest.raises(ValueError, match="provider said no"):
        call(tracer, ValueError("provider said no"))

    assert raising.calls == 1


def test_error_path_ends_the_span(monkeypatch):
    tracer, _ = _tracer()
    ended = []
    monkeypatch.setattr(instrumentation, "_end_span", ended.append)

    with pytest.raises(ValueError):
        _call_wrapped(tracer, ValueError("boom"))

    assert len(ended) == 1




def test_end_span_swallows_processor_failures():
    raising = _RaisingSpanProcessor()
    tracer, _ = _tracer(raising)
    span = tracer.start_span("direct")

    _end_span(span)

    assert raising.calls == 1
    assert not span.is_recording()


def test_set_span_error_keeps_frames_without_source_lines(monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    tracer, exporter = _tracer()
    span = tracer.start_span("direct")

    try:
        raise KeyError("secret payload")
    except KeyError as exc:
        _set_span_error(span, exc)

    event = span.events[0]
    assert event.attributes["exception.stacktrace"].startswith("  File ")
    assert "secret payload" not in event.attributes["exception.stacktrace"]


def test_dont_throw_survives_a_raising_exception_logger(caplog):
    original = Config.exception_logger

    def boom(_exc):
        raise RuntimeError("user hook failed")

    Config.exception_logger = boom
    try:
        with caplog.at_level("DEBUG"):
            dont_throw(lambda: 1 / 0)()
    finally:
        Config.exception_logger = original

    assert any("exception logger failed" in r.message for r in caplog.records)


def test_dont_throw_logs_no_traceback_when_content_disabled(monkeypatch, caplog):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    def fail():
        raise ValueError("prompt and answer leaked here")

    with caplog.at_level("DEBUG"):
        dont_throw(fail)()

    assert "prompt and answer leaked here" not in caplog.text
    assert "ValueError" in caplog.text

