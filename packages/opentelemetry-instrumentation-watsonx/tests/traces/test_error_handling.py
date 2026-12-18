from unittest.mock import MagicMock

import pytest
from opentelemetry.instrumentation.watsonx import _wrap
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import NoOpTracer
from opentelemetry.trace.status import StatusCode


class _RaisingProcessor(SimpleSpanProcessor):
    """A span processor whose export raises, as a broken exporter would."""

    def __init__(self):
        super().__init__(InMemorySpanExporter())

    def on_end(self, span):
        raise RuntimeError("exporter is down")


def _local_tracer():
    """A tracer on its own provider and exporter, so a test never depends on test order."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer(__name__), exporter


def _generate_wrapper(tracer):
    return _wrap(
        tracer,
        {"span_name": "watsonx.generate", "method": "generate"},
        None,
        None,
        None,
        None,
        None,
    )


def _failing_call(*args, **kwargs):
    raise ValueError("invalid credentials")


def test_watsonx_generate_error_exports_the_span():
    """A failed call still exports its span, marked ERROR, with the exception on it."""
    tracer, exporter = _local_tracer()

    with pytest.raises(ValueError):
        _generate_wrapper(tracer)(_failing_call, MagicMock(), (), {})

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ERROR_TYPE) == "ValueError"
    assert span.attributes.get("gen_ai.system") == "Watsonx"
    events = [e for e in span.events if e.name == "exception"]
    assert len(events) == 1
    assert events[0].attributes["exception.type"] == "ValueError"
    assert "invalid credentials" in events[0].attributes["exception.message"]


def test_watsonx_generate_error_propagates_unchanged():
    """The caller still sees the original exception, not a wrapped or replaced one."""
    tracer, _ = _local_tracer()

    with pytest.raises(ValueError) as raised:
        _generate_wrapper(tracer)(_failing_call, MagicMock(), (), {})

    assert str(raised.value) == "invalid credentials"
    assert raised.value.__cause__ is None


def test_watsonx_error_path_survives_a_non_recording_tracer():
    """A tracer that records nothing must not turn the caller's error into an AttributeError."""
    with pytest.raises(ValueError):
        _generate_wrapper(NoOpTracer())(_failing_call, MagicMock(), (), {})


def test_watsonx_error_path_survives_a_failing_exporter():
    """Telemetry failing while the error span is exported must not replace the caller's error."""
    provider = TracerProvider()
    provider.add_span_processor(_RaisingProcessor())

    with pytest.raises(ValueError):
        _generate_wrapper(provider.get_tracer(__name__))(_failing_call, MagicMock(), (), {})
