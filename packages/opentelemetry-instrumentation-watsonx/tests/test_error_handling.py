import pytest
from opentelemetry.instrumentation.watsonx import _wrap
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace.status import StatusCode


@pytest.mark.parametrize("method", ["generate", "generate_text_stream"])
def test_failed_call_ends_span_with_error(method):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    wrapper = _wrap(
        provider.get_tracer(__name__),
        {"span_name": "watsonx.generate", "method": method},
        None,
        None,
        None,
        None,
        None,
    )

    def failing_call(*args, **kwargs):
        raise RuntimeError("model failed")

    with pytest.raises(RuntimeError, match="model failed"):
        wrapper(failing_call, None, (), {})

    (span,) = exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "RuntimeError"
    assert [e.name for e in span.events] == ["exception"]
