import pytest
from opentelemetry.instrumentation.vertexai import _awrap, _wrap
from opentelemetry.trace.status import StatusCode

TO_WRAP = {"span_name": "vertexai.generate_content"}


def _assert_failed_span(span_exporter):
    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "RuntimeError"
    assert [event.name for event in span.events] == ["exception"]


def test_sync_error_ends_span(tracer_provider, span_exporter):
    error = RuntimeError("provider failed")

    def failing(*args, **kwargs):
        raise error

    wrapper = _wrap(tracer_provider.get_tracer(__name__), None, TO_WRAP)
    with pytest.raises(RuntimeError) as raised:
        wrapper(failing, object(), (), {})

    assert raised.value is error
    _assert_failed_span(span_exporter)


async def test_async_error_ends_span(tracer_provider, span_exporter):
    error = RuntimeError("provider failed")

    async def failing(*args, **kwargs):
        raise error

    wrapper = _awrap(tracer_provider.get_tracer(__name__), None, TO_WRAP)
    with pytest.raises(RuntimeError) as raised:
        await wrapper(failing, object(), (), {})

    assert raised.value is error
    _assert_failed_span(span_exporter)
