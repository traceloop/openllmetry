import asyncio

import opentelemetry.instrumentation.vertexai as vertexai
import pytest
from opentelemetry.instrumentation.vertexai import _awrap, _wrap
from opentelemetry.instrumentation.vertexai.config import Config
from opentelemetry.instrumentation.vertexai.utils import dont_throw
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


async def test_async_cancellation_ends_span(tracer_provider, span_exporter):
    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError()

    wrapper = _awrap(tracer_provider.get_tracer(__name__), None, TO_WRAP)
    with pytest.raises(asyncio.CancelledError):
        await wrapper(cancelled, object(), (), {})

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes["error.type"] == "CancelledError"


def test_sync_request_handling_error_ends_span(
    tracer_provider, span_exporter, monkeypatch
):
    def broken(*args, **kwargs):
        raise RuntimeError("request handling failed")

    monkeypatch.setattr(vertexai, "set_model_input_attributes", broken)

    wrapper = _wrap(tracer_provider.get_tracer(__name__), None, TO_WRAP)
    with pytest.raises(RuntimeError):
        wrapper(lambda: None, object(), (), {})

    _assert_failed_span(span_exporter)


async def test_async_request_handling_error_does_not_block_call(
    tracer_provider, span_exporter, monkeypatch
):
    async def broken(*args, **kwargs):
        raise RuntimeError("request handling failed")

    async def succeeding():
        return None

    monkeypatch.setattr(vertexai, "set_input_attributes", dont_throw(broken))

    wrapper = _awrap(tracer_provider.get_tracer(__name__), None, TO_WRAP)
    assert await wrapper(succeeding, object(), (), {}) is None

    assert len(span_exporter.get_finished_spans()) == 1


class _FunctionCallOnlyCandidate:
    @property
    def text(self):
        raise ValueError("response has no text")


class _FunctionCallOnlyResponse:
    usage_metadata = None
    candidates = [_FunctionCallOnlyCandidate()]


def test_response_handling_error_ends_span(tracer_provider, span_exporter):
    response = _FunctionCallOnlyResponse()

    wrapper = _wrap(tracer_provider.get_tracer(__name__), None, TO_WRAP)
    assert wrapper(lambda: response, object(), (), {}) is response

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.OK


def test_failing_exception_logger_does_not_throw(monkeypatch):
    def broken_logger(error):
        raise LookupError("logger failed")

    def failing():
        raise RuntimeError("instrumentation failed")

    monkeypatch.setattr(Config, "exception_logger", broken_logger)

    assert dont_throw(failing)() is None
