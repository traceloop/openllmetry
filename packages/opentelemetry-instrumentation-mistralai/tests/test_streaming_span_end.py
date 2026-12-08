"""Unit test for the async Mistral stream wrapper's span lifecycle.

The wrapper must end its span even when the wrapped stream fails; a fake async
generator is the faithful boundary, with no provider request or cassette.
"""

from types import SimpleNamespace
from unittest.mock import Mock

from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

import pytest
from opentelemetry.instrumentation.mistralai import (
    _aaccumulate_streaming_response,
    _accumulate_streaming_response,
)
from opentelemetry.semconv_ai import LLMRequestTypeValues



def _assert_error_telemetry(span):
    span.set_attribute.assert_called_once_with(ERROR_TYPE, "RuntimeError")
    span.record_exception.assert_called_once()
    assert span.set_status.call_args.args[0].status_code == StatusCode.ERROR

async def _failing_stream():
    yield SimpleNamespace(model="", usage=None, id="", choices=[])
    raise RuntimeError("boom")


def _failing_sync_stream():
    yield SimpleNamespace(model="", usage=None, id="", choices=[])
    raise RuntimeError("boom")


@pytest.mark.asyncio
async def test_async_stream_ends_span_when_iteration_fails():
    span = Mock()
    event_logger = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        async for _ in _aaccumulate_streaming_response(
            span, event_logger, LLMRequestTypeValues.CHAT, _failing_stream()
        ):
            pass

    span.end.assert_called_once()
    _assert_error_telemetry(span)


def test_sync_stream_ends_span_when_iteration_fails():
    span = Mock()
    event_logger = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        for _ in _accumulate_streaming_response(span, event_logger, LLMRequestTypeValues.CHAT, _failing_sync_stream()):
            pass

    span.end.assert_called_once()
    _assert_error_telemetry(span)
