"""Unit test for the async Google Generative AI stream wrapper's span lifecycle.

The wrapper must end its span even when the wrapped stream fails; a fake async
generator is the faithful boundary, with no provider request or cassette.
"""

from types import SimpleNamespace
from unittest.mock import Mock

from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

import pytest
from opentelemetry.instrumentation.google_generativeai import (
    _abuild_from_streaming_response,
    _build_from_streaming_response,
)


async def _failing_stream():
    yield SimpleNamespace(text="hi")
    raise RuntimeError("boom")


def _failing_sync_stream():
    yield SimpleNamespace(text="hi")
    raise RuntimeError("boom")


@pytest.mark.asyncio
async def test_async_stream_ends_span_when_iteration_fails():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        async for _ in _abuild_from_streaming_response(span, _failing_stream(), Mock(), Mock(), Mock()):
            pass

    span.end.assert_called_once()
    _assert_error_telemetry(span)



def _assert_error_telemetry(span):
    span.set_attribute.assert_called_once_with(ERROR_TYPE, "RuntimeError")
    span.record_exception.assert_called_once()
    span.set_status.assert_called_once_with(StatusCode.ERROR)

def test_sync_stream_ends_span_when_iteration_fails():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        for _ in _build_from_streaming_response(span, _failing_sync_stream(), "model", Mock(), Mock()):
            pass

    span.end.assert_called_once()
    _assert_error_telemetry(span)
