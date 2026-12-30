import asyncio
from unittest.mock import Mock

from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

import pytest

from opentelemetry.instrumentation.vertexai import (
    _abuild_from_streaming_response,
    _build_from_streaming_response,
)



def _assert_error_telemetry(span):
    span.set_attribute.assert_called_once_with(ERROR_TYPE, "RuntimeError")
    span.record_exception.assert_called_once()
    assert span.set_status.call_args.args[0].status_code == StatusCode.ERROR


class _FakeItem:
    def __init__(self, text="chunk"):
        self.text = text
        self.usage_metadata = None


def _failing_stream():
    yield _FakeItem()
    raise RuntimeError("boom")


async def _failing_async_stream():
    yield _FakeItem()
    raise RuntimeError("boom")


def test_sync_stream_ends_span_on_error():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        for _ in _build_from_streaming_response(span, Mock(), _failing_stream(), "model"):
            pass

    span.end.assert_called_once()
    _assert_error_telemetry(span)


def test_async_stream_ends_span_on_error():
    span = Mock()

    async def consume():
        async for _ in _abuild_from_streaming_response(span, Mock(), _failing_async_stream(), "model"):
            pass

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(consume())

    span.end.assert_called_once()
    _assert_error_telemetry(span)
