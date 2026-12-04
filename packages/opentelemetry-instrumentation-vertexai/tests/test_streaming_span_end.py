import asyncio
from unittest.mock import Mock

import pytest

from opentelemetry.instrumentation.vertexai import (
    _abuild_from_streaming_response,
    _build_from_streaming_response,
)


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


def test_async_stream_ends_span_on_error():
    span = Mock()

    async def consume():
        async for _ in _abuild_from_streaming_response(span, Mock(), _failing_async_stream(), "model"):
            pass

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(consume())

    span.end.assert_called_once()
