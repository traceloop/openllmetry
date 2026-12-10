import asyncio
from unittest.mock import Mock, patch

import pytest

from opentelemetry.instrumentation.anthropic.streaming import (
    AnthropicAsyncStream,
    AnthropicStream,
)


class _FakeStream:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class _FakeAsyncStream:
    def __init__(self):
        self.closed = False

    async def close(self):
        self.closed = True


def test_sync_close_completes_instrumentation():
    wrapped = _FakeStream()
    stream = AnthropicStream(Mock(), wrapped, Mock(), 0)
    stream._complete_instrumentation = Mock()

    stream.close()

    assert wrapped.closed
    stream._complete_instrumentation.assert_called_once()


@pytest.mark.asyncio
async def test_async_aclose_completes_instrumentation():
    wrapped = _FakeAsyncStream()
    stream = AnthropicAsyncStream(Mock(), wrapped, Mock(), 0)
    stream._complete_instrumentation = Mock()

    await stream.close()

    assert wrapped.closed
    stream._complete_instrumentation.assert_called_once()


def test_sync_close_failure_is_recorded():
    class _BrokenStream:
        def close(self):
            raise RuntimeError("close failed")

    stream = AnthropicStream(Mock(), _BrokenStream(), Mock(), 0)
    stream._complete_instrumentation = Mock()

    with (
        pytest.raises(RuntimeError, match="close failed"),
        patch("opentelemetry.instrumentation.anthropic.streaming._handle_stream_error") as handle_stream_error,
    ):
        stream.close()

    handle_stream_error.assert_called_once()
    stream._complete_instrumentation.assert_not_called()


def test_sync_close_ends_span_when_completion_raises():
    stream = AnthropicStream(Mock(), _FakeStream(), Mock(), 0)

    with patch(
        "opentelemetry.instrumentation.anthropic.streaming._handle_streaming_response",
        side_effect=RuntimeError("partial tool args"),
    ):
        stream.close()

    stream._span.end.assert_called_once()


@pytest.mark.asyncio
async def test_async_close_failure_is_recorded():
    class _BrokenAsyncStream:
        async def close(self):
            raise RuntimeError("close failed")

    stream = AnthropicAsyncStream(Mock(), _BrokenAsyncStream(), Mock(), 0)
    stream._complete_instrumentation = Mock()

    with (
        pytest.raises(RuntimeError, match="close failed"),
        patch("opentelemetry.instrumentation.anthropic.streaming._handle_stream_error") as handle_stream_error,
    ):
        await stream.close()

    handle_stream_error.assert_called_once()
    stream._complete_instrumentation.assert_not_called()


@pytest.mark.asyncio
async def test_async_close_ends_span_when_completion_raises():
    stream = AnthropicAsyncStream(Mock(), _FakeAsyncStream(), Mock(), 0)

    with patch(
        "opentelemetry.instrumentation.anthropic.streaming._handle_streaming_response",
        side_effect=RuntimeError("partial tool args"),
    ):
        await stream.close()

    stream._span.end.assert_called_once()


@pytest.mark.asyncio
async def test_async_cancelled_close_completes_instrumentation():
    class _CancelledStream:
        async def close(self):
            raise asyncio.CancelledError()

    stream = AnthropicAsyncStream(Mock(), _CancelledStream(), Mock(), 0)
    stream._complete_instrumentation = Mock()

    with pytest.raises(asyncio.CancelledError):
        await stream.close()

    stream._complete_instrumentation.assert_called_once()
