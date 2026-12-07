from unittest.mock import Mock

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

    async def aclose(self):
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

    await stream.aclose()

    assert wrapped.closed
    stream._complete_instrumentation.assert_called_once()
