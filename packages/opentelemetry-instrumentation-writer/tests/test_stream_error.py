from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from opentelemetry.instrumentation.writer import (
    _create_async_stream_processor,
    _create_stream_processor,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE


class _FailingStream:
    def __init__(self):
        self.response = SimpleNamespace(request=SimpleNamespace(url=SimpleNamespace(path="/v1/chat")))

    def __iter__(self):
        return self

    def __next__(self):
        raise RuntimeError("boom")


class _FailingAsyncStream:
    def __init__(self):
        self.response = SimpleNamespace(request=SimpleNamespace(url=SimpleNamespace(path="/v1/chat")))

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise RuntimeError("boom")


def _assert_error_telemetry(span, exc):
    span.set_attribute.assert_any_call(ERROR_TYPE, "RuntimeError")
    span.record_exception.assert_called_once_with(exc)
    status = span.set_status.call_args.args[0]
    assert status.status_code.name == "ERROR"
    assert status.description == "boom"


def test_sync_stream_records_error():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom") as excinfo:
        for _ in _create_stream_processor(_FailingStream(), span, Mock(), 0, None, None, None, None, "chat"):
            pass

    _assert_error_telemetry(span, excinfo.value)


@pytest.mark.asyncio
async def test_async_stream_records_error():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom") as excinfo:
        async for _ in _create_async_stream_processor(
            _FailingAsyncStream(), span, Mock(), 0, None, None, None, None, "chat"
        ):
            pass

    _assert_error_telemetry(span, excinfo.value)
