from unittest.mock import Mock

import pytest
from opentelemetry.instrumentation.cohere.streaming import (
    aprocess_chat_v1_streaming_response,
    process_chat_v1_streaming_response,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import LLMRequestTypeValues


def _failing_stream():
    yield {"event_type": "text-generation"}
    raise RuntimeError("boom")


async def _failing_async_stream():
    yield {"event_type": "text-generation"}
    raise RuntimeError("boom")


def _assert_error_telemetry(span, exc):
    span.set_attribute.assert_any_call(ERROR_TYPE, "RuntimeError")
    span.record_exception.assert_called_once_with(exc)
    status = span.set_status.call_args.args[0]
    assert status.status_code.name == "ERROR"
    assert status.description == "boom"


def test_sync_v1_stream_records_error():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom") as excinfo:
        for _ in process_chat_v1_streaming_response(span, Mock(), LLMRequestTypeValues.CHAT, _failing_stream()):
            pass

    _assert_error_telemetry(span, excinfo.value)


@pytest.mark.asyncio
async def test_async_v1_stream_records_error():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom") as excinfo:
        async for _ in aprocess_chat_v1_streaming_response(
            span, Mock(), LLMRequestTypeValues.CHAT, _failing_async_stream()
        ):
            pass

    _assert_error_telemetry(span, excinfo.value)
