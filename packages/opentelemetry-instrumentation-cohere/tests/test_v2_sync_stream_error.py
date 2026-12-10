from unittest.mock import Mock

import pytest
from opentelemetry.instrumentation.cohere.streaming import (
    process_chat_v2_streaming_response,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import LLMRequestTypeValues


def _failing_stream():
    yield {"type": "message-start"}
    raise RuntimeError("boom")


def test_sync_v2_stream_records_error():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom") as excinfo:
        for _ in process_chat_v2_streaming_response(span, Mock(), LLMRequestTypeValues.CHAT, _failing_stream()):
            pass

    span.set_attribute.assert_any_call(ERROR_TYPE, "RuntimeError")
    span.record_exception.assert_called_once_with(excinfo.value)
    status = span.set_status.call_args.args[0]
    assert status.status_code.name == "ERROR"
    assert status.description == "boom"
    span.end.assert_called_once()
