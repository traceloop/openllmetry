from unittest.mock import Mock

from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

import pytest

from opentelemetry.instrumentation.replicate import _build_from_streaming_response



def _assert_error_telemetry(span):
    span.set_attribute.assert_called_once_with(ERROR_TYPE, "RuntimeError")
    span.record_exception.assert_called_once()
    assert span.set_status.call_args.args[0].status_code == StatusCode.ERROR

def _failing_stream():
    yield "chunk"
    raise RuntimeError("boom")


def test_stream_ends_span_on_error():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        for _ in _build_from_streaming_response(span, Mock(), _failing_stream()):
            pass

    span.end.assert_called_once()
    _assert_error_telemetry(span)
