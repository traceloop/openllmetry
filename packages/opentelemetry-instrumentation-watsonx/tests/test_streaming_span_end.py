from unittest.mock import Mock

from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

import pytest

from opentelemetry.instrumentation.watsonx import _build_and_set_stream_response



def _assert_error_telemetry(span):
    span.set_attribute.assert_called_once_with(ERROR_TYPE, "RuntimeError")
    span.record_exception.assert_called_once()
    assert span.set_status.call_args.args[0].status_code == StatusCode.ERROR

def _chunk():
    return {
        "model_id": "model",
        "results": [
            {
                "generated_text": "hi",
                "input_token_count": 1,
                "generated_token_count": 1,
                "stop_reason": "eos",
            }
        ],
    }


def _failing_stream():
    yield _chunk()
    raise RuntimeError("boom")


def test_stream_ends_span_on_error():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        for _ in _build_and_set_stream_response(span, Mock(), _failing_stream(), False, None, None, None, 0):
            pass

    span.end.assert_called_once()
    _assert_error_telemetry(span)
