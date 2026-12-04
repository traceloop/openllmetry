from unittest.mock import Mock

import pytest

from opentelemetry.instrumentation.watsonx import _build_and_set_stream_response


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
