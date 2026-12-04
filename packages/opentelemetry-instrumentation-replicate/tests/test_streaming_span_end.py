from unittest.mock import Mock

import pytest

from opentelemetry.instrumentation.replicate import _build_from_streaming_response


def _failing_stream():
    yield "chunk"
    raise RuntimeError("boom")


def test_stream_ends_span_on_error():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        for _ in _build_from_streaming_response(span, Mock(), _failing_stream()):
            pass

    span.end.assert_called_once()
