"""Unit test for the async Google Generative AI stream wrapper's span lifecycle.

The wrapper must end its span even when the wrapped stream fails; a fake async
generator is the faithful boundary, with no provider request or cassette.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from opentelemetry.instrumentation.google_generativeai import (
    _abuild_from_streaming_response,
    _build_from_streaming_response,
)


async def _failing_stream():
    yield SimpleNamespace(text="hi")
    raise RuntimeError("boom")


def _failing_sync_stream():
    yield SimpleNamespace(text="hi")
    raise RuntimeError("boom")


@pytest.mark.asyncio
async def test_async_stream_ends_span_when_iteration_fails():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        async for _ in _abuild_from_streaming_response(span, _failing_stream(), Mock(), Mock(), Mock()):
            pass

    span.end.assert_called_once()


def test_sync_stream_ends_span_when_iteration_fails():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        for _ in _build_from_streaming_response(span, _failing_sync_stream(), "model", Mock(), Mock()):
            pass

    span.end.assert_called_once()
