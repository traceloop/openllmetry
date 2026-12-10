from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from opentelemetry.instrumentation.vertexai import (
    _abuild_from_streaming_response,
    _build_from_streaming_response,
)


def _chunk(text):
    return SimpleNamespace(text=text, usage_metadata=None)


@pytest.mark.asyncio
async def test_async_uses_accumulated_text_for_response():
    span = Mock()
    event_logger = Mock()

    async def stream():
        yield _chunk("he")
        yield _chunk("llo")

    with (
        patch(
            "opentelemetry.instrumentation.vertexai.should_emit_events",
            return_value=True,
        ),
        patch("opentelemetry.instrumentation.vertexai.emit_response_events") as emit_response_events,
        patch("opentelemetry.instrumentation.vertexai.set_model_response_attributes"),
    ):
        async for _ in _abuild_from_streaming_response(span, event_logger, stream(), "model"):
            pass

    emit_response_events.assert_called_once_with("hello", event_logger)


def test_sync_uses_accumulated_text_for_response():
    span = Mock()
    event_logger = Mock()

    with (
        patch(
            "opentelemetry.instrumentation.vertexai.should_emit_events",
            return_value=True,
        ),
        patch("opentelemetry.instrumentation.vertexai.emit_response_events") as emit_response_events,
        patch("opentelemetry.instrumentation.vertexai.set_model_response_attributes"),
    ):
        list(_build_from_streaming_response(span, event_logger, iter([_chunk("he"), _chunk("llo")]), "model"))

    emit_response_events.assert_called_once_with("hello", event_logger)
