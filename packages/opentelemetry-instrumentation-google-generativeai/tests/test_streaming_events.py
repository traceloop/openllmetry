from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from opentelemetry.instrumentation.google_generativeai import (
    _abuild_from_streaming_response,
    _build_from_streaming_response,
)


def _chunk(text):
    return SimpleNamespace(text=text, candidates=[], usage_metadata=None)


def test_sync_uses_final_chunk_for_choice_events():
    span = Mock()
    event_logger = Mock()
    chunk = _chunk("hello")

    with (
        patch(
            "opentelemetry.instrumentation.google_generativeai.should_emit_events",
            return_value=True,
        ),
        patch("opentelemetry.instrumentation.google_generativeai.emit_choice_events") as emit_choice_events,
        patch("opentelemetry.instrumentation.google_generativeai.set_model_response_attributes"),
    ):
        list(_build_from_streaming_response(span, iter([chunk]), "model", event_logger, Mock()))

    emit_choice_events.assert_called_once_with(chunk, event_logger)


@pytest.mark.asyncio
async def test_async_uses_final_chunk_for_choice_events():
    span = Mock()
    event_logger = Mock()
    chunk = _chunk("hello")

    async def stream():
        yield chunk

    with (
        patch(
            "opentelemetry.instrumentation.google_generativeai.should_emit_events",
            return_value=True,
        ),
        patch("opentelemetry.instrumentation.google_generativeai.emit_choice_events") as emit_choice_events,
        patch("opentelemetry.instrumentation.google_generativeai.set_model_response_attributes"),
    ):
        async for _ in _abuild_from_streaming_response(span, stream(), "model", event_logger, Mock()):
            pass

    emit_choice_events.assert_called_once_with(chunk, event_logger)
