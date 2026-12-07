from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from opentelemetry.instrumentation.google_generativeai import (
    _abuild_from_streaming_response,
    _build_from_streaming_response,
)


def _chunk(text):
    part = SimpleNamespace(text=text)
    candidate = SimpleNamespace(
        index=None,
        content=SimpleNamespace(parts=[part], role="assistant"),
        finish_reason="STOP",
    )
    return SimpleNamespace(text=text, candidates=[candidate], usage_metadata=None)


def test_sync_uses_final_chunk_for_choice_events():
    span = Mock()
    event_logger = Mock()
    chunk = _chunk("he")
    chunk2 = _chunk("llo")

    with (
        patch(
            "opentelemetry.instrumentation.google_generativeai.should_emit_events",
            return_value=True,
        ),
        patch("opentelemetry.instrumentation.google_generativeai.emit_choice_events") as emit_choice_events,
        patch("opentelemetry.instrumentation.google_generativeai.set_model_response_attributes"),
    ):
        list(_build_from_streaming_response(span, iter([chunk, chunk2]), "model", event_logger, Mock()))

    emit_choice_events.assert_called_once()
    aggregated = emit_choice_events.call_args.args[0]
    assert len(aggregated.candidates) == 1
    candidate = aggregated.candidates[0]
    assert candidate.index == 0
    assert candidate.content.role == "assistant"
    assert candidate.finish_reason == "STOP"
    assert [part.text for part in candidate.content.parts] == ["he", "llo"]


@pytest.mark.asyncio
async def test_async_uses_final_chunk_for_choice_events():
    span = Mock()
    event_logger = Mock()
    chunk = _chunk("he")
    chunk2 = _chunk("llo")

    async def stream():
        yield chunk
        yield chunk2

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

    emit_choice_events.assert_called_once()
    aggregated = emit_choice_events.call_args.args[0]
    assert len(aggregated.candidates) == 1
    candidate = aggregated.candidates[0]
    assert candidate.index == 0
    assert candidate.content.role == "assistant"
    assert candidate.finish_reason == "STOP"
    assert [part.text for part in candidate.content.parts] == ["he", "llo"]
