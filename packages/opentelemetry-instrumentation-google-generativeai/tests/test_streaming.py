import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import opentelemetry.instrumentation.google_generativeai as google_generativeai
from opentelemetry.instrumentation.google_generativeai import span_utils
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


def _make_chunk(text, finish_reason=None):
    reason = SimpleNamespace(name=finish_reason) if finish_reason else None
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=reason)],
    )


def _output_messages(span):
    for call in span.set_attribute.call_args_list:
        if call.args[0] == GenAIAttributes.GEN_AI_OUTPUT_MESSAGES:
            return json.loads(call.args[1])
    return None


def _assert_stream_output(span):
    messages = _output_messages(span)
    assert messages is not None
    assert messages[0]["parts"] == [{"type": "text", "content": "first second"}]
    assert messages[0]["finish_reason"] == "stop"
    assert (
        GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS,
        ["stop"],
    ) in [call.args for call in span.set_attribute.call_args_list]


def test_streaming_response_records_all_text_chunks(monkeypatch):
    monkeypatch.setattr(google_generativeai, "should_emit_events", lambda: False)
    monkeypatch.setattr(span_utils, "should_send_prompts", lambda: True)
    span = MagicMock()
    span.is_recording.return_value = True
    response = iter([_make_chunk("first "), _make_chunk("second", "STOP")])

    list(
        google_generativeai._build_from_streaming_response(
            span, response, "gemini-pro", None, None
        )
    )

    _assert_stream_output(span)
    span.end.assert_called_once()


@pytest.mark.asyncio
async def test_async_streaming_response_records_all_text_chunks(monkeypatch):
    monkeypatch.setattr(google_generativeai, "should_emit_events", lambda: False)
    monkeypatch.setattr(span_utils, "should_send_prompts", lambda: True)
    span = MagicMock()

    async def response():
        yield _make_chunk("first ")
        yield _make_chunk("second", "STOP")

    async for _ in google_generativeai._abuild_from_streaming_response(
        span, response(), "gemini-pro", None, None
    ):
        pass

    _assert_stream_output(span)
    span.end.assert_called_once()
