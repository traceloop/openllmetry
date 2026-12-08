"""Tests for the accepted shapes of `contents` in set_input_attributes(_sync)."""

import json
from unittest.mock import MagicMock

import pytest
from google.genai import types
from opentelemetry.instrumentation.google_generativeai import span_utils as su
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

QUESTION = "What is the capital of France?"
EXPECTED = [{"role": "user", "parts": [{"type": "text", "content": QUESTION}]}]

CONTENTS_SHAPES = pytest.mark.parametrize(
    "contents",
    [
        (QUESTION,),
        types.Content(role="user", parts=[types.Part(text=QUESTION)]),
        {"role": "user", "parts": [{"text": QUESTION}]},
    ],
    ids=["tuple", "content", "dict"],
)


@pytest.fixture
def span(monkeypatch):
    monkeypatch.setattr(su, "should_send_prompts", lambda: True)
    span = MagicMock()
    span.is_recording.return_value = True
    return span


def _recorded_input_messages(span_mock):
    for call in span_mock.set_attribute.call_args_list:
        args = call[0]
        if args[0] == GenAIAttributes.GEN_AI_INPUT_MESSAGES:
            return json.loads(args[1])
    return None


@CONTENTS_SHAPES
def test_sync_contents_shapes_recorded(span, contents):
    su.set_input_attributes_sync(span, (), {"contents": contents}, "gemini-2.0-flash")

    assert _recorded_input_messages(span) == EXPECTED


@CONTENTS_SHAPES
@pytest.mark.asyncio
async def test_async_contents_shapes_recorded(span, contents):
    await su.set_input_attributes(span, (), {"contents": contents}, "gemini-2.0-flash")

    assert _recorded_input_messages(span) == EXPECTED


NONE_PARTS = pytest.mark.parametrize(
    "none_parts_item",
    [types.Content(role="model"), {"role": "model", "parts": None}],
    ids=["content", "dict"],
)


@NONE_PARTS
def test_sync_none_parts_keeps_other_messages(span, none_parts_item):
    contents = [types.Content(role="user", parts=[types.Part(text=QUESTION)]), none_parts_item]
    su.set_input_attributes_sync(span, (), {"contents": contents}, "gemini-2.0-flash")

    assert _recorded_input_messages(span) == EXPECTED


@NONE_PARTS
@pytest.mark.asyncio
async def test_async_none_parts_keeps_other_messages(span, none_parts_item):
    contents = [types.Content(role="user", parts=[types.Part(text=QUESTION)]), none_parts_item]
    await su.set_input_attributes(span, (), {"contents": contents}, "gemini-2.0-flash")

    assert _recorded_input_messages(span) == EXPECTED
