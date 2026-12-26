# anthropic>=1.1.0 returns an AsyncAPIResponse from async with_raw_response calls,
# and its parse() is a coroutine.

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from opentelemetry.instrumentation.anthropic import (
    _ahandle_response,
    _aset_token_usage,
    _handle_response,
)
from opentelemetry.instrumentation.anthropic.config import Config
from opentelemetry.instrumentation.anthropic.span_utils import aset_response_attributes
from opentelemetry.instrumentation.anthropic.utils import ashared_metrics_attributes
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


class _RawResponse:
    def __init__(self, parsed):
        self._parsed = parsed

    def parse(self):
        return self._parsed


class _AsyncRawResponse:
    def __init__(self, parsed):
        self._parsed = parsed

    async def parse(self):
        return self._parsed


def _message():
    return SimpleNamespace(
        id="msg_abc123",
        model="claude-3-haiku-20240307",
        role="assistant",
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="Hello")],
        usage=SimpleNamespace(
            input_tokens=12,
            output_tokens=7,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )


def _span():
    attributes = {}
    span = MagicMock()
    span.attributes = attributes
    span.set_attribute = lambda k, v: attributes.update({k: v})
    return span


def test_aset_response_attributes_awaits_async_parse():
    span = _span()
    asyncio.run(aset_response_attributes(span, _AsyncRawResponse(_message())))

    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "claude-3-haiku-20240307"
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == "msg_abc123"
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 12
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 7


def test_ashared_metrics_attributes_awaits_async_parse():
    attributes = asyncio.run(ashared_metrics_attributes(_AsyncRawResponse(_message())))

    assert attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "claude-3-haiku-20240307"


def test_aset_token_usage_awaits_async_parse():
    span = _span()
    token_histogram = MagicMock()
    asyncio.run(
        _aset_token_usage(
            span,
            anthropic=MagicMock(),
            request={},
            response=_AsyncRawResponse(_message()),
            token_histogram=token_histogram,
        )
    )

    recorded = sorted(call.args[0] for call in token_histogram.record.call_args_list)
    assert recorded == [7, 12]
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 12
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 7


def _choice_events(event_logger):
    return [
        call.args[0]
        for call in event_logger.emit.call_args_list
        if call.args[0].event_name == "gen_ai.choice"
    ]


def test_ahandle_response_emits_choice_for_async_raw_response(monkeypatch):
    monkeypatch.setattr(Config, "use_legacy_attributes", False)
    event_logger = MagicMock()

    asyncio.run(_ahandle_response(_span(), event_logger, _AsyncRawResponse(_message())))

    (choice,) = _choice_events(event_logger)
    assert choice.body["message"]["content"] == "Hello"


def test_handle_response_emits_choice_for_raw_response(monkeypatch):
    monkeypatch.setattr(Config, "use_legacy_attributes", False)
    event_logger = MagicMock()

    _handle_response(_span(), event_logger, _RawResponse(_message()))

    (choice,) = _choice_events(event_logger)
    assert choice.body["message"]["content"] == "Hello"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_with_streaming_response_records_response_and_usage(
    instrument_legacy, async_anthropic_client, span_exporter
):
    async with async_anthropic_client.messages.with_streaming_response.create(
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": "Tell me a joke about OpenTelemetry",
            }
        ],
        model="claude-haiku-4-5-20251001",
    ) as response:
        message = await response.parse()

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["anthropic.chat"]
    anthropic_span = spans[0]
    assert anthropic_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "claude-haiku-4-5-20251001"
    assert anthropic_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == message.id
    assert anthropic_span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == message.usage.input_tokens
    assert anthropic_span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == message.usage.output_tokens
    assert message.usage.input_tokens > 0
    assert message.usage.output_tokens > 0
