# anthropic>=1.1.0 returns an AsyncAPIResponse from async with_raw_response calls,
# and its parse() is a coroutine.

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

from opentelemetry.instrumentation.anthropic import _aset_token_usage
from opentelemetry.instrumentation.anthropic.span_utils import aset_response_attributes
from opentelemetry.instrumentation.anthropic.utils import ashared_metrics_attributes
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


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
