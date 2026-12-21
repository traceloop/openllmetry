"""A reported token count of zero must reach the span, not be dropped."""

from unittest.mock import MagicMock

from opentelemetry.instrumentation.openai.shared.chat_wrappers import (
    _set_streaming_token_metrics,
)
from opentelemetry.instrumentation.openai.shared.completion_wrappers import (
    _set_token_usage,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


def _attributes(span: MagicMock) -> dict:
    return {call.args[0]: call.args[1] for call in span.set_attribute.call_args_list}


def test_streaming_zero_completion_tokens_is_recorded() -> None:
    span = MagicMock()
    complete_response = {"usage": {"prompt_tokens": 5, "completion_tokens": 0}}

    _set_streaming_token_metrics({}, complete_response, span, None, {})

    attributes = _attributes(span)
    assert attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 0
    assert attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 5
    assert attributes["gen_ai.usage.total_tokens"] == 5


def test_streaming_zero_prompt_tokens_is_recorded() -> None:
    span = MagicMock()
    complete_response = {"usage": {"prompt_tokens": 0, "completion_tokens": 7}}

    _set_streaming_token_metrics({}, complete_response, span, None, {})

    attributes = _attributes(span)
    assert attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 0
    assert attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 7


def test_completion_zero_completion_tokens_is_recorded() -> None:
    span = MagicMock()
    complete_response = {"usage": {"prompt_tokens": 4, "completion_tokens": 0}}

    _set_token_usage(span, {}, complete_response)

    attributes = _attributes(span)
    assert attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 0
    assert attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 4


def test_missing_usage_still_sets_nothing() -> None:
    span = MagicMock()

    _set_streaming_token_metrics({}, {}, span, None, {})

    assert span.set_attribute.call_args_list == []


def test_streaming_missing_completion_tokens_writes_no_total() -> None:
    span = MagicMock()
    complete_response = {"usage": {"prompt_tokens": 5}}

    _set_streaming_token_metrics({}, complete_response, span, None, {})

    attributes = _attributes(span)
    assert attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 5
    assert "gen_ai.usage.total_tokens" not in attributes
