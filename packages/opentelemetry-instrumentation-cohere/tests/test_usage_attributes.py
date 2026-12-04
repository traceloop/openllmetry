"""Unit tests for Cohere token usage attributes.

Usage mapping is internal span state, so a fake span and synthetic responses are
the faithful boundary; no provider request or cassette is involved.
"""

from unittest.mock import Mock

from opentelemetry.instrumentation.cohere.span_utils import set_span_response_attributes
from opentelemetry.semconv_ai import SpanAttributes


def _span() -> Mock:
    span = Mock()
    span.is_recording.return_value = True
    return span


def test_v1_meta_tokens_are_used_when_billed_units_are_missing():
    span = _span()
    response = {"meta": {"tokens": {"input_tokens": 5, "output_tokens": 6}}}

    set_span_response_attributes(span, response)

    span.set_attribute.assert_any_call(SpanAttributes.LLM_USAGE_PROMPT_TOKENS, 5)
    span.set_attribute.assert_any_call(SpanAttributes.LLM_USAGE_COMPLETION_TOKENS, 6)


def test_v2_usage_tokens_are_used_when_billed_units_are_missing():
    span = _span()
    response = {"usage": {"tokens": {"input_tokens": 7, "output_tokens": 8}}}

    set_span_response_attributes(span, response)

    span.set_attribute.assert_any_call(SpanAttributes.LLM_USAGE_PROMPT_TOKENS, 7)
    span.set_attribute.assert_any_call(SpanAttributes.LLM_USAGE_COMPLETION_TOKENS, 8)
