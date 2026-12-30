from unittest.mock import MagicMock

from opentelemetry.instrumentation.bedrock.span_utils import (
    _set_imported_model_span_attributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import SpanAttributes


def _attrs(span):
    return {c.args[0]: c.args[1] for c in span.set_attribute.call_args_list}


def test_imported_model_zero_completion_tokens_recorded():
    span = MagicMock()
    body = {"usage": {"prompt_tokens": 7, "completion_tokens": 0}}

    _set_imported_model_span_attributes(span, {}, body, MagicMock(token_histogram=None))

    attrs = _attrs(span)
    assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 7
    assert attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 0
    assert attrs[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS] == 7
