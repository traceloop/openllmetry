"""Regression tests for None-valued token counts in span_utils (#4929).

Cohere v5 embeds return billed_units with only input_tokens (output_tokens is
None after model_dump), and rerank responses only populate search_units. The
old code did ``input_tokens + output_tokens`` where one operand could be None,
raising TypeError inside the dont_throw wrapper and dropping every usage
attribute.
"""

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv_ai import SpanAttributes

from opentelemetry.instrumentation.cohere.span_utils import (
    set_span_response_attributes,
)


def _span():
    provider = TracerProvider()
    return provider.get_tracer("test").start_span("test.cohere")


@pytest.mark.parametrize(
    "billed_units, expected_total",
    [
        # v5 embed: only input_tokens set, output_tokens None
        ({"input_tokens": 208, "output_tokens": None}, 208),
        # v1 rerank: neither token count present
        ({"search_units": 1}, 0),
        # both set
        ({"input_tokens": 10, "output_tokens": 5}, 15),
        # output_tokens None but input 0
        ({"input_tokens": 0, "output_tokens": None}, 0),
    ],
)
def test_set_span_response_attributes_handles_none_tokens(billed_units, expected_total):
    span = _span()
    response = {
        "id": "resp-1",
        "meta": {
            "api_version": {"version": "2"},
            "billed_units": billed_units,
        },
    }
    set_span_response_attributes(span, response)

    # The bug swallowed the TypeError via dont_throw, leaving no usage attrs.
    # Now the span must carry total/completion/prompt tokens.
    assert span.attributes.get(SpanAttributes.LLM_USAGE_TOTAL_TOKENS) == expected_total
    span.end()
