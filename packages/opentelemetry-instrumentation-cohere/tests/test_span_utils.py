import pytest

from opentelemetry.instrumentation.cohere.span_utils import (
    set_span_response_attributes,
)
from opentelemetry.semconv_ai import SpanAttributes


@pytest.mark.parametrize(
    ("response", "expected_input", "expected_output"),
    [
        (
            {"meta": {"billed_units": {"input_tokens": 5, "output_tokens": None}}},
            5,
            0,
        ),
        (
            {"usage": {"billed_units": {"input_tokens": 5, "output_tokens": None}}},
            5,
            0,
        ),
        (
            {"token_count": {"prompt_tokens": 5, "response_tokens": None}},
            5,
            0,
        ),
    ],
)
def test_usage_attributes_accept_missing_token_side(
    tracer_provider, span_exporter, response, expected_input, expected_output
):
    tracer = tracer_provider.get_tracer(__name__)

    with tracer.start_as_current_span("cohere.test") as span:
        set_span_response_attributes(span, response)

    attributes = span_exporter.get_finished_spans()[0].attributes
    assert (
        attributes[SpanAttributes.LLM_USAGE_TOTAL_TOKENS]
        == expected_input + expected_output
    )
    assert (
        attributes[SpanAttributes.LLM_USAGE_PROMPT_TOKENS] == expected_input
    )
    assert (
        attributes[SpanAttributes.LLM_USAGE_COMPLETION_TOKENS] == expected_output
    )


@pytest.mark.parametrize(
    "response",
    [
        {"meta": {"billed_units": {"search_units": 1}}},
        {"usage": {"billed_units": {"search_units": 1}}},
    ],
)
def test_rerank_without_token_counts_skips_usage_attributes(
    tracer_provider, span_exporter, response
):
    tracer = tracer_provider.get_tracer(__name__)

    with tracer.start_as_current_span("cohere.test") as span:
        set_span_response_attributes(span, response)

    attributes = span_exporter.get_finished_spans()[0].attributes
    assert SpanAttributes.LLM_USAGE_TOTAL_TOKENS not in attributes
    assert SpanAttributes.LLM_USAGE_PROMPT_TOKENS not in attributes
    assert SpanAttributes.LLM_USAGE_COMPLETION_TOKENS not in attributes
