from types import SimpleNamespace
from unittest.mock import MagicMock

from opentelemetry.instrumentation.voyageai.span_utils import (
    OPERATION_EMBEDDINGS,
    OPERATION_RERANK,
    set_span_request_attributes,
    set_span_response_attributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


def _recording_span():
    span = MagicMock()
    attrs = {}
    span.is_recording.return_value = True
    span.set_attribute.side_effect = lambda k, v: attrs.__setitem__(k, v)
    return span, attrs


def test_set_span_request_attributes_records_zero_top_k():
    span, attrs = _recording_span()
    set_span_request_attributes(span, {"model": "rerank-2-lite", "top_k": 0})
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "rerank-2-lite"
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_TOP_K] == 0


def test_set_span_request_attributes_omits_none_top_k():
    span, attrs = _recording_span()
    set_span_request_attributes(span, {"model": "rerank-2-lite", "top_k": None})
    assert GenAIAttributes.GEN_AI_REQUEST_TOP_K not in attrs


def test_set_span_response_attributes_records_zero_total_tokens():
    for op in (OPERATION_EMBEDDINGS, OPERATION_RERANK):
        span, attrs = _recording_span()
        response = SimpleNamespace(total_tokens=0, embeddings=[])
        set_span_response_attributes(span, op, response)
        assert attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 0


def test_set_span_response_attributes_omits_none_total_tokens():
    span, attrs = _recording_span()
    response = SimpleNamespace(total_tokens=None, embeddings=[])
    set_span_response_attributes(span, OPERATION_EMBEDDINGS, response)
    assert GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS not in attrs
