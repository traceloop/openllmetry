from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from opentelemetry.instrumentation.replicate.span_utils import (
    set_input_attributes,
    set_model_input_attributes,
)
from opentelemetry.instrumentation.replicate.utils import TRACELOOP_TRACE_CONTENT
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


@pytest.fixture(name="span")
def fixture_span(monkeypatch):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, "true")
    attributes = {}
    span = MagicMock()
    span.is_recording.return_value = True
    span.set_attribute.side_effect = lambda k, v: attributes.__setitem__(k, v)
    span.recorded = attributes
    return span


def test_model_kwarg(span):
    set_model_input_attributes(span, (), {"model": "meta/llama", "input": {}})
    assert span.recorded[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "meta/llama"


def test_model_tuple(span):
    set_model_input_attributes(span, (), {"model": ("meta", "llama"), "input": {}})
    assert span.recorded[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "meta/llama"


def test_version_str_keeps_temperature(span):
    set_model_input_attributes(
        span, (), {"version": "abc123", "input": {"temperature": 0.7, "top_p": 0.9}}
    )
    assert span.recorded[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "abc123"
    assert span.recorded[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.7
    assert span.recorded[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.9


def test_version_object(span):
    set_model_input_attributes(
        span, (), {"version": SimpleNamespace(id="v1"), "input": {}}
    )
    assert span.recorded[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "v1"


def test_positional_input(span):
    args = ("owner/model", {"prompt": "hi", "temperature": 0.5})
    set_model_input_attributes(span, args, {})
    set_input_attributes(span, args, {})
    assert span.recorded[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "owner/model"
    assert span.recorded[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.5
    assert span.recorded[f"{GenAIAttributes.GEN_AI_PROMPT}.0.user"] == "hi"
