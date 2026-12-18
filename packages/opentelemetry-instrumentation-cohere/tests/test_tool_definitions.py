"""Unit tests for Cohere tool definitions in the input span attributes.

Tool definitions are internal span state, so a fake span and synthetic tools are
the faithful boundary; no provider request or cassette is involved.
"""

from unittest.mock import Mock

from pydantic import BaseModel
from opentelemetry.instrumentation.cohere.config import Config
from opentelemetry.instrumentation.cohere.span_utils import set_input_content_attributes
from opentelemetry.semconv_ai import LLMRequestTypeValues, SpanAttributes


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: dict


class ToolObject(BaseModel):
    """A Pydantic tool object, matching the Cohere SDK's tool models."""

    function: FunctionDefinition


def _span() -> Mock:
    span = Mock()
    span.is_recording.return_value = True
    return span


def _kwargs(tool) -> dict:
    return {"messages": [{"role": "user", "content": "hi"}], "tools": [tool]}


def test_v2_tool_object_is_recorded(monkeypatch):
    monkeypatch.setattr(Config, "use_legacy_attributes", True)
    span = _span()

    tool = ToolObject(
        function=FunctionDefinition(name="get_weather", description="Get the weather", parameters={"type": "object"})
    )
    set_input_content_attributes(span, LLMRequestTypeValues.CHAT, _kwargs(tool))

    span.set_attribute.assert_any_call(f"{SpanAttributes.LLM_REQUEST_FUNCTIONS}.0.name", "get_weather")
    span.set_attribute.assert_any_call(f"{SpanAttributes.LLM_REQUEST_FUNCTIONS}.0.parameters", '{"type": "object"}')


def test_v1_tool_dict_is_recorded(monkeypatch):
    monkeypatch.setattr(Config, "use_legacy_attributes", True)
    span = _span()
    tool = {
        "name": "get_time",
        "description": "Get the time",
        "parameter_definitions": {"type": "object"},
    }

    set_input_content_attributes(span, LLMRequestTypeValues.CHAT, _kwargs(tool))

    span.set_attribute.assert_any_call(f"{SpanAttributes.LLM_REQUEST_FUNCTIONS}.0.name", "get_time")
    span.set_attribute.assert_any_call(f"{SpanAttributes.LLM_REQUEST_FUNCTIONS}.0.parameters", '{"type": "object"}')


def test_explicitly_empty_parameters_are_preserved(monkeypatch):
    monkeypatch.setattr(Config, "use_legacy_attributes", True)
    span = _span()
    tool = {"function": {"name": "noop", "parameters": {}}}

    set_input_content_attributes(span, LLMRequestTypeValues.CHAT, _kwargs(tool))

    span.set_attribute.assert_any_call(f"{SpanAttributes.LLM_REQUEST_FUNCTIONS}.0.parameters", "{}")
