"""Request-config cases shared by the sync and async ``_handle_request`` tests.

Each case is a ``(config, check)`` pair: the test passes ``config`` (a dict, or a
``types.GenerateContentConfig`` built from the same settings) as the request config,
records the request attributes, and passes them to ``check``.
"""

import json

import pytest
from google.genai import types
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import SpanAttributes
from pydantic import BaseModel

_SNAKE_CASE_SETTINGS = {
    "temperature": 0.3,
    "top_p": 0.9,
    "top_k": 40,
    "max_output_tokens": 50,
    "presence_penalty": 0.4,
    "frequency_penalty": 0.6,
    "seed": 7,
    "stop_sequences": ["END"],
    "system_instruction": "be brief",
    "tools": [{"function_declarations": [{"name": "get_weather"}]}],
}

_CAMEL_CASE_SETTINGS = {
    "temperature": 0.3,
    "topP": 0.9,
    "topK": 40,
    "maxOutputTokens": 50,
    "presencePenalty": 0.4,
    "frequencyPenalty": 0.6,
    "seed": 7,
    "stopSequences": ["END"],
    "systemInstruction": {"parts": [{"text": "be brief"}]},
}


def _system_instructions(*texts):
    def check(attrs):
        assert json.loads(attrs[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS]) == [
            {"type": "text", "content": text} for text in texts
        ]

    return check


def _request_params(attrs):
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.3
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.9
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_TOP_K] == 40
    assert isinstance(attrs[GenAIAttributes.GEN_AI_REQUEST_TOP_K], float)
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 50
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_PRESENCE_PENALTY] == 0.4
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_FREQUENCY_PENALTY] == 0.6
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_SEED] == 7
    assert list(attrs[GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES]) == ["END"]
    _system_instructions("be brief")(attrs)


def _weather_tool(attrs):
    tools = json.loads(attrs[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS])
    assert tools[0]["function_declarations"][0]["name"] == "get_weather"


def _all_snake_case(attrs):
    _request_params(attrs)
    _weather_tool(attrs)


def _no_stop_sequences(attrs):
    assert GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES not in attrs


def _unserializable_tool_keeps_other_tools(attrs):
    tools = json.loads(attrs[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS])
    assert len(tools) == 2
    assert tools[0]["function_declarations"][0] == "_get_weather"
    assert tools[1]["function_declarations"][0]["name"] == "get_weather"


def _get_weather():
    pass


class _City(BaseModel):
    name: str


_CITY_JSON_SCHEMA = {
    "properties": {"name": {"title": "Name", "type": "string"}},
    "required": ["name"],
    "title": "_City",
    "type": "object",
}


def _structured_output_schema(expected):
    def check(attrs):
        assert json.loads(attrs[SpanAttributes.GEN_AI_REQUEST_STRUCTURED_OUTPUT_SCHEMA]) == expected

    return check


# (id, settings, check, dict_only): dict_only cases have no GenerateContentConfig form.
_CASES = [
    ("snake_case", _SNAKE_CASE_SETTINGS, _all_snake_case, False),
    ("camel_case", _CAMEL_CASE_SETTINGS, _request_params, False),
    (
        "empty_stop_sequences",
        {**_SNAKE_CASE_SETTINGS, "stop_sequences": []},
        _no_stop_sequences,
        False,
    ),
    (
        "system_instruction_list",
        {"system_instruction": ["be", "brief"]},
        _system_instructions("be", "brief"),
        False,
    ),
    (
        "system_instruction_part",
        {"system_instruction": types.Part(text="be brief")},
        _system_instructions("be brief"),
        False,
    ),
    (
        "system_instruction_part_dict",
        {"system_instruction": {"text": "be brief"}},
        _system_instructions("be brief"),
        False,
    ),
    (
        "tool_with_sdk_object",
        {"tools": [{"function_declarations": [types.FunctionDeclaration(name="get_weather")]}]},
        _weather_tool,
        False,
    ),
    (
        "tool_with_unserializable_object",
        {
            "tools": [
                {"function_declarations": [_get_weather]},
                {"function_declarations": [{"name": "get_weather"}]},
            ]
        },
        _unserializable_tool_keeps_other_tools,
        True,
    ),
    (
        "response_schema_dict",
        {"response_schema": {"type": "OBJECT", "properties": {"name": {"type": "STRING"}}}},
        _structured_output_schema({"type": "OBJECT", "properties": {"name": {"type": "STRING"}}}),
        False,
    ),
    (
        "response_schema_sdk_object",
        {"response_schema": types.Schema(type="STRING")},
        _structured_output_schema({"type": "STRING"}),
        False,
    ),
    (
        "response_schema_pydantic_class",
        {"response_schema": _City},
        _structured_output_schema(_CITY_JSON_SCHEMA),
        False,
    ),
    (
        "response_schema_list_of_pydantic_class",
        {"response_schema": list[_City]},
        _structured_output_schema(
            {
                "$defs": {"_City": _CITY_JSON_SCHEMA},
                "items": {"$ref": "#/$defs/_City"},
                "type": "array",
            }
        ),
        False,
    ),
    (
        "response_json_schema",
        {"response_json_schema": {"type": "object", "properties": {"name": {"type": "string"}}}},
        _structured_output_schema({"type": "object", "properties": {"name": {"type": "string"}}}),
        False,
    ),
    (
        "response_json_schema_camel_case",
        {"responseJsonSchema": {"type": "string"}},
        _structured_output_schema({"type": "string"}),
        True,
    ),
]

REQUEST_CONFIG_CASES = [
    pytest.param(
        types.GenerateContentConfig(**settings) if as_object else dict(settings),
        check,
        id=f"{case_id}-{'object' if as_object else 'dict'}",
    )
    for case_id, settings, check, dict_only in _CASES
    for as_object in ((False,) if dict_only else (False, True))
]
