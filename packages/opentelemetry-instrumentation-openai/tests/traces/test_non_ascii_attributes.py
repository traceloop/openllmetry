"""Regression tests for #4426: non-ASCII content must survive into span attributes."""

import ast
import json
import pathlib

import pytest

import opentelemetry.instrumentation.openai as openai_instrumentation
from opentelemetry.instrumentation.openai.utils import json_dumps
from opentelemetry.semconv_ai import SpanAttributes

PROMPT = "Какая погода в Бостоне сегодня?"
TOOL_DESCRIPTION = "Узнать погоду"
TOOL_ARG_CITY = "Бостон"
SCHEMA_DESCRIPTION = "Прогноз погоды"
# Reasoning summaries come back in English, but quote a Russian prompt's wording.
RIDDLE = (
    "У Маши было 7 яблок, она отдала Пете половину и ещё пол-яблока. "
    "Сколько яблок у неё осталось? Реши логическую задачу по шагам."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": TOOL_DESCRIPTION,
            "parameters": {
                "type": "object",
                "required": ["location"],
                "properties": {"location": {"type": "string", "description": "Город"}},
            },
        },
    }
]

MESSAGES = [
    {"role": "user", "content": PROMPT},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "arguments": json.dumps({"location": TOOL_ARG_CITY}),
                },
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "ясно"},
]

RESPONSES_TOOLS = [
    {
        "type": "function",
        "name": "get_current_weather",
        "description": TOOL_DESCRIPTION,
        "parameters": {
            "type": "object",
            "required": ["location"],
            "properties": {"location": {"type": "string", "description": "Город"}},
        },
    }
]


def _has_cyrillic(text):
    return any("\u0400" <= char <= "\u04ff" for char in text)


def _as_json_string(text):
    # How the text appears inside the JSON attribute: newlines and quotes escaped, non-ASCII kept.
    return json.dumps(text, ensure_ascii=False)[1:-1]


def _assert_readable(attr_value, *expected):
    for text in expected:
        assert _has_cyrillic(text)
        assert _as_json_string(text) in attr_value
    assert "\\u04" not in attr_value  # no escaped Cyrillic
    json.loads(attr_value)  # still valid JSON


@pytest.mark.vcr
def test_chat_preserves_non_ascii(instrument_legacy, span_exporter, openai_client):
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini", messages=MESSAGES, tools=TOOLS
    )

    attrs = span_exporter.get_finished_spans()[-1].attributes

    _assert_readable(attrs["gen_ai.input.messages"], PROMPT, TOOL_ARG_CITY)
    _assert_readable(attrs["gen_ai.tool.definitions"], TOOL_DESCRIPTION)
    _assert_readable(attrs["gen_ai.output.messages"], response.choices[0].message.content)


@pytest.mark.vcr
def test_streaming_chat_preserves_non_ascii(instrument_legacy, span_exporter, openai_client):
    stream = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": PROMPT}],
        stream=True,
    )
    completion = "".join(
        chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices
    )

    attrs = span_exporter.get_finished_spans()[-1].attributes

    _assert_readable(attrs["gen_ai.input.messages"], PROMPT)
    _assert_readable(attrs["gen_ai.output.messages"], completion)


@pytest.mark.vcr
def test_response_format_schema_preserves_non_ascii(
    instrument_legacy, span_exporter, openai_client
):
    openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": PROMPT}],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "weather",
                "schema": {"type": "object", "description": SCHEMA_DESCRIPTION},
            },
        },
    )

    attrs = span_exporter.get_finished_spans()[-1].attributes

    _assert_readable(
        attrs[SpanAttributes.GEN_AI_REQUEST_STRUCTURED_OUTPUT_SCHEMA],
        SCHEMA_DESCRIPTION,
    )


@pytest.mark.vcr
def test_completions_preserve_non_ascii(instrument_legacy, span_exporter, openai_client):
    response = openai_client.completions.create(model="gpt-4o-mini", prompt=PROMPT, max_tokens=20)

    attrs = span_exporter.get_finished_spans()[-1].attributes

    _assert_readable(attrs["gen_ai.input.messages"], PROMPT)
    _assert_readable(attrs["gen_ai.output.messages"], response.choices[0].text)


@pytest.mark.vcr
def test_embeddings_preserve_non_ascii(instrument_legacy, span_exporter, openai_client):
    openai_client.embeddings.create(
        model="text-embedding-3-small", input=PROMPT, encoding_format="float"
    )

    attrs = span_exporter.get_finished_spans()[-1].attributes

    _assert_readable(attrs["gen_ai.input.messages"], PROMPT)


@pytest.mark.vcr
def test_responses_preserve_non_ascii(instrument_legacy, span_exporter, openai_client):
    response = openai_client.responses.create(
        model="gpt-5.4-mini",
        input=[{"role": "user", "content": RIDDLE}],
        tools=RESPONSES_TOOLS,
        # Answer in text so the output holds a message, not a tool call.
        tool_choice="none",
        reasoning={"effort": "high", "summary": "detailed"},
    )
    summaries = [
        part.text for item in response.output if item.type == "reasoning" for part in item.summary
    ]
    assert summaries, "the recorded response must carry a reasoning summary"

    attrs = span_exporter.get_finished_spans()[-1].attributes

    _assert_readable(attrs["gen_ai.input.messages"], RIDDLE)
    _assert_readable(attrs["gen_ai.tool.definitions"], TOOL_DESCRIPTION)
    _assert_readable(attrs["gen_ai.output.messages"], response.output_text)
    # The summary is JSON nested inside the output messages' JSON, so it is read back decoded;
    # _assert_readable above already found no escaped Cyrillic anywhere in the attribute.
    assert any(_has_cyrillic(summary) for summary in summaries)
    recorded = [
        block["text"]
        for message in json.loads(attrs["gen_ai.output.messages"])
        for part in message["parts"]
        if part["type"] == "reasoning"
        for block in json.loads(part["content"])
    ]
    assert recorded == summaries


def test_no_bare_json_dumps_in_package():
    """Every JSON span attribute must go through utils.json_dumps (#4426)."""
    package_root = pathlib.Path(openai_instrumentation.__file__).parent
    offenders = []
    for path in package_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "dumps"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "json"
            ):
                offenders.append(f"{path.relative_to(package_root)}:{node.lineno}")

    # utils.json_dumps itself is the single allowed caller.
    offenders = [o for o in offenders if not o.startswith("utils.py:")]
    assert offenders == []


def test_json_dumps_escapes_only_lone_surrogate():
    payload = {"content": "Бостон \ud83d café"}

    result = json_dumps(payload)

    result.encode("utf-8")  # must not raise
    assert "\\ud83d" in result  # the unpairable surrogate is escaped
    assert "Бостон" in result  # other non-ASCII text stays readable
    assert "café" in result
    assert json.loads(result) == payload
