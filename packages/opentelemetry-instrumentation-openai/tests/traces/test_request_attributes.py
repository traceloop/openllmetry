"""Regression tests for #4538: seed, stop and response_format must be recorded on the span."""

import json

import httpx
import openai
import pytest
from pydantic.dataclasses import dataclass as pydantic_dataclass
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.trace import StatusCode

MESSAGES = [{"role": "user", "content": "hi"}]
USAGE = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

CHAT_RESPONSE = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini",
    "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "{}"}}
    ],
    "usage": USAGE,
}

COMPLETION_RESPONSE = {
    "id": "cmpl-1",
    "object": "text_completion",
    "created": 1,
    "model": "gpt-3.5-turbo-instruct",
    "choices": [{"index": 0, "text": "{}", "finish_reason": "stop", "logprobs": None}],
    "usage": USAGE,
}

STREAM_CHUNKS = [
    {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {"index": 0, "delta": {"role": "assistant", "content": "{}"}, "finish_reason": None}
        ],
    },
    {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    },
]

ERROR_RESPONSE = {
    "error": {"message": "bad request", "type": "invalid_request_error", "param": None, "code": None}
}

JSON_SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "S", "schema": {"type": "object"}},
}

REQUEST_KWARGS = {"seed": 4242, "stop": ["ZZSTOP"], "response_format": JSON_SCHEMA_FORMAT}

# (request kwargs, expected seed, expected stop_sequences, expected output type)
CHAT_CASES = [
    (REQUEST_KWARGS, 4242, ("ZZSTOP",), "json"),
    ({"stop": "X", "response_format": {"type": "json_object"}}, None, ("X",), "json"),
    ({"seed": 7, "response_format": {"type": "text"}}, 7, None, "text"),
    ({}, None, None, None),
]




# parse() also accepts a pydantic dataclass, which is not a pydantic.BaseModel subclass.
@pydantic_dataclass
class DataclassFormat:
    answer: str

PARSE_RESPONSE = {
    **CHAT_RESPONSE,
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": '{"answer": "a"}'},
        }
    ],
}


def _response(status, body):
    return lambda request: httpx.Response(status, json=body)


def _stream_response(request):
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in STREAM_CHUNKS) + "data: [DONE]\n\n"
    return httpx.Response(
        200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"}
    )


def _client(handler):
    # No network and no API key: only request-derived attributes are under test.
    return openai.OpenAI(
        api_key="test-key", http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )


def _async_client(handler):
    return openai.AsyncOpenAI(
        api_key="test-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _assert_request_attributes(span, seed, stop_sequences, output_type):
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_SEED) == seed
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES) == stop_sequences
    assert span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_TYPE) == output_type


def _assert_error_span(span):
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ERROR_TYPE) == "BadRequestError"
    _assert_request_attributes(span, 4242, ("ZZSTOP",), "json")


@pytest.mark.parametrize("kwargs, seed, stop_sequences, output_type", CHAT_CASES)
def test_chat_request_seed_stop_output_type(
    instrument_legacy, span_exporter, kwargs, seed, stop_sequences, output_type
):
    _client(_response(200, CHAT_RESPONSE)).chat.completions.create(
        model="gpt-4o-mini", messages=MESSAGES, **kwargs
    )

    span = span_exporter.get_finished_spans()[-1]
    assert span.name == "openai.chat"
    _assert_request_attributes(span, seed, stop_sequences, output_type)


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs, seed, stop_sequences, output_type", CHAT_CASES)
async def test_async_chat_request_seed_stop_output_type(
    instrument_legacy, span_exporter, kwargs, seed, stop_sequences, output_type
):
    await _async_client(_response(200, CHAT_RESPONSE)).chat.completions.create(
        model="gpt-4o-mini", messages=MESSAGES, **kwargs
    )

    span = span_exporter.get_finished_spans()[-1]
    assert span.name == "openai.chat"
    _assert_request_attributes(span, seed, stop_sequences, output_type)


def test_parse_pydantic_dataclass_output_type(instrument_legacy, span_exporter):
    _client(_response(200, PARSE_RESPONSE)).chat.completions.parse(
        model="gpt-4o-mini", messages=MESSAGES, response_format=DataclassFormat
    )

    span = span_exporter.get_finished_spans()[-1]
    assert span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_TYPE) == "json"


@pytest.mark.asyncio
async def test_async_parse_pydantic_dataclass_output_type(instrument_legacy, span_exporter):
    await _async_client(_response(200, PARSE_RESPONSE)).chat.completions.parse(
        model="gpt-4o-mini", messages=MESSAGES, response_format=DataclassFormat
    )

    span = span_exporter.get_finished_spans()[-1]
    assert span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_TYPE) == "json"


def test_chat_streaming_request_seed_stop_output_type(instrument_legacy, span_exporter):
    stream = _client(_stream_response).chat.completions.create(
        model="gpt-4o-mini", messages=MESSAGES, stream=True, **REQUEST_KWARGS
    )
    for _ in stream:
        pass

    span = span_exporter.get_finished_spans()[-1]
    assert span.attributes.get(SpanAttributes.GEN_AI_IS_STREAMING) is True
    _assert_request_attributes(span, 4242, ("ZZSTOP",), "json")


@pytest.mark.asyncio
async def test_async_chat_streaming_request_seed_stop_output_type(
    instrument_legacy, span_exporter
):
    stream = await _async_client(_stream_response).chat.completions.create(
        model="gpt-4o-mini", messages=MESSAGES, stream=True, **REQUEST_KWARGS
    )
    async for _ in stream:
        pass

    span = span_exporter.get_finished_spans()[-1]
    assert span.attributes.get(SpanAttributes.GEN_AI_IS_STREAMING) is True
    _assert_request_attributes(span, 4242, ("ZZSTOP",), "json")


def test_chat_request_attributes_on_error(instrument_legacy, span_exporter):
    with pytest.raises(openai.BadRequestError):
        _client(_response(400, ERROR_RESPONSE)).chat.completions.create(
            model="gpt-4o-mini", messages=MESSAGES, **REQUEST_KWARGS
        )

    _assert_error_span(span_exporter.get_finished_spans()[-1])


@pytest.mark.asyncio
async def test_async_chat_request_attributes_on_error(instrument_legacy, span_exporter):
    with pytest.raises(openai.BadRequestError):
        await _async_client(_response(400, ERROR_RESPONSE)).chat.completions.create(
            model="gpt-4o-mini", messages=MESSAGES, **REQUEST_KWARGS
        )

    _assert_error_span(span_exporter.get_finished_spans()[-1])


def test_completion_request_seed_stop(instrument_legacy, span_exporter):
    _client(_response(200, COMPLETION_RESPONSE)).completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi", seed=4242, stop=["ZZSTOP"]
    )

    span = span_exporter.get_finished_spans()[-1]
    assert span.name == "openai.completion"
    _assert_request_attributes(span, 4242, ("ZZSTOP",), None)


@pytest.mark.asyncio
async def test_async_completion_request_seed_stop(instrument_legacy, span_exporter):
    await _async_client(_response(200, COMPLETION_RESPONSE)).completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi", seed=4242, stop=["ZZSTOP"]
    )

    span = span_exporter.get_finished_spans()[-1]
    assert span.name == "openai.completion"
    _assert_request_attributes(span, 4242, ("ZZSTOP",), None)
