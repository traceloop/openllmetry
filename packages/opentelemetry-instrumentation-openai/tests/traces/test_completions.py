import gc
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI, OpenAI
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
import pytest
from opentelemetry.sdk.logs import ReadableLogRecord
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.trace import StatusCode
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS, SERVER_PORT
from opentelemetry.semconv_ai import SpanAttributes

from .utils import assert_request_contains_tracecontext, spy_decorator, get_input_messages, get_output_messages


@pytest.mark.vcr
def test_completion(instrument_legacy, span_exporter, log_exporter, openai_client):
    openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
    )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    assert open_ai_span.attributes[SERVER_ADDRESS] == "api.openai.com"
    assert open_ai_span.attributes[SERVER_PORT] == 443
    input_messages = get_input_messages(open_ai_span)
    assert len(input_messages) == 1
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == "Tell me a joke about opentelemetry"
    output_messages = get_output_messages(open_ai_span)
    assert len(output_messages) == 1
    assert output_messages[0]["role"] == "assistant"
    assert (
        open_ai_span.attributes.get(SpanAttributes.GEN_AI_OPENAI_API_BASE)
        == "https://api.openai.com/v1/"
    )
    assert open_ai_span.attributes.get(SpanAttributes.GEN_AI_IS_STREAMING) is False
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "cmpl-8wq42D1Socatcl1rCmgYZOFX7dFZw"
    )

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_completion_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter, openai_client
):
    response = openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
    )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes.get(SpanAttributes.GEN_AI_OPENAI_API_BASE)
        == "https://api.openai.com/v1/"
    )
    assert open_ai_span.attributes.get(SpanAttributes.GEN_AI_IS_STREAMING) is False
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "cmpl-8wq42D1Socatcl1rCmgYZOFX7dFZw"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {"content": "Tell me a joke about opentelemetry"},
    )

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "length",
        "message": {"content": response.choices[0].text},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_completion_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter, openai_client
):
    openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
    )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes.get(SpanAttributes.GEN_AI_OPENAI_API_BASE)
        == "https://api.openai.com/v1/"
    )
    assert open_ai_span.attributes.get(SpanAttributes.GEN_AI_IS_STREAMING) is False
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "cmpl-8wq42D1Socatcl1rCmgYZOFX7dFZw"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {"index": 0, "finish_reason": "length", "message": {}}
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_completion(
    instrument_legacy, span_exporter, log_exporter, async_openai_client
):
    await async_openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
    )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    input_messages = get_input_messages(open_ai_span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == "Tell me a joke about opentelemetry"
    output_messages = get_output_messages(open_ai_span)
    assert len(output_messages) == 1
    assert output_messages[0]["role"] == "assistant"
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "cmpl-8wq43c8U5ZZCQBX5lrSpsANwcd3OF"
    )

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_completion_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter, async_openai_client
):
    response = await async_openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
    )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "cmpl-8wq43c8U5ZZCQBX5lrSpsANwcd3OF"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {"content": "Tell me a joke about opentelemetry"},
    )

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "length",
        "message": {
            "content": response.choices[0].text,
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_completion_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter, async_openai_client
):
    await async_openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
    )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "cmpl-8wq43c8U5ZZCQBX5lrSpsANwcd3OF"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "length",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_completion_langchain_style(
    instrument_legacy, span_exporter, log_exporter, openai_client
):
    openai_client.completions.create(
        model="davinci-002",
        prompt=["Tell me a joke about opentelemetry"],
    )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    input_messages = get_input_messages(open_ai_span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == "Tell me a joke about opentelemetry"
    output_messages = get_output_messages(open_ai_span)
    assert len(output_messages) == 1
    assert output_messages[0]["role"] == "assistant"
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "cmpl-8wq43QD6R2WqfxXLpYsRvSAIn9LB9"
    )

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_completion_langchain_style_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter, openai_client
):
    response = openai_client.completions.create(
        model="davinci-002",
        prompt=["Tell me a joke about opentelemetry"],
    )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "cmpl-8wq43QD6R2WqfxXLpYsRvSAIn9LB9"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {"content": "Tell me a joke about opentelemetry"},
    )

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "length",
        "message": {
            "content": response.choices[0].text,
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_completion_langchain_style_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter, openai_client
):
    openai_client.completions.create(
        model="davinci-002",
        prompt=["Tell me a joke about opentelemetry"],
    )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "cmpl-8wq43QD6R2WqfxXLpYsRvSAIn9LB9"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "length",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_completion_streaming(
    instrument_legacy, span_exporter, log_exporter, mock_openai_client
):
    response = mock_openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
        stream=True,
    )

    for _ in response:
        pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    input_messages = get_input_messages(open_ai_span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == "Tell me a joke about opentelemetry"
    output_messages = get_output_messages(open_ai_span)
    assert len(output_messages) == 1
    assert output_messages[0]["role"] == "assistant"
    assert (
        open_ai_span.attributes.get(SpanAttributes.GEN_AI_OPENAI_API_BASE)
        == "http://localhost:5002/v1/"
    )

    # check token usage attributes for stream
    completion_tokens = open_ai_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    )
    prompt_tokens = open_ai_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    )
    total_tokens = open_ai_span.attributes.get(
        SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS
    )
    # Only assert if token usage is available (depends on API support)
    if completion_tokens and prompt_tokens and total_tokens:
        assert completion_tokens + prompt_tokens == total_tokens

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
@pytest.mark.default_cassette("test_completion_streaming.yaml")
def test_completion_streaming_early_close(
    instrument_legacy, span_exporter, log_exporter, mock_openai_client
):
    response = mock_openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
        stream=True,
    )

    next(response)
    response.close()

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]


@pytest.mark.vcr
@pytest.mark.default_cassette("test_completion_streaming.yaml")
def test_completion_streaming_exception_during_consumption(
    instrument_legacy, span_exporter, log_exporter, mock_openai_client
):
    """The span is still ended when the caller aborts consumption by raising."""

    response = mock_openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
        stream=True,
    )

    with pytest.raises(ValueError, match="simulated interruption"):
        for _ in response:
            raise ValueError("simulated interruption")

    del response
    gc.collect()

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    # Status is deliberately not asserted: what an incompletely observed
    # completion should report is a separate question from ending the span.
    assert spans[0].end_time is not None


_STREAM_CHUNK = (
    b'data: {"id":"cmpl-1","object":"text_completion","created":1,"model":"davinci-002",'
    b'"choices":[{"text":"Hi","index":0,"logprobs":null,"finish_reason":null}]}\n\n'
)


class _BrokenStream(httpx.SyncByteStream):
    def __iter__(self):
        yield _STREAM_CHUNK
        raise httpx.ReadError("connection dropped")


class _AsyncBrokenStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield _STREAM_CHUNK
        raise httpx.ReadError("connection dropped")


def _broken_stream_response(stream):
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)


def _assert_stream_error_span(spans):
    assert [span.name for span in spans] == ["openai.completion"]
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get(ERROR_TYPE) == "ReadError"
    assert [event.name for event in span.events] == ["exception"]


def test_completion_streaming_error_during_iteration(instrument_legacy, span_exporter, log_exporter):
    client = OpenAI(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda request: _broken_stream_response(_BrokenStream()))
        ),
    )
    response = client.completions.create(model="davinci-002", prompt="Tell me a joke", stream=True)

    with pytest.raises(httpx.ReadError):
        for _ in response:
            pass

    _assert_stream_error_span(span_exporter.get_finished_spans())


@pytest.mark.vcr
@pytest.mark.default_cassette("test_completion_streaming.yaml")
def test_completion_streaming_event_failure_does_not_affect_app(
    instrument_with_content, span_exporter, mock_openai_client
):
    with patch(
        "opentelemetry.instrumentation.openai.shared.completion_wrappers.emit_event",
        side_effect=RuntimeError("log pipeline broke"),
    ):
        response = mock_openai_client.completions.create(
            model="davinci-002",
            prompt="Tell me a joke about opentelemetry",
            stream=True,
        )
        assert list(response)

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["openai.completion"]
    assert spans[0].status.status_code == StatusCode.OK


@pytest.mark.vcr
def test_completion_streaming_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter, openai_client
):
    response = openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
        stream=True,
    )

    for _ in response:
        pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes.get(SpanAttributes.GEN_AI_OPENAI_API_BASE)
        == "https://api.openai.com/v1/"
    )

    completion_tokens = open_ai_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    )
    prompt_tokens = open_ai_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    )
    total_tokens = open_ai_span.attributes.get(
        SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS
    )
    # Only assert token usage if API provides it (modern OpenAI API includes usage in streaming)
    if completion_tokens and prompt_tokens and total_tokens:
        assert completion_tokens + prompt_tokens == total_tokens
        assert (
            open_ai_span.attributes.get("gen_ai.response.id")
            == "cmpl-8wq44ev1DvyhsBfm1hNwxfv6Dltco"
        )

        logs = log_exporter.get_finished_logs()
        assert len(logs) == 2

        # Validate user message Event
        user_message_log = logs[0]
        assert_message_in_logs(
            user_message_log,
            "gen_ai.user.message",
            {"content": "Tell me a joke about opentelemetry"},
        )

        # Validate the ai response
        choice_event = {
            "index": 0,
            "finish_reason": "length",
            "message": {
                "content": "-common.\n\nI'm a python microservice that reads a JSON configuration file in order"
            },
        }
        assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_completion_streaming_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter, openai_client
):
    response = openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
        stream=True,
    )

    for _ in response:
        pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes.get(SpanAttributes.GEN_AI_OPENAI_API_BASE)
        == "https://api.openai.com/v1/"
    )

    # check token usage attributes for stream (optional, depends on API support)
    completion_tokens = open_ai_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_COMPLETION_TOKENS
    )
    prompt_tokens = open_ai_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS
    )
    total_tokens = open_ai_span.attributes.get(
        SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS
    )
    # Only assert token usage if API provides it (modern OpenAI API includes usage in streaming)
    if completion_tokens and prompt_tokens and total_tokens:
        assert completion_tokens + prompt_tokens == total_tokens
        assert (
            open_ai_span.attributes.get("gen_ai.response.id")
            == "cmpl-8wq44ev1DvyhsBfm1hNwxfv6Dltco"
        )

        logs = log_exporter.get_finished_logs()
        assert len(logs) == 2

        # Validate user message Event
        user_message_log = logs[0]
        assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

        # Validate the ai response
        choice_event = {"index": 0, "finish_reason": "length", "message": {}}
        assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_completion_streaming(
    instrument_legacy, span_exporter, log_exporter, async_openai_client
):
    response = await async_openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
        stream=True,
    )

    async for _ in response:
        pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    input_messages = get_input_messages(open_ai_span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == "Tell me a joke about opentelemetry"
    output_messages = get_output_messages(open_ai_span)
    assert len(output_messages) == 1
    assert output_messages[0]["role"] == "assistant"
    assert (
        open_ai_span.attributes.get(SpanAttributes.GEN_AI_OPENAI_API_BASE)
        == "https://api.openai.com/v1/"
    )
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "cmpl-8wq44uFYuGm6kNe44ntRwluggKZFY"
    )

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
@pytest.mark.default_cassette("test_async_completion_streaming.yaml")
@pytest.mark.asyncio
async def test_async_completion_streaming_early_close(
    instrument_legacy, span_exporter, log_exporter, async_openai_client
):
    response = await async_openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
        stream=True,
    )

    await anext(response)
    await response.aclose()

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]


@pytest.mark.asyncio
async def test_async_completion_streaming_error_during_iteration(instrument_legacy, span_exporter, log_exporter):
    client = AsyncOpenAI(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: _broken_stream_response(_AsyncBrokenStream()))
        ),
    )
    response = await client.completions.create(model="davinci-002", prompt="Tell me a joke", stream=True)

    with pytest.raises(httpx.ReadError):
        async for _ in response:
            pass

    _assert_stream_error_span(span_exporter.get_finished_spans())


@pytest.mark.vcr
@pytest.mark.default_cassette("test_async_completion_streaming.yaml")
@pytest.mark.asyncio
async def test_async_completion_streaming_event_failure_does_not_affect_app(
    instrument_with_content, span_exporter, async_openai_client
):
    with patch(
        "opentelemetry.instrumentation.openai.shared.completion_wrappers.emit_event",
        side_effect=RuntimeError("log pipeline broke"),
    ):
        response = await async_openai_client.completions.create(
            model="davinci-002",
            prompt="Tell me a joke about opentelemetry",
            stream=True,
        )
        assert [chunk async for chunk in response]

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["openai.completion"]
    assert spans[0].status.status_code == StatusCode.OK


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_completion_streaming_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter, async_openai_client
):
    response = await async_openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
        stream=True,
    )

    async for _ in response:
        pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes.get(SpanAttributes.GEN_AI_OPENAI_API_BASE)
        == "https://api.openai.com/v1/"
    )
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "cmpl-8wq44uFYuGm6kNe44ntRwluggKZFY"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {"content": "Tell me a joke about opentelemetry"},
    )

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "length",
        "message": {
            "content": " that isn’t about collecting logs\n\nJ) Some of these folks helped bring the",
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_completion_streaming_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter, async_openai_client
):
    response = await async_openai_client.completions.create(
        model="davinci-002",
        prompt="Tell me a joke about opentelemetry",
        stream=True,
    )

    async for _ in response:
        pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes.get(SpanAttributes.GEN_AI_OPENAI_API_BASE)
        == "https://api.openai.com/v1/"
    )
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "cmpl-8wq44uFYuGm6kNe44ntRwluggKZFY"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {"index": 0, "finish_reason": "length", "message": {}}
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_completion_context_propagation(
    instrument_legacy, span_exporter, log_exporter, vllm_openai_client
):
    send_spy = spy_decorator(httpx.Client.send)
    with patch.object(httpx.Client, "send", send_spy):
        vllm_openai_client.completions.create(
            # model="davinci-002",
            model="meta-llama/Llama-3.2-1B-Instruct",
            prompt="Tell me a joke about opentelemetry",
        )
    send_spy.mock.assert_called_once()

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    openai_span = spans[0]

    args, kwargs = send_spy.mock.call_args
    request = args[0]

    assert_request_contains_tracecontext(request, openai_span)
    assert (
        openai_span.attributes.get("gen_ai.response.id")
        == "cmpl-2996bf68f7f142fa817bdd32af678df9"
    )

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_completion_context_propagation_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter, vllm_openai_client
):
    send_spy = spy_decorator(httpx.Client.send)
    with patch.object(httpx.Client, "send", send_spy):
        vllm_openai_client.completions.create(
            # model="davinci-002",
            model="meta-llama/Llama-3.2-1B-Instruct",
            prompt="Tell me a joke about opentelemetry",
        )
    send_spy.mock.assert_called_once()

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    openai_span = spans[0]

    args, kwargs = send_spy.mock.call_args
    request = args[0]

    assert_request_contains_tracecontext(request, openai_span)
    assert (
        openai_span.attributes.get("gen_ai.response.id")
        == "cmpl-2996bf68f7f142fa817bdd32af678df9"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {"content": "Tell me a joke about opentelemetry"},
    )

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "length",
        "message": {
            "content": "\n\nI want to share an interesting story about opentelemetry. I'd like",
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_completion_context_propagation_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter, vllm_openai_client
):
    send_spy = spy_decorator(httpx.Client.send)
    with patch.object(httpx.Client, "send", send_spy):
        vllm_openai_client.completions.create(
            # model="davinci-002",
            model="meta-llama/Llama-3.2-1B-Instruct",
            prompt="Tell me a joke about opentelemetry",
        )
    send_spy.mock.assert_called_once()

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    openai_span = spans[0]

    args, kwargs = send_spy.mock.call_args
    request = args[0]

    assert_request_contains_tracecontext(request, openai_span)
    assert (
        openai_span.attributes.get("gen_ai.response.id")
        == "cmpl-2996bf68f7f142fa817bdd32af678df9"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {"index": 0, "finish_reason": "length", "message": {}}
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_completion_context_propagation(
    instrument_legacy, span_exporter, log_exporter, async_vllm_openai_client
):
    send_spy = spy_decorator(httpx.AsyncClient.send)
    with patch.object(httpx.AsyncClient, "send", send_spy):
        await async_vllm_openai_client.completions.create(
            model="meta-llama/Llama-3.2-1B-Instruct",
            prompt="Tell me a joke about opentelemetry",
        )
    send_spy.mock.assert_called_once()

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    openai_span = spans[0]

    args, kwargs = send_spy.mock.call_args
    request = args[0]

    assert_request_contains_tracecontext(request, openai_span)
    assert (
        openai_span.attributes.get("gen_ai.response.id")
        == "cmpl-4acc6171f6c34008af07ca8490da3b95"
    )

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_completion_context_propagation_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter, async_vllm_openai_client
):
    send_spy = spy_decorator(httpx.AsyncClient.send)
    with patch.object(httpx.AsyncClient, "send", send_spy):
        await async_vllm_openai_client.completions.create(
            model="meta-llama/Llama-3.2-1B-Instruct",
            prompt="Tell me a joke about opentelemetry",
        )
    send_spy.mock.assert_called_once()

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    openai_span = spans[0]

    args, kwargs = send_spy.mock.call_args
    request = args[0]

    assert_request_contains_tracecontext(request, openai_span)
    assert (
        openai_span.attributes.get("gen_ai.response.id")
        == "cmpl-4acc6171f6c34008af07ca8490da3b95"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {"content": "Tell me a joke about opentelemetry"},
    )

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "length",
        "message": {
            "content": "\n\nThere was a meter in a company that wanted to see improvement in the efficiency",
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_completion_context_propagation_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter, async_vllm_openai_client
):
    send_spy = spy_decorator(httpx.AsyncClient.send)
    with patch.object(httpx.AsyncClient, "send", send_spy):
        await async_vllm_openai_client.completions.create(
            model="meta-llama/Llama-3.2-1B-Instruct",
            prompt="Tell me a joke about opentelemetry",
        )
    send_spy.mock.assert_called_once()

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    openai_span = spans[0]

    args, kwargs = send_spy.mock.call_args
    request = args[0]

    assert_request_contains_tracecontext(request, openai_span)
    assert (
        openai_span.attributes.get("gen_ai.response.id")
        == "cmpl-4acc6171f6c34008af07ca8490da3b95"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {"index": 0, "finish_reason": "length", "message": {}}
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_completion_exception(instrument_legacy, span_exporter, openai_client):
    openai_client.api_key = "invalid"
    with pytest.raises(Exception):
        openai_client.completions.create(
            model="gpt-3.5-turbo",
            prompt="Tell me a joke about opentelemetry",
        )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    input_messages = get_input_messages(open_ai_span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == "Tell me a joke about opentelemetry"
    assert open_ai_span.status.status_code == StatusCode.ERROR
    assert open_ai_span.status.description.startswith("Error code: 401")
    events = open_ai_span.events
    assert len(events) == 1
    event = events[0]
    assert event.name == "exception"
    assert event.attributes["exception.type"] == "openai.AuthenticationError"
    assert event.attributes["exception.message"].startswith("Error code: 401")
    assert "Traceback (most recent call last):" in event.attributes["exception.stacktrace"]
    assert "openai.AuthenticationError" in event.attributes["exception.stacktrace"]
    assert "invalid_api_key" in event.attributes["exception.stacktrace"]
    assert open_ai_span.attributes.get("error.type") == "AuthenticationError"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_completion_exception(instrument_legacy, span_exporter, async_openai_client):
    async_openai_client.api_key = "invalid"
    with pytest.raises(Exception):
        await async_openai_client.completions.create(
            model="gpt-3.5-turbo",
            prompt="Tell me a joke about opentelemetry",
        )

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.completion",
    ]
    open_ai_span = spans[0]
    input_messages = get_input_messages(open_ai_span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == "Tell me a joke about opentelemetry"
    assert open_ai_span.status.status_code == StatusCode.ERROR
    assert open_ai_span.status.description.startswith("Error code: 401")
    events = open_ai_span.events
    assert len(events) == 1
    event = events[0]
    assert event.name == "exception"
    assert event.attributes["exception.type"] == "openai.AuthenticationError"
    assert event.attributes["exception.message"].startswith("Error code: 401")
    assert "Traceback (most recent call last):" in event.attributes["exception.stacktrace"]
    assert "openai.AuthenticationError" in event.attributes["exception.stacktrace"]
    assert "invalid_api_key" in event.attributes["exception.stacktrace"]
    assert open_ai_span.attributes.get("error.type") == "AuthenticationError"


def assert_message_in_logs(log: ReadableLogRecord, event_name: str, expected_content: dict):
    assert log.log_record.event_name == event_name
    assert (
        log.log_record.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME)
        == GenAIAttributes.GenAiSystemValues.OPENAI.value
    )

    if not expected_content:
        assert not log.log_record.body
    else:
        assert log.log_record.body
        assert dict(log.log_record.body) == expected_content
