"""Anthropic SDK sentinels (NOT_GIVEN, omit) forwarded as request params.

Frameworks that mirror the SDK signature pass these sentinels for params they
leave unset (for example ``tools=tools or omit``). The SDK drops them before
sending, so each request is an ordinary one. The instrumentation must not read
them as values: OpenTelemetry logs "Invalid type" for a sentinel attribute, and
a sentinel passed as ``tools`` fails iteration, which drops the rest of the
request attributes.
"""

import logging

import pytest
from anthropic import NOT_GIVEN, NotGiven, Omit, omit
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

MODEL = "claude-haiku-4-5"
MAX_TOKENS = 64
USER_MESSAGE = {"role": "user", "content": "Say hello in one word."}

SENTINEL_PARAMS = {
    "temperature": omit,
    "top_p": NOT_GIVEN,
    "top_k": omit,
    "stop_sequences": NOT_GIVEN,
    "system": omit,
    "tools": omit,
    "tool_choice": NOT_GIVEN,
}

SENTINEL_ATTRIBUTES = (
    GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE,
    GenAIAttributes.GEN_AI_REQUEST_TOP_P,
    GenAIAttributes.GEN_AI_REQUEST_TOP_K,
    GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS,
    GenAIAttributes.GEN_AI_TOOL_DEFINITIONS,
)


@pytest.fixture
def telemetry_logs(caplog):
    caplog.set_level(logging.DEBUG, logger="opentelemetry")
    return caplog


def _assert_no_telemetry_errors(caplog):
    messages = [record.getMessage() for record in caplog.records]
    assert not [m for m in messages if "Invalid type" in m]
    assert not [m for m in messages if "OpenLLMetry failed to trace" in m]


def _assert_span_has_no_sentinels(span_exporter):
    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["anthropic.chat"]
    attributes = spans[0].attributes

    assert not any(isinstance(v, (NotGiven, Omit)) for v in attributes.values())
    for name in SENTINEL_ATTRIBUTES:
        assert name not in attributes

    assert attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == MODEL
    assert attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == MAX_TOKENS
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES in attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES in attributes


@pytest.mark.vcr
def test_create_with_sentinel_params(
    instrument_legacy, anthropic_client, span_exporter, telemetry_logs
):
    anthropic_client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[USER_MESSAGE],
        **SENTINEL_PARAMS,
    )

    _assert_no_telemetry_errors(telemetry_logs)
    _assert_span_has_no_sentinels(span_exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_create_with_sentinel_params(
    instrument_legacy, async_anthropic_client, span_exporter, telemetry_logs
):
    await async_anthropic_client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[USER_MESSAGE],
        **SENTINEL_PARAMS,
    )

    _assert_no_telemetry_errors(telemetry_logs)
    _assert_span_has_no_sentinels(span_exporter)


@pytest.mark.vcr
def test_stream_with_sentinel_params(
    instrument_legacy, anthropic_client, span_exporter, telemetry_logs
):
    with anthropic_client.messages.stream(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[USER_MESSAGE],
        **SENTINEL_PARAMS,
    ) as stream:
        for _ in stream:
            pass

    _assert_no_telemetry_errors(telemetry_logs)
    _assert_span_has_no_sentinels(span_exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_stream_with_sentinel_params(
    instrument_legacy, async_anthropic_client, span_exporter, telemetry_logs
):
    async with async_anthropic_client.messages.stream(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[USER_MESSAGE],
        **SENTINEL_PARAMS,
    ) as stream:
        async for _ in stream:
            pass

    _assert_no_telemetry_errors(telemetry_logs)
    _assert_span_has_no_sentinels(span_exporter)


@pytest.mark.vcr
def test_create_with_sentinel_params_with_events(
    instrument_with_content, anthropic_client, span_exporter, log_exporter, telemetry_logs
):
    anthropic_client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[USER_MESSAGE],
        **SENTINEL_PARAMS,
    )

    _assert_no_telemetry_errors(telemetry_logs)

    logs = log_exporter.get_finished_logs()
    assert [log.log_record.event_name for log in logs] == [
        "gen_ai.user.message",
        "gen_ai.choice",
    ]
    assert dict(logs[0].log_record.body) == {"content": USER_MESSAGE["content"]}


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_create_with_sentinel_params_with_events(
    instrument_with_content, async_anthropic_client, span_exporter, log_exporter, telemetry_logs
):
    await async_anthropic_client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        messages=[USER_MESSAGE],
        **SENTINEL_PARAMS,
    )

    _assert_no_telemetry_errors(telemetry_logs)

    logs = log_exporter.get_finished_logs()
    assert [log.log_record.event_name for log in logs] == [
        "gen_ai.user.message",
        "gen_ai.choice",
    ]
    assert dict(logs[0].log_record.body) == {"content": USER_MESSAGE["content"]}
