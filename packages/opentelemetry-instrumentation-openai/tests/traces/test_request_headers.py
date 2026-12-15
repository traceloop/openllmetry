"""Regression tests for #4829: credential headers must not reach the span unredacted."""

import ast

import httpx
import openai
import pytest

from opentelemetry.semconv_ai import SpanAttributes

SECRET = "sk-secret-value"

EXTRA_HEADERS = {
    "Authorization": f"Bearer {SECRET}",
    "api-key": SECRET,
    "X-Api-Key": SECRET,
    "Proxy-Authorization": f"Basic {SECRET}",
    "Cookie": f"session={SECRET}",
    "X-Gateway-Token": SECRET,
    "X-Client-Secret": SECRET,
    # Credential names a deny-list would have to anticipate.
    "X-Amz-Signature": SECRET,
    "X-JWT": SECRET,
    "X-Credential": SECRET,
    # A header whose name looks harmless still carries no value when it is not known to be safe.
    "X-Request-Source": "billing-batch",
    # Known-safe headers keep their values...
    "X-Request-Id": "req-123",
    "OpenAI-Beta": "assistants=v2",
    # ...unless the value is in an HTTP auth scheme.
    "X-Client-Request-Id": f"Bearer {SECRET}",
}

KEPT = {"X-Request-Id": "req-123", "OpenAI-Beta": "assistants=v2"}
REDACTED_NAMES = [name for name in EXTRA_HEADERS if name not in KEPT]

CHAT_RESPONSE = {
    "id": "chatcmpl-headers",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok"},
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

COMPLETION_RESPONSE = {
    "id": "cmpl-headers",
    "object": "text_completion",
    "created": 1,
    "model": "gpt-3.5-turbo-instruct",
    "choices": [{"index": 0, "finish_reason": "stop", "text": "ok", "logprobs": None}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.fixture
def received():
    return []


def _handler(received):
    def handler(request):
        received.append(request)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json=CHAT_RESPONSE)
        return httpx.Response(200, json=COMPLETION_RESPONSE)

    return handler


@pytest.fixture
def client(received):
    return openai.OpenAI(
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler(received))),
    )


@pytest.fixture
def async_client(received):
    return openai.AsyncOpenAI(
        api_key="test-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler(received))),
    )


def _assert_redacted(span_exporter, received):
    span = span_exporter.get_finished_spans()[-1]
    recorded = span.attributes[SpanAttributes.GEN_AI_HEADERS]

    assert SECRET not in recorded
    headers = ast.literal_eval(recorded)
    for name in REDACTED_NAMES:
        assert headers[name] == "[REDACTED]"
    for name, value in KEPT.items():
        assert headers[name] == value

    # Only the span is redacted: the request still carries the real credentials.
    sent = received[-1].headers
    assert sent["x-gateway-token"] == SECRET
    assert sent["authorization"] == f"Bearer {SECRET}"


def test_chat_redacts_credential_headers(instrument_legacy, span_exporter, client, received):
    client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        extra_headers=EXTRA_HEADERS,
    )

    _assert_redacted(span_exporter, received)


@pytest.mark.asyncio
async def test_chat_redacts_credential_headers_async(instrument_legacy, span_exporter, async_client, received):
    await async_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        extra_headers=EXTRA_HEADERS,
    )

    _assert_redacted(span_exporter, received)


def test_completion_redacts_credential_headers(instrument_legacy, span_exporter, client, received):
    client.completions.create(model="gpt-3.5-turbo-instruct", prompt="hi", extra_headers=EXTRA_HEADERS)

    _assert_redacted(span_exporter, received)


@pytest.mark.asyncio
async def test_completion_redacts_credential_headers_async(
    instrument_legacy, span_exporter, async_client, received
):
    await async_client.completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi", extra_headers=EXTRA_HEADERS
    )

    _assert_redacted(span_exporter, received)


def test_chat_without_extra_headers_records_no_headers(instrument_legacy, span_exporter, client, received):
    client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])

    span = span_exporter.get_finished_spans()[-1]
    assert SpanAttributes.GEN_AI_HEADERS not in span.attributes


# An allowed header name with a non-str value: the SDK sends bytes as is, so the value can't be
# checked for an auth scheme and is redacted.
BYTES_HEADERS = {"X-Request-Id": f"Bearer {SECRET}".encode(), "OpenAI-Beta": "assistants=v2"}


def _assert_bytes_redacted(span_exporter, received):
    span = span_exporter.get_finished_spans()[-1]
    recorded = span.attributes[SpanAttributes.GEN_AI_HEADERS]

    assert SECRET not in recorded
    headers = ast.literal_eval(recorded)
    assert headers["X-Request-Id"] == "[REDACTED]"
    assert headers["OpenAI-Beta"] == "assistants=v2"

    # The request itself still carries the original value.
    assert received[-1].headers["x-request-id"] == f"Bearer {SECRET}"


def test_chat_redacts_bytes_value_under_allowed_name(instrument_legacy, span_exporter, client, received):
    client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        extra_headers=BYTES_HEADERS,
    )

    _assert_bytes_redacted(span_exporter, received)


@pytest.mark.asyncio
async def test_chat_redacts_bytes_value_under_allowed_name_async(
    instrument_legacy, span_exporter, async_client, received
):
    await async_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        extra_headers=BYTES_HEADERS,
    )

    _assert_bytes_redacted(span_exporter, received)


def test_completion_redacts_bytes_value_under_allowed_name(instrument_legacy, span_exporter, client, received):
    client.completions.create(model="gpt-3.5-turbo-instruct", prompt="hi", extra_headers=BYTES_HEADERS)

    _assert_bytes_redacted(span_exporter, received)


@pytest.mark.asyncio
async def test_completion_redacts_bytes_value_under_allowed_name_async(
    instrument_legacy, span_exporter, async_client, received
):
    await async_client.completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi", extra_headers=BYTES_HEADERS
    )

    _assert_bytes_redacted(span_exporter, received)


# The SDK's own x-stainless- headers keep their values; a credential under that prefix does not.
STAINLESS_HEADERS = {"X-Stainless-Lang": "python", "X-Stainless-Api-Key": SECRET}


def _assert_stainless_credential_redacted(span_exporter, received):
    span = span_exporter.get_finished_spans()[-1]
    recorded = span.attributes[SpanAttributes.GEN_AI_HEADERS]

    assert SECRET not in recorded
    headers = ast.literal_eval(recorded)
    assert headers["X-Stainless-Lang"] == "python"
    assert headers["X-Stainless-Api-Key"] == "[REDACTED]"

    # The request itself still carries the original value.
    assert received[-1].headers["x-stainless-api-key"] == SECRET


def test_chat_redacts_credential_under_stainless_prefix(instrument_legacy, span_exporter, client, received):
    client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        extra_headers=STAINLESS_HEADERS,
    )

    _assert_stainless_credential_redacted(span_exporter, received)


@pytest.mark.asyncio
async def test_chat_redacts_credential_under_stainless_prefix_async(
    instrument_legacy, span_exporter, async_client, received
):
    await async_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        extra_headers=STAINLESS_HEADERS,
    )

    _assert_stainless_credential_redacted(span_exporter, received)


def test_completion_redacts_credential_under_stainless_prefix(instrument_legacy, span_exporter, client, received):
    client.completions.create(model="gpt-3.5-turbo-instruct", prompt="hi", extra_headers=STAINLESS_HEADERS)

    _assert_stainless_credential_redacted(span_exporter, received)


@pytest.mark.asyncio
async def test_completion_redacts_credential_under_stainless_prefix_async(
    instrument_legacy, span_exporter, async_client, received
):
    await async_client.completions.create(
        model="gpt-3.5-turbo-instruct", prompt="hi", extra_headers=STAINLESS_HEADERS
    )

    _assert_stainless_credential_redacted(span_exporter, received)
