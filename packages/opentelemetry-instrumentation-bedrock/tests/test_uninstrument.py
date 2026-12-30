import asyncio
import json

import aioboto3
import boto3
import pytest
from botocore.awsrequest import AWSResponse
from botocore.config import Config

from opentelemetry.instrumentation.bedrock import (
    _instrumented_async_converse,
    _instrumented_async_converse_stream,
    _instrumented_async_model_invoke,
    _instrumented_async_model_invoke_with_response_stream,
    _instrumented_converse,
    _instrumented_converse_stream,
    _instrumented_model_invoke,
    _instrumented_model_invoke_with_response_stream,
)

MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"
MESSAGES = [{"role": "user", "content": [{"text": "hi"}]}]


class _Raw:
    def __init__(self, data: bytes):
        self.data = data

    def stream(self, *args, **kwargs):
        yield self.data

    def read(self, amt=None):
        return self.data

    def close(self):
        pass

    release_conn = close


def _canned_converse_response(request, **_):
    body = {
        "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }
    return AWSResponse(
        request.url,
        200,
        {"content-type": "application/json"},
        _Raw(json.dumps(body).encode()),
    )


def _make_sync_client():
    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
        config=Config(retries={"total_max_attempts": 1}),
    )
    client.meta.events.register("before-send.bedrock-runtime.*", _canned_converse_response)
    return client


def _fake_async_converse_response():
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "stopReason": "end_turn",
        "ResponseMetadata": {"HTTPStatusCode": 200, "HTTPHeaders": {}},
    }


async def _make_async_client():
    session = aioboto3.Session(
        aws_access_key_id="test",
        aws_secret_access_key="test",
        region_name="us-east-1",
    )
    ctx = session.client("bedrock-runtime")
    client = await ctx.__aenter__()

    async def fake_call(operation_name, api_params):
        return _fake_async_converse_response()

    client._make_api_call = fake_call
    return client, ctx


def test_uninstrument_stops_tracing_existing_sync_client(instrument_legacy, span_exporter):
    client = _make_sync_client()

    client.converse(modelId=MODEL_ID, messages=MESSAGES)
    assert len(span_exporter.get_finished_spans()) == 1

    span_exporter.clear()
    instrument_legacy.uninstrument()
    client.converse(modelId=MODEL_ID, messages=MESSAGES)

    assert len(span_exporter.get_finished_spans()) == 0


@pytest.mark.asyncio
async def test_uninstrument_stops_tracing_existing_async_client(instrument_legacy, span_exporter):
    client, ctx = await _make_async_client()
    try:
        await client.converse(modelId=MODEL_ID, messages=MESSAGES)
        assert len(span_exporter.get_finished_spans()) == 1

        span_exporter.clear()
        instrument_legacy.uninstrument()
        await client.converse(modelId=MODEL_ID, messages=MESSAGES)

        assert len(span_exporter.get_finished_spans()) == 0
    finally:
        await ctx.__aexit__(None, None, None)


SYNC_WRAPPERS = (
    _instrumented_model_invoke,
    _instrumented_model_invoke_with_response_stream,
    _instrumented_converse,
    _instrumented_converse_stream,
)

ASYNC_WRAPPERS = (
    _instrumented_async_model_invoke,
    _instrumented_async_model_invoke_with_response_stream,
    _instrumented_async_converse,
    _instrumented_async_converse_stream,
)


def test_uninstrument_disables_every_per_client_wrapper(instrument_legacy):
    instrument_legacy.uninstrument()
    sentinel = object()

    def fake(*args, **kwargs):
        return sentinel

    for factory in SYNC_WRAPPERS:
        assert factory(fake, None, None, None)() is sentinel

    async def check_async_wrappers():
        async def fake_async(*args, **kwargs):
            return sentinel

        for factory in ASYNC_WRAPPERS:
            assert await factory(fake_async, None, None, None)() is sentinel

    asyncio.run(check_async_wrappers())
