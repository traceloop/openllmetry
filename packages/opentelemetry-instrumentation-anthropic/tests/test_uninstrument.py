import httpx
import pytest
from anthropic import (
    Anthropic,
    AnthropicBedrock,
    AsyncAnthropic,
    AsyncAnthropicBedrock,
    BadRequestError,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import Meters

MESSAGE_KWARGS = {
    "model": "claude-x",
    "max_tokens": 10,
    "messages": [{"role": "user", "content": "hi"}],
}
COMPLETION_KWARGS = {
    "model": "claude-x",
    "max_tokens_to_sample": 10,
    "prompt": "\n\nHuman: hi\n\nAssistant:",
}
MESSAGE_BODY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-x",
    "content": [{"type": "text", "text": "Hello"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 3, "output_tokens": 1},
}
COMPLETION_BODY = {
    "id": "compl_1",
    "type": "completion",
    "completion": " Hello",
    "stop_reason": "stop_sequence",
    "model": "claude-x",
}
ERROR_BODY = {"type": "error", "error": {"type": "invalid_request_error", "message": "bad request"}}

RESOURCES = ["messages", "beta.messages", "completions"]
ACCESSORS = ["with_raw_response", "with_streaming_response"]


def _respond(request):
    if request.url.path.endswith("/v1/complete"):
        return httpx.Response(200, json=COMPLETION_BODY)
    return httpx.Response(200, json=MESSAGE_BODY)


def _reject(request):
    return httpx.Response(400, json=ERROR_BODY)


def _client(handler=_respond):
    return Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def _async_client(handler=_respond):
    return AsyncAnthropic(api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def _bedrock_kwargs():
    return {"aws_region": "us-east-1", "aws_access_key": "test-key", "aws_secret_key": "test-secret"}


def _create(client, resource, accessor):
    api = client.beta.messages if resource == "beta.messages" else getattr(client, resource)
    kwargs = COMPLETION_KWARGS if resource == "completions" else MESSAGE_KWARGS
    return getattr(api, accessor).create, kwargs


def _call(client, resource="messages", accessor="with_raw_response"):
    create, kwargs = _create(client, resource, accessor)
    if accessor == "with_raw_response":
        return create(**kwargs).parse()
    with create(**kwargs) as response:
        return response.parse()


async def _acall(client, resource="messages", accessor="with_raw_response"):
    create, kwargs = _create(client, resource, accessor)
    if accessor == "with_raw_response":
        return (await create(**kwargs)).parse()
    async with create(**kwargs) as response:
        return await response.parse()


def _metric_points(reader, name=None):
    data = reader.get_metrics_data()
    return [
        point
        for resource_metrics in (data.resource_metrics if data else [])
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
        if name is None or metric.name == name
        for point in metric.data.data_points
    ]


def _assert_traced(span_exporter, resource):
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    if resource == "completions":
        assert spans[0].name == "anthropic.completion"
    else:
        assert spans[0].name == "anthropic.chat"
        assert spans[0].attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert spans[0].attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "anthropic"


def _assert_untraced(response, resource, span_exporter, reader):
    if resource == "completions":
        assert response.completion == " Hello"
    else:
        assert response.content[0].text == "Hello"
    assert span_exporter.get_finished_spans() == ()
    assert _metric_points(reader) == []


def _reset(instrumentor, span_exporter, reader):
    instrumentor.uninstrument()
    span_exporter.clear()
    reader.get_metrics_data()


@pytest.mark.parametrize("accessor", ACCESSORS)
@pytest.mark.parametrize("resource", RESOURCES)
def test_cached_accessor_not_traced_after_uninstrument(
    instrument_legacy, span_exporter, reader, resource, accessor
):
    client = _client()
    _call(client, resource, accessor)
    _assert_traced(span_exporter, resource)

    _reset(instrument_legacy, span_exporter, reader)
    response = _call(client, resource, accessor)
    _assert_untraced(response, resource, span_exporter, reader)


@pytest.mark.asyncio
@pytest.mark.parametrize("accessor", ACCESSORS)
@pytest.mark.parametrize("resource", RESOURCES)
async def test_async_cached_accessor_not_traced_after_uninstrument(
    instrument_legacy, span_exporter, reader, resource, accessor
):
    client = _async_client()
    await _acall(client, resource, accessor)
    _assert_traced(span_exporter, resource)

    _reset(instrument_legacy, span_exporter, reader)
    response = await _acall(client, resource, accessor)
    _assert_untraced(response, resource, span_exporter, reader)


def test_bedrock_cached_accessor_not_traced_after_uninstrument(instrument_legacy, span_exporter, reader):
    client = AnthropicBedrock(
        **_bedrock_kwargs(), http_client=httpx.Client(transport=httpx.MockTransport(_respond))
    )
    _call(client, "beta.messages")
    _assert_traced(span_exporter, "beta.messages")

    _reset(instrument_legacy, span_exporter, reader)
    response = _call(client, "beta.messages")
    _assert_untraced(response, "beta.messages", span_exporter, reader)


@pytest.mark.asyncio
async def test_async_bedrock_cached_accessor_not_traced_after_uninstrument(instrument_legacy, span_exporter, reader):
    client = AsyncAnthropicBedrock(
        **_bedrock_kwargs(), http_client=httpx.AsyncClient(transport=httpx.MockTransport(_respond))
    )
    await _acall(client, "beta.messages")
    _assert_traced(span_exporter, "beta.messages")

    _reset(instrument_legacy, span_exporter, reader)
    response = await _acall(client, "beta.messages")
    _assert_untraced(response, "beta.messages", span_exporter, reader)


def test_cached_accessor_error_after_uninstrument(instrument_legacy, span_exporter, reader):
    client = _client(_reject)
    with pytest.raises(BadRequestError):
        _call(client)

    _reset(instrument_legacy, span_exporter, reader)
    with pytest.raises(BadRequestError):
        _call(client)
    assert span_exporter.get_finished_spans() == ()
    assert _metric_points(reader) == []


@pytest.mark.asyncio
async def test_async_cached_accessor_error_after_uninstrument(instrument_legacy, span_exporter, reader):
    client = _async_client(_reject)
    with pytest.raises(BadRequestError):
        await _acall(client)

    _reset(instrument_legacy, span_exporter, reader)
    with pytest.raises(BadRequestError):
        await _acall(client)
    assert span_exporter.get_finished_spans() == ()
    assert _metric_points(reader) == []


def test_cached_accessor_reinstrument_single_span(
    instrument_legacy, span_exporter, reader, tracer_provider, meter_provider
):
    client = _client()
    _call(client)
    _reset(instrument_legacy, span_exporter, reader)
    instrument_legacy.instrument(tracer_provider=tracer_provider, meter_provider=meter_provider)

    _call(client)
    _assert_traced(span_exporter, "messages")
    durations = _metric_points(reader, Meters.LLM_OPERATION_DURATION)
    assert sum(point.count for point in durations) == 1

    span_exporter.clear()
    client.messages.create(**MESSAGE_KWARGS)
    _assert_traced(span_exporter, "messages")


@pytest.mark.asyncio
async def test_async_cached_accessor_reinstrument_single_span(
    instrument_legacy, span_exporter, reader, tracer_provider, meter_provider
):
    client = _async_client()
    await _acall(client)
    _reset(instrument_legacy, span_exporter, reader)
    instrument_legacy.instrument(tracer_provider=tracer_provider, meter_provider=meter_provider)

    await _acall(client)
    _assert_traced(span_exporter, "messages")
    durations = _metric_points(reader, Meters.LLM_OPERATION_DURATION)
    assert sum(point.count for point in durations) == 1

    span_exporter.clear()
    await client.messages.create(**MESSAGE_KWARGS)
    _assert_traced(span_exporter, "messages")
