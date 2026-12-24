import pytest
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import Meters

MESSAGE_KWARGS = {
    "model": "claude-haiku-5-5",
    "max_tokens": 16,
    "messages": [{"role": "user", "content": "Say hello in one word."}],
}
ACCESSORS = ["with_raw_response", "with_streaming_response"]


def _call(client, accessor="with_raw_response"):
    create = getattr(client.messages, accessor).create
    if accessor == "with_raw_response":
        return create(**MESSAGE_KWARGS).parse()
    with create(**MESSAGE_KWARGS) as response:
        return response.parse()


async def _acall(client, accessor="with_raw_response"):
    create = getattr(client.messages, accessor).create
    if accessor == "with_raw_response":
        return (await create(**MESSAGE_KWARGS)).parse()
    async with create(**MESSAGE_KWARGS) as response:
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


def _assert_traced(span_exporter):
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "anthropic.chat"
    assert spans[0].attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert spans[0].attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "anthropic"


def _assert_untraced(response, span_exporter, reader):
    assert response.type == "message"
    assert response.content[0].text
    assert span_exporter.get_finished_spans() == ()
    assert _metric_points(reader) == []


def _reset(instrumentor, span_exporter, reader):
    instrumentor.uninstrument()
    span_exporter.clear()
    reader.get_metrics_data()


@pytest.mark.vcr
@pytest.mark.parametrize("accessor", ACCESSORS)
def test_cached_accessor_not_traced_after_uninstrument(
    instrument_legacy, anthropic_client, span_exporter, reader, accessor
):
    _call(anthropic_client, accessor)
    _assert_traced(span_exporter)

    _reset(instrument_legacy, span_exporter, reader)
    response = _call(anthropic_client, accessor)
    _assert_untraced(response, span_exporter, reader)


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize("accessor", ACCESSORS)
async def test_async_cached_accessor_not_traced_after_uninstrument(
    instrument_legacy, async_anthropic_client, span_exporter, reader, accessor
):
    await _acall(async_anthropic_client, accessor)
    _assert_traced(span_exporter)

    _reset(instrument_legacy, span_exporter, reader)
    response = await _acall(async_anthropic_client, accessor)
    _assert_untraced(response, span_exporter, reader)


@pytest.mark.vcr
def test_cached_accessor_reinstrument_single_span(
    instrument_legacy, anthropic_client, span_exporter, reader, tracer_provider, meter_provider
):
    _call(anthropic_client)
    _reset(instrument_legacy, span_exporter, reader)
    instrument_legacy.instrument(tracer_provider=tracer_provider, meter_provider=meter_provider)

    _call(anthropic_client)
    _assert_traced(span_exporter)
    durations = _metric_points(reader, Meters.LLM_OPERATION_DURATION)
    assert sum(point.count for point in durations) == 1

    span_exporter.clear()
    anthropic_client.messages.create(**MESSAGE_KWARGS)
    _assert_traced(span_exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_cached_accessor_reinstrument_single_span(
    instrument_legacy, async_anthropic_client, span_exporter, reader, tracer_provider, meter_provider
):
    await _acall(async_anthropic_client)
    _reset(instrument_legacy, span_exporter, reader)
    instrument_legacy.instrument(tracer_provider=tracer_provider, meter_provider=meter_provider)

    await _acall(async_anthropic_client)
    _assert_traced(span_exporter)
    durations = _metric_points(reader, Meters.LLM_OPERATION_DURATION)
    assert sum(point.count for point in durations) == 1

    span_exporter.clear()
    await async_anthropic_client.messages.create(**MESSAGE_KWARGS)
    _assert_traced(span_exporter)
