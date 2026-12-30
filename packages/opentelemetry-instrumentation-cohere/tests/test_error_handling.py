"""Failed Cohere calls add the exception type to sync and async spans."""

import asyncio
import json

import cohere
import httpx
import pytest
from cohere.errors import InternalServerError
from opentelemetry.instrumentation.cohere import streaming
from opentelemetry.instrumentation.cohere.config import Config
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import LLMRequestTypeValues
from opentelemetry.trace import StatusCode


def _server_error(request):
    return httpx.Response(500, json={"message": "test error"})


_TRUNCATED_V1_STREAM = "".join(
    json.dumps(event) + "\n"
    for event in (
        {"event_type": "stream-start", "generation_id": "1", "is_finished": False},
        {"event_type": "text-generation", "text": "Hello", "is_finished": False},
    )
)


def _truncated_v1_stream(request):
    return httpx.Response(200, text=_TRUNCATED_V1_STREAM)


def test_sync_chat_records_error_type(instrument_legacy, span_exporter):
    with httpx.Client(transport=httpx.MockTransport(_server_error)) as http_client:
        client = cohere.Client(api_key="test_api_key", httpx_client=http_client)
        with pytest.raises(InternalServerError):
            client.chat(model="command", message="test")

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "cohere.chat"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "InternalServerError"


@pytest.mark.asyncio
async def test_async_chat_records_error_type(instrument_legacy, span_exporter):
    async with httpx.AsyncClient(transport=httpx.MockTransport(_server_error)) as http_client:
        client = cohere.AsyncClient(api_key="test_api_key", httpx_client=http_client)
        with pytest.raises(InternalServerError):
            await client.chat(model="command", message="test")

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "cohere.chat"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "InternalServerError"


def test_sync_v1_chat_stream_truncated_does_not_raise_telemetry_error(
    instrument_legacy, span_exporter, monkeypatch
):
    recorded = []
    monkeypatch.setattr(Config, "exception_logger", recorded.append)

    with httpx.Client(transport=httpx.MockTransport(_truncated_v1_stream)) as http_client:
        client = cohere.Client(api_key="test_api_key", httpx_client=http_client)
        event_types = [e.event_type for e in client.chat_stream(model="command-r", message="Hi")]

    assert event_types == ["stream-start", "text-generation"]
    assert len(recorded) == 2
    assert all(isinstance(exc, AttributeError) for exc in recorded)
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "cohere.chat"


@pytest.mark.asyncio
async def test_async_v1_chat_stream_truncated_does_not_raise_telemetry_error(
    instrument_legacy, span_exporter, monkeypatch
):
    recorded = []
    monkeypatch.setattr(Config, "exception_logger", recorded.append)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_truncated_v1_stream)) as http_client:
        client = cohere.AsyncClient(api_key="test_api_key", httpx_client=http_client)
        event_types = [e.event_type async for e in client.chat_stream(model="command-r", message="Hi")]

    assert event_types == ["stream-start", "text-generation"]
    assert len(recorded) == 2
    assert all(isinstance(exc, AttributeError) for exc in recorded)
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "cohere.chat"


def _failing_finalize(*args, **kwargs):
    raise RuntimeError("telemetry boom")


def test_sync_v2_chat_stream_telemetry_error_does_not_propagate(
    tracer_provider, span_exporter, monkeypatch
):
    recorded = []
    monkeypatch.setattr(Config, "exception_logger", recorded.append)
    monkeypatch.setattr(Config, "use_legacy_attributes", True)
    monkeypatch.setattr(streaming, "_set_span_chat_response", _failing_finalize)

    tracer = tracer_provider.get_tracer(__name__)
    span = tracer.start_span("cohere.chat")
    original_add_event = span.add_event

    def broken_add_event(*args, **kwargs):
        raise RuntimeError("add_event boom")

    monkeypatch.setattr(span, "add_event", broken_add_event)
    chunks = [{"type": "content-delta"}, {"type": "message-end"}]

    items = list(
        streaming.process_chat_v2_streaming_response(span, None, LLMRequestTypeValues.CHAT, iter(chunks))
    )

    monkeypatch.setattr(span, "add_event", original_add_event)
    assert items == chunks
    assert [str(e) for e in recorded] == ["add_event boom", "add_event boom", "telemetry boom"]
    (finished,) = span_exporter.get_finished_spans()
    assert finished.name == "cohere.chat"


@pytest.mark.asyncio
async def test_async_v2_chat_stream_telemetry_error_does_not_propagate(
    tracer_provider, span_exporter, monkeypatch
):
    recorded = []
    monkeypatch.setattr(Config, "exception_logger", recorded.append)
    monkeypatch.setattr(Config, "use_legacy_attributes", True)
    monkeypatch.setattr(streaming, "_set_span_chat_response", _failing_finalize)

    tracer = tracer_provider.get_tracer(__name__)
    span = tracer.start_span("cohere.chat")

    def broken_add_event(*args, **kwargs):
        raise RuntimeError("add_event boom")

    monkeypatch.setattr(span, "add_event", broken_add_event)
    chunks = [{"type": "content-delta"}, {"type": "message-end"}]

    async def async_chunks():
        for chunk in chunks:
            yield chunk

    items = [
        item
        async for item in streaming.aprocess_chat_v2_streaming_response(
            span, None, LLMRequestTypeValues.CHAT, async_chunks()
        )
    ]

    assert items == chunks
    assert [str(e) for e in recorded] == ["add_event boom", "add_event boom", "telemetry boom"]
    (finished,) = span_exporter.get_finished_spans()
    assert finished.name == "cohere.chat"


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_sync_chat_stream_provider_error_still_propagates(
    tracer_provider, span_exporter, monkeypatch, version
):
    recorded = []
    monkeypatch.setattr(Config, "exception_logger", recorded.append)
    tracer = tracer_provider.get_tracer(__name__)
    span = tracer.start_span("cohere.chat")

    def failing_stream():
        yield {"type": "chunk-1"}
        raise RuntimeError("provider failure")

    fn = (
        streaming.process_chat_v1_streaming_response
        if version == "v1"
        else streaming.process_chat_v2_streaming_response
    )
    gen = fn(span, None, LLMRequestTypeValues.CHAT, failing_stream())
    assert next(gen) == {"type": "chunk-1"}
    with pytest.raises(RuntimeError, match="provider failure"):
        next(gen)

    assert recorded == []
    (finished,) = span_exporter.get_finished_spans()
    assert finished.name == "cohere.chat"
    assert finished.status.status_code is StatusCode.ERROR
    assert finished.attributes[ERROR_TYPE] == "RuntimeError"
    assert any(event.name == "exception" for event in finished.events)


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["v1", "v2"])
async def test_async_chat_stream_provider_error_still_propagates(
    tracer_provider, span_exporter, monkeypatch, version
):
    recorded = []
    monkeypatch.setattr(Config, "exception_logger", recorded.append)
    tracer = tracer_provider.get_tracer(__name__)
    span = tracer.start_span("cohere.chat")

    async def failing_astream():
        yield {"type": "chunk-1"}
        raise RuntimeError("provider failure")

    fn = (
        streaming.aprocess_chat_v1_streaming_response
        if version == "v1"
        else streaming.aprocess_chat_v2_streaming_response
    )
    gen = fn(span, None, LLMRequestTypeValues.CHAT, failing_astream())
    assert await anext(gen) == {"type": "chunk-1"}
    with pytest.raises(RuntimeError, match="provider failure"):
        await anext(gen)

    assert recorded == []
    (finished,) = span_exporter.get_finished_spans()
    assert finished.name == "cohere.chat"
    assert finished.status.status_code is StatusCode.ERROR
    assert finished.attributes[ERROR_TYPE] == "RuntimeError"
    assert any(event.name == "exception" for event in finished.events)


def _failing_accumulate(*args, **kwargs):
    raise RuntimeError("accum boom")


def _raising_exception_logger(exc):
    raise RuntimeError("logger boom")


def test_sync_v2_chat_stream_raising_exception_logger_still_yields(
    tracer_provider, span_exporter, monkeypatch
):
    monkeypatch.setattr(Config, "exception_logger", _raising_exception_logger)
    monkeypatch.setattr(streaming, "_accumulate_stream_item", _failing_accumulate)
    tracer = tracer_provider.get_tracer(__name__)
    span = tracer.start_span("cohere.chat")
    chunks = [{"type": "content-delta"}, {"type": "message-end"}]

    items = list(
        streaming.process_chat_v2_streaming_response(span, None, LLMRequestTypeValues.CHAT, iter(chunks))
    )

    assert items == chunks
    (finished,) = span_exporter.get_finished_spans()
    assert finished.name == "cohere.chat"


@pytest.mark.asyncio
async def test_async_v2_chat_stream_raising_exception_logger_still_yields(
    tracer_provider, span_exporter, monkeypatch
):
    monkeypatch.setattr(Config, "exception_logger", _raising_exception_logger)
    monkeypatch.setattr(streaming, "_accumulate_stream_item", _failing_accumulate)
    tracer = tracer_provider.get_tracer(__name__)
    span = tracer.start_span("cohere.chat")
    chunks = [{"type": "content-delta"}, {"type": "message-end"}]

    async def async_chunks():
        for chunk in chunks:
            yield chunk

    items = [
        item
        async for item in streaming.aprocess_chat_v2_streaming_response(
            span, None, LLMRequestTypeValues.CHAT, async_chunks()
        )
    ]

    assert items == chunks
    (finished,) = span_exporter.get_finished_spans()
    assert finished.name == "cohere.chat"


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_sync_chat_stream_span_end_error_preserves_provider_error(
    tracer_provider, monkeypatch, version
):
    recorded = []
    monkeypatch.setattr(Config, "exception_logger", recorded.append)
    tracer = tracer_provider.get_tracer(__name__)
    span = tracer.start_span("cohere.chat")

    def broken_end(*args, **kwargs):
        raise RuntimeError("end failed")

    monkeypatch.setattr(span, "end", broken_end)

    def failing_stream():
        yield {"type": "chunk-1"}
        raise ValueError("provider failed")

    fn = (
        streaming.process_chat_v1_streaming_response
        if version == "v1"
        else streaming.process_chat_v2_streaming_response
    )
    gen = fn(span, None, LLMRequestTypeValues.CHAT, failing_stream())
    assert next(gen) == {"type": "chunk-1"}
    with pytest.raises(ValueError, match="provider failed"):
        next(gen)

    assert [str(exc) for exc in recorded] == ["end failed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["v1", "v2"])
async def test_async_chat_stream_span_end_error_preserves_provider_error(
    tracer_provider, monkeypatch, version
):
    recorded = []
    monkeypatch.setattr(Config, "exception_logger", recorded.append)
    tracer = tracer_provider.get_tracer(__name__)
    span = tracer.start_span("cohere.chat")

    def broken_end(*args, **kwargs):
        raise RuntimeError("end failed")

    monkeypatch.setattr(span, "end", broken_end)

    async def failing_astream():
        yield {"type": "chunk-1"}
        raise ValueError("provider failed")

    fn = (
        streaming.aprocess_chat_v1_streaming_response
        if version == "v1"
        else streaming.aprocess_chat_v2_streaming_response
    )
    gen = fn(span, None, LLMRequestTypeValues.CHAT, failing_astream())
    assert await anext(gen) == {"type": "chunk-1"}
    with pytest.raises(ValueError, match="provider failed"):
        await anext(gen)

    assert [str(exc) for exc in recorded] == ["end failed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["v1", "v2"])
async def test_async_chat_stream_span_end_error_preserves_cancellation(
    tracer_provider, monkeypatch, version
):
    recorded = []
    monkeypatch.setattr(Config, "exception_logger", recorded.append)
    tracer = tracer_provider.get_tracer(__name__)
    span = tracer.start_span("cohere.chat")

    def broken_end(*args, **kwargs):
        raise RuntimeError("end failed")

    monkeypatch.setattr(span, "end", broken_end)
    ready = asyncio.Event()
    blocked = asyncio.Event()

    async def slow_astream():
        yield {"type": "chunk-1"}
        ready.set()
        await blocked.wait()

    fn = (
        streaming.aprocess_chat_v1_streaming_response
        if version == "v1"
        else streaming.aprocess_chat_v2_streaming_response
    )

    async def consume():
        gen = fn(span, None, LLMRequestTypeValues.CHAT, slow_astream())
        try:
            async for _ in gen:
                pass
        finally:
            await gen.aclose()

    task = asyncio.create_task(consume())
    await ready.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [str(exc) for exc in recorded] == ["end failed"]
