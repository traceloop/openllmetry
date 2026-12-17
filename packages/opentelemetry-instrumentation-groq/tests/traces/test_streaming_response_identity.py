"""Streaming spans record gen_ai.response.model and gen_ai.response.id.

Fake streams only: no network calls, no cassettes.
"""

from types import SimpleNamespace

import pytest

from opentelemetry.instrumentation.groq import (
    _create_async_stream_processor,
    _create_stream_processor,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as GenAIAttributes
from opentelemetry.trace import get_tracer


def _chunk(content="", finish_reason=None, model="llama-3.3-70b-versatile", chunk_id="chatcmpl-123"):
    return SimpleNamespace(
        id=chunk_id,
        model=model,
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=content, tool_calls=None),
                finish_reason=finish_reason,
            )
        ],
        x_groq=None,
    )


def _chunks():
    return [_chunk("Hel"), _chunk("lo", finish_reason="stop")]


async def _aiter(chunks):
    for chunk in chunks:
        yield chunk


def test_sync_stream_records_response_model_and_id(tracer_provider, span_exporter):
    span = get_tracer(__name__, tracer_provider=tracer_provider).start_span("groq.chat")
    list(_create_stream_processor(iter(_chunks()), span, None, llm_model="llama-3.3-70b"))

    attrs = span_exporter.get_finished_spans()[0].attributes
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "llama-3.3-70b-versatile"
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "chatcmpl-123"


@pytest.mark.asyncio
async def test_async_stream_records_response_model_and_id(tracer_provider, span_exporter):
    span = get_tracer(__name__, tracer_provider=tracer_provider).start_span("groq.chat")
    async for _ in _create_async_stream_processor(_aiter(_chunks()), span, None, llm_model="llama-3.3-70b"):
        pass

    attrs = span_exporter.get_finished_spans()[0].attributes
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "llama-3.3-70b-versatile"
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "chatcmpl-123"


def test_stream_without_server_model_leaves_response_model_unset(tracer_provider, span_exporter):
    span = get_tracer(__name__, tracer_provider=tracer_provider).start_span("groq.chat")
    chunks = [_chunk("hi", finish_reason="stop", model=None, chunk_id=None)]
    list(_create_stream_processor(iter(chunks), span, None, llm_model="llama-3.3-70b"))

    attrs = span_exporter.get_finished_spans()[0].attributes
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL not in attrs
    assert GenAIAttributes.GEN_AI_RESPONSE_ID not in attrs


def _failing_chunks():
    yield _chunk("Hel")
    raise RuntimeError("stream broke")


async def _afailing_chunks():
    yield _chunk("Hel")
    raise RuntimeError("stream broke")


def _assert_identity(span_exporter):
    attrs = span_exporter.get_finished_spans()[0].attributes
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "llama-3.3-70b-versatile"
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_ID] == "chatcmpl-123"


def test_sync_stream_closed_early_records_response_model_and_id(tracer_provider, span_exporter):
    span = get_tracer(__name__, tracer_provider=tracer_provider).start_span("groq.chat")
    stream = _create_stream_processor(iter(_chunks()), span, None, llm_model="llama-3.3-70b")
    for _ in stream:
        break
    stream.close()  # a break alone leaves closing to the GC; raises GeneratorExit inside

    _assert_identity(span_exporter)


@pytest.mark.asyncio
async def test_async_stream_closed_early_records_response_model_and_id(tracer_provider, span_exporter):
    span = get_tracer(__name__, tracer_provider=tracer_provider).start_span("groq.chat")
    stream = _create_async_stream_processor(_aiter(_chunks()), span, None, llm_model="llama-3.3-70b")
    async for _ in stream:
        break
    await stream.aclose()

    _assert_identity(span_exporter)


def test_sync_stream_that_raises_records_response_model_and_id(tracer_provider, span_exporter):
    span = get_tracer(__name__, tracer_provider=tracer_provider).start_span("groq.chat")
    with pytest.raises(RuntimeError):
        list(_create_stream_processor(_failing_chunks(), span, None, llm_model="llama-3.3-70b"))

    _assert_identity(span_exporter)


@pytest.mark.asyncio
async def test_async_stream_that_raises_records_response_model_and_id(tracer_provider, span_exporter):
    span = get_tracer(__name__, tracer_provider=tracer_provider).start_span("groq.chat")
    with pytest.raises(RuntimeError):
        async for _ in _create_async_stream_processor(_afailing_chunks(), span, None, llm_model="llama-3.3-70b"):
            pass

    _assert_identity(span_exporter)
