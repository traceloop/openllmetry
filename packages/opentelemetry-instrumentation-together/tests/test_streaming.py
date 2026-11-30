"""Unit tests for Together streaming instrumentation (mock-based, no API key).

These cover the cases called out in the streaming feature request: early
``close()``, an error mid-stream, multiple choices (``n > 1``), usage on the
last chunk only, content tracing off, and the async path. They patch the
Together ``create`` method *before* instrumenting so the instrumentation wraps
our fake stream (patching after ``instrument()`` would replace the already
wrapped method and bypass the tracer).
"""

import os
from types import SimpleNamespace

import pytest
from opentelemetry.instrumentation.together import TogetherAiInstrumentor
from opentelemetry.trace.status import StatusCode
from together import Together
from together.resources.chat.completions import ChatCompletions


def _chat_chunk(content=None, reasoning=None, tool_calls=None, finish_reason=None,
                model="test-model", chunk_id="resp-1", usage=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning"] = reasoning
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    return SimpleNamespace(id=chunk_id, model=model, choices=[choice], usage=usage)


class _FakeSyncStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if not self._chunks:
            raise StopIteration
        return self._chunks.pop(0)

    def close(self):
        self.closed = True


class _FakeAsyncStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)

    async def close(self):
        self.closed = True


def _client():
    return Together(api_key=os.environ.get("TOGETHER_API_KEY", "test_api_key"))


def test_streaming_sync_accumulates_and_records_usage(
    tracer_provider, span_exporter, monkeypatch
):
    chunks = [
        _chat_chunk(content="Hello"),
        _chat_chunk(content=" world"),
        _chat_chunk(
            finish_reason="stop",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        ),
    ]
    monkeypatch.setattr(ChatCompletions, "create", lambda self, *a, **k: _FakeSyncStream(chunks))
    TogetherAiInstrumentor().instrument(tracer_provider=tracer_provider)
    try:
        response = _client().chat.completions.create(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        for _ in response:
            pass
    finally:
        TogetherAiInstrumentor().uninstrument()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.OK
    assert span.attributes.get("gen_ai.usage.input_tokens") == 10
    assert span.attributes.get("gen_ai.usage.output_tokens") == 5
    assert span.attributes.get("gen_ai.response.id") == "resp-1"
    assert span.attributes.get("gen_ai.completion.0.content") == "Hello world"


def test_streaming_early_close_ends_span_once(
    tracer_provider, span_exporter, monkeypatch
):
    stream = _FakeSyncStream([_chat_chunk(content="a"), _chat_chunk(content="b")])
    monkeypatch.setattr(ChatCompletions, "create", lambda self, *a, **k: stream)
    TogetherAiInstrumentor().instrument(tracer_provider=tracer_provider)
    try:
        response = _client().chat.completions.create(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        next(response)
        response.close()
    finally:
        TogetherAiInstrumentor().uninstrument()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert stream.closed


def test_streaming_error_midstream_records_and_reraises(
    tracer_provider, span_exporter, monkeypatch
):
    class _Boom(Exception):
        pass

    class _ErrorStream:
        def __iter__(self):
            return self

        def __next__(self):
            raise _Boom("stream failed")

        def close(self):
            pass

    monkeypatch.setattr(ChatCompletions, "create", lambda self, *a, **k: _ErrorStream())
    TogetherAiInstrumentor().instrument(tracer_provider=tracer_provider)
    try:
        response = _client().chat.completions.create(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        with pytest.raises(_Boom, match="stream failed"):
            for _ in response:
                pass
    finally:
        TogetherAiInstrumentor().uninstrument()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get("error.type") == "_Boom"
    events = [e for e in span.events if e.name == "exception"]
    assert len(events) == 1


def test_streaming_multiple_choices(tracer_provider, span_exporter, monkeypatch):
    chunk = SimpleNamespace(
        id="resp-2",
        model="test-model",
        choices=[
            {"index": 0, "delta": {"content": "A"}, "finish_reason": "stop"},
            {"index": 1, "delta": {"content": "B"}, "finish_reason": "stop"},
        ],
        usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    )
    monkeypatch.setattr(ChatCompletions, "create", lambda self, *a, **k: _FakeSyncStream([chunk]))
    TogetherAiInstrumentor().instrument(tracer_provider=tracer_provider)
    try:
        response = _client().chat.completions.create(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        for _ in response:
            pass
    finally:
        TogetherAiInstrumentor().uninstrument()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    # both choices accumulate without error and usage is recorded
    assert span.attributes.get("gen_ai.usage.input_tokens") == 3
    assert span.attributes.get("gen_ai.usage.output_tokens") == 2


def test_streaming_content_tracing_off(tracer_provider, span_exporter, monkeypatch):
    chunks = [
        _chat_chunk(content="secret"),
        _chat_chunk(
            finish_reason="stop",
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        ),
    ]
    monkeypatch.setattr(ChatCompletions, "create", lambda self, *a, **k: _FakeSyncStream(chunks))
    os.environ["TRACELOOP_TRACE_CONTENT"] = "False"
    TogetherAiInstrumentor().instrument(tracer_provider=tracer_provider)
    try:
        response = _client().chat.completions.create(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        for _ in response:
            pass
    finally:
        TogetherAiInstrumentor().uninstrument()
        os.environ.pop("TRACELOOP_TRACE_CONTENT", None)

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.attributes.get("gen_ai.completion.0.content") is None
    assert span.attributes.get("gen_ai.usage.input_tokens") == 1


@pytest.mark.asyncio
async def test_streaming_async_accumulates(tracer_provider, span_exporter, monkeypatch):
    chunks = [
        _chat_chunk(content="foo"),
        _chat_chunk(
            finish_reason="stop",
            usage={"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        ),
    ]

    async def _fake_create(self, *a, **k):
        return _FakeAsyncStream(chunks)

    monkeypatch.setattr(ChatCompletions, "create", _fake_create)
    TogetherAiInstrumentor().instrument(tracer_provider=tracer_provider)
    try:
        response = await _client().chat.completions.create(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        async for _ in response:
            pass
    finally:
        TogetherAiInstrumentor().uninstrument()

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.status.status_code == StatusCode.OK
    assert span.attributes.get("gen_ai.usage.output_tokens") == 2
    assert span.attributes.get("gen_ai.completion.0.content") == "foo"
