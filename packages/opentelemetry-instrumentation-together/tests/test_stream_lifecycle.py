"""Lifecycle of instrumented `stream=True` responses, with fake streams in place of
the SDK's: the span ends exactly once, however the stream ends, and the app sees
the chunks and errors it would without instrumentation."""

import asyncio
import gc
from contextlib import AbstractAsyncContextManager, AbstractContextManager
from types import SimpleNamespace

import pytest
from opentelemetry import trace
from opentelemetry.instrumentation.together import WRAPPED_METHODS, _awrap, _Telemetry, _wrap
from opentelemetry.instrumentation.together.config import Config
from opentelemetry.instrumentation.together.utils import TRACELOOP_TRACE_CONTENT
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics as GenAIMetrics
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import Meters, SpanAttributes
from opentelemetry.trace.status import StatusCode

from .helpers import _data_points, output_messages
from .test_telemetry_failures import RaisingOnEndProcessor

CHAT_METHOD = next(m for m in WRAPPED_METHODS if m["object"] == "ChatCompletions")
COMPLETION_METHOD = next(m for m in WRAPPED_METHODS if m["object"] == "Completions")
CHAT_KWARGS = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True}


def chat_chunk(index=0, content=None, finish_reason=None, tool_calls=None, usage=None, choices=True, **delta):
    choice_list = []
    if choices:
        choice_list = [
            SimpleNamespace(
                index=index,
                finish_reason=finish_reason,
                delta=SimpleNamespace(content=content, tool_calls=tool_calls, **delta),
            )
        ]
    return SimpleNamespace(id="resp-1", model="m-served", choices=choice_list, usage=usage)


def tool_call_delta(index, id=None, name=None, arguments=None):
    return SimpleNamespace(
        index=index, id=id, type="function" if id else None, function=SimpleNamespace(name=name, arguments=arguments)
    )


USAGE = {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}

CHUNKS = [
    chat_chunk(content="Hel", role="assistant"),
    chat_chunk(content="lo"),
    chat_chunk(finish_reason="stop"),
    # Usage comes on its own chunk, without choices, at the end.
    chat_chunk(choices=False, usage=USAGE),
]


class FakeStream:
    """Mimics together 2.x/3.x `Stream`: an iterator with `close()`, context manager
    methods and `.response`."""

    def __init__(self, chunks, error=None):
        self.response = SimpleNamespace(status_code=200)
        self.closed = False
        self._chunks = iter(chunks)
        self._error = error

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self._chunks)
        except StopIteration:
            if self._error is not None:
                raise self._error
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self):
        self.closed = True


async def agenerator(chunks, error=None):
    """Mimics together 1.x's async stream: a plain async generator."""
    for chunk in chunks:
        yield chunk
    if error is not None:
        raise error


@pytest.fixture
def exporter_and_telemetry(span_exporter, tracer_provider, meter_provider, monkeypatch):
    monkeypatch.setattr(Config, "use_legacy_attributes", True)
    meter = meter_provider.get_meter(__name__)
    telemetry = _Telemetry(
        tracer_provider.get_tracer(__name__),
        None,
        GenAIMetrics.create_gen_ai_client_token_usage(meter),
        GenAIMetrics.create_gen_ai_client_operation_duration(meter),
        meter.create_counter(Meters.LLM_GENERATION_CHOICES),
    )
    return span_exporter, telemetry


def call(telemetry, stream, method=CHAT_METHOD, kwargs=CHAT_KWARGS):
    return _wrap(telemetry, method)(lambda *a, **k: stream, None, (), dict(kwargs))


def acall(telemetry, stream, method=CHAT_METHOD, kwargs=CHAT_KWARGS):
    async def create(*args, **kwargs):
        return stream

    return _awrap(telemetry, method)(create, None, (), dict(kwargs))


def single_span(exporter):
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    return spans[0]


# Runs a test against both the sync and the async proxy (2.x/3.x streams).
sync_and_async = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


def fake_stream(chunks, is_async):
    return FakeAsyncStream(chunks) if is_async else FakeStream(chunks)


def create(telemetry, stream, is_async, **call_kwargs):
    """What the instrumented `create` returns for `stream`."""
    if is_async:
        return asyncio.run(acall(telemetry, stream, **call_kwargs))
    return call(telemetry, stream, **call_kwargs)


def read_all(stream, is_async):
    if not is_async:
        return list(stream)

    async def read():
        return [chunk async for chunk in stream]

    return asyncio.run(read())


def test_span_ends_when_the_stream_is_read_to_the_end(exporter_and_telemetry, reader):
    exporter, telemetry = exporter_and_telemetry
    stream = call(telemetry, FakeStream(CHUNKS))

    # The span stays open while the app reads.
    assert not exporter.get_finished_spans()
    assert list(stream) == CHUNKS

    span = single_span(exporter)
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == "resp-1"
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "m-served"
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 3
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    assert span.attributes[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS] == 8
    assert span.attributes[SpanAttributes.GEN_AI_IS_STREAMING] is True
    assert span.status.status_code == StatusCode.UNSET
    assert output_messages(span) == [
        {"role": "assistant", "parts": [{"type": "text", "content": "Hello"}], "finish_reason": "stop"}
    ]
    tokens = {
        point.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE]: point.sum
        for point in _data_points(reader, GenAIMetrics.GEN_AI_CLIENT_TOKEN_USAGE)
    }
    assert tokens == {"input": 3, "output": 5}
    [duration] = _data_points(reader, GenAIMetrics.GEN_AI_CLIENT_OPERATION_DURATION)
    assert duration.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "m-served"


def test_async_span_ends_when_the_stream_is_read_to_the_end(exporter_and_telemetry):
    exporter, telemetry = exporter_and_telemetry

    async def read():
        stream = await acall(telemetry, agenerator(CHUNKS))
        assert not exporter.get_finished_spans()
        return [chunk async for chunk in stream]

    assert asyncio.run(read()) == CHUNKS
    span = single_span(exporter)
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 3


class StreamError(Exception):
    pass


def test_error_mid_stream_is_recorded_and_reraised(exporter_and_telemetry, reader):
    exporter, telemetry = exporter_and_telemetry
    error = StreamError("connection dropped")
    stream = call(telemetry, FakeStream(CHUNKS[:1], error=error))

    read = []
    with pytest.raises(StreamError) as raised:
        for chunk in stream:
            read.append(chunk)
    assert raised.value is error
    assert read == CHUNKS[:1]

    span = single_span(exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ERROR_TYPE].endswith("StreamError")
    assert [event.name for event in span.events] == ["exception"]
    # What the chunks read before the error carried is kept.
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == "resp-1"
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "m-served"
    [duration] = _data_points(reader, GenAIMetrics.GEN_AI_CLIENT_OPERATION_DURATION)
    assert duration.attributes[ERROR_TYPE] == span.attributes[ERROR_TYPE]
    assert duration.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "m-served"
    assert not _data_points(reader, GenAIMetrics.GEN_AI_CLIENT_TOKEN_USAGE)


def test_async_error_mid_stream_is_recorded_and_reraised(exporter_and_telemetry):
    exporter, telemetry = exporter_and_telemetry
    error = StreamError("connection dropped")

    async def read():
        stream = await acall(telemetry, agenerator(CHUNKS[:1], error=error))
        return [chunk async for chunk in stream]

    with pytest.raises(StreamError) as raised:
        asyncio.run(read())
    assert raised.value is error
    span = single_span(exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ERROR_TYPE].endswith("StreamError")
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == "resp-1"
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "m-served"


def test_async_cancellation_mid_stream_ends_the_span(exporter_and_telemetry):
    exporter, telemetry = exporter_and_telemetry

    async def read():
        stream = await acall(telemetry, agenerator(CHUNKS[:1], error=asyncio.CancelledError()))
        return [chunk async for chunk in stream]

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(read())
    span = single_span(exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "asyncio.exceptions.CancelledError"


def assert_ended_with_what_was_read(exporter, reader):
    span = single_span(exporter)
    assert span.status.status_code == StatusCode.UNSET
    assert output_messages(span) == [
        {"role": "assistant", "parts": [{"type": "text", "content": "Hel"}], "finish_reason": ""}
    ]
    assert GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes
    # A choice the app stopped reading before it finished is not counted.
    assert not _data_points(reader, Meters.LLM_GENERATION_CHOICES)


def test_closing_early_ends_the_span_with_what_was_read(exporter_and_telemetry, reader):
    exporter, telemetry = exporter_and_telemetry
    fake = FakeStream(CHUNKS)
    stream = call(telemetry, fake)

    assert next(stream) is CHUNKS[0]
    stream.close()

    assert fake.closed
    assert_ended_with_what_was_read(exporter, reader)

    # Closing again, or reading on, never ends the span a second time.
    stream.close()
    list(stream)
    assert len(exporter.get_finished_spans()) == 1


def test_async_aclose_of_a_1x_async_generator_ends_the_span(exporter_and_telemetry):
    exporter, telemetry = exporter_and_telemetry

    async def read_one():
        stream = await acall(telemetry, agenerator(CHUNKS))
        await stream.__anext__()
        await stream.aclose()

    asyncio.run(read_one())
    single_span(exporter)


class FakeAsyncStream:
    """Mimics together 2.x/3.x `AsyncStream`: an async iterator with an async
    `close()`, no `aclose()`, and async context manager methods."""

    def __init__(self, chunks):
        self.closed = False
        self._chunks = iter(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration from None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        await self.close()

    async def close(self):
        self.closed = True


def generator(chunks):
    """Mimics together 1.x's sync stream: a plain generator."""
    yield from chunks


@pytest.mark.parametrize(
    "make_stream, is_async",
    [
        (lambda: FakeStream(CHUNKS), False),
        (lambda: generator(CHUNKS), False),
        (lambda: FakeAsyncStream(CHUNKS), True),
        (lambda: agenerator(CHUNKS), True),
    ],
    ids=["2x-stream", "1x-generator", "2x-async-stream", "1x-async-generator"],
)
def test_proxy_has_the_close_and_context_manager_methods_the_sdk_stream_has(
    exporter_and_telemetry, make_stream, is_async
):
    # Code that checks `hasattr(stream, "aclose")`, or whether the stream is a
    # context manager, must see the same answer with and without instrumentation.
    _, telemetry = exporter_and_telemetry
    raw = make_stream()
    stream = asyncio.run(acall(telemetry, make_stream())) if is_async else call(telemetry, make_stream())

    assert stream is not raw
    for name in ("close", "aclose"):
        assert hasattr(stream, name) == hasattr(raw, name), name
    # `with` / `async with` and the context manager ABCs look these up on the type;
    # None means "not defined", as in `__hash__ = None`.
    for name in ("__enter__", "__exit__", "__aenter__", "__aexit__"):
        assert (getattr(type(stream), name, None) is None) == (getattr(type(raw), name, None) is None), name
    assert isinstance(stream, AbstractContextManager) == isinstance(raw, AbstractContextManager)
    assert isinstance(stream, AbstractAsyncContextManager) == isinstance(raw, AbstractAsyncContextManager)


def test_with_on_a_1x_generator_raises_as_without_instrumentation(exporter_and_telemetry):
    _, telemetry = exporter_and_telemetry

    with pytest.raises(TypeError):
        with call(telemetry, generator(CHUNKS)):
            pass

    async def async_with():
        async with await acall(telemetry, agenerator(CHUNKS)):
            pass

    with pytest.raises(TypeError):
        asyncio.run(async_with())


def test_async_context_manager_returns_the_proxy_and_ends_the_span(exporter_and_telemetry):
    exporter, telemetry = exporter_and_telemetry
    fake = FakeAsyncStream(CHUNKS)

    async def read_one():
        async with await acall(telemetry, fake) as stream:
            await stream.__anext__()
            assert not exporter.get_finished_spans()

    asyncio.run(read_one())
    assert fake.closed
    single_span(exporter)


def test_async_closing_early_ends_the_span_with_what_was_read(exporter_and_telemetry, reader):
    exporter, telemetry = exporter_and_telemetry
    fake = FakeAsyncStream(CHUNKS)

    async def read_one():
        stream = await acall(telemetry, fake)
        assert await stream.__anext__() is CHUNKS[0]
        await stream.close()

        # Closing again, or reading on, never ends the span a second time.
        await stream.close()
        assert [chunk async for chunk in stream] == CHUNKS[1:]

    asyncio.run(read_one())
    assert fake.closed
    assert_ended_with_what_was_read(exporter, reader)


def test_context_manager_returns_the_proxy_and_ends_the_span(exporter_and_telemetry):
    exporter, telemetry = exporter_and_telemetry
    fake = FakeStream(CHUNKS)

    with call(telemetry, fake) as stream:
        # The SDK stream's interface is kept: type and attributes.
        assert isinstance(stream, FakeStream)
        assert stream.response.status_code == 200
        next(stream)
        assert not exporter.get_finished_spans()

    assert fake.closed
    single_span(exporter)


def test_unread_stream_ends_the_span_when_garbage_collected(exporter_and_telemetry):
    exporter, telemetry = exporter_and_telemetry
    stream = call(telemetry, FakeStream(CHUNKS))
    next(stream)

    del stream
    gc.collect()

    single_span(exporter)


def test_async_unread_stream_ends_the_span_when_garbage_collected(exporter_and_telemetry):
    exporter, telemetry = exporter_and_telemetry

    async def read_one():
        stream = await acall(telemetry, FakeAsyncStream(CHUNKS))
        await stream.__anext__()

    asyncio.run(read_one())
    gc.collect()

    single_span(exporter)


@sync_and_async
def test_multiple_choices_and_tool_calls_are_merged(exporter_and_telemetry, reader, is_async):
    exporter, telemetry = exporter_and_telemetry
    chunks = [
        chat_chunk(index=0, content="A", role="assistant"),
        chat_chunk(index=1, tool_calls=[tool_call_delta(0, id="call_a", name="get_weather", arguments='{"ci')]),
        chat_chunk(index=1, tool_calls=[tool_call_delta(1, id="call_b", name="get_time", arguments="{}")]),
        chat_chunk(index=0, content="B", reasoning_content="think"),
        chat_chunk(index=1, tool_calls=[tool_call_delta(0, arguments='ty": "Paris"}')]),
        chat_chunk(index=1, finish_reason="tool_calls"),
        chat_chunk(index=0, finish_reason="eos"),
        chat_chunk(choices=False, usage=USAGE),
    ]
    read_all(create(telemetry, fake_stream(chunks, is_async), is_async, kwargs={**CHAT_KWARGS, "n": 2}), is_async)

    span = single_span(exporter)
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop", "tool_call")
    assert output_messages(span) == [
        {
            "role": "assistant",
            "parts": [{"type": "reasoning", "content": "think"}, {"type": "text", "content": "AB"}],
            "finish_reason": "stop",
        },
        {
            "role": "assistant",
            "parts": [
                {"type": "tool_call", "id": "call_a", "name": "get_weather", "arguments": {"city": "Paris"}},
                {"type": "tool_call", "id": "call_b", "name": "get_time", "arguments": {}},
            ],
            "finish_reason": "tool_call",
        },
    ]
    choices = {
        point.attributes[SpanAttributes.GEN_AI_RESPONSE_FINISH_REASON]: point.value
        for point in _data_points(reader, Meters.LLM_GENERATION_CHOICES)
    }
    assert choices == {"stop": 1, "tool_call": 1}


@sync_and_async
def test_tool_call_deltas_without_an_index_are_merged(exporter_and_telemetry, is_async):
    # Without an index, a delta with an id starts a tool call and one without
    # continues the last.
    exporter, telemetry = exporter_and_telemetry
    chunks = [
        chat_chunk(role="assistant", tool_calls=[tool_call_delta(None, id="call_a", name="get_weather")]),
        chat_chunk(tool_calls=[tool_call_delta(None, arguments='{"city"')]),
        chat_chunk(tool_calls=[tool_call_delta(None, arguments=': "Paris"}')]),
        chat_chunk(tool_calls=[tool_call_delta(None, id="call_b", name="get_time", arguments="{}")]),
        chat_chunk(finish_reason="tool_calls"),
    ]
    read_all(create(telemetry, fake_stream(chunks, is_async), is_async), is_async)

    assert output_messages(single_span(exporter)) == [
        {
            "role": "assistant",
            "parts": [
                {"type": "tool_call", "id": "call_a", "name": "get_weather", "arguments": {"city": "Paris"}},
                {"type": "tool_call", "id": "call_b", "name": "get_time", "arguments": {}},
            ],
            "finish_reason": "tool_call",
        }
    ]


@sync_and_async
def test_stream_read_to_the_end_counts_choices_without_a_finish_reason(exporter_and_telemetry, reader, is_async):
    # A stream read to the end is counted as a non-streamed response is, even when
    # no chunk carried a finish reason.
    _, telemetry = exporter_and_telemetry
    chunks = [chat_chunk(content="Hi", role="assistant"), chat_chunk(choices=False, usage=USAGE)]
    read_all(create(telemetry, fake_stream(chunks, is_async), is_async), is_async)

    [choices] = _data_points(reader, Meters.LLM_GENERATION_CHOICES)
    assert choices.value == 1
    assert SpanAttributes.GEN_AI_RESPONSE_FINISH_REASON not in choices.attributes


def test_text_completion_finish_reason_on_the_chunk(exporter_and_telemetry):
    # together 2.x/3.x's CompletionChunk can carry the finish reason on the chunk
    # rather than on the choice, and the text in `text`.
    exporter, telemetry = exporter_and_telemetry
    chunks = [
        SimpleNamespace(id="c", model="m", choices=[SimpleNamespace(index=0, text="Hi", delta=None)]),
        SimpleNamespace(
            id="c", model="m", finish_reason="length", choices=[SimpleNamespace(index=0, text=" there", delta=None)]
        ),
    ]
    kwargs = {"model": "m", "prompt": "p", "stream": True}
    list(call(telemetry, FakeStream(chunks), method=COMPLETION_METHOD, kwargs=kwargs))

    span = single_span(exporter)
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("length",)
    assert output_messages(span) == [
        {"role": "assistant", "parts": [{"type": "text", "content": "Hi there"}], "finish_reason": "length"}
    ]


def chat_chunk_with_text(text, **kwargs):
    chunk = chat_chunk(**kwargs)
    chunk.choices[0].text = text
    return chunk


# Chat chunks are read from `delta` only: a choice-level `text` (SDK models keep
# fields they don't define) must not end up in the output content.
CHAT_CHUNKS_WITH_TEXT = [
    chat_chunk_with_text("think", role="assistant", reasoning_content="think"),
    chat_chunk_with_text("other", content="Hi"),
    chat_chunk(finish_reason="stop"),
]
CHAT_OUTPUT_WITH_TEXT = [
    {
        "role": "assistant",
        "parts": [{"type": "reasoning", "content": "think"}, {"type": "text", "content": "Hi"}],
        "finish_reason": "stop",
    }
]


@sync_and_async
def test_chat_content_comes_from_the_delta_only(exporter_and_telemetry, is_async):
    exporter, telemetry = exporter_and_telemetry
    read_all(create(telemetry, fake_stream(CHAT_CHUNKS_WITH_TEXT, is_async), is_async), is_async)

    assert output_messages(single_span(exporter)) == CHAT_OUTPUT_WITH_TEXT


def test_content_tracing_off_records_no_output(exporter_and_telemetry, monkeypatch):
    exporter, telemetry = exporter_and_telemetry
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, "false")

    list(call(telemetry, FakeStream(CHUNKS)))

    span = single_span(exporter)
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)


def test_span_is_not_current_while_the_app_reads(exporter_and_telemetry, tracer_provider):
    # The together span is current only inside `create`; it must not leak into
    # the app's context while the app reads the stream.
    exporter, telemetry = exporter_and_telemetry
    parent_tracer = tracer_provider.get_tracer("app")
    with parent_tracer.start_as_current_span("parent") as parent:
        stream = call(telemetry, FakeStream(CHUNKS))
        for _ in stream:
            assert trace.get_current_span() is parent

    together_span = next(span for span in exporter.get_finished_spans() if span.name != "parent")
    assert together_span.parent.span_id == parent.get_span_context().span_id


def test_async_span_is_not_current_while_the_app_reads(exporter_and_telemetry, tracer_provider):
    exporter, telemetry = exporter_and_telemetry
    parent_tracer = tracer_provider.get_tracer("app")

    async def read():
        with parent_tracer.start_as_current_span("parent") as parent:
            async for _ in await acall(telemetry, FakeAsyncStream(CHUNKS)):
                assert trace.get_current_span() is parent
        return parent

    parent = asyncio.run(read())

    together_span = next(span for span in exporter.get_finished_spans() if span.name != "parent")
    assert together_span.parent.span_id == parent.get_span_context().span_id


class BrokenChunk:
    """A chunk whose fields can't be read: collecting it fails, the app still gets it."""

    @property
    def choices(self):
        raise RuntimeError("unreadable")

    id = model = usage = None


@sync_and_async
def test_unreadable_chunk_does_not_break_the_stream(exporter_and_telemetry, is_async):
    exporter, telemetry = exporter_and_telemetry
    chunks = [CHUNKS[0], BrokenChunk(), *CHUNKS[1:]]

    assert read_all(create(telemetry, fake_stream(chunks, is_async), is_async), is_async) == chunks
    single_span(exporter)


@sync_and_async
def test_span_ends_when_the_collected_response_cannot_be_built(exporter_and_telemetry, reader, is_async):
    # Content that is not a string makes joining the fragments fail.
    exporter, telemetry = exporter_and_telemetry
    chunks = [chat_chunk(content=1), *CHUNKS[1:]]

    assert read_all(create(telemetry, fake_stream(chunks, is_async), is_async), is_async) == chunks
    span = single_span(exporter)
    assert span.status.status_code == StatusCode.UNSET
    # The call completed, so its duration is still recorded.
    assert len(_data_points(reader, GenAIMetrics.GEN_AI_CLIENT_OPERATION_DURATION)) == 1


def test_span_ends_with_the_error_when_the_collected_response_cannot_be_built(exporter_and_telemetry):
    exporter, telemetry = exporter_and_telemetry
    stream = call(telemetry, FakeStream([chat_chunk(content=1)], error=StreamError("connection dropped")))

    with pytest.raises(StreamError):
        list(stream)
    span = single_span(exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ERROR_TYPE].endswith("StreamError")


@sync_and_async
def test_failing_span_processor_does_not_break_reading(span_exporter, is_async):
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(RaisingOnEndProcessor())
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    telemetry = _Telemetry(tracer_provider.get_tracer(__name__), None, None, None, None)

    assert read_all(create(telemetry, fake_stream(CHUNKS, is_async), is_async), is_async) == CHUNKS


@sync_and_async
@pytest.mark.parametrize("mode", ["raw", "stream"])
def test_raw_response_streams_are_not_wrapped(exporter_and_telemetry, reader, is_async, mode):
    # `with_raw_response` / `with_streaming_response` `.create(stream=True)` returns
    # an APIResponse whose body the app reads after `create` returns. It is passed
    # through, and the span covers the request only: no metrics are recorded from
    # a response that hasn't been read yet.
    exporter, telemetry = exporter_and_telemetry
    fake = fake_stream(CHUNKS, is_async)
    kwargs = {**CHAT_KWARGS, "extra_headers": {"X-Stainless-Raw-Response": mode}}

    assert create(telemetry, fake, is_async, kwargs=kwargs) is fake
    single_span(exporter)
    assert not _data_points(reader, GenAIMetrics.GEN_AI_CLIENT_OPERATION_DURATION)
    assert not _data_points(reader, Meters.LLM_GENERATION_CHOICES)


@sync_and_async
def test_suppressed_streams_are_not_wrapped(exporter_and_telemetry, is_async):
    from opentelemetry import context as context_api
    from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY

    exporter, telemetry = exporter_and_telemetry
    fake = fake_stream(CHUNKS, is_async)
    token = context_api.attach(context_api.set_value(_SUPPRESS_INSTRUMENTATION_KEY, True))
    try:
        assert create(telemetry, fake, is_async) is fake
    finally:
        context_api.detach(token)
    assert not exporter.get_finished_spans()

