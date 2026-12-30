"""
Calls made through a real OpenAI SDK client, with the HTTP layer replaced by a mock transport.

These cover what the application sees (the request that is sent, the object that is
returned) and the telemetry of a whole call, which the mock-based unit tests cannot.
"""

import asyncio
import gc
import json

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI
from opentelemetry import trace
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import Meters, SpanAttributes
from opentelemetry.trace import StatusCode

from opentelemetry.instrumentation.deepseek.span_utils import GEN_AI_DEEPSEEK_REASONING_CONTENT

MODEL = "deepseek-reasoner"
MESSAGES = [{"role": "user", "content": "hello"}]
TOOLS = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]
USAGE = {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}


def _chunk(choices, usage=None):
    return {
        "id": "chat-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": MODEL,
        "choices": choices,
        "usage": usage,
    }


def _delta(finish_reason=None, **delta):
    return {"index": 0, "delta": delta, "finish_reason": finish_reason}


COMPLETION = {
    "id": "chat-1",
    "object": "chat.completion",
    "created": 1,
    "model": MODEL,
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi there"}, "finish_reason": "stop"}],
    "usage": USAGE,
}
# With stream_options={"include_usage": True} the usage arrives on an extra chunk without choices.
STREAM = [
    _chunk([_delta(role="assistant", reasoning_content="Thinking")]),
    _chunk([_delta(content="Hi ")]),
    _chunk([_delta(content="there")]),
    _chunk([_delta(finish_reason="stop")]),
    _chunk([], usage=USAGE),
]
STREAM_ERROR = {"error": {"message": "overloaded"}}


def _sse(events):
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"


class _Api:
    """Stands in for the DeepSeek API and keeps the request bodies it received."""

    def __init__(self):
        self.requests = []
        self.stream = STREAM

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=_sse(self.stream))
        return httpx.Response(200, json=COMPLETION)


@pytest.fixture
def api():
    return _Api()


@pytest.fixture
def client(api):
    return OpenAI(
        api_key="test",
        base_url="https://api.deepseek.com",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(api)),
    )


@pytest.fixture
def async_client(api):
    return AsyncOpenAI(
        api_key="test",
        base_url="https://api.deepseek.com",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(api)),
    )


def _single_span(span_exporter):
    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [f"chat {MODEL}"]
    return spans[0]


def _points(reader, name):
    data = reader.get_metrics_data()
    return [
        point
        for resource in (data.resource_metrics if data else [])
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == name
        for point in metric.data.data_points
    ]


def _assert_full_stream_span(span):
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 3
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 5
    assert span.attributes[GEN_AI_DEEPSEEK_REASONING_CONTENT] == "Thinking"
    output = json.loads(span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert output[0]["parts"] == [{"type": "text", "content": "Hi there"}]
    assert span.status.status_code == StatusCode.UNSET


# ---------------------------------------------------------------------------
# One-shot iterables passed as arguments
# ---------------------------------------------------------------------------


class TestOneShotIterables:
    def test_generators_reach_the_api(self, instrument_legacy, span_exporter, api, client):
        client.chat.completions.create(model=MODEL, messages=(m for m in MESSAGES), tools=(t for t in TOOLS))

        assert api.requests[0]["messages"] == MESSAGES
        assert api.requests[0]["tools"] == TOOLS
        attributes = _single_span(span_exporter).attributes
        assert "hello" in attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]
        assert "ping" in attributes[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS]

    @pytest.mark.asyncio
    async def test_generators_reach_the_api_async(self, instrument_legacy, span_exporter, api, async_client):
        await async_client.chat.completions.create(
            model=MODEL, messages=(m for m in MESSAGES), tools=(t for t in TOOLS)
        )

        assert api.requests[0]["messages"] == MESSAGES
        assert api.requests[0]["tools"] == TOOLS
        assert "hello" in _single_span(span_exporter).attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES]

    def test_generator_error_reaches_the_caller(self, instrument_legacy, span_exporter, api, client):
        def broken():
            yield MESSAGES[0]
            raise LookupError("from the application")

        with pytest.raises(LookupError, match="from the application"):
            client.chat.completions.create(model=MODEL, messages=broken())

        assert api.requests == []
        assert span_exporter.get_finished_spans() == ()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


class TestMetrics:
    @staticmethod
    def _assert_recorded(reader):
        metrics = reader.get_metrics_data().resource_metrics[0].scope_metrics[0].metrics
        points = {metric.name: list(metric.data.data_points) for metric in metrics}

        (duration,) = points[Meters.LLM_OPERATION_DURATION]
        assert duration.count == 1
        assert duration.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == MODEL

        tokens = {p.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE]: p for p in points[Meters.LLM_TOKEN_USAGE]}
        assert {token_type: p.sum for token_type, p in tokens.items()} == {"input": 3, "output": 5}
        for point in tokens.values():
            assert point.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == MODEL
            assert point.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"

        (choices,) = points[Meters.LLM_GENERATION_CHOICES]
        assert choices.value == 1
        assert choices.attributes[SpanAttributes.GEN_AI_RESPONSE_FINISH_REASON] == "stop"

    def test_completion(self, instrument_legacy, reader, client):
        client.chat.completions.create(model=MODEL, messages=MESSAGES)
        self._assert_recorded(reader)

    @pytest.mark.asyncio
    async def test_completion_async(self, instrument_legacy, reader, async_client):
        await async_client.chat.completions.create(model=MODEL, messages=MESSAGES)
        self._assert_recorded(reader)

    def test_stream(self, instrument_legacy, reader, span_exporter, client):
        chunks = list(client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=True))
        assert len(chunks) == len(STREAM)
        _assert_full_stream_span(_single_span(span_exporter))
        self._assert_recorded(reader)

    @pytest.mark.asyncio
    async def test_stream_async(self, instrument_legacy, reader, span_exporter, async_client):
        stream = await async_client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=True)
        assert len([chunk async for chunk in stream]) == len(STREAM)
        _assert_full_stream_span(_single_span(span_exporter))
        self._assert_recorded(reader)

    def test_stream_error(self, instrument_legacy, reader, span_exporter, api, client):
        api.stream = [STREAM[0], STREAM_ERROR]
        with pytest.raises(Exception, match="overloaded"):
            list(client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=True))

        assert _single_span(span_exporter).status.status_code == StatusCode.ERROR
        (duration,) = _points(reader, Meters.LLM_OPERATION_DURATION)
        assert duration.attributes[ERROR_TYPE] == "APIError"

    @pytest.mark.asyncio
    async def test_stream_error_async(self, instrument_legacy, reader, span_exporter, api, async_client):
        api.stream = [STREAM[0], STREAM_ERROR]
        stream = await async_client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=True)
        with pytest.raises(Exception, match="overloaded"):
            [chunk async for chunk in stream]

        assert _single_span(span_exporter).status.status_code == StatusCode.ERROR
        (duration,) = _points(reader, Meters.LLM_OPERATION_DURATION)
        assert duration.attributes[ERROR_TYPE] == "APIError"


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


class TestCancellation:
    @staticmethod
    async def _cancel(coroutine, started):
        task = asyncio.ensure_future(coroutine)
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    @staticmethod
    def _assert_error_span(span_exporter):
        span = _single_span(span_exporter)
        assert span.status.status_code == StatusCode.ERROR
        assert span.attributes[ERROR_TYPE] == "CancelledError"

    def test_keyboard_interrupt(self, instrument_legacy, span_exporter):
        def interrupted(request):
            raise KeyboardInterrupt

        client = OpenAI(
            api_key="test",
            base_url="https://api.deepseek.com",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(interrupted)),
        )
        with pytest.raises(KeyboardInterrupt):
            client.chat.completions.create(model=MODEL, messages=MESSAGES)

        assert _single_span(span_exporter).attributes[ERROR_TYPE] == "KeyboardInterrupt"

    @pytest.mark.asyncio
    async def test_cancelled_while_waiting_for_the_response(self, instrument_legacy, span_exporter):
        started = asyncio.Event()

        async def never_answers(request):
            started.set()
            await asyncio.Event().wait()

        client = AsyncOpenAI(
            api_key="test",
            base_url="https://api.deepseek.com",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(never_answers)),
        )
        await self._cancel(client.chat.completions.create(model=MODEL, messages=MESSAGES), started)
        self._assert_error_span(span_exporter)

    @pytest.mark.asyncio
    async def test_cancelled_while_reading_the_stream(self, instrument_legacy, span_exporter):
        started = asyncio.Event()

        class Stalls(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield f"data: {json.dumps(STREAM[0])}\n\n".encode()
                started.set()
                await asyncio.Event().wait()

        client = AsyncOpenAI(
            api_key="test",
            base_url="https://api.deepseek.com",
            max_retries=0,
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stalls())
                )
            ),
        )

        async def consume():
            async for _ in await client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=True):
                pass

        await self._cancel(consume(), started)
        self._assert_error_span(span_exporter)


# ---------------------------------------------------------------------------
# The returned stream keeps the SDK's interface
# ---------------------------------------------------------------------------


class TestStreamInterface:
    def test_context_manager_and_attributes(self, instrument_legacy, span_exporter, client):
        with client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=True) as stream:
            assert stream.response.status_code == 200
            assert next(stream).choices[0].delta.reasoning_content == "Thinking"
            assert len(list(stream)) == len(STREAM) - 1

        assert stream.response.is_closed
        _assert_full_stream_span(_single_span(span_exporter))

    @pytest.mark.asyncio
    async def test_context_manager_and_attributes_async(self, instrument_legacy, span_exporter, async_client):
        async with await async_client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=True) as stream:
            assert stream.response.status_code == 200
            assert (await stream.__anext__()).choices[0].delta.reasoning_content == "Thinking"
            assert len([chunk async for chunk in stream]) == len(STREAM) - 1

        assert stream.response.is_closed
        _assert_full_stream_span(_single_span(span_exporter))

    def test_sdk_stream_helper(self, instrument_legacy, span_exporter, client):
        """`chat.completions.stream()` wraps the returned stream and passes Omit for unset arguments."""
        with client.chat.completions.stream(model=MODEL, messages=MESSAGES) as stream:
            assert stream.get_final_completion().choices[0].message.content == "Hi there"

        span = _single_span(span_exporter)
        _assert_full_stream_span(span)
        assert GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE not in span.attributes

    @pytest.mark.parametrize("chunks_read", [0, 1])
    def test_close_ends_the_span(self, instrument_legacy, span_exporter, client, chunks_read):
        stream = client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=True)
        for _ in range(chunks_read):
            next(stream)
        assert span_exporter.get_finished_spans() == ()

        stream.close()

        assert stream.response.is_closed
        assert _single_span(span_exporter).status.status_code == StatusCode.UNSET

    @pytest.mark.asyncio
    @pytest.mark.parametrize("chunks_read", [0, 1])
    async def test_close_ends_the_span_async(self, instrument_legacy, span_exporter, async_client, chunks_read):
        stream = await async_client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=True)
        for _ in range(chunks_read):
            await stream.__anext__()
        assert span_exporter.get_finished_spans() == ()

        await stream.close()

        assert stream.response.is_closed
        assert _single_span(span_exporter).status.status_code == StatusCode.UNSET

    def test_abandoned_stream_ends_the_span(self, instrument_legacy, span_exporter, client):
        stream = client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=True)
        del stream
        gc.collect()
        _single_span(span_exporter)


# ---------------------------------------------------------------------------
# with_raw_response / with_streaming_response
# ---------------------------------------------------------------------------


class TestRawResponseStreams:
    def test_raw_response(self, instrument_legacy, span_exporter, client):
        raw = client.chat.completions.with_raw_response.create(model=MODEL, messages=MESSAGES, stream=True)
        assert raw.status_code == 200
        assert span_exporter.get_finished_spans() == ()

        stream = raw.parse()
        assert raw.parse() is stream
        assert len(list(stream)) == len(STREAM)

        _assert_full_stream_span(_single_span(span_exporter))

    @pytest.mark.asyncio
    async def test_raw_response_async(self, instrument_legacy, span_exporter, async_client):
        raw = await async_client.chat.completions.with_raw_response.create(
            model=MODEL, messages=MESSAGES, stream=True
        )
        assert len([chunk async for chunk in raw.parse()]) == len(STREAM)
        _assert_full_stream_span(_single_span(span_exporter))

    def test_streaming_response(self, instrument_legacy, span_exporter, client):
        with client.chat.completions.with_streaming_response.create(
            model=MODEL, messages=MESSAGES, stream=True
        ) as response:
            assert len(list(response.parse())) == len(STREAM)
        _assert_full_stream_span(_single_span(span_exporter))

    @pytest.mark.asyncio
    async def test_streaming_response_async(self, instrument_legacy, span_exporter, async_client):
        async with async_client.chat.completions.with_streaming_response.create(
            model=MODEL, messages=MESSAGES, stream=True
        ) as response:
            assert len([chunk async for chunk in await response.parse()]) == len(STREAM)
        _assert_full_stream_span(_single_span(span_exporter))

    def test_response_that_is_never_parsed_ends_the_span(self, instrument_legacy, span_exporter, client):
        raw = client.chat.completions.with_raw_response.create(model=MODEL, messages=MESSAGES, stream=True)
        assert raw.http_response.status_code == 200
        del raw
        gc.collect()
        _single_span(span_exporter)


# ---------------------------------------------------------------------------
# Events belong to the DeepSeek span
# ---------------------------------------------------------------------------


class TestEventContext:
    @staticmethod
    def _assert_events_on_span(span_exporter, log_exporter):
        span = next(s for s in span_exporter.get_finished_spans() if s.name == f"chat {MODEL}")
        records = [log.log_record for log in log_exporter.get_finished_logs()]
        assert [record.event_name for record in records] == ["gen_ai.user.message", "gen_ai.choice"]
        for record in records:
            assert (record.trace_id, record.span_id) == (span.context.trace_id, span.context.span_id)

    @pytest.mark.parametrize("stream", [False, True])
    def test_events(self, instrument_with_content, tracer_provider, span_exporter, log_exporter, client, stream):
        with tracer_provider.get_tracer("app").start_as_current_span("parent") as parent:
            response = client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=stream)
            if stream:
                for _ in response:
                    # The DeepSeek span must not leak into the application's context between chunks.
                    assert trace.get_current_span() is parent
            assert trace.get_current_span() is parent
        self._assert_events_on_span(span_exporter, log_exporter)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    async def test_events_async(
        self, instrument_with_content, tracer_provider, span_exporter, log_exporter, async_client, stream
    ):
        with tracer_provider.get_tracer("app").start_as_current_span("parent") as parent:
            response = await async_client.chat.completions.create(model=MODEL, messages=MESSAGES, stream=stream)
            if stream:
                async for _ in response:
                    assert trace.get_current_span() is parent
            assert trace.get_current_span() is parent
        self._assert_events_on_span(span_exporter, log_exporter)
