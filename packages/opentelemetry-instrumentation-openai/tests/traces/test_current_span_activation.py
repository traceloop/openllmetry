"""Tests that OpenAI instrumentation activates spans in OTel context for child span parenting
and streaming event correlation, without leaking context or breaking application behavior.

Regression suite for https://github.com/traceloop/openllmetry/issues/1543.
"""

import asyncio
import json
import types
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest
from openai import AssistantEventHandler, AsyncOpenAI, OpenAI
from opentelemetry import context as context_api, trace
from opentelemetry.instrumentation.openai.shared.config import Config
from opentelemetry.instrumentation.openai.v1 import assistant_wrappers, responses_wrappers
from opentelemetry.instrumentation.openai.v1.assistant_wrappers import (
    _AssistantStreamManagerWrapper,
)
from opentelemetry.instrumentation.openai.v1.realtime_wrappers import (
    RealtimeConnectionManagerWrapper,
)
from opentelemetry.instrumentation.openai.version import __version__
from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.logs import get_logger
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, ALWAYS_ON, ParentBased
from opentelemetry.semconv_ai import SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
from opentelemetry.trace import StatusCode
from pydantic import BaseModel


class _Person(BaseModel):
    name: str
    age: int


class _LeakTrackingSpanProcessor(SpanProcessor):
    """Records every started and ended span_id so tests can assert zero leaked spans."""

    def __init__(self):
        self.started: list[tuple[str, int]] = []
        self.ended: list[tuple[str, int]] = []

    def on_start(self, span, parent_context=None):
        self.started.append((span.name, span.get_span_context().span_id))

    def on_end(self, span):
        self.ended.append((span.name, span.get_span_context().span_id))

    def reset(self):
        self.started.clear()
        self.ended.clear()

    def assert_no_leaks(self, name_filter: str | None = None):
        s = [x for x in self.started if name_filter is None or x[0] == name_filter]
        e = [x for x in self.ended if name_filter is None or x[0] == name_filter]
        assert sorted(s) == sorted(e), f"Leaked spans detected: started={s}, ended={e}"


@pytest.fixture
def leak_tracker(tracer_provider):
    tracker = _LeakTrackingSpanProcessor()
    tracer_provider.add_span_processor(tracker)
    yield tracker
    # Stop accumulating entries after test completes
    tracker.on_start = lambda *a, **kw: None
    tracker.on_end = lambda *a, **kw: None


# ---------------------------------------------------------------------------
# Fixtures & mock HTTP helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def clean_responses_state():
    responses_wrappers.responses.clear()
    responses_wrappers._completed_response_ids.clear()
    yield
    responses_wrappers.responses.clear()
    responses_wrappers._completed_response_ids.clear()


@pytest.fixture
def emit_events_mode(instrument_legacy, logger_provider, log_exporter, monkeypatch):
    """Enable OTel event emission without tearing down the session-scoped instrumentor."""
    monkeypatch.setattr(Config, "use_legacy_attributes", False)
    monkeypatch.setattr(
        Config,
        "event_logger",
        get_logger(__name__, __version__, logger_provider=logger_provider),
    )
    return log_exporter


@contextmanager
def _suppressed(key):
    token = context_api.attach(context_api.set_value(key, True))
    try:
        yield
    finally:
        context_api.detach(token)


def _make_traced_transport(tracer_provider, handler):
    """Wrap an httpx MockTransport handler so every HTTP request creates a child span
    (simulating opentelemetry-instrumentation-httpx)."""
    http_tracer = tracer_provider.get_tracer("test.httpx")

    def traced_handler(request: httpx.Request) -> httpx.Response:
        span_name = f"HTTP {request.method} {request.url.path}"
        with http_tracer.start_as_current_span(span_name):
            return handler(request)

    return httpx.MockTransport(traced_handler)


def _sync_client(tracer_provider, handler) -> OpenAI:
    return OpenAI(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.Client(transport=_make_traced_transport(tracer_provider, handler)),
    )


def _async_client(tracer_provider, handler) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=_make_traced_transport(tracer_provider, handler)),
    )


def _sse_response(events: list[tuple[str | None, dict | str]]) -> httpx.Response:
    chunks = []
    for event_name, payload in events:
        if event_name:
            chunks.append(f"event: {event_name}\n")
        data = payload if isinstance(payload, str) else json.dumps(payload)
        chunks.append(f"data: {data}\n\n")
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(chunks).encode(),
    )


def _chat_json():
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl_1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    )


def _chat_sse():
    return _sse_response(
        [
            (
                None,
                {
                    "id": "chatcmpl_1",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "gpt-4o-mini",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}],
                },
            ),
            (
                None,
                {
                    "id": "chatcmpl_1",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "gpt-4o-mini",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            ),
            (None, "[DONE]"),
        ]
    )


def _completion_json():
    return httpx.Response(
        200,
        json={
            "id": "cmpl_1",
            "object": "text_completion",
            "created": 0,
            "model": "gpt-3.5-turbo-instruct",
            "choices": [{"index": 0, "text": "hi", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        },
    )


def _completion_sse():
    return _sse_response(
        [
            (
                None,
                {
                    "id": "cmpl_1",
                    "object": "text_completion",
                    "created": 0,
                    "model": "gpt-3.5-turbo-instruct",
                    "choices": [{"index": 0, "text": "hi", "finish_reason": "stop"}],
                },
            ),
            (None, "[DONE]"),
        ]
    )


def _response_payload(response_id="resp_1", status="completed", text="hello"):
    output = (
        [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ]
        if status == "completed"
        else []
    )
    usage = (
        {
            "input_tokens": 5,
            "output_tokens": 2,
            "total_tokens": 7,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
        if status == "completed"
        else None
    )
    return {
        "id": response_id,
        "object": "response",
        "created_at": 0,
        "status": status,
        "model": "gpt-4.1-mini-2025-04-14",
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": usage,
    }


def _response_sse(response_id="resp_1", terminal_status="completed"):
    events = [
        (
            "response.created",
            {
                "type": "response.created",
                "sequence_number": 0,
                "response": _response_payload(response_id, "in_progress"),
            },
        ),
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "msg_1",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                },
            },
        ),
        (
            "response.content_part.added",
            {
                "type": "response.content_part.added",
                "sequence_number": 2,
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
        ),
        (
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "sequence_number": 3,
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": "hi",
            },
        ),
    ]
    if terminal_status is not None:
        events.append(
            (
                f"response.{terminal_status}",
                {
                    "type": f"response.{terminal_status}",
                    "sequence_number": 4,
                    "response": _response_payload(response_id, terminal_status, text="hi"),
                },
            )
        )
    return _sse_response(events)


def _assert_child_of(child, parent):
    assert child.context.trace_id == parent.context.trace_id
    assert child.parent is not None
    assert child.parent.span_id == parent.context.span_id


def _spans_by_name(span_exporter, name):
    return [s for s in span_exporter.get_finished_spans() if s.name == name]


def _http_spans(span_exporter):
    return [s for s in span_exporter.get_finished_spans() if s.name.startswith("HTTP ")]


def _exception_events(span):
    return [e for e in span.events if e.name == "exception"]


# ---------------------------------------------------------------------------
# 1. Chat & Completion wrappers (sync & async, non-streaming, streaming, error)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_chat_child_span_parenting_and_streaming_events(
    emit_events_mode, span_exporter, tracer_provider, leak_tracker, is_async
):
    tracer = tracer_provider.get_tracer("test.outer")
    with tracer.start_as_current_span("outer") as outer:
        # Non-streaming
        if is_async:
            client = _async_client(tracer_provider, lambda r: _chat_json())
            await client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
        else:
            client = _sync_client(tracer_provider, lambda r: _chat_json())
            client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
        assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id

        [chat_span] = _spans_by_name(span_exporter, "openai.chat")
        [http_span] = _http_spans(span_exporter)
        _assert_child_of(http_span, chat_span)

        # Streaming + choice event correlation
        span_exporter.clear()
        emit_events_mode.clear()
        if is_async:
            s_client = _async_client(tracer_provider, lambda r: _chat_sse())
            stream = await s_client.chat.completions.create(
                model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], stream=True
            )
            assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
            _ = [chunk async for chunk in stream]
        else:
            s_client = _sync_client(tracer_provider, lambda r: _chat_sse())
            stream = s_client.chat.completions.create(
                model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], stream=True
            )
            assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
            _ = list(stream)

        [stream_span] = _spans_by_name(span_exporter, "openai.chat")
        [stream_http] = _http_spans(span_exporter)
        _assert_child_of(stream_http, stream_span)
        choice_logs = [
            lr for lr in emit_events_mode.get_finished_logs() if lr.log_record.event_name == "gen_ai.choice"
        ]
        assert len(choice_logs) == 1
        assert choice_logs[0].log_record.trace_id == stream_span.context.trace_id
        assert choice_logs[0].log_record.span_id == stream_span.context.span_id

        # Error path — HTTP child parented, single exception event, context restored
        span_exporter.clear()

        def fail_handler(req):
            raise httpx.ConnectError("chat boom", request=req)

        with pytest.raises(openai.APIConnectionError):
            if is_async:
                await _async_client(tracer_provider, fail_handler).chat.completions.create(
                    model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}]
                )
            else:
                _sync_client(tracer_provider, fail_handler).chat.completions.create(
                    model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}]
                )
        assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
        [err_span] = _spans_by_name(span_exporter, "openai.chat")
        [err_http] = _http_spans(span_exporter)
        _assert_child_of(err_http, err_span)
        assert len(_exception_events(err_span)) == 1

    leak_tracker.assert_no_leaks("openai.chat")


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_completion_child_span_parenting_and_streaming_events(
    emit_events_mode, span_exporter, tracer_provider, leak_tracker, is_async
):
    tracer = tracer_provider.get_tracer("test.outer")
    with tracer.start_as_current_span("outer") as outer:
        if is_async:
            client = _async_client(tracer_provider, lambda r: _completion_json())
            await client.completions.create(model="gpt-3.5-turbo-instruct", prompt="hi")
        else:
            client = _sync_client(tracer_provider, lambda r: _completion_json())
            client.completions.create(model="gpt-3.5-turbo-instruct", prompt="hi")
        assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id

        [cmpl_span] = _spans_by_name(span_exporter, "openai.completion")
        [http_span] = _http_spans(span_exporter)
        _assert_child_of(http_span, cmpl_span)

        # Streaming + choice event correlation
        span_exporter.clear()
        emit_events_mode.clear()
        if is_async:
            s_client = _async_client(tracer_provider, lambda r: _completion_sse())
            stream = await s_client.completions.create(model="gpt-3.5-turbo-instruct", prompt="hi", stream=True)
            assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
            _ = [chunk async for chunk in stream]
        else:
            s_client = _sync_client(tracer_provider, lambda r: _completion_sse())
            stream = s_client.completions.create(model="gpt-3.5-turbo-instruct", prompt="hi", stream=True)
            assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
            _ = list(stream)

        [stream_span] = _spans_by_name(span_exporter, "openai.completion")
        [stream_http] = _http_spans(span_exporter)
        _assert_child_of(stream_http, stream_span)
        choice_logs = [
            lr for lr in emit_events_mode.get_finished_logs() if lr.log_record.event_name == "gen_ai.choice"
        ]
        assert len(choice_logs) == 1
        assert choice_logs[0].log_record.trace_id == stream_span.context.trace_id
        assert choice_logs[0].log_record.span_id == stream_span.context.span_id

        # Error path — HTTP child parented, single exception event, context restored
        span_exporter.clear()

        def fail_handler(req):
            raise httpx.ConnectError("cmpl boom", request=req)

        with pytest.raises(openai.APIConnectionError):
            if is_async:
                await _async_client(tracer_provider, fail_handler).completions.create(
                    model="gpt-3.5-turbo-instruct", prompt="hi"
                )
            else:
                _sync_client(tracer_provider, fail_handler).completions.create(
                    model="gpt-3.5-turbo-instruct", prompt="hi"
                )
        assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
        [err_span] = _spans_by_name(span_exporter, "openai.completion")
        [err_http] = _http_spans(span_exporter)
        _assert_child_of(err_http, err_span)
        assert len(_exception_events(err_span)) == 1

    leak_tracker.assert_no_leaks("openai.completion")


# ---------------------------------------------------------------------------
# 2. Responses API — single-call span activation (create, parse, stream, error)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_responses_create_parse_stream_and_error_parenting(
    instrument_legacy, span_exporter, tracer_provider, leak_tracker, is_async
):
    tracer = tracer_provider.get_tracer("test.outer")
    with tracer.start_as_current_span("outer") as outer:
        # 1. Non-streaming create()
        handler = lambda r: httpx.Response(200, json=_response_payload("resp_create"))  # noqa: E731
        if is_async:
            await _async_client(tracer_provider, handler).responses.create(model="gpt-4.1-mini", input="hi")
        else:
            _sync_client(tracer_provider, handler).responses.create(model="gpt-4.1-mini", input="hi")
        assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
        [resp_span] = _spans_by_name(span_exporter, "openai.response")
        [http_span] = _http_spans(span_exporter)
        _assert_child_of(http_span, resp_span)
        _assert_child_of(resp_span, outer)
        leak_tracker.assert_no_leaks("openai.response")

        # 2. Non-streaming parse()
        span_exporter.clear()
        leak_tracker.reset()
        parse_handler = lambda r: httpx.Response(  # noqa: E731
            200, json=_response_payload("resp_parse", text='{"name":"Alice","age":30}')
        )
        if is_async:
            parsed = await _async_client(tracer_provider, parse_handler).responses.parse(
                model="gpt-4.1-mini", input="Alice is 30", text_format=_Person
            )
        else:
            parsed = _sync_client(tracer_provider, parse_handler).responses.parse(
                model="gpt-4.1-mini", input="Alice is 30", text_format=_Person
            )
        assert parsed.output_parsed == _Person(name="Alice", age=30)
        assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
        [parse_span] = _spans_by_name(span_exporter, "openai.response")
        [parse_http] = _http_spans(span_exporter)
        _assert_child_of(parse_http, parse_span)
        _assert_child_of(parse_span, outer)
        leak_tracker.assert_no_leaks("openai.response")

        # 3. Streaming create(stream=True)
        span_exporter.clear()
        leak_tracker.reset()
        s_handler = lambda r: _response_sse("resp_stream")  # noqa: E731
        if is_async:
            stream = await _async_client(tracer_provider, s_handler).responses.create(
                model="gpt-4.1-mini", input="hi", stream=True
            )
            assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
            _ = [e async for e in stream]
        else:
            stream = _sync_client(tracer_provider, s_handler).responses.create(
                model="gpt-4.1-mini", input="hi", stream=True
            )
            assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
            _ = list(stream)
        [s_span] = _spans_by_name(span_exporter, "openai.response")
        [s_http] = _http_spans(span_exporter)
        _assert_child_of(s_http, s_span)
        _assert_child_of(s_span, outer)
        leak_tracker.assert_no_leaks("openai.response")

        # 4. responses.stream() helper (delegates to create(stream=True))
        span_exporter.clear()
        leak_tracker.reset()
        sh_handler = lambda r: _response_sse("resp_stream_mgr")  # noqa: E731
        if is_async:
            async with _async_client(tracer_provider, sh_handler).responses.stream(
                model="gpt-4.1-mini", input="hi"
            ) as sm:
                _ = [e async for e in sm]
        else:
            with _sync_client(tracer_provider, sh_handler).responses.stream(
                model="gpt-4.1-mini", input="hi"
            ) as sm:
                _ = list(sm)
        assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
        [sm_span] = _spans_by_name(span_exporter, "openai.response")
        [sm_http] = _http_spans(span_exporter)
        _assert_child_of(sm_http, sm_span)
        _assert_child_of(sm_span, outer)
        leak_tracker.assert_no_leaks("openai.response")

        # 5. Errors on create() (non-streaming and streaming) — single span, single exception event
        def fail_handler(req):
            raise httpx.ConnectError("boom", request=req)

        for stream_flag in (False, True):
            span_exporter.clear()
            leak_tracker.reset()
            with pytest.raises(openai.APIConnectionError):
                if is_async:
                    await _async_client(tracer_provider, fail_handler).responses.create(
                        model="gpt-4.1-mini", input="hi", stream=stream_flag
                    )
                else:
                    _sync_client(tracer_provider, fail_handler).responses.create(
                        model="gpt-4.1-mini", input="hi", stream=stream_flag
                    )
            assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
            [err_span] = _spans_by_name(span_exporter, "openai.response")
            [err_http] = _http_spans(span_exporter)
            _assert_child_of(err_http, err_span)
            assert err_span.status.status_code == StatusCode.ERROR
            assert len(_exception_events(err_span)) == 1
            leak_tracker.assert_no_leaks("openai.response")


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_responses_with_streaming_and_raw_response_variants(
    instrument_legacy, span_exporter, tracer_provider, leak_tracker, is_async
):
    sse_handler = lambda req: _response_sse("resp_raw_stream")  # noqa: E731
    unparseable = lambda req: httpx.Response(  # noqa: E731
        200, headers={"content-type": "application/json"}, content=b"{not json"
    )

    # 1. with_raw_response.create(stream=True) -> 0 spans started/leaked/orphaned
    if is_async:
        raw = await _async_client(tracer_provider, sse_handler).responses.with_raw_response.create(
            model="gpt-4.1-mini", input="hi", stream=True
        )
        _ = [e async for e in raw.parse()]
    else:
        raw = _sync_client(tracer_provider, sse_handler).responses.with_raw_response.create(
            model="gpt-4.1-mini", input="hi", stream=True
        )
        _ = list(raw.parse())

    leak_tracker.assert_no_leaks("openai.response")
    assert [s for s in leak_tracker.started if s[0] == "openai.response"] == []
    assert _spans_by_name(span_exporter, "openai.response") == []
    assert len(_http_spans(span_exporter)) == 1
    assert _http_spans(span_exporter)[0].parent is None

    # 2. with_streaming_response.create(stream=True) -> 0 spans started/leaked
    span_exporter.clear()
    leak_tracker.reset()
    if is_async:
        async with _async_client(tracer_provider, sse_handler).responses.with_streaming_response.create(
            model="gpt-4.1-mini", input="hi", stream=True
        ) as raw:
            stream = await raw.parse()
            _ = [e async for e in stream]
    else:
        with _sync_client(tracer_provider, sse_handler).responses.with_streaming_response.create(
            model="gpt-4.1-mini", input="hi", stream=True
        ) as raw:
            stream = raw.parse()
            _ = list(stream)

    leak_tracker.assert_no_leaks("openai.response")
    assert [s for s in leak_tracker.started if s[0] == "openai.response"] == []
    assert _spans_by_name(span_exporter, "openai.response") == []
    assert _http_spans(span_exporter)[0].parent is None

    # 3. Unparseable with_raw_response.create() and with_streaming_response.create() -> 0 spans started/leaked
    for mode in ("raw", "streaming"):
        span_exporter.clear()
        leak_tracker.reset()
        if is_async:
            client = _async_client(tracer_provider, unparseable)
            if mode == "raw":
                raw = await client.responses.with_raw_response.create(model="gpt-4.1-mini", input="hi")
                assert raw.status_code == 200
            else:
                async with client.responses.with_streaming_response.create(model="gpt-4.1-mini", input="hi") as raw:
                    assert raw.status_code == 200
        else:
            client = _sync_client(tracer_provider, unparseable)
            if mode == "raw":
                raw = client.responses.with_raw_response.create(model="gpt-4.1-mini", input="hi")
                assert raw.status_code == 200
            else:
                with client.responses.with_streaming_response.create(model="gpt-4.1-mini", input="hi") as raw:
                    assert raw.status_code == 200
        leak_tracker.assert_no_leaks("openai.response")
        assert [s for s in leak_tracker.started if s[0] == "openai.response"] == []
        assert _spans_by_name(span_exporter, "openai.response") == []
        assert _http_spans(span_exporter)[0].parent is None

    # 4. Valid non-streaming with_raw_response.create() emits 1 complete openai.response span with 0 leaks
    span_exporter.clear()
    leak_tracker.reset()
    ok_handler = lambda r: httpx.Response(200, json=_response_payload("resp_raw_ok"))  # noqa: E731
    if is_async:
        raw = await _async_client(tracer_provider, ok_handler).responses.with_raw_response.create(
            model="gpt-4.1-mini", input="hi"
        )
        assert raw.parse().id == "resp_raw_ok"
    else:
        raw = _sync_client(tracer_provider, ok_handler).responses.with_raw_response.create(
            model="gpt-4.1-mini", input="hi"
        )
        assert raw.parse().id == "resp_raw_ok"

    leak_tracker.assert_no_leaks("openai.response")
    [resp_span] = _spans_by_name(span_exporter, "openai.response")
    assert resp_span.attributes["gen_ai.response.id"] == "resp_raw_ok"


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "suppress_key",
    [_SUPPRESS_INSTRUMENTATION_KEY, SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY],
    ids=["suppress_all", "suppress_llm"],
)
@pytest.mark.asyncio
async def test_responses_suppression_never_starts_or_activates_span(
    instrument_legacy, span_exporter, tracer_provider, leak_tracker, is_async, suppress_key
):
    tracer = tracer_provider.get_tracer("test.outer")
    ok_handler = lambda r: httpx.Response(200, json=_response_payload("resp_suppressed"))  # noqa: E731
    sse_handler = lambda r: _response_sse("resp_suppressed_stream")  # noqa: E731

    with tracer.start_as_current_span("outer") as outer:
        with _suppressed(suppress_key):
            if is_async:
                await _async_client(tracer_provider, ok_handler).responses.create(model="gpt-4.1-mini", input="hi")
                stream = await _async_client(tracer_provider, sse_handler).responses.create(
                    model="gpt-4.1-mini", input="hi", stream=True
                )
                _ = [e async for e in stream]
            else:
                _sync_client(tracer_provider, ok_handler).responses.create(model="gpt-4.1-mini", input="hi")
                stream = _sync_client(tracer_provider, sse_handler).responses.create(
                    model="gpt-4.1-mini", input="hi", stream=True
                )
                _ = list(stream)

    assert [s for s in leak_tracker.started if s[0] == "openai.response"] == []
    assert _spans_by_name(span_exporter, "openai.response") == []
    http_spans = _http_spans(span_exporter)
    assert len(http_spans) == 2
    for hs in http_spans:
        _assert_child_of(hs, outer)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_responses_non_recording_span_preserves_parent_based_sampling(is_async):
    """Unsampled (NonRecordingSpan) spans must propagate unsampled context to child HTTP spans
    without re-rolling samplers."""
    exporter = InMemorySpanExporter()
    unsampled_provider = TracerProvider(sampler=ALWAYS_OFF)
    unsampled_provider.add_span_processor(SimpleSpanProcessor(exporter))
    child_provider = TracerProvider(sampler=ParentBased(root=ALWAYS_ON))
    child_provider.add_span_processor(SimpleSpanProcessor(exporter))

    resp_tracer = unsampled_provider.get_tracer("test.responses")
    http_tracer = child_provider.get_tracer("test.httpx")

    done = types.SimpleNamespace(
        id="resp_unsampled", status="completed", model="gpt-4.1-mini",
        usage=None, output=[], output_text="hi", service_tier=None, incomplete_details=None,
    )

    def sync_call(*a, **kw):
        with http_tracer.start_as_current_span("HTTP child") as s:
            assert not s.is_recording()
            return done

    async def async_call(*a, **kw):
        with http_tracer.start_as_current_span("HTTP child") as s:
            assert not s.is_recording()
            return done

    if is_async:
        res = await responses_wrappers.async_responses_get_or_create_wrapper(resp_tracer)(
            async_call, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
        )
    else:
        res = responses_wrappers.responses_get_or_create_wrapper(resp_tracer)(
            sync_call, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
        )
    assert res is done
    assert exporter.get_finished_spans() == ()


# ---------------------------------------------------------------------------
# 3. Responses API — BaseException/CancelledError, telemetry resilience & leaks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_responses_base_exception_and_cancellation_cleanup(
    span_exporter, tracer_provider, leak_tracker, monkeypatch
):
    tracer = tracer_provider.get_tracer("test.cancel")

    # 1. Async CancelledError during await wrapped() ends span cleanly, restores context, 0 exception events
    async def cancelled_wrapped(*args, **kwargs):
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await responses_wrappers.async_responses_get_or_create_wrapper(tracer)(
            cancelled_wrapped, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
        )
    [span] = _spans_by_name(span_exporter, "openai.response")
    assert len(_exception_events(span)) == 0
    assert not trace.get_current_span().get_span_context().is_valid
    leak_tracker.assert_no_leaks("openai.response")

    # 2. Async CancelledError during await async_parse_response() ends span cleanly
    span_exporter.clear()
    leak_tracker.reset()

    async def ok_wrapped(*args, **kwargs):
        return object()

    async def cancelled_parse(_):
        raise asyncio.CancelledError()

    with monkeypatch.context() as mp:
        mp.setattr(responses_wrappers, "async_parse_response", cancelled_parse)
        with pytest.raises(asyncio.CancelledError):
            await responses_wrappers.async_responses_get_or_create_wrapper(tracer)(
                ok_wrapped, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
            )
    assert len(_spans_by_name(span_exporter, "openai.response")) == 1
    leak_tracker.assert_no_leaks("openai.response")

    # 3. Sync BaseException (KeyboardInterrupt) during wrapped() ends span cleanly, restores context
    span_exporter.clear()
    leak_tracker.reset()

    def interrupted_wrapped(*args, **kwargs):
        raise KeyboardInterrupt("user interrupt")

    with pytest.raises(KeyboardInterrupt):
        responses_wrappers.responses_get_or_create_wrapper(tracer)(
            interrupted_wrapped, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
        )
    [kb_span] = _spans_by_name(span_exporter, "openai.response")
    assert len(_exception_events(kb_span)) == 0
    assert not trace.get_current_span().get_span_context().is_valid
    leak_tracker.assert_no_leaks("openai.response")


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_responses_telemetry_failures_never_break_sdk_call_or_leak_spans(
    span_exporter, tracer_provider, leak_tracker, monkeypatch, is_async
):
    tracer = tracer_provider.get_tracer("test.resilience")
    ok_resp = types.SimpleNamespace(
        id="resp_res", status="completed", model="gpt-4.1-mini",
        usage=None, output=[], output_text="ok", service_tier=None, incomplete_details=None,
    )

    class FakeSDKError(RuntimeError):
        pass

    async def async_ok(*a, **kw):
        return ok_resp

    async def async_sdk_err(*a, **kw):
        raise FakeSDKError("sdk failed")

    fake_stream = openai.Stream.__new__(openai.Stream)

    async def async_stream(*a, **kw):
        return fake_stream

    # Case 1: tracer.start_span raises before wrapped() — non-stream, stream, and SDK error all survive
    broken_tracer = MagicMock()
    broken_tracer.start_span.side_effect = RuntimeError("tracer down")
    if is_async:
        assert await responses_wrappers.async_responses_get_or_create_wrapper(broken_tracer)(
            async_ok, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
        ) is ok_resp
        assert await responses_wrappers.async_responses_get_or_create_wrapper(broken_tracer)(
            async_stream, None, (), {"model": "gpt-4.1-mini", "input": "hi", "stream": True}
        ) is fake_stream
        with pytest.raises(FakeSDKError, match="sdk failed"):
            await responses_wrappers.async_responses_get_or_create_wrapper(broken_tracer)(
                async_sdk_err, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
            )
    else:
        assert responses_wrappers.responses_get_or_create_wrapper(broken_tracer)(
            lambda *a, **kw: ok_resp, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
        ) is ok_resp
        assert responses_wrappers.responses_get_or_create_wrapper(broken_tracer)(
            lambda *a, **kw: fake_stream, None, (), {"model": "gpt-4.1-mini", "input": "hi", "stream": True}
        ) is fake_stream
        with pytest.raises(FakeSDKError, match="sdk failed"):
            responses_wrappers.responses_get_or_create_wrapper(broken_tracer)(
                MagicMock(side_effect=FakeSDKError("sdk failed")),
                None, (), {"model": "gpt-4.1-mini", "input": "hi"},
            )

    # Case 2: _set_request_attributes raises before wrapped() — SDK call still runs with active span & ends cleanly
    responses_wrappers._completed_response_ids.clear()
    seen_active = []

    def inspect_sync(*a, **kw):
        seen_active.append(trace.get_current_span().get_span_context().span_id)
        return ok_resp

    async def inspect_async(*a, **kw):
        seen_active.append(trace.get_current_span().get_span_context().span_id)
        return ok_resp

    with monkeypatch.context() as mp:
        mp.setattr(responses_wrappers, "_set_request_attributes", MagicMock(side_effect=RuntimeError("attr boom")))
        if is_async:
            res = await responses_wrappers.async_responses_get_or_create_wrapper(tracer)(
                inspect_async, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
            )
        else:
            res = responses_wrappers.responses_get_or_create_wrapper(tracer)(
                inspect_sync, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
            )
    assert res is ok_resp
    [ended_span] = _spans_by_name(span_exporter, "openai.response")
    assert seen_active == [ended_span.context.span_id]
    leak_tracker.assert_no_leaks("openai.response")

    # Case 3: ResponseStream constructor raises — raw stream returned, pre-started span ended cleanly (0 leaks)
    span_exporter.clear()
    leak_tracker.reset()
    with monkeypatch.context() as mp:
        mp.setattr(responses_wrappers, "ResponseStream", MagicMock(side_effect=RuntimeError("stream wrap boom")))
        if is_async:
            res = await responses_wrappers.async_responses_get_or_create_wrapper(tracer)(
                async_stream, None, (), {"model": "gpt-4.1-mini", "input": "hi", "stream": True}
            )
        else:
            res = responses_wrappers.responses_get_or_create_wrapper(tracer)(
                lambda *a, **kw: fake_stream, None, (), {"model": "gpt-4.1-mini", "input": "hi", "stream": True}
            )
    assert res is fake_stream
    leak_tracker.assert_no_leaks("openai.response")

    # Case 4: set_data_attributes raises on completion & error paths — response/SDK error preserved & 0 leaks
    span_exporter.clear()
    leak_tracker.reset()
    responses_wrappers._completed_response_ids.clear()
    with monkeypatch.context() as mp:
        mp.setattr(responses_wrappers, "set_data_attributes", MagicMock(side_effect=RuntimeError("post boom")))
        if is_async:
            assert await responses_wrappers.async_responses_get_or_create_wrapper(tracer)(
                async_ok, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
            ) is ok_resp
        else:
            assert responses_wrappers.responses_get_or_create_wrapper(tracer)(
                lambda *a, **kw: ok_resp, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
            ) is ok_resp
        assert len(_spans_by_name(span_exporter, "openai.response")) == 1
        leak_tracker.assert_no_leaks("openai.response")

        span_exporter.clear()
        leak_tracker.reset()
        with pytest.raises(FakeSDKError, match="sdk failed"):
            if is_async:
                await responses_wrappers.async_responses_get_or_create_wrapper(tracer)(
                    async_sdk_err, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
                )
            else:
                responses_wrappers.responses_get_or_create_wrapper(tracer)(
                    MagicMock(side_effect=FakeSDKError("sdk failed")),
                    None, (), {"model": "gpt-4.1-mini", "input": "hi"},
                )
        assert len(_spans_by_name(span_exporter, "openai.response")) == 1
        leak_tracker.assert_no_leaks("openai.response")

    # Case 5: Failing Config.exception_logger + failing telemetry must not abort SDK call or mask SDK error
    responses_wrappers._completed_response_ids.clear()
    with monkeypatch.context() as mp:
        mp.setattr(Config, "exception_logger", MagicMock(side_effect=RuntimeError("logger broken")))
        mp.setattr(responses_wrappers, "set_data_attributes", MagicMock(side_effect=RuntimeError("attr fail")))
        if is_async:
            assert await responses_wrappers.async_responses_get_or_create_wrapper(broken_tracer)(
                async_ok, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
            ) is ok_resp
            with pytest.raises(FakeSDKError, match="sdk failed"):
                await responses_wrappers.async_responses_get_or_create_wrapper(tracer)(
                    async_sdk_err, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
                )
        else:
            assert responses_wrappers.responses_get_or_create_wrapper(broken_tracer)(
                lambda *a, **kw: ok_resp, None, (), {"model": "gpt-4.1-mini", "input": "hi"}
            ) is ok_resp
            with pytest.raises(FakeSDKError, match="sdk failed"):
                responses_wrappers.responses_get_or_create_wrapper(tracer)(
                    MagicMock(side_effect=FakeSDKError("sdk failed")),
                    None, (), {"model": "gpt-4.1-mini", "input": "hi"},
                )
    leak_tracker.assert_no_leaks("openai.response")


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_responses_unexpected_returns_and_early_exits_never_leak_spans(
    span_exporter, tracer_provider, leak_tracker, monkeypatch, is_async
):
    """Every unexpected return type, validation failure, duplicate ID, or early return must end
    the pre-started span so on_start == on_end."""
    tracer = tracer_provider.get_tracer("test.leaks")

    async def invoke(ret, *, is_poll=False, args=(), kwargs=None):
        call_kwargs = {"model": "gpt-4.1-mini", "input": "hi"} if kwargs is None else kwargs
        if is_async:
            async def wrapped(*a, **kw):
                return ret

            return await responses_wrappers.async_responses_get_or_create_wrapper(tracer, is_poll=is_poll)(
                wrapped, None, args, call_kwargs
            )
        return responses_wrappers.responses_get_or_create_wrapper(tracer, is_poll=is_poll)(
            lambda *a, **kw: ret, None, args, call_kwargs
        )

    # 1. None / missing .id / non-str .id
    for weird in (None, types.SimpleNamespace(status="completed"), types.SimpleNamespace(id=12345, status="completed")):
        leak_tracker.reset()
        assert await invoke(weird) is weird
        leak_tracker.assert_no_leaks("openai.response")

    # 2. Response ID already in _completed_response_ids on non-poll create() -> populated span, 0 leaks
    span_exporter.clear()
    leak_tracker.reset()
    responses_wrappers._completed_response_ids["resp_dup"] = None
    dup_resp = types.SimpleNamespace(
        id="resp_dup", status="completed", model="gpt-4.1-mini",
        usage=None, output=[], output_text="x", service_tier=None, incomplete_details=None,
    )
    assert await invoke(dup_resp) is dup_resp
    leak_tracker.assert_no_leaks("openai.response")
    [dup_span] = _spans_by_name(span_exporter, "openai.response")
    assert dup_span.attributes["gen_ai.response.id"] == "resp_dup"
    assert dup_span.attributes["gen_ai.response.model"] == "gpt-4.1-mini"

    # 3. get_tools_from_kwargs raises
    leak_tracker.reset()
    ok_resp = types.SimpleNamespace(
        id="resp_tools_err", status="completed", model="gpt-4.1-mini",
        usage=None, output=[], output_text="x", service_tier=None, incomplete_details=None,
    )
    with monkeypatch.context() as mp:
        mp.setattr(responses_wrappers, "get_tools_from_kwargs", MagicMock(side_effect=RuntimeError("tools boom")))
        assert await invoke(ok_resp) is ok_resp
    leak_tracker.assert_no_leaks("openai.response")

    # 4. Non-terminal status on non-background create(): ends request span cleanly while retaining
    #    deferred record so follow-up retrieve() still emits terminal telemetry (matching origin/main)
    span_exporter.clear()
    leak_tracker.reset()
    queued_resp = types.SimpleNamespace(
        id="resp_unexpected_queued", status="queued", model="gpt-4.1-mini",
        usage=None, output=[], output_text="", service_tier=None, incomplete_details=None,
    )
    assert await invoke(queued_resp) is queued_resp
    leak_tracker.assert_no_leaks("openai.response")
    assert "resp_unexpected_queued" in responses_wrappers.responses
    [queued_span] = _spans_by_name(span_exporter, "openai.response")
    assert queued_span.attributes["gen_ai.response.id"] == "resp_unexpected_queued"
    assert queued_span.attributes["gen_ai.response.model"] == "gpt-4.1-mini"

    done_resp = types.SimpleNamespace(
        id="resp_unexpected_queued", status="completed", model="gpt-4.1-mini",
        usage=None, output=[], output_text="done", service_tier=None, incomplete_details=None,
    )
    assert await invoke(done_resp, is_poll=True, args=("resp_unexpected_queued",), kwargs={}) is done_resp
    spans = _spans_by_name(span_exporter, "openai.response")
    assert len(spans) == 2
    assert spans[1].attributes["gen_ai.response.id"] == "resp_unexpected_queued"
    assert spans[1].attributes["gen_ai.response.model"] == "gpt-4.1-mini"
    assert "resp_unexpected_queued" not in responses_wrappers.responses

    # 5. Defense-in-depth: parse_response returning Stream without raw header
    leak_tracker.reset()
    fake_stream = openai.Stream.__new__(openai.Stream)
    raw_obj = object()
    with monkeypatch.context() as mp:
        if is_async:
            mp.setattr(responses_wrappers, "async_parse_response", AsyncMock(return_value=fake_stream))
        else:
            mp.setattr(responses_wrappers, "parse_response", MagicMock(return_value=fake_stream))
        assert await invoke(raw_obj) is raw_obj
    leak_tracker.assert_no_leaks("openai.response")


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_responses_cross_caller_isolation_on_error_and_id_collision(
    instrument_legacy, span_exporter, tracer_provider, leak_tracker, is_async
):
    """Non-poll create()/parse() calls must never read another caller's `responses` entry
    on either error or response-ID collision."""
    tracer = tracer_provider.get_tracer("test.tenants")
    victim_id = "resp_tenant_a_secret"

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json=_response_payload(victim_id, "completed", text="tenant-a-done"))
        body = json.loads(req.content)
        status = "queued" if body.get("background") else "completed"
        return httpx.Response(200, json=_response_payload(victim_id, status, text="ok"))

    client = _async_client(tracer_provider, handler) if is_async else _sync_client(tracer_provider, handler)

    # Tenant A stores a background response with sensitive input & instructions
    with tracer.start_as_current_span("tenant_a") as tenant_a:
        if is_async:
            created = await client.responses.create(
                model="gpt-4.1-mini",
                input="TENANT_A_SECRET",
                instructions="TENANT_A_SYS_SECRET",
                background=True,
            )
        else:
            created = client.responses.create(
                model="gpt-4.1-mini",
                input="TENANT_A_SECRET",
                instructions="TENANT_A_SYS_SECRET",
                background=True,
            )
    assert created.id == victim_id
    assert victim_id in responses_wrappers.responses

    # Tenant B passes bogus response_id to create() and parse() -> TypeError; must NOT leak Tenant A's data
    with tracer.start_as_current_span("tenant_b") as tenant_b:
        for method in ("create", "parse"):
            span_exporter.clear()
            with pytest.raises(TypeError):
                call = getattr(client.responses, method)
                if is_async:
                    await call(model="gpt-4.1-mini", input="tenant-b-err", response_id=victim_id)
                else:
                    call(model="gpt-4.1-mini", input="tenant-b-err", response_id=victim_id)
            [err_span] = _spans_by_name(span_exporter, "openai.response")
            _assert_child_of(err_span, tenant_b)
            attrs_dump = json.dumps(dict(err_span.attributes))
            assert "TENANT_A_SECRET" not in attrs_dump
            assert "TENANT_A_SYS_SECRET" not in attrs_dump

        # Tenant B's non-poll create() returning the same response_id must NOT inherit or evict Tenant A's entry
        span_exporter.clear()
        if is_async:
            await client.responses.create(model="gpt-4.1-mini", input="tenant-b-public")
        else:
            client.responses.create(model="gpt-4.1-mini", input="tenant-b-public")
        [ok_span] = _spans_by_name(span_exporter, "openai.response")
        _assert_child_of(ok_span, tenant_b)
        attrs_dump = json.dumps(dict(ok_span.attributes))
        assert "tenant-b-public" in attrs_dump
        assert "TENANT_A_SECRET" not in attrs_dump
        assert "TENANT_A_SYS_SECRET" not in attrs_dump

    # Tenant A's in-flight background entry survived Tenant B's colliding create() and completes normally
    assert victim_id in responses_wrappers.responses
    span_exporter.clear()
    retrieved = await client.responses.retrieve(victim_id) if is_async else client.responses.retrieve(victim_id)
    assert retrieved.status == "completed"
    assert victim_id not in responses_wrappers.responses
    [tenant_a_span] = _spans_by_name(span_exporter, "openai.response")
    _assert_child_of(tenant_a_span, tenant_a)
    assert "TENANT_A_SECRET" in tenant_a_span.attributes["gen_ai.input.messages"]
    assert "TENANT_A_SYS_SECRET" in tenant_a_span.attributes["gen_ai.input.messages"]

    leak_tracker.assert_no_leaks("openai.response")


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_responses_extra_body_background_preserves_deferred_behavior(
    instrument_legacy, span_exporter, tracer_provider, leak_tracker, is_async
):
    """extra_body={'background': True} (and background=True with extra_body={'background': NOT_GIVEN})
    must defer tracing until terminal retrieve(), emitting 1 span total."""
    for call_kwargs, rid in (
        ({"extra_body": {"background": True}}, "resp_extra_bg"),
        ({"background": True, "extra_body": {"background": openai.NOT_GIVEN}}, "resp_not_given_bg"),
    ):
        span_exporter.clear()
        leak_tracker.reset()
        statuses = iter(["queued", "completed"])

        def handler(req: httpx.Request, _statuses=statuses, _rid=rid) -> httpx.Response:
            return httpx.Response(200, json=_response_payload(_rid, next(_statuses), text="done"))

        client = _async_client(tracer_provider, handler) if is_async else _sync_client(tracer_provider, handler)
        if is_async:
            created = await client.responses.create(
                model="gpt-4.1-mini", input=f"prompt-{rid}", **call_kwargs
            )
        else:
            created = client.responses.create(
                model="gpt-4.1-mini", input=f"prompt-{rid}", **call_kwargs
            )

        assert created.status == "queued"
        assert [s for s in leak_tracker.started if s[0] == "openai.response"] == []
        assert _spans_by_name(span_exporter, "openai.response") == []
        assert created.id in responses_wrappers.responses

        done = await client.responses.retrieve(created.id) if is_async else client.responses.retrieve(created.id)
        assert done.status == "completed"
        assert len(responses_wrappers.responses) == 0
        leak_tracker.assert_no_leaks("openai.response")
        [span] = _spans_by_name(span_exporter, "openai.response")
        assert f"prompt-{rid}" in span.attributes["gen_ai.input.messages"]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_responses_client_default_headers_raw_response_and_omit_override(
    instrument_legacy, span_exporter, tracer_provider, leak_tracker, is_async
):
    """Client-level default_headers / with_options raw-response header must skip span pre-start,
    while per-call extra_headers Omit() override must restore span activation."""
    unparseable = lambda req: httpx.Response(  # noqa: E731
        200, headers={"content-type": "application/json"}, content=b"{not json"
    )
    ok_handler = lambda req: httpx.Response(200, json=_response_payload("resp_omit_override"))  # noqa: E731

    def make_client(handler, default_headers=None):
        cls = AsyncOpenAI if is_async else OpenAI
        http_cls = httpx.AsyncClient if is_async else httpx.Client
        return cls(
            api_key="test-key",
            max_retries=0,
            default_headers=default_headers,
            http_client=http_cls(transport=_make_traced_transport(tracer_provider, handler)),
        )

    # 1. Client constructed with default_headers={"X-Stainless-Raw-Response": "true"} -> 0 spans started/leaked
    raw_client = make_client(unparseable, default_headers={"X-Stainless-Raw-Response": "true"})
    raw = (
        await raw_client.responses.create(model="gpt-4.1-mini", input="hi")
        if is_async
        else raw_client.responses.create(model="gpt-4.1-mini", input="hi")
    )
    assert raw.status_code == 200
    assert [s for s in leak_tracker.started if s[0] == "openai.response"] == []
    assert _spans_by_name(span_exporter, "openai.response") == []
    assert _http_spans(span_exporter)[0].parent is None
    leak_tracker.assert_no_leaks("openai.response")

    # 2. Client cloned via with_options(default_headers=...) -> 0 spans started/leaked
    span_exporter.clear()
    leak_tracker.reset()
    opt_client = make_client(unparseable).with_options(default_headers={"X-Stainless-Raw-Response": "true"})
    raw2 = (
        await opt_client.responses.create(model="gpt-4.1-mini", input="hi")
        if is_async
        else opt_client.responses.create(model="gpt-4.1-mini", input="hi")
    )
    assert raw2.status_code == 200
    assert [s for s in leak_tracker.started if s[0] == "openai.response"] == []
    assert _spans_by_name(span_exporter, "openai.response") == []
    leak_tracker.assert_no_leaks("openai.response")

    # 3. Per-call extra_headers={"X-Stainless-Raw-Response": NOT_GIVEN} falls back to client default_headers -> 0 spans
    span_exporter.clear()
    leak_tracker.reset()
    ng_client = make_client(unparseable, default_headers={"X-Stainless-Raw-Response": "true"})
    raw3 = (
        await ng_client.responses.create(
            model="gpt-4.1-mini", input="hi", extra_headers={"X-Stainless-Raw-Response": openai.NOT_GIVEN}
        )
        if is_async
        else ng_client.responses.create(
            model="gpt-4.1-mini", input="hi", extra_headers={"X-Stainless-Raw-Response": openai.NOT_GIVEN}
        )
    )
    assert raw3.status_code == 200
    assert [s for s in leak_tracker.started if s[0] == "openai.response"] == []
    assert _spans_by_name(span_exporter, "openai.response") == []
    leak_tracker.assert_no_leaks("openai.response")

    # 4. Per-call extra_headers={"X-Stainless-Raw-Response": Omit()} overrides default_headers -> span activated!
    span_exporter.clear()
    leak_tracker.reset()
    override_client = make_client(ok_handler, default_headers={"X-Stainless-Raw-Response": "true"})
    res = (
        await override_client.responses.create(
            model="gpt-4.1-mini", input="hi", extra_headers={"X-Stainless-Raw-Response": openai.Omit()}
        )
        if is_async
        else override_client.responses.create(
            model="gpt-4.1-mini", input="hi", extra_headers={"X-Stainless-Raw-Response": openai.Omit()}
        )
    )
    assert res.id == "resp_omit_override"
    [resp_span] = _spans_by_name(span_exporter, "openai.response")
    [http_span] = _http_spans(span_exporter)
    _assert_child_of(http_span, resp_span)
    leak_tracker.assert_no_leaks("openai.response")


# ---------------------------------------------------------------------------
# 4. Responses API — background=True, retrieve(), and cancel() deferred behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_responses_background_retrieve_cancel_preserve_deferred_behavior(
    instrument_legacy, span_exporter, tracer_provider, leak_tracker, is_async
):
    """background=True, retrieve(), and cancel() must preserve origin/main's deferred span model:
    no live Span in TracedData/responses, no cross-call span activation, no cross-export of content."""
    assert "span" not in responses_wrappers.TracedData.model_fields

    tracer = tracer_provider.get_tracer("test.callers")
    poll_statuses = iter(["in_progress", "completed"])

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/cancel"):
            return httpx.Response(200, json=_response_payload("resp_bg_cancel", "cancelled"))
        if req.method == "POST":
            body = json.loads(req.content)
            rid = "resp_bg_cancel" if "cancel-me" in body["input"] else "resp_bg_poll"
            return httpx.Response(200, json=_response_payload(rid, "queued"))
        return httpx.Response(200, json=_response_payload("resp_bg_poll", next(poll_statuses), text="done"))

    client = _async_client(tracer_provider, handler) if is_async else _sync_client(tracer_provider, handler)

    # Caller A & Caller B create two separate background responses
    with tracer.start_as_current_span("caller_a") as caller_a:
        if is_async:
            created_a = await client.responses.create(model="gpt-4.1-mini", input="secret-a", background=True)
        else:
            created_a = client.responses.create(model="gpt-4.1-mini", input="secret-a", background=True)
    with tracer.start_as_current_span("caller_b") as caller_b:
        if is_async:
            created_b = await client.responses.create(model="gpt-4.1-mini", input="cancel-me-b", background=True)
        else:
            created_b = client.responses.create(model="gpt-4.1-mini", input="cancel-me-b", background=True)

    # Neither background create started a live openai.response span or stored one in `responses`
    assert [s for s in leak_tracker.started if s[0] == "openai.response"] == []
    assert set(responses_wrappers.responses.keys()) == {"resp_bg_poll", "resp_bg_cancel"}
    for td in responses_wrappers.responses.values():
        assert not hasattr(td, "span")

    # Separate poller/canceller callers must NOT activate Caller A/B's live span
    with tracer.start_as_current_span("poller") as poller:
        if is_async:
            mid = await client.responses.retrieve(created_a.id)
            done = await client.responses.retrieve(created_a.id)
        else:
            mid = client.responses.retrieve(created_a.id)
            done = client.responses.retrieve(created_a.id)
    assert mid.status == "in_progress"
    assert done.status == "completed"

    with tracer.start_as_current_span("canceller") as canceller:
        if is_async:
            cancelled = await client.responses.cancel(created_b.id)
        else:
            cancelled = client.responses.cancel(created_b.id)
    assert cancelled.status == "cancelled"
    assert len(responses_wrappers.responses) == 0

    leak_tracker.assert_no_leaks("openai.response")

    # Deferred spans parent under their respective creator spans without cross-exporting content
    resp_spans = {s.attributes["gen_ai.response.id"]: s for s in _spans_by_name(span_exporter, "openai.response")}
    assert set(resp_spans.keys()) == {"resp_bg_poll", "resp_bg_cancel"}
    _assert_child_of(resp_spans["resp_bg_poll"], caller_a)
    _assert_child_of(resp_spans["resp_bg_cancel"], caller_b)
    assert "secret-a" in resp_spans["resp_bg_poll"].attributes["gen_ai.input.messages"]
    assert "cancel-me-b" not in resp_spans["resp_bg_poll"].attributes["gen_ai.input.messages"]
    assert "cancel-me-b" in resp_spans["resp_bg_cancel"].attributes["gen_ai.input.messages"]
    assert "secret-a" not in resp_spans["resp_bg_cancel"].attributes["gen_ai.input.messages"]

    # Retrieve & cancel HTTP spans parent under their own caller spans, NOT another caller's live span
    get_http = [s for s in _http_spans(span_exporter) if s.name.startswith("HTTP GET ")]
    cancel_http = [s for s in _http_spans(span_exporter) if s.name.endswith("/cancel")]
    assert len(get_http) == 2
    assert len(cancel_http) == 1
    for hs in get_http:
        _assert_child_of(hs, poller)
    _assert_child_of(cancel_http[0], canceller)


# ---------------------------------------------------------------------------
# 5. Assistants streaming wrapper & EventHandleWrapper
# ---------------------------------------------------------------------------


def test_assistant_create_and_stream_parenting_events_and_enter_error(
    emit_events_mode, span_exporter, tracer_provider, leak_tracker
):
    tracer = tracer_provider.get_tracer("test.outer")
    sse = _sse_response(
        [
            (
                "thread.message.completed",
                {
                    "id": "msg_1",
                    "object": "thread.message",
                    "created_at": 0,
                    "thread_id": "thread_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "text", "text": {"value": "hello", "annotations": []}}],
                },
            ),
            ("done", "[DONE]"),
        ]
    )

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/assistants/asst_1"):
            return httpx.Response(
                200,
                json={
                    "id": "asst_1",
                    "object": "assistant",
                    "created_at": 0,
                    "name": "Tutor",
                    "model": "gpt-4o-mini",
                    "instructions": "Help",
                    "tools": [],
                },
            )
        return sse

    client = _sync_client(tracer_provider, handler)
    try:
        with tracer.start_as_current_span("outer") as outer:
            with client.beta.threads.runs.create_and_stream(
                thread_id="thread_1",
                assistant_id="asst_1",
                instructions="Answer briefly",
                event_handler=AssistantEventHandler(),
            ) as stream:
                assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
                stream.until_done()

        [run_span] = _spans_by_name(span_exporter, "openai.assistant.run_stream")
        post_spans = [s for s in _http_spans(span_exporter) if "POST" in s.name]
        assert len(post_spans) == 1
        _assert_child_of(post_spans[0], run_span)

        choice_logs = [
            lr for lr in emit_events_mode.get_finished_logs() if lr.log_record.event_name == "gen_ai.choice"
        ]
        assert len(choice_logs) == 1
        assert choice_logs[0].log_record.trace_id == run_span.context.trace_id
        assert choice_logs[0].log_record.span_id == run_span.context.span_id
        leak_tracker.assert_no_leaks("openai.assistant.run_stream")

        # __enter__ exception: ends span once, single exception event, context restored
        span_exporter.clear()
        leak_tracker.reset()

        def fail_post(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("/assistants/asst_1"):
                return handler(req)
            raise httpx.ConnectError("stream connect failed", request=req)

        fail_client = _sync_client(tracer_provider, fail_post)
        with tracer.start_as_current_span("outer2") as outer2:
            with pytest.raises(openai.APIConnectionError):
                with fail_client.beta.threads.runs.create_and_stream(
                    thread_id="thread_1",
                    assistant_id="asst_1",
                    instructions="Answer briefly",
                    event_handler=AssistantEventHandler(),
                ):
                    pass
            assert trace.get_current_span().get_span_context().span_id == outer2.get_span_context().span_id

        [err_span] = _spans_by_name(span_exporter, "openai.assistant.run_stream")
        assert err_span.status.status_code == StatusCode.ERROR
        assert len(_exception_events(err_span)) == 1
        leak_tracker.assert_no_leaks("openai.assistant.run_stream")
    finally:
        assistant_wrappers.assistants.pop("asst_1", None)

    # Telemetry failure during __enter__ error handling must NOT mask the real SDK exception
    broken_span = MagicMock()
    broken_span.is_recording.return_value = True
    broken_span.record_exception.side_effect = RuntimeError("telemetry boom")
    failing_mgr = MagicMock()
    failing_mgr.__enter__.side_effect = ConnectionError("real sdk error")
    with pytest.raises(ConnectionError, match="real sdk error"):
        with _AssistantStreamManagerWrapper(failing_mgr, broken_span):
            pass
    broken_span.end.assert_called_once()

    # BaseException during __enter__ ends span once without marking error
    kb_span = MagicMock()
    kb_span.is_recording.return_value = True
    kb_mgr = MagicMock()
    kb_mgr.__enter__.side_effect = KeyboardInterrupt("interrupted")
    with pytest.raises(KeyboardInterrupt):
        with _AssistantStreamManagerWrapper(kb_mgr, kb_span):
            pass
    kb_span.end.assert_called_once()
    kb_span.record_exception.assert_not_called()


# ---------------------------------------------------------------------------
# 6. Realtime API wrapper — child parenting, context restore, error & cancel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_realtime_child_span_parenting_context_restore_and_errors(span_exporter, tracer_provider):
    tracer = tracer_provider.get_tracer("test.realtime")
    ws_tracer = tracer_provider.get_tracer("test.ws")

    def make_traced_coro(span_name, fail_with=None):
        async def fn(*args, **kwargs):
            with ws_tracer.start_as_current_span(span_name):
                if fail_with is not None:
                    raise fail_with
        return fn

    conn = MagicMock()
    conn.session = MagicMock()
    conn.session.update = make_traced_coro("WS session.update")
    conn.conversation = MagicMock()
    conn.conversation.item = MagicMock()
    conn.conversation.item.create = make_traced_coro("WS item.create")
    conn.response = MagicMock()
    conn.response.create = make_traced_coro("WS response.create")
    conn.response.cancel = make_traced_coro("WS response.cancel")
    conn.send = make_traced_coro("WS send")
    conn.close = AsyncMock()

    manager = AsyncMock()

    async def enter_conn(*args, **kwargs):
        with ws_tracer.start_as_current_span("WS connect"):
            return conn

    manager.__aenter__ = enter_conn
    manager.__aexit__ = AsyncMock(return_value=None)

    with tracer.start_as_current_span("outer") as outer:
        wrapper = RealtimeConnectionManagerWrapper(manager, tracer, "gpt-4o-realtime-preview")
        async with wrapper as c:
            assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id
            await c.session.update(session={"temperature": 0.5})
            await c.conversation.item.create(item={"type": "message", "content": []})
            # cancel() with no active response_span falls back to session_span
            conn.response.cancel = make_traced_coro("WS response.cancel.no_resp")
            await c.response.cancel()
            conn.response.cancel = make_traced_coro("WS response.cancel")
            await c.response.create()
            # session.* and conversation.* events via send() during active response still parent under session_span
            conn.send = make_traced_coro("WS send.session_update")
            await c.send({"type": "session.update", "session": {}})
            conn.send = make_traced_coro("WS send.conv_item")
            await c.send({"type": "conversation.item.create", "item": {}})
            conn.send = make_traced_coro("WS send")
            await c.send({"type": "input_audio_buffer.commit"})
            await c.response.cancel()
            assert trace.get_current_span().get_span_context().span_id == outer.get_span_context().span_id

    [session_span] = _spans_by_name(span_exporter, "openai.session")
    [response_span] = _spans_by_name(span_exporter, "openai.realtime")
    by_name = {s.name: s for s in span_exporter.get_finished_spans()}
    _assert_child_of(by_name["WS connect"], session_span)
    _assert_child_of(by_name["WS session.update"], session_span)
    _assert_child_of(by_name["WS item.create"], session_span)
    _assert_child_of(by_name["WS response.cancel.no_resp"], session_span)
    _assert_child_of(by_name["WS send.session_update"], session_span)
    _assert_child_of(by_name["WS send.conv_item"], session_span)
    _assert_child_of(by_name["WS response.create"], response_span)
    _assert_child_of(by_name["WS send"], response_span)
    _assert_child_of(by_name["WS response.cancel"], response_span)

    # Caught error inside session.update must NOT poison session_span; propagated error must NOT double-record
    span_exporter.clear()
    conn.session.update = make_traced_coro("WS session.update", fail_with=RuntimeError("transient"))
    async with RealtimeConnectionManagerWrapper(manager, tracer, "gpt-4o-realtime-preview") as c:
        with pytest.raises(RuntimeError, match="transient"):
            await c.session.update(session={})
    [healthy_session] = _spans_by_name(span_exporter, "openai.session")
    assert healthy_session.status.status_code == StatusCode.UNSET
    assert len(_exception_events(healthy_session)) == 0

    # Propagated error from session.update must record ONCE (via __aexit__), not twice
    span_exporter.clear()
    with pytest.raises(RuntimeError, match="transient"):
        async with RealtimeConnectionManagerWrapper(manager, tracer, "gpt-4o-realtime-preview") as c:
            await c.session.update(session={})
    [failed_session] = _spans_by_name(span_exporter, "openai.session")
    assert failed_session.status.status_code == StatusCode.ERROR
    assert len(_exception_events(failed_session)) == 1

    # __aenter__ error and CancelledError both end session_span cleanly without double recording
    for exc in (RuntimeError("connect failed"), asyncio.CancelledError()):
        span_exporter.clear()
        bad_manager = AsyncMock()
        bad_manager.__aenter__ = make_traced_coro("WS connect", fail_with=exc)
        with pytest.raises(type(exc)):
            async with RealtimeConnectionManagerWrapper(bad_manager, tracer, "gpt-4o-realtime-preview"):
                pass
        [sess] = _spans_by_name(span_exporter, "openai.session")
        assert not trace.get_current_span().get_span_context().is_valid
        if isinstance(exc, Exception):
            assert sess.status.status_code == StatusCode.ERROR
            assert len(_exception_events(sess)) == 1
        else:
            assert len(_exception_events(sess)) == 0

    # Telemetry failure during __aenter__ error handling must NOT mask the real SDK exception
    broken_span = MagicMock()
    broken_span.is_recording.return_value = True
    broken_span.record_exception.side_effect = RuntimeError("telemetry boom")
    broken_tracer = MagicMock()
    broken_tracer.start_span.return_value = broken_span
    bad_mgr = AsyncMock()
    bad_mgr.__aenter__ = AsyncMock(side_effect=ConnectionError("real ws error"))
    with pytest.raises(ConnectionError, match="real ws error"):
        async with RealtimeConnectionManagerWrapper(bad_mgr, broken_tracer, "gpt-4o-realtime-preview"):
            pass
    broken_span.end.assert_called_once()
