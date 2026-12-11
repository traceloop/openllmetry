import json
import time
import uuid
from collections import OrderedDict
from contextlib import contextmanager

import httpx
import openai
import pytest
from opentelemetry import context as context_api
from opentelemetry.instrumentation.openai.shared.config import Config
from opentelemetry.instrumentation.openai.v1 import responses_wrappers
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, Meters
from opentelemetry.trace import StatusCode
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


def _respond(request: httpx.Request) -> httpx.Response:
    # Shape copied from a recorded Responses API reply.
    return httpx.Response(200, json={
        "id": f"resp_{uuid.uuid4().hex}", "object": "response", "created_at": 0, "status": "completed",
        "model": "gpt-4.1-nano-2025-04-14",
        "output": [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": '{"name":"Alice","age":30}', "annotations": []}]}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10,
                  "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
    })


def _fail(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def _background(*statuses):
    """Serve one background response that reports each status in turn, failing on a None status."""
    response_id = f"resp_{uuid.uuid4().hex}"
    replies = iter(statuses)

    def respond(request: httpx.Request) -> httpx.Response:
        status = next(replies)
        if status is None:
            return _fail(request)
        body = _respond(request).json() | {"id": response_id, "status": status}
        if status != "completed":
            # A queued, in-progress or cancelled background response has no output or usage yet.
            body |= {"output": [], "usage": None}
        return httpx.Response(200, json=body)

    return response_id, respond


def _background_stream():
    """Serve a background stream the client leaves while queued, then the completed response on retrieve()."""
    response_id = f"resp_{uuid.uuid4().hex}"

    def respond(request: httpx.Request) -> httpx.Response:
        body = _respond(request).json() | {"id": response_id}
        if request.method == "GET":
            return httpx.Response(200, json=body)
        event = {"type": "response.created", "sequence_number": 0,
                 "response": body | {"status": "queued", "output": [], "usage": None}}
        sse = f"event: response.created\ndata: {json.dumps(event)}\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    return response_id, respond


def _unparseable(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "application/json"}, content=b"{not json")


_RAW_CALLS = [
    ("create", (), {"model": "gpt-4.1-nano", "input": "hello"}),
    ("parse", (), {"model": "gpt-4.1-nano", "input": "Alice is 30", "text_format": Person}),
    ("retrieve", ("resp_1",), {}),
    ("cancel", ("resp_1",), {}),
]


@pytest.fixture
def reported_exceptions(monkeypatch):
    reported = []
    monkeypatch.setattr(Config, "exception_logger", reported.append)
    return reported


@pytest.fixture
def metric_points(reader):
    reader.get_metrics_data()  # drop points left by earlier tests

    def collect():
        points = {}
        data = reader.get_metrics_data()
        for rm in data.resource_metrics if data else []:
            for sm in rm.scope_metrics:
                for metric in sm.metrics:
                    points.setdefault(metric.name, []).extend(metric.data.data_points)
        return points

    return collect


def _client(handler):
    return openai.OpenAI(
        api_key="test-key", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )


def _async_client(handler):
    return openai.AsyncOpenAI(
        api_key="test-key", max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


def _assert_starts_with_span(duration, span, finished_ns):
    # Recorded after the span ended and before the call returned, so the metric must
    # measure from the span's start time.
    assert (span.end_time - span.start_time) / 1e9 <= duration.sum <= (finished_ns - span.start_time) / 1e9


def _assert_success_metrics(points, span_exporter, finished_ns, stream=False):
    [span] = span_exporter.get_finished_spans()
    [duration] = points[Meters.LLM_OPERATION_DURATION]
    assert duration.count == 1
    _assert_starts_with_span(duration, span, finished_ns)
    assert ERROR_TYPE not in duration.attributes
    assert duration.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert duration.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "gpt-4.1-nano-2025-04-14"
    assert duration.attributes["server.address"] == "https://api.openai.com/v1/"
    assert duration.attributes["stream"] is stream

    tokens = {
        p.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE]: p.sum for p in points.get(Meters.LLM_TOKEN_USAGE, [])
    }
    assert tokens == {"input": 7, "output": 3}


def _assert_error_metrics(points, span_exporter, stream, finished_ns):
    [span] = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "APIConnectionError"

    [duration] = points[Meters.LLM_OPERATION_DURATION]
    assert duration.count == 1
    _assert_starts_with_span(duration, span, finished_ns)
    assert duration.attributes[ERROR_TYPE] == "APIConnectionError"
    # No response exists, so the request model is reported.
    assert duration.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "gpt-4.1-nano"
    assert duration.attributes["stream"] is stream
    assert Meters.LLM_TOKEN_USAGE not in points


def test_responses_create_records_duration_and_tokens(instrument_legacy, span_exporter, metric_points):
    _client(_respond).responses.create(model="gpt-4.1-nano", input="hello")

    _assert_success_metrics(metric_points(), span_exporter, time.time_ns())


@pytest.mark.asyncio
async def test_async_responses_create_records_duration_and_tokens(instrument_legacy, span_exporter, metric_points):
    await _async_client(_respond).responses.create(model="gpt-4.1-nano", input="hello")

    _assert_success_metrics(metric_points(), span_exporter, time.time_ns())


def test_responses_parse_records_duration_and_tokens(instrument_legacy, span_exporter, metric_points):
    _client(_respond).responses.parse(model="gpt-4.1-nano", input="Alice is 30", text_format=Person)

    _assert_success_metrics(metric_points(), span_exporter, time.time_ns())


@pytest.mark.asyncio
async def test_async_responses_parse_records_duration_and_tokens(instrument_legacy, span_exporter, metric_points):
    await _async_client(_respond).responses.parse(model="gpt-4.1-nano", input="Alice is 30", text_format=Person)

    _assert_success_metrics(metric_points(), span_exporter, time.time_ns())


@pytest.mark.parametrize("stream", [False, True])
def test_responses_create_error_records_duration_with_error_type(
    instrument_legacy, span_exporter, metric_points, stream
):
    with pytest.raises(openai.APIConnectionError):
        _client(_fail).responses.create(model="gpt-4.1-nano", input="hello", stream=stream)

    _assert_error_metrics(metric_points(), span_exporter, stream, time.time_ns())


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_async_responses_create_error_records_duration_with_error_type(
    instrument_legacy, span_exporter, metric_points, stream
):
    with pytest.raises(openai.APIConnectionError):
        await _async_client(_fail).responses.create(model="gpt-4.1-nano", input="hello", stream=stream)

    _assert_error_metrics(metric_points(), span_exporter, stream, time.time_ns())


_retrieve_calls = pytest.mark.parametrize(
    "retrieve",
    [
        lambda responses, response_id: responses.retrieve(response_id),
        lambda responses, response_id: responses.retrieve(response_id=response_id),
    ],
    ids=["positional", "keyword"],
)


def test_reread_of_finished_response_records_no_duration(instrument_legacy, metric_points):
    response_id, respond = _background("queued", "completed", "completed", "completed")
    client = _client(respond)
    client.responses.create(model="gpt-4.1-nano", input="hello", background=True)
    client.responses.retrieve(response_id)
    metric_points()  # drop the operation's own point

    client.responses.retrieve(response_id)
    client.responses.cancel(response_id)
    assert not metric_points().get(Meters.LLM_OPERATION_DURATION)


@pytest.mark.asyncio
async def test_async_reread_of_finished_response_records_no_duration(instrument_legacy, metric_points):
    response_id, respond = _background("queued", "completed", "completed", "completed")
    client = _async_client(respond)
    await client.responses.create(model="gpt-4.1-nano", input="hello", background=True)
    await client.responses.retrieve(response_id)
    metric_points()  # drop the operation's own point

    await client.responses.retrieve(response_id)
    await client.responses.cancel(response_id)
    assert not metric_points().get(Meters.LLM_OPERATION_DURATION)


def _assert_untracked_spans_only(points, span_exporter):
    # The terminal retrieve and the cancel still end their spans, as before.
    assert len(span_exporter.get_finished_spans()) == 2
    assert not points.get(Meters.LLM_OPERATION_DURATION)
    assert not points.get(Meters.LLM_TOKEN_USAGE)


def test_untracked_retrieve_records_no_duration(instrument_legacy, span_exporter, metric_points):
    # Responses another process created: polled here to completion, polled then cancelled, and only cancelled.
    polled_id, polled = _background("queued", "completed")
    _client(polled).responses.retrieve(polled_id)
    _client(polled).responses.retrieve(polled_id)
    cancelled_id, cancelled = _background("queued", "cancelled")
    _client(cancelled).responses.retrieve(cancelled_id)
    _client(cancelled).responses.cancel(cancelled_id)
    untracked_id, untracked = _background("cancelled")
    _client(untracked).responses.cancel(untracked_id)

    _assert_untracked_spans_only(metric_points(), span_exporter)


@pytest.mark.asyncio
async def test_async_untracked_retrieve_records_no_duration(instrument_legacy, span_exporter, metric_points):
    polled_id, polled = _background("queued", "completed")
    await _async_client(polled).responses.retrieve(polled_id)
    await _async_client(polled).responses.retrieve(polled_id)
    cancelled_id, cancelled = _background("queued", "cancelled")
    await _async_client(cancelled).responses.retrieve(cancelled_id)
    await _async_client(cancelled).responses.cancel(cancelled_id)
    untracked_id, untracked = _background("cancelled")
    await _async_client(untracked).responses.cancel(untracked_id)

    _assert_untracked_spans_only(metric_points(), span_exporter)


def _assert_failed_poll_span_only(points, span_exporter):
    [span] = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "APIConnectionError"
    assert not points.get(Meters.LLM_OPERATION_DURATION)
    span_exporter.clear()


@_retrieve_calls
def test_failed_poll_records_no_duration(instrument_legacy, span_exporter, metric_points, retrieve):
    response_id, respond = _background("queued", None, "completed")
    client = _client(respond)
    client.responses.create(model="gpt-4.1-nano", input="hello", background=True)
    with pytest.raises(openai.APIConnectionError):
        retrieve(client.responses, response_id)

    _assert_failed_poll_span_only(metric_points(), span_exporter)
    retrieve(client.responses, response_id)
    _assert_success_metrics(metric_points(), span_exporter, time.time_ns())


@pytest.mark.asyncio
@_retrieve_calls
async def test_async_failed_poll_records_no_duration(instrument_legacy, span_exporter, metric_points, retrieve):
    response_id, respond = _background("queued", None, "completed")
    client = _async_client(respond)
    await client.responses.create(model="gpt-4.1-nano", input="hello", background=True)
    with pytest.raises(openai.APIConnectionError):
        await retrieve(client.responses, response_id)

    _assert_failed_poll_span_only(metric_points(), span_exporter)
    await retrieve(client.responses, response_id)
    _assert_success_metrics(metric_points(), span_exporter, time.time_ns())


def test_background_stream_polled_here_records_duration(instrument_legacy, span_exporter, metric_points):
    response_id, respond = _background_stream()
    client = _client(respond)
    list(client.responses.create(model="gpt-4.1-nano", input="hello", background=True, stream=True))
    assert not metric_points().get(Meters.LLM_OPERATION_DURATION)
    span_exporter.clear()

    client.responses.retrieve(response_id)
    _assert_success_metrics(metric_points(), span_exporter, time.time_ns(), stream=True)


@pytest.mark.asyncio
async def test_async_background_stream_polled_here_records_duration(
    instrument_legacy, span_exporter, metric_points
):
    response_id, respond = _background_stream()
    client = _async_client(respond)
    stream = await client.responses.create(model="gpt-4.1-nano", input="hello", background=True, stream=True)
    [_ async for _ in stream]
    assert not metric_points().get(Meters.LLM_OPERATION_DURATION)
    span_exporter.clear()

    await client.responses.retrieve(response_id)
    _assert_success_metrics(metric_points(), span_exporter, time.time_ns(), stream=True)


def _assert_untraced(points, span_exporter):
    assert span_exporter.get_finished_spans() == ()
    assert Meters.LLM_OPERATION_DURATION not in points
    assert Meters.LLM_TOKEN_USAGE not in points


def _assert_raw_untraced(response, points, span_exporter):
    assert response.status_code == 200
    _assert_untraced(points, span_exporter)


def _assert_parse_failure_reported(reported):
    assert len(reported) == 1
    assert isinstance(reported[0], json.JSONDecodeError)


@pytest.mark.parametrize("method, args, kwargs", _RAW_CALLS)
def test_responses_raw_unparseable_body_returns_untraced(
    instrument_legacy, span_exporter, metric_points, reported_exceptions, method, args, kwargs
):
    raw = _client(_unparseable).responses.with_raw_response
    response = getattr(raw, method)(*args, **kwargs)

    _assert_raw_untraced(response, metric_points(), span_exporter)
    _assert_parse_failure_reported(reported_exceptions)


@pytest.mark.asyncio
@pytest.mark.parametrize("method, args, kwargs", _RAW_CALLS)
async def test_async_responses_raw_unparseable_body_returns_untraced(
    instrument_legacy, span_exporter, metric_points, reported_exceptions, method, args, kwargs
):
    raw = _async_client(_unparseable).responses.with_raw_response
    response = await getattr(raw, method)(*args, **kwargs)

    _assert_raw_untraced(response, metric_points(), span_exporter)
    _assert_parse_failure_reported(reported_exceptions)


def _raising_exception_logger(e):
    raise RuntimeError("exception_logger failed")


@pytest.mark.parametrize("method, args, kwargs", _RAW_CALLS)
def test_responses_raw_unparseable_body_survives_failing_exception_logger(
    instrument_legacy, span_exporter, metric_points, monkeypatch, method, args, kwargs
):
    monkeypatch.setattr(Config, "exception_logger", _raising_exception_logger)
    raw = _client(_unparseable).responses.with_raw_response
    response = getattr(raw, method)(*args, **kwargs)

    _assert_raw_untraced(response, metric_points(), span_exporter)


@pytest.mark.asyncio
@pytest.mark.parametrize("method, args, kwargs", _RAW_CALLS)
async def test_async_responses_raw_unparseable_body_survives_failing_exception_logger(
    instrument_legacy, span_exporter, metric_points, monkeypatch, method, args, kwargs
):
    monkeypatch.setattr(Config, "exception_logger", _raising_exception_logger)
    raw = _async_client(_unparseable).responses.with_raw_response
    response = await getattr(raw, method)(*args, **kwargs)

    _assert_raw_untraced(response, metric_points(), span_exporter)


def test_cancel_of_finished_response_records_returned_usage(instrument_legacy, span_exporter, metric_points):
    # The response finished on the server just before the cancel, which returns it completed with usage.
    response_id, respond = _background("queued", "completed")
    client = _client(respond)
    client.responses.create(model="gpt-4.1-nano", input="hello", background=True)
    client.responses.cancel(response_id)

    _assert_success_metrics(metric_points(), span_exporter, time.time_ns())


@pytest.mark.asyncio
async def test_async_cancel_of_finished_response_records_returned_usage(
    instrument_legacy, span_exporter, metric_points
):
    response_id, respond = _background("queued", "completed")
    client = _async_client(respond)
    await client.responses.create(model="gpt-4.1-nano", input="hello", background=True)
    await client.responses.cancel(response_id)

    _assert_success_metrics(metric_points(), span_exporter, time.time_ns())


@contextmanager
def _language_model_instrumentation_suppressed():
    # LangChain and LiteLLM set this around the LLM calls they trace themselves.
    token = context_api.attach(context_api.set_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, True))
    try:
        yield
    finally:
        context_api.detach(token)


_SUPPRESSED_CREATES = [
    pytest.param("create", {"model": "gpt-4.1-nano", "input": "hello"}, id="create"),
    pytest.param("parse", {"model": "gpt-4.1-nano", "input": "Alice is 30", "text_format": Person}, id="parse"),
    pytest.param(
        "create", {"model": "gpt-4.1-nano", "input": "hello", "background": True, "stream": True}, id="stream"
    ),
]


def _create_handler(kwargs):
    return _background_stream()[1] if kwargs.get("stream") else _respond


@pytest.mark.parametrize("method, kwargs", _SUPPRESSED_CREATES)
def test_suppressed_create_records_nothing(instrument_legacy, span_exporter, metric_points, method, kwargs):
    with _language_model_instrumentation_suppressed():
        response = getattr(_client(_create_handler(kwargs)).responses, method)(**kwargs)
        if kwargs.get("stream"):
            list(response)

    _assert_untraced(metric_points(), span_exporter)


@pytest.mark.asyncio
@pytest.mark.parametrize("method, kwargs", _SUPPRESSED_CREATES)
async def test_async_suppressed_create_records_nothing(instrument_legacy, span_exporter, metric_points, method, kwargs):
    with _language_model_instrumentation_suppressed():
        response = await getattr(_async_client(_create_handler(kwargs)).responses, method)(**kwargs)
        if kwargs.get("stream"):
            [_ async for _ in response]

    _assert_untraced(metric_points(), span_exporter)


def test_suppressed_retrieve_records_nothing(instrument_legacy, span_exporter, metric_points):
    response_id, respond = _background("queued", "completed", "completed")
    client = _client(respond)
    client.responses.create(model="gpt-4.1-nano", input="hello", background=True)
    with _language_model_instrumentation_suppressed():
        client.responses.retrieve(response_id)

    _assert_untraced(metric_points(), span_exporter)
    # The suppressed poll left the response tracked, so the next poll still records the operation.
    client.responses.retrieve(response_id)
    _assert_success_metrics(metric_points(), span_exporter, time.time_ns())


@pytest.mark.asyncio
async def test_async_suppressed_retrieve_records_nothing(instrument_legacy, span_exporter, metric_points):
    response_id, respond = _background("queued", "completed", "completed")
    client = _async_client(respond)
    await client.responses.create(model="gpt-4.1-nano", input="hello", background=True)
    with _language_model_instrumentation_suppressed():
        await client.responses.retrieve(response_id)

    _assert_untraced(metric_points(), span_exporter)
    await client.responses.retrieve(response_id)
    _assert_success_metrics(metric_points(), span_exporter, time.time_ns())


def test_suppressed_cancel_records_nothing(instrument_legacy, span_exporter, metric_points):
    response_id, respond = _background("queued", "cancelled")
    client = _client(respond)
    client.responses.create(model="gpt-4.1-nano", input="hello", background=True)
    with _language_model_instrumentation_suppressed():
        client.responses.cancel(response_id)

    _assert_untraced(metric_points(), span_exporter)


@pytest.mark.asyncio
async def test_async_suppressed_cancel_records_nothing(instrument_legacy, span_exporter, metric_points):
    response_id, respond = _background("queued", "cancelled")
    client = _async_client(respond)
    await client.responses.create(model="gpt-4.1-nano", input="hello", background=True)
    with _language_model_instrumentation_suppressed():
        await client.responses.cancel(response_id)

    _assert_untraced(metric_points(), span_exporter)


@pytest.fixture
def limited_response_tracking(monkeypatch):
    tracked = type(responses_wrappers.responses)()
    monkeypatch.setattr(responses_wrappers, "responses", tracked)
    monkeypatch.setattr(responses_wrappers, "_MAX_SUPPRESSED_RESPONSES", 1, raising=False)
    monkeypatch.setattr(responses_wrappers, "_suppressed_response_ids", OrderedDict(), raising=False)
    return tracked


@pytest.mark.parametrize("evict_before_write", [False, True])
def test_stale_poll_cannot_escape_suppressed_response_retention(
    instrument_legacy, limited_response_tracking, evict_before_write
):
    stale_id, respond = _background("queued", "in_progress", "completed")
    newer_id, newer_handler = _background("queued", "completed")

    def interleave_polls(request):
        response = respond(request)
        if request.method == "GET":
            with _language_model_instrumentation_suppressed():
                assert competing.responses.retrieve(stale_id).status == "completed"
                if evict_before_write:
                    assert newer.responses.retrieve(newer_id).status == "completed"
        return response

    with _client(interleave_polls) as stale, _client(respond) as competing, _client(newer_handler) as newer:
        for client in (stale, newer):
            client.responses.create(model="gpt-4.1-nano", input="hello", background=True)

        assert stale.responses.retrieve(stale_id).status == "in_progress"
        if not evict_before_write:
            with _language_model_instrumentation_suppressed():
                assert newer.responses.retrieve(newer_id).status == "completed"

        assert set(limited_response_tracking) == {newer_id}


@pytest.mark.asyncio
@pytest.mark.parametrize("evict_before_write", [False, True])
async def test_async_stale_poll_cannot_escape_suppressed_response_retention(
    instrument_legacy, limited_response_tracking, evict_before_write
):
    stale_id, respond = _background("queued", "in_progress", "completed")
    newer_id, newer_handler = _background("queued", "completed")

    async def interleave_polls(request):
        response = respond(request)
        if request.method == "GET":
            with _language_model_instrumentation_suppressed():
                assert (await competing.responses.retrieve(stale_id)).status == "completed"
                if evict_before_write:
                    assert (await newer.responses.retrieve(newer_id)).status == "completed"
        return response

    async with (
        _async_client(interleave_polls) as stale,
        _async_client(respond) as competing,
        _async_client(newer_handler) as newer,
    ):
        for client in (stale, newer):
            await client.responses.create(model="gpt-4.1-nano", input="hello", background=True)

        assert (await stale.responses.retrieve(stale_id)).status == "in_progress"
        if not evict_before_write:
            with _language_model_instrumentation_suppressed():
                assert (await newer.responses.retrieve(newer_id)).status == "completed"

        assert set(limited_response_tracking) == {newer_id}


@pytest.mark.parametrize("method, terminal_status", [("retrieve", "completed"), ("cancel", "cancelled")])
@pytest.mark.parametrize("raw", [False, True])
def test_suppressed_response_retention_leaves_active_responses_tracked(
    instrument_legacy, limited_response_tracking, method, terminal_status, raw
):
    active_id, active_handler = _background("queued", "in_progress", "completed")
    older_id, older_handler = _background("queued", terminal_status)
    newer_id, newer_handler = _background("queued", terminal_status, "completed")
    with _client(active_handler) as active, _client(older_handler) as older, _client(newer_handler) as newer:
        for client in (active, older, newer):
            client.responses.create(model="gpt-4.1-nano", input="hello", background=True)
        assert set(limited_response_tracking) == {active_id, older_id, newer_id}

        older_responses = older.responses.with_raw_response if raw else older.responses
        newer_responses = newer.responses.with_raw_response if raw else newer.responses
        with _language_model_instrumentation_suppressed():
            response = getattr(older_responses, method)(older_id)
            assert (response.parse() if raw else response).status == terminal_status
            assert older_id in limited_response_tracking
            active_responses = active.responses.with_raw_response if raw else active.responses
            response = active_responses.retrieve(active_id)
            assert (response.parse() if raw else response).status == "in_progress"
            assert older_id in limited_response_tracking
            response = getattr(newer_responses, method)(response_id=newer_id)
            assert (response.parse() if raw else response).status == terminal_status

        assert set(limited_response_tracking) == {active_id, newer_id}
        assert active.responses.retrieve(active_id).status == "completed"
        assert newer.responses.retrieve(newer_id).status == "completed"
        assert not limited_response_tracking
        assert not responses_wrappers._suppressed_response_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("method, terminal_status", [("retrieve", "completed"), ("cancel", "cancelled")])
@pytest.mark.parametrize("raw", [False, True])
async def test_async_suppressed_response_retention_leaves_active_responses_tracked(
    instrument_legacy, limited_response_tracking, method, terminal_status, raw
):
    active_id, active_handler = _background("queued", "in_progress", "completed")
    older_id, older_handler = _background("queued", terminal_status)
    newer_id, newer_handler = _background("queued", terminal_status, "completed")
    async with (
        _async_client(active_handler) as active,
        _async_client(older_handler) as older,
        _async_client(newer_handler) as newer,
    ):
        for client in (active, older, newer):
            await client.responses.create(model="gpt-4.1-nano", input="hello", background=True)
        assert set(limited_response_tracking) == {active_id, older_id, newer_id}

        older_responses = older.responses.with_raw_response if raw else older.responses
        newer_responses = newer.responses.with_raw_response if raw else newer.responses
        with _language_model_instrumentation_suppressed():
            response = await getattr(older_responses, method)(older_id)
            assert (response.parse() if raw else response).status == terminal_status
            assert older_id in limited_response_tracking
            active_responses = active.responses.with_raw_response if raw else active.responses
            response = await active_responses.retrieve(active_id)
            assert (response.parse() if raw else response).status == "in_progress"
            assert older_id in limited_response_tracking
            response = await getattr(newer_responses, method)(response_id=newer_id)
            assert (response.parse() if raw else response).status == terminal_status

        assert set(limited_response_tracking) == {active_id, newer_id}
        assert (await active.responses.retrieve(active_id)).status == "completed"
        assert (await newer.responses.retrieve(newer_id)).status == "completed"
        assert not limited_response_tracking
        assert not responses_wrappers._suppressed_response_ids
