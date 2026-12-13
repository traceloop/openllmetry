import asyncio
import json
import os
import time
import uuid
from contextlib import contextmanager

import httpx
import openai
import pytest
from opentelemetry import context as context_api
from opentelemetry.instrumentation.openai.shared.config import Config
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


MODEL = "gpt-4.1-mini"
OPENAI_BASE_URL = "https://api.openai.com/v1"


def _respond(request: httpx.Request) -> httpx.Response:
    # Shape copied from a recorded Responses API reply.
    return httpx.Response(200, json={
        "id": f"resp_{uuid.uuid4().hex}", "object": "response", "created_at": 0, "status": "completed",
        "model": "gpt-4.1-mini-2025-04-14",
        "output": [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": '{"name":"Alice","age":30}', "annotations": []}]}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10,
                  "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
    })


def _background(*statuses):
    """Serve one background response that reports each status in turn."""
    response_id = f"resp_{uuid.uuid4().hex}"
    replies = iter(statuses)

    def respond(request: httpx.Request) -> httpx.Response:
        status = next(replies)
        body = _respond(request).json() | {"id": response_id, "status": status}
        if status != "completed":
            # A queued, in-progress or cancelled background response has no output or usage yet.
            body |= {"output": [], "usage": None}
        return httpx.Response(200, json=body)

    return response_id, respond


def _unparseable(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "application/json"}, content=b"{not json")


_RAW_CALLS = [
    ("create", (), {"model": MODEL, "input": "hello"}),
    ("parse", (), {"model": MODEL, "input": "Alice is 30", "text_format": Person}),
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


@pytest.fixture
def poll_interval(vcr):
    # Only a live call has to wait for the background response; a replayed cassette doesn't.
    # vcr is None under --disable-recording, where the calls go to the live API.
    return 3 if vcr is None or not vcr.write_protected else 0


def _mock_client(handler):
    return openai.OpenAI(
        api_key="test-key", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )


def _async_mock_client(handler):
    return openai.AsyncOpenAI(
        api_key="test-key", max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


def _failing_requests(should_fail):
    """httpx request hooks that drop the connection for every request where should_fail(request) is true.

    A recording can't capture a request that never reached the server, so the failure is injected
    in front of the transport; every request that does go out is recorded.
    """
    def fail(request):
        if should_fail(request):
            raise httpx.ConnectError("connection refused", request=request)

    async def async_fail(request):
        fail(request)

    return fail, async_fail


def _client(should_fail=lambda request: False):
    fail, _ = _failing_requests(should_fail)
    return openai.OpenAI(max_retries=0, http_client=httpx.Client(event_hooks={"request": [fail]}))


def _async_client(should_fail=lambda request: False):
    _, async_fail = _failing_requests(should_fail)
    return openai.AsyncOpenAI(max_retries=0, http_client=httpx.AsyncClient(event_hooks={"request": [async_fail]}))


def _fail_nth_request(n):
    """Fail only the n-th request (1-based) the client sends."""
    sent = []

    def should_fail(request):
        sent.append(request)
        return len(sent) == n

    return should_fail


def _create_elsewhere(**body):
    """Create a background response as another process would: straight over HTTP, not through the SDK."""
    response = httpx.post(
        f"{OPENAI_BASE_URL}/responses",
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        json={"model": MODEL, "background": True} | body,
        timeout=60,
    )
    response.raise_for_status()
    created = response.json()
    assert created["status"] in ("queued", "in_progress")
    return created["id"]


def _poll(client, response_id, poll_interval):
    for _ in range(10):
        time.sleep(poll_interval)
        response = client.responses.retrieve(response_id)
        if response.status not in ("queued", "in_progress"):
            return response
    raise AssertionError(f"{response_id} still {response.status}")


async def _async_poll(client, response_id, poll_interval):
    for _ in range(10):
        await asyncio.sleep(poll_interval)
        response = await client.responses.retrieve(response_id)
        if response.status not in ("queued", "in_progress"):
            return response
    raise AssertionError(f"{response_id} still {response.status}")


def _assert_starts_with_span(duration, span, finished_ns):
    # Recorded after the span ended and before the call returned, so the metric must
    # measure from the span's start time.
    assert (span.end_time - span.start_time) / 1e9 <= duration.sum <= (finished_ns - span.start_time) / 1e9


def _assert_success_metrics(points, span_exporter, finished_ns, response, stream=False):
    [span] = span_exporter.get_finished_spans()
    [duration] = points[Meters.LLM_OPERATION_DURATION]
    assert duration.count == 1
    _assert_starts_with_span(duration, span, finished_ns)
    assert ERROR_TYPE not in duration.attributes
    assert duration.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert duration.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == response.model
    assert response.model.startswith(f"{MODEL}-")
    assert duration.attributes["server.address"] == "https://api.openai.com/v1/"
    assert duration.attributes["stream"] is stream

    tokens = {
        p.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE]: p.sum for p in points.get(Meters.LLM_TOKEN_USAGE, [])
    }
    assert tokens == {"input": response.usage.input_tokens, "output": response.usage.output_tokens}
    assert all(tokens.values())


def _assert_error_metrics(points, span_exporter, stream, finished_ns):
    [span] = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "APIConnectionError"

    [duration] = points[Meters.LLM_OPERATION_DURATION]
    assert duration.count == 1
    _assert_starts_with_span(duration, span, finished_ns)
    assert duration.attributes[ERROR_TYPE] == "APIConnectionError"
    # No response exists, so the request model is reported.
    assert duration.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == MODEL
    assert duration.attributes["stream"] is stream
    assert Meters.LLM_TOKEN_USAGE not in points


@pytest.mark.vcr
def test_responses_create_records_duration_and_tokens(instrument_legacy, span_exporter, metric_points):
    response = _client().responses.create(model=MODEL, input="hello", max_output_tokens=16)

    _assert_success_metrics(metric_points(), span_exporter, time.time_ns(), response)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_responses_create_records_duration_and_tokens(instrument_legacy, span_exporter, metric_points):
    response = await _async_client().responses.create(model=MODEL, input="hello", max_output_tokens=16)

    _assert_success_metrics(metric_points(), span_exporter, time.time_ns(), response)


@pytest.mark.vcr
def test_responses_parse_records_duration_and_tokens(instrument_legacy, span_exporter, metric_points):
    response = _client().responses.parse(model=MODEL, input="Alice is 30", text_format=Person)

    assert response.output_parsed == Person(name="Alice", age=30)
    _assert_success_metrics(metric_points(), span_exporter, time.time_ns(), response)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_responses_parse_records_duration_and_tokens(instrument_legacy, span_exporter, metric_points):
    response = await _async_client().responses.parse(model=MODEL, input="Alice is 30", text_format=Person)

    assert response.output_parsed == Person(name="Alice", age=30)
    _assert_success_metrics(metric_points(), span_exporter, time.time_ns(), response)


# No cassette: the injected connection failure stops every request before it reaches the server.
@pytest.mark.parametrize("stream", [False, True])
def test_responses_create_error_records_duration_with_error_type(
    instrument_legacy, span_exporter, metric_points, stream
):
    with pytest.raises(openai.APIConnectionError):
        _client(should_fail=lambda request: True).responses.create(model=MODEL, input="hello", stream=stream)

    _assert_error_metrics(metric_points(), span_exporter, stream, time.time_ns())


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_async_responses_create_error_records_duration_with_error_type(
    instrument_legacy, span_exporter, metric_points, stream
):
    with pytest.raises(openai.APIConnectionError):
        await _async_client(should_fail=lambda request: True).responses.create(
            model=MODEL, input="hello", stream=stream
        )

    _assert_error_metrics(metric_points(), span_exporter, stream, time.time_ns())


_retrieve_calls = pytest.mark.parametrize(
    "retrieve",
    [
        lambda responses, response_id: responses.retrieve(response_id),
        lambda responses, response_id: responses.retrieve(response_id=response_id),
    ],
    ids=["positional", "keyword"],
)


@pytest.mark.vcr
def test_reread_of_finished_response_records_no_duration(instrument_legacy, metric_points, poll_interval):
    client = _client()
    created = client.responses.create(model=MODEL, input="hello", background=True, max_output_tokens=16)
    assert _poll(client, created.id, poll_interval).status == "completed"
    metric_points()  # drop the operation's own point

    client.responses.retrieve(created.id)
    # The API refuses to cancel a finished response.
    with pytest.raises(openai.BadRequestError, match="Cannot cancel a completed response"):
        client.responses.cancel(created.id)
    assert not metric_points().get(Meters.LLM_OPERATION_DURATION)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_reread_of_finished_response_records_no_duration(instrument_legacy, metric_points, poll_interval):
    client = _async_client()
    created = await client.responses.create(model=MODEL, input="hello", background=True, max_output_tokens=16)
    assert (await _async_poll(client, created.id, poll_interval)).status == "completed"
    metric_points()  # drop the operation's own point

    await client.responses.retrieve(created.id)
    with pytest.raises(openai.BadRequestError, match="Cannot cancel a completed response"):
        await client.responses.cancel(created.id)
    assert not metric_points().get(Meters.LLM_OPERATION_DURATION)


def _assert_untracked_spans_only(points, span_exporter):
    # The terminal retrieve and the cancel still end their spans, as before.
    assert len(span_exporter.get_finished_spans()) == 2
    assert not points.get(Meters.LLM_OPERATION_DURATION)
    assert not points.get(Meters.LLM_TOKEN_USAGE)


_LONG_ANSWER = {"input": "Write a long story about the sea.", "max_output_tokens": 1024}


@pytest.mark.vcr
def test_untracked_retrieve_records_no_duration(instrument_legacy, span_exporter, metric_points, poll_interval):
    # Responses another process created: polled here to completion, polled then cancelled, and only cancelled.
    client = _client()
    polled_id = _create_elsewhere(input="hello", max_output_tokens=16)
    assert client.responses.retrieve(polled_id).status in ("queued", "in_progress")
    assert _poll(client, polled_id, poll_interval).status == "completed"
    cancelled_id = _create_elsewhere(**_LONG_ANSWER)
    assert client.responses.retrieve(cancelled_id).status in ("queued", "in_progress")
    assert client.responses.cancel(cancelled_id).status == "cancelled"
    untracked_id = _create_elsewhere(**_LONG_ANSWER)
    assert client.responses.cancel(untracked_id).status == "cancelled"

    _assert_untracked_spans_only(metric_points(), span_exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_untracked_retrieve_records_no_duration(
    instrument_legacy, span_exporter, metric_points, poll_interval
):
    client = _async_client()
    polled_id = _create_elsewhere(input="hello", max_output_tokens=16)
    assert (await client.responses.retrieve(polled_id)).status in ("queued", "in_progress")
    assert (await _async_poll(client, polled_id, poll_interval)).status == "completed"
    cancelled_id = _create_elsewhere(**_LONG_ANSWER)
    assert (await client.responses.retrieve(cancelled_id)).status in ("queued", "in_progress")
    assert (await client.responses.cancel(cancelled_id)).status == "cancelled"
    untracked_id = _create_elsewhere(**_LONG_ANSWER)
    assert (await client.responses.cancel(untracked_id)).status == "cancelled"

    _assert_untracked_spans_only(metric_points(), span_exporter)


def _assert_failed_poll_span_only(points, span_exporter):
    [span] = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "APIConnectionError"
    assert not points.get(Meters.LLM_OPERATION_DURATION)
    span_exporter.clear()


@pytest.mark.vcr
@_retrieve_calls
def test_failed_poll_records_no_duration(instrument_legacy, span_exporter, metric_points, retrieve, poll_interval):
    # The second request, the first poll, loses its connection; the create and later polls are recorded.
    client = _client(should_fail=_fail_nth_request(2))
    created = client.responses.create(model=MODEL, input="hello", background=True, max_output_tokens=16)
    with pytest.raises(openai.APIConnectionError):
        retrieve(client.responses, created.id)

    _assert_failed_poll_span_only(metric_points(), span_exporter)
    time.sleep(poll_interval)
    response = retrieve(client.responses, created.id)
    while response.status in ("queued", "in_progress"):
        time.sleep(poll_interval)
        response = retrieve(client.responses, created.id)
    assert response.status == "completed"
    _assert_success_metrics(metric_points(), span_exporter, time.time_ns(), response)


@pytest.mark.vcr
@pytest.mark.asyncio
@_retrieve_calls
async def test_async_failed_poll_records_no_duration(
    instrument_legacy, span_exporter, metric_points, retrieve, poll_interval
):
    client = _async_client(should_fail=_fail_nth_request(2))
    created = await client.responses.create(model=MODEL, input="hello", background=True, max_output_tokens=16)
    with pytest.raises(openai.APIConnectionError):
        await retrieve(client.responses, created.id)

    _assert_failed_poll_span_only(metric_points(), span_exporter)
    await asyncio.sleep(poll_interval)
    response = await retrieve(client.responses, created.id)
    while response.status in ("queued", "in_progress"):
        await asyncio.sleep(poll_interval)
        response = await retrieve(client.responses, created.id)
    assert response.status == "completed"
    _assert_success_metrics(metric_points(), span_exporter, time.time_ns(), response)


@pytest.mark.vcr
def test_background_stream_polled_here_records_duration(
    instrument_legacy, span_exporter, metric_points, poll_interval
):
    # The client leaves the background stream after its first event, while the response is still queued.
    client = _client()
    with client.responses.create(model=MODEL, input="hello", background=True, stream=True, max_output_tokens=16) as s:
        first = next(iter(s))
    assert first.type == "response.created"
    assert first.response.status in ("queued", "in_progress")
    assert not metric_points().get(Meters.LLM_OPERATION_DURATION)
    span_exporter.clear()

    response = _poll(client, first.response.id, poll_interval)
    assert response.status == "completed"
    _assert_success_metrics(metric_points(), span_exporter, time.time_ns(), response, stream=True)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_background_stream_polled_here_records_duration(
    instrument_legacy, span_exporter, metric_points, poll_interval
):
    client = _async_client()
    stream = await client.responses.create(
        model=MODEL, input="hello", background=True, stream=True, max_output_tokens=16
    )
    async with stream as s:
        first = await s.__aiter__().__anext__()
    assert first.type == "response.created"
    assert first.response.status in ("queued", "in_progress")
    assert not metric_points().get(Meters.LLM_OPERATION_DURATION)
    span_exporter.clear()

    response = await _async_poll(client, first.response.id, poll_interval)
    assert response.status == "completed"
    _assert_success_metrics(metric_points(), span_exporter, time.time_ns(), response, stream=True)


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


# Mocked: the API never answers 200 with a body that isn't JSON, so no recording can produce one.
@pytest.mark.parametrize("method, args, kwargs", _RAW_CALLS)
def test_responses_raw_unparseable_body_returns_untraced(
    instrument_legacy, span_exporter, metric_points, reported_exceptions, method, args, kwargs
):
    raw = _mock_client(_unparseable).responses.with_raw_response
    response = getattr(raw, method)(*args, **kwargs)

    _assert_raw_untraced(response, metric_points(), span_exporter)
    _assert_parse_failure_reported(reported_exceptions)


# Mocked: the API never answers 200 with a body that isn't JSON, so no recording can produce one.
@pytest.mark.asyncio
@pytest.mark.parametrize("method, args, kwargs", _RAW_CALLS)
async def test_async_responses_raw_unparseable_body_returns_untraced(
    instrument_legacy, span_exporter, metric_points, reported_exceptions, method, args, kwargs
):
    raw = _async_mock_client(_unparseable).responses.with_raw_response
    response = await getattr(raw, method)(*args, **kwargs)

    _assert_raw_untraced(response, metric_points(), span_exporter)
    _assert_parse_failure_reported(reported_exceptions)


def _raising_exception_logger(e):
    raise RuntimeError("exception_logger failed")


# Mocked: the API never answers 200 with a body that isn't JSON, so no recording can produce one.
@pytest.mark.parametrize("method, args, kwargs", _RAW_CALLS)
def test_responses_raw_unparseable_body_survives_failing_exception_logger(
    instrument_legacy, span_exporter, metric_points, monkeypatch, method, args, kwargs
):
    monkeypatch.setattr(Config, "exception_logger", _raising_exception_logger)
    raw = _mock_client(_unparseable).responses.with_raw_response
    response = getattr(raw, method)(*args, **kwargs)

    _assert_raw_untraced(response, metric_points(), span_exporter)


# Mocked: the API never answers 200 with a body that isn't JSON, so no recording can produce one.
@pytest.mark.asyncio
@pytest.mark.parametrize("method, args, kwargs", _RAW_CALLS)
async def test_async_responses_raw_unparseable_body_survives_failing_exception_logger(
    instrument_legacy, span_exporter, metric_points, monkeypatch, method, args, kwargs
):
    monkeypatch.setattr(Config, "exception_logger", _raising_exception_logger)
    raw = _async_mock_client(_unparseable).responses.with_raw_response
    response = await getattr(raw, method)(*args, **kwargs)

    _assert_raw_untraced(response, metric_points(), span_exporter)


# Mocked: the API answers a cancel after completion with 400 "Cannot cancel a completed response."
# (checked 2026-12-13); a cancel that races the finish and returns it completed can't be recorded on demand.
def test_cancel_of_finished_response_records_returned_usage(instrument_legacy, span_exporter, metric_points):
    # The response finished on the server just before the cancel, which returns it completed with usage.
    response_id, respond = _background("queued", "completed")
    client = _mock_client(respond)
    client.responses.create(model=MODEL, input="hello", background=True)
    response = client.responses.cancel(response_id)

    _assert_success_metrics(metric_points(), span_exporter, time.time_ns(), response)


# Mocked: see test_cancel_of_finished_response_records_returned_usage.
@pytest.mark.asyncio
async def test_async_cancel_of_finished_response_records_returned_usage(
    instrument_legacy, span_exporter, metric_points
):
    response_id, respond = _background("queued", "completed")
    client = _async_mock_client(respond)
    await client.responses.create(model=MODEL, input="hello", background=True)
    response = await client.responses.cancel(response_id)

    _assert_success_metrics(metric_points(), span_exporter, time.time_ns(), response)


@contextmanager
def _language_model_suppressed():
    token = context_api.attach(context_api.set_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, True))
    try:
        yield
    finally:
        context_api.detach(token)


@pytest.mark.vcr
def test_create_under_language_model_suppression_emits_nothing(instrument_legacy, span_exporter, metric_points):
    with _language_model_suppressed():
        response = _client().responses.create(model=MODEL, input="hello", max_output_tokens=16)

    assert response.output_text
    _assert_untraced(metric_points(), span_exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_create_under_language_model_suppression_emits_nothing(
    instrument_legacy, span_exporter, metric_points
):
    with _language_model_suppressed():
        response = await _async_client().responses.create(model=MODEL, input="hello", max_output_tokens=16)

    assert response.output_text
    _assert_untraced(metric_points(), span_exporter)


@pytest.mark.vcr
def test_parse_under_language_model_suppression_emits_nothing(instrument_legacy, span_exporter, metric_points):
    with _language_model_suppressed():
        response = _client().responses.parse(model=MODEL, input="Alice is 30", text_format=Person)

    assert response.output_parsed == Person(name="Alice", age=30)
    _assert_untraced(metric_points(), span_exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_parse_under_language_model_suppression_emits_nothing(
    instrument_legacy, span_exporter, metric_points
):
    with _language_model_suppressed():
        response = await _async_client().responses.parse(model=MODEL, input="Alice is 30", text_format=Person)

    assert response.output_parsed == Person(name="Alice", age=30)
    _assert_untraced(metric_points(), span_exporter)


@pytest.mark.vcr
def test_stream_under_language_model_suppression_emits_nothing(instrument_legacy, span_exporter, metric_points):
    with _language_model_suppressed():
        stream = _client().responses.create(model=MODEL, input="hello", stream=True, max_output_tokens=16)
        assert type(stream) is openai.Stream
        events = [event.type for event in stream]

    assert events[0] == "response.created"
    assert events[-1] == "response.completed"
    _assert_untraced(metric_points(), span_exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_stream_under_language_model_suppression_emits_nothing(
    instrument_legacy, span_exporter, metric_points
):
    with _language_model_suppressed():
        stream = await _async_client().responses.create(model=MODEL, input="hello", stream=True, max_output_tokens=16)
        assert type(stream) is openai.AsyncStream
        events = [event.type async for event in stream]

    assert events[0] == "response.created"
    assert events[-1] == "response.completed"
    _assert_untraced(metric_points(), span_exporter)


@pytest.mark.vcr
def test_poll_under_language_model_suppression_emits_nothing(
    instrument_legacy, span_exporter, metric_points, poll_interval
):
    client = _client()
    created = client.responses.create(model=MODEL, input="hello", background=True, max_output_tokens=16)  # tracked
    with _language_model_suppressed():
        assert _poll(client, created.id, poll_interval).status == "completed"

    _assert_untraced(metric_points(), span_exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_poll_under_language_model_suppression_emits_nothing(
    instrument_legacy, span_exporter, metric_points, poll_interval
):
    client = _async_client()
    created = await client.responses.create(model=MODEL, input="hello", background=True, max_output_tokens=16)
    with _language_model_suppressed():
        assert (await _async_poll(client, created.id, poll_interval)).status == "completed"

    _assert_untraced(metric_points(), span_exporter)


@pytest.mark.vcr
def test_cancel_under_language_model_suppression_emits_nothing(instrument_legacy, span_exporter, metric_points):
    client = _client()
    created = client.responses.create(model=MODEL, background=True, **_LONG_ANSWER)  # tracked
    with _language_model_suppressed():
        assert client.responses.cancel(created.id).status == "cancelled"

    _assert_untraced(metric_points(), span_exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_cancel_under_language_model_suppression_emits_nothing(
    instrument_legacy, span_exporter, metric_points
):
    client = _async_client()
    created = await client.responses.create(model=MODEL, background=True, **_LONG_ANSWER)
    with _language_model_suppressed():
        assert (await client.responses.cancel(created.id)).status == "cancelled"

    _assert_untraced(metric_points(), span_exporter)


def _assert_retrieve_span_only(points, span_exporter):
    # The retrieve holds no state for an id created under the key, so it traces like an untracked id.
    assert len(span_exporter.get_finished_spans()) == 1
    assert not points.get(Meters.LLM_OPERATION_DURATION)
    assert not points.get(Meters.LLM_TOKEN_USAGE)


@pytest.mark.vcr
def test_suppressed_background_create_then_poll_records_no_duration(
    instrument_legacy, span_exporter, metric_points, poll_interval
):
    client = _client()
    with _language_model_suppressed():
        created = client.responses.create(model=MODEL, input="hello", background=True, max_output_tokens=16)
    assert _poll(client, created.id, poll_interval).status == "completed"

    _assert_retrieve_span_only(metric_points(), span_exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_suppressed_background_create_then_poll_records_no_duration(
    instrument_legacy, span_exporter, metric_points, poll_interval
):
    client = _async_client()
    with _language_model_suppressed():
        created = await client.responses.create(model=MODEL, input="hello", background=True, max_output_tokens=16)
    assert (await _async_poll(client, created.id, poll_interval)).status == "completed"

    _assert_retrieve_span_only(metric_points(), span_exporter)
