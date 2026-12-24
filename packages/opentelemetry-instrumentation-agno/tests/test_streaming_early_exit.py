"""A stream the caller stops reading early still ends its span, status Unset."""

import asyncio
import time

import pytest
from opentelemetry.instrumentation.agno.streaming import AgnoAsyncStream, AgnoStream
from opentelemetry.trace import StatusCode


def _events():
    yield "first"
    yield "second"


async def _aevents():
    yield "first"
    yield "second"


def test_sync_stream_break_ends_span(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("agno.agent.test")
    stream = AgnoStream(span, _events(), None, time.time())

    for _ in stream:
        break

    (finished,) = span_exporter.get_finished_spans()
    assert finished.name == "agno.agent.test"
    assert finished.status.status_code == StatusCode.UNSET


def test_sync_stream_close_ends_span(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("agno.agent.test")
    events = _events()
    stream = AgnoStream(span, events, None, time.time())

    next(stream)
    stream.close()

    (finished,) = span_exporter.get_finished_spans()
    assert finished.name == "agno.agent.test"
    assert finished.status.status_code == StatusCode.UNSET
    assert list(events) == []


@pytest.mark.asyncio
async def test_async_stream_aclose_ends_span(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("agno.agent.test")
    events = _aevents()
    stream = AgnoAsyncStream(span, events, None, time.time())

    await stream.__anext__()
    await stream.aclose()

    (finished,) = span_exporter.get_finished_spans()
    assert finished.name == "agno.agent.test"
    assert finished.status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
async def test_async_stream_break_ends_span(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("agno.agent.test")
    stream = AgnoAsyncStream(span, _aevents(), None, time.time())

    async for _ in stream:
        break
    # asyncio closes the abandoned async generator on a later loop iteration.
    for _ in range(3):
        await asyncio.sleep(0)

    (finished,) = span_exporter.get_finished_spans()
    assert finished.name == "agno.agent.test"
    assert finished.status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
async def test_async_stream_cancelled_task_ends_span(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("agno.agent.test")
    started = asyncio.Event()

    async def _stalled():
        yield "first"
        await asyncio.sleep(3600)
        yield "second"

    async def _consume():
        async for _ in AgnoAsyncStream(span, _stalled(), None, time.time()):
            started.set()

    task = asyncio.create_task(_consume())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    (finished,) = span_exporter.get_finished_spans()
    assert finished.name == "agno.agent.test"
    assert finished.status.status_code == StatusCode.UNSET


def test_sync_stream_read_to_end_leaves_status_unset(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("agno.agent.test")

    assert list(AgnoStream(span, _events(), None, time.time())) == ["first", "second"]

    (finished,) = span_exporter.get_finished_spans()
    assert finished.status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
async def test_async_stream_read_to_end_leaves_status_unset(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("agno.agent.test")

    events = [e async for e in AgnoAsyncStream(span, _aevents(), None, time.time())]

    assert events == ["first", "second"]
    (finished,) = span_exporter.get_finished_spans()
    assert finished.status.status_code == StatusCode.UNSET


def _duration_points(reader):
    return [
        point
        for resource_metrics in reader.get_metrics_data().resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
        for point in metric.data.data_points
    ]


def test_sync_stream_break_records_duration(
    tracer_provider, span_exporter, meter_provider, reader
):
    span = tracer_provider.get_tracer(__name__).start_span("agno.agent.test")
    histogram = meter_provider.get_meter(__name__).create_histogram("duration")
    stream = AgnoStream(
        span, _events(), None, time.time(), duration_histogram=histogram
    )

    for _ in stream:
        break

    assert [point.count for point in _duration_points(reader)] == [1]


@pytest.mark.asyncio
async def test_async_stream_break_records_duration(
    tracer_provider, span_exporter, meter_provider, reader
):
    span = tracer_provider.get_tracer(__name__).start_span("agno.agent.test")
    histogram = meter_provider.get_meter(__name__).create_histogram("duration")
    stream = AgnoAsyncStream(
        span, _aevents(), None, time.time(), duration_histogram=histogram
    )

    async for _ in stream:
        break
    for _ in range(3):
        await asyncio.sleep(0)

    assert [point.count for point in _duration_points(reader)] == [1]


def _failing_cleanup():
    try:
        yield "first"
    finally:
        raise RuntimeError("cleanup failed")


async def _afailing_cleanup():
    try:
        yield "first"
    finally:
        raise RuntimeError("cleanup failed")


def test_sync_stream_close_error_marks_span(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("agno.agent.test")
    stream = AgnoStream(span, _failing_cleanup(), None, time.time())

    next(stream)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        stream.close()

    (finished,) = span_exporter.get_finished_spans()
    assert finished.status.status_code == StatusCode.ERROR
    assert [e.name for e in finished.events] == ["exception"]


@pytest.mark.asyncio
async def test_async_stream_aclose_error_marks_span(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("agno.agent.test")
    stream = AgnoAsyncStream(span, _afailing_cleanup(), None, time.time())

    await stream.__anext__()
    with pytest.raises(RuntimeError, match="cleanup failed"):
        await stream.aclose()

    (finished,) = span_exporter.get_finished_spans()
    assert finished.status.status_code == StatusCode.ERROR
    assert [e.name for e in finished.events] == ["exception"]
