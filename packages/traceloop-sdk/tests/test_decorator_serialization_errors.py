"""Serialization errors in @task/@workflow input/output must never reach the caller.

JSONEncoder.default calls an object's own .json()/to_json()/dict(), which can raise
anything (e.g. JSONDecodeError for an httpx.Response(204)), and json.dumps raises
ValueError for circular structures. The decorated function must still run, its span
must still be ended, and only the input/output attribute is omitted.
"""

import json

import pytest
from opentelemetry import trace
from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.trace.status import StatusCode

from traceloop.sdk.decorators import task, workflow


class _EmptyBodyResponse:
    """Mimics an HTTP response with an empty body: .json() raises JSONDecodeError."""

    status_code = 204

    def json(self):
        return json.loads("")


def _circular():
    cycle = []
    cycle.append(cycle)
    return cycle


@pytest.fixture(params=["json_decode_error", "circular"])
def unserializable(request):
    return _EmptyBodyResponse() if request.param == "json_decode_error" else _circular()


@task(name="sibling")
def sibling():
    trace.get_tracer(__name__).start_span("sibling.child").end()


def _assert_sibling_clean(by_name):
    child = by_name["sibling.child"].attributes
    assert SpanAttributes.TRACELOOP_WORKFLOW_NAME not in child
    assert child[SpanAttributes.TRACELOOP_ENTITY_PATH] == "sibling"


def _spans(exporter):
    return {span.name: span for span in exporter.get_finished_spans()}


def test_sync_unserializable_input_runs_function(exporter, unserializable):
    @workflow(name="wf")
    def wf(value):
        return "ran"

    assert wf(unserializable) == "ran"
    sibling()

    by_name = _spans(exporter)
    span = by_name["wf.workflow"]
    assert span.status.status_code == StatusCode.UNSET
    assert SpanAttributes.TRACELOOP_ENTITY_INPUT not in span.attributes
    assert span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT] == '"ran"'
    _assert_sibling_clean(by_name)


def test_sync_unserializable_output_returns_result(exporter, unserializable):
    @task(name="produce")
    def produce():
        return unserializable

    assert produce() is unserializable
    sibling()

    by_name = _spans(exporter)
    span = by_name["produce.task"]
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT] == (
        '{"args": [], "kwargs": {}}'
    )
    assert SpanAttributes.TRACELOOP_ENTITY_OUTPUT not in span.attributes
    _assert_sibling_clean(by_name)


def test_sync_unserializable_input_user_exception_propagates(exporter, unserializable):
    @task(name="fails")
    def fails(value):
        raise RuntimeError("user failure")

    with pytest.raises(RuntimeError, match="user failure"):
        fails(unserializable)

    span = _spans(exporter)["fails.task"]
    assert span.status.status_code == StatusCode.ERROR
    assert SpanAttributes.TRACELOOP_ENTITY_INPUT not in span.attributes
    assert [e.attributes["exception.type"] for e in span.events] == ["RuntimeError"]


@pytest.mark.asyncio
async def test_async_unserializable_input_runs_function(exporter, unserializable):
    @workflow(name="wf")
    async def wf(value):
        return "ran"

    assert await wf(unserializable) == "ran"
    sibling()

    by_name = _spans(exporter)
    span = by_name["wf.workflow"]
    assert span.status.status_code == StatusCode.UNSET
    assert SpanAttributes.TRACELOOP_ENTITY_INPUT not in span.attributes
    assert span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT] == '"ran"'
    _assert_sibling_clean(by_name)


@pytest.mark.asyncio
async def test_async_unserializable_input_user_exception_propagates(
    exporter, unserializable
):
    @task(name="fails")
    async def fails(value):
        raise RuntimeError("user failure")

    with pytest.raises(RuntimeError, match="user failure"):
        await fails(unserializable)

    span = _spans(exporter)["fails.task"]
    assert span.status.status_code == StatusCode.ERROR
    assert SpanAttributes.TRACELOOP_ENTITY_INPUT not in span.attributes
    assert [e.attributes["exception.type"] for e in span.events] == ["RuntimeError"]


@pytest.mark.asyncio
async def test_async_unserializable_output_returns_result(exporter, unserializable):
    @task(name="produce")
    async def produce():
        return unserializable

    assert await produce() is unserializable
    sibling()

    by_name = _spans(exporter)
    span = by_name["produce.task"]
    assert span.status.status_code == StatusCode.UNSET
    assert not span.events
    assert span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT] == (
        '{"args": [], "kwargs": {}}'
    )
    assert SpanAttributes.TRACELOOP_ENTITY_OUTPUT not in span.attributes
    _assert_sibling_clean(by_name)


def test_sync_generator_unserializable_input_yields(exporter, unserializable):
    @task(name="gen")
    def gen(value):
        yield 1
        yield 2

    assert list(gen(unserializable)) == [1, 2]
    sibling()

    by_name = _spans(exporter)
    span = by_name["gen.task"]
    assert span.status.status_code == StatusCode.UNSET
    assert SpanAttributes.TRACELOOP_ENTITY_INPUT not in span.attributes
    _assert_sibling_clean(by_name)


@pytest.mark.asyncio
async def test_async_generator_unserializable_input_yields(exporter, unserializable):
    @workflow(name="agen")
    async def agen(value):
        yield 1
        yield 2

    assert [item async for item in agen(unserializable)] == [1, 2]
    sibling()

    by_name = _spans(exporter)
    span = by_name["agen.workflow"]
    assert span.status.status_code == StatusCode.UNSET
    assert SpanAttributes.TRACELOOP_ENTITY_INPUT not in span.attributes
    _assert_sibling_clean(by_name)
