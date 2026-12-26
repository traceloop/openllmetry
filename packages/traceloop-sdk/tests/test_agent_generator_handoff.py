from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from traceloop.sdk.decorators import agent, task


@task(name="read_size")
def read_size(path):
    return path.stat().st_size


def assert_handoff(exporter, caller):
    tool, owner = exporter.get_finished_spans()
    assert tool.parent.span_id == owner.context.span_id
    assert owner.status.status_code != StatusCode.ERROR
    assert trace.get_current_span() is caller


@pytest.mark.parametrize("start_after_error", [True, False])
def test_rejected_initial_send_leaves_the_agent_ready(exporter, start_after_error):
    @agent(name="reader")
    def reader():
        yield Path.cwd()

    caller = trace.get_current_span()
    stream = reader()
    with pytest.raises(TypeError):
        stream.send(Path(__file__))
    assert not exporter.get_finished_spans()
    if start_after_error:
        assert next(stream) == Path.cwd()

    stream.close()
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code != StatusCode.ERROR
    assert trace.get_current_span() is caller


def test_agent_can_yield_after_an_explicit_generator_exit(exporter):
    @agent(name="reader")
    def reader():
        try:
            yield Path.cwd()
        except GeneratorExit:
            yield read_size(Path(__file__))

    caller = trace.get_current_span()
    stream = reader()
    assert next(stream) == Path.cwd()
    assert stream.throw(GeneratorExit()) == Path(__file__).stat().st_size
    stream.close()
    assert_handoff(exporter, caller)


@pytest.mark.asyncio
async def test_async_agent_can_yield_after_an_explicit_generator_exit(exporter):
    @agent(name="reader")
    async def reader():
        try:
            yield Path.cwd()
        except GeneratorExit:
            yield read_size(Path(__file__))

    caller = trace.get_current_span()
    stream = reader()
    assert await anext(stream) == Path.cwd()
    assert await stream.athrow(GeneratorExit()) == Path(__file__).stat().st_size
    await stream.aclose()
    assert_handoff(exporter, caller)


def test_agent_receives_the_callers_file_and_handles_a_retry(exporter):
    @agent(name="reader")
    def reader():
        try:
            path = yield Path.cwd()
        except OSError:
            path = yield Path(__file__).parent
        yield read_size(path)

    caller = trace.get_current_span()
    stream = reader()
    assert next(stream) == Path.cwd()
    assert trace.get_current_span() is caller
    with pytest.raises(OSError) as error:
        (Path(__file__) / "child").stat()
    assert stream.throw(error.value) == Path(__file__).parent
    assert stream.send(Path(__file__)) == Path(__file__).stat().st_size
    stream.close()
    assert_handoff(exporter, caller)


@pytest.mark.asyncio
async def test_async_agent_receives_the_callers_file_and_handles_a_retry(exporter):
    @agent(name="reader")
    async def reader():
        try:
            path = yield Path.cwd()
        except OSError:
            path = yield Path(__file__).parent
        yield read_size(path)

    caller = trace.get_current_span()
    stream = reader()
    assert await anext(stream) == Path.cwd()
    assert trace.get_current_span() is caller
    with pytest.raises(OSError) as error:
        (Path(__file__) / "child").stat()
    assert await stream.athrow(error.value) == Path(__file__).parent
    assert await stream.asend(Path(__file__)) == Path(__file__).stat().st_size
    await stream.aclose()
    assert_handoff(exporter, caller)
