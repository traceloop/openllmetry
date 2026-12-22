"""Failed Agno operations record the exception type on their spans."""

import time
from types import SimpleNamespace

import pytest
from opentelemetry.instrumentation.agno import (
    _AgentARunWrapper,
    _AgentRunWrapper,
    _TeamARunWrapper,
    _TeamRunWrapper,
)
from opentelemetry.instrumentation.agno._tool_wrappers import (
    _FunctionCallAExecuteWrapper,
    _FunctionCallExecuteWrapper,
)
from opentelemetry.instrumentation.agno.streaming import AgnoAsyncStream, AgnoStream
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

AGENT = SimpleNamespace(name="TestAgent", model=SimpleNamespace(id="test-model"))
TEAM = SimpleNamespace(name="TestTeam")
TOOL = SimpleNamespace(
    function=SimpleNamespace(name="my_tool", description=None),
    arguments=None,
)


def _failing(error):
    def call(*args, **kwargs):
        raise error

    return call


def _failing_async(error):
    async def call(*args, **kwargs):
        raise error

    return call


def _assert_error_span(span_exporter, name, error_type):
    (span,) = span_exporter.get_finished_spans()
    assert span.name == name
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == error_type


def _call_ignoring_reraise(wrapper, *args, **kwargs):
    """Call a wrapper whose dont_throw decorator may or may not swallow the failure."""
    try:
        return wrapper(*args, **kwargs)
    except RuntimeError:
        return None


async def _acall_ignoring_reraise(wrapper, *args, **kwargs):
    try:
        return await wrapper(*args, **kwargs)
    except RuntimeError:
        return None


def test_agent_run_failure_records_error_type(tracer_provider, span_exporter):
    wrapper = _AgentRunWrapper(tracer_provider.get_tracer(__name__), None, None)
    _call_ignoring_reraise(wrapper, _failing(RuntimeError("boom")), AGENT, ("hello",), {})
    _assert_error_span(span_exporter, "TestAgent.agent", "RuntimeError")


def test_agent_run_stream_failure_records_error_type(tracer_provider, span_exporter):
    wrapper = _AgentRunWrapper(tracer_provider.get_tracer(__name__), None, None)
    _call_ignoring_reraise(wrapper, _failing(RuntimeError("boom")), AGENT, ("hello",), {"stream": True})
    _assert_error_span(span_exporter, "TestAgent.agent", "RuntimeError")


@pytest.mark.asyncio
async def test_agent_arun_failure_records_error_type(tracer_provider, span_exporter):
    wrapper = _AgentARunWrapper(tracer_provider.get_tracer(__name__), None, None)
    await _acall_ignoring_reraise(wrapper, _failing_async(RuntimeError("boom")), AGENT, ("hello",), {})
    _assert_error_span(span_exporter, "TestAgent.agent", "RuntimeError")


def test_agent_arun_stream_failure_records_error_type(tracer_provider, span_exporter):
    wrapper = _AgentARunWrapper(tracer_provider.get_tracer(__name__), None, None)
    _call_ignoring_reraise(wrapper, _failing(RuntimeError("boom")), AGENT, ("hello",), {"stream": True})
    _assert_error_span(span_exporter, "TestAgent.agent", "RuntimeError")


def test_team_run_failure_records_error_type(tracer_provider, span_exporter):
    wrapper = _TeamRunWrapper(tracer_provider.get_tracer(__name__), None, None)
    _call_ignoring_reraise(wrapper, _failing(RuntimeError("boom")), TEAM, ("hello",), {})
    _assert_error_span(span_exporter, "TestTeam.team", "RuntimeError")


@pytest.mark.asyncio
async def test_team_arun_failure_records_error_type(tracer_provider, span_exporter):
    wrapper = _TeamARunWrapper(tracer_provider.get_tracer(__name__), None, None)
    await _acall_ignoring_reraise(wrapper, _failing_async(RuntimeError("boom")), TEAM, ("hello",), {})
    _assert_error_span(span_exporter, "TestTeam.team", "RuntimeError")


def test_tool_execute_failure_records_error_type(tracer_provider, span_exporter):
    wrapper = _FunctionCallExecuteWrapper(tracer_provider.get_tracer(__name__), None, None)
    _call_ignoring_reraise(wrapper, _failing(RuntimeError("boom")), TOOL, (), {})
    _assert_error_span(span_exporter, "my_tool.tool", "RuntimeError")


@pytest.mark.asyncio
async def test_tool_aexecute_failure_records_error_type(tracer_provider, span_exporter):
    wrapper = _FunctionCallAExecuteWrapper(tracer_provider.get_tracer(__name__), None, None)
    await _acall_ignoring_reraise(wrapper, _failing_async(RuntimeError("boom")), TOOL, (), {})
    _assert_error_span(span_exporter, "my_tool.tool", "RuntimeError")


class _FailingIterator:
    def __iter__(self):
        return self

    def __next__(self):
        raise RuntimeError("boom")


class _FailingAsyncIterator:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise RuntimeError("boom")


def test_sync_stream_failure_records_error_type(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("test.stream")
    stream = AgnoStream(span, _FailingIterator(), None, time.time())
    with pytest.raises(RuntimeError):
        next(stream)
    _assert_error_span(span_exporter, "test.stream", "RuntimeError")


@pytest.mark.asyncio
async def test_async_stream_failure_records_error_type(tracer_provider, span_exporter):
    span = tracer_provider.get_tracer(__name__).start_span("test.async_stream")
    stream = AgnoAsyncStream(span, _FailingAsyncIterator(), None, time.time())
    with pytest.raises(RuntimeError):
        await stream.__anext__()
    _assert_error_span(span_exporter, "test.async_stream", "RuntimeError")
