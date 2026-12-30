"""Regression tests for gen_ai.agent.name / entity_path leaking across entities.

The @agent / @workflow / @task decorators wrote the entity name (and TASK/TOOL
entity path) into the OTel context with `attach()` but discarded the returned
token, so the value was never detached when the decorated function returned.
The innermost entity's name then stuck on the context and got stamped onto
every span that started afterwards in the same trace -- including spans
belonging to the *parent* entity.

The tests are grouped as:
  * leak reproducers -- fail before the fix, pass after (nested/sibling/async,
    plus a context-level check and a re-entry check);
  * guardrails -- pass before AND after, to catch over-detaching or blanking a
    name mid-unit.

See packages/sample-app/sample_app/faithfulness_traces/BUG_agent_name_leak.md
(shapes Q and T) for the discovery fixtures.
"""

import asyncio

import pytest
from opentelemetry import context as context_api, trace
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_AGENT_NAME,
)
from opentelemetry.semconv_ai import SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, SpanAttributes

from traceloop.sdk.decorators import agent, task, workflow


def _make_child_span(name: str) -> None:
    """Create and immediately end a manual span, simulating a child LLM call.

    A real instrumented LLM span reads gen_ai.agent.name off the context at the
    moment it starts, which is exactly what this stand-in does.
    """
    tracer = trace.get_tracer(__name__)
    with tracer.start_as_current_span(name):
        pass


def test_nested_agent_name_does_not_leak_to_parent_terminal_span(exporter):
    """shape_Q: an orchestrator's terminal span keeps the orchestrator's name.

    research_lead (agent)
      child.plan           -> research_lead
      fact_checker (agent)
        child.subagent     -> fact_checker
      child.terminal       -> research_lead  (leaks to fact_checker before the fix)
    """

    @agent(name="fact_checker")
    def fact_checker_agent():
        _make_child_span("child.subagent")

    @agent(name="research_lead")
    def research_lead():
        _make_child_span("child.plan")       # own work, before nesting
        fact_checker_agent()
        _make_child_span("child.terminal")   # own work, after the sub-agent returned

    research_lead()

    by_name = {span.name: span for span in exporter.get_finished_spans()}

    assert by_name["child.plan"].attributes[GEN_AI_AGENT_NAME] == "research_lead"
    assert by_name["child.subagent"].attributes[GEN_AI_AGENT_NAME] == "fact_checker"
    # The crux: the parent's terminal span must NOT inherit the sub-agent's name.
    assert by_name["child.terminal"].attributes[GEN_AI_AGENT_NAME] == "research_lead"


# --- Broader leak reproducers (also failed before the fix) --------------------


def test_sibling_agents_names_do_not_leak(exporter):
    """shape_T: after a worker agent returns, the orchestrator's own span is clean.

    trip_orchestrator (agent)
      weather_agent (agent)
        weather.child   -> weather_agent
      synthesis         -> trip_orchestrator  (leaked to weather_agent before the fix)
    """

    @agent(name="weather_agent")
    def weather_agent():
        _make_child_span("weather.child")

    @agent(name="trip_orchestrator")
    def trip_orchestrator():
        weather_agent()
        _make_child_span("synthesis")  # orchestrator's own work, after worker returned

    trip_orchestrator()

    by_name = {span.name: span for span in exporter.get_finished_spans()}

    assert by_name["weather.child"].attributes[GEN_AI_AGENT_NAME] == "weather_agent"
    assert by_name["synthesis"].attributes[GEN_AI_AGENT_NAME] == "trip_orchestrator"


@pytest.mark.asyncio
async def test_cancelled_sync_agent_restores_parent_context(exporter):
    future = asyncio.get_running_loop().create_future()
    future.cancel()

    @agent(name="lookup")
    def lookup():
        return future.result()

    with trace.get_tracer(__name__).start_as_current_span("parent") as parent:
        with pytest.raises(asyncio.CancelledError):
            lookup()
        _make_child_span("sibling")

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert "lookup.agent" in spans
    assert spans["sibling"].parent.span_id == parent.get_span_context().span_id
    assert GEN_AI_AGENT_NAME not in spans["sibling"].attributes


@pytest.mark.asyncio
async def test_async_nested_agent_name_does_not_leak(exporter):
    """The async @agent path must scope names the same way the sync path does."""

    @agent(name="inner")
    async def inner_agent():
        _make_child_span("async.inner.child")

    @agent(name="outer")
    async def outer_agent():
        await inner_agent()
        _make_child_span("async.outer.terminal")

    await outer_agent()

    by_name = {span.name: span for span in exporter.get_finished_spans()}

    assert by_name["async.inner.child"].attributes[GEN_AI_AGENT_NAME] == "inner"
    assert by_name["async.outer.terminal"].attributes[GEN_AI_AGENT_NAME] == "outer"


def test_agent_name_cleared_after_bare_agent_returns(exporter):
    """Root cause at the context level: the name is gone once the agent returns,
    so a standalone @task that runs afterwards carries no agent name (#4378)."""

    @agent(name="solo")
    def solo_agent():
        _make_child_span("solo.child")

    @task(name="standalone_task")
    def standalone_task():
        pass

    solo_agent()

    # Back at the top level nothing should still be attached.
    assert context_api.get_value("agent_name") is None
    standalone_task()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert by_name["solo.child"].attributes[GEN_AI_AGENT_NAME] == "solo"
    assert GEN_AI_AGENT_NAME not in by_name["standalone_task.task"].attributes


@pytest.mark.asyncio
async def test_async_agent_name_cleared_after_bare_agent_returns(exporter):
    """Async version: a standalone async @task after a bare async @agent (#4378)."""

    @agent(name="solo")
    async def solo_agent():
        _make_child_span("solo.child")

    @task(name="standalone_task")
    async def standalone_task():
        pass

    await solo_agent()

    assert context_api.get_value("agent_name") is None
    await standalone_task()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert by_name["solo.child"].attributes[GEN_AI_AGENT_NAME] == "solo"
    assert GEN_AI_AGENT_NAME not in by_name["standalone_task.task"].attributes


def test_reentering_same_parent_restores_its_name_between_children(exporter):
    """Deep re-entry: the parent's name is restored between two nested calls.

    outer (agent)
      inner_a (agent)      inner_a.child   -> inner_a
      between              -> outer   (must be restored, not stuck on inner_a)
      inner_b (agent)      inner_b.child   -> inner_b
      after                -> outer   (must be restored, not stuck on inner_b)
    """

    @agent(name="inner_a")
    def inner_a():
        _make_child_span("inner_a.child")

    @agent(name="inner_b")
    def inner_b():
        _make_child_span("inner_b.child")

    @agent(name="outer")
    def outer():
        inner_a()
        _make_child_span("between")
        inner_b()
        _make_child_span("after")

    outer()

    by_name = {span.name: span for span in exporter.get_finished_spans()}

    assert by_name["inner_a.child"].attributes[GEN_AI_AGENT_NAME] == "inner_a"
    assert by_name["between"].attributes[GEN_AI_AGENT_NAME] == "outer"
    assert by_name["inner_b.child"].attributes[GEN_AI_AGENT_NAME] == "inner_b"
    assert by_name["after"].attributes[GEN_AI_AGENT_NAME] == "outer"


# --- Guardrails: passed before the fix and must keep passing ------------------


def test_flat_single_agent_labels_child(exporter):
    """Simplest happy path: a lone agent's child span is labeled correctly."""

    @agent(name="assistant")
    def assistant():
        _make_child_span("llm.call")

    assistant()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert by_name["llm.call"].attributes[GEN_AI_AGENT_NAME] == "assistant"


def test_agent_inside_workflow_keeps_both_names(exporter):
    """The token-detach fix must not disturb workflow_name propagation.

    A child span inside @agent-inside-@workflow must carry BOTH the enclosing
    workflow name and the agent name.
    """

    @agent(name="planner")
    def planner_agent():
        _make_child_span("child.llm")

    @workflow(name="rag")
    def rag_workflow():
        planner_agent()

    rag_workflow()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    child = by_name["child.llm"]

    assert child.attributes[SpanAttributes.TRACELOOP_WORKFLOW_NAME] == "rag"
    assert child.attributes[GEN_AI_AGENT_NAME] == "planner"


def test_sibling_task_entity_path_does_not_leak(exporter):
    """entity_path (the other affected setter) is scoped per task subtree."""

    @task(name="child_a")
    def child_a():
        _make_child_span("a.child")

    @task(name="child_b")
    def child_b():
        _make_child_span("b.child")

    @workflow(name="parent")
    def parent():
        child_a()
        child_b()

    parent()

    by_name = {span.name: span for span in exporter.get_finished_spans()}

    # A task's child span sees the task's own chained path. (The task's own span
    # does not, because its entity_path is attached after the span starts, so we
    # assert on the child spans, which is where a leak would show.)
    assert by_name["a.child"].attributes[SpanAttributes.TRACELOOP_ENTITY_PATH] == "child_a"
    # The crux: child_a's path must not leak onto child_b's subtree.
    assert by_name["b.child"].attributes[SpanAttributes.TRACELOOP_ENTITY_PATH] == "child_b"


# --- Generator cleanup paths (the most reworked part of the fix) --------------


def test_sync_generator_agent_name_does_not_leak_after_exhaustion(exporter):
    """A @agent generator's name is detached in _handle_generator's finally.

    We probe two ways, because a following @agent would mask a leak by attaching its
    own name on top:
      1. a plain child span created AFTER exhaustion must carry no agent name;
      2. the context value itself must be cleared.
    """

    @agent(name="streamer")
    def streaming_agent():
        _make_child_span("stream.child")
        yield 1
        yield 2

    # Fully consume the generator so its finally-block cleanup runs.
    assert list(streaming_agent()) == [1, 2]

    # Context value must be gone once the generator is exhausted.
    assert context_api.get_value("agent_name") is None

    # A plain span created afterwards (no @agent to mask a leak) must be unnamed.
    _make_child_span("after.plain")

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert "streamer.agent" in by_name, "agent span never ended"
    assert by_name["stream.child"].attributes[GEN_AI_AGENT_NAME] == "streamer"
    assert GEN_AI_AGENT_NAME not in by_name["after.plain"].attributes


@pytest.mark.asyncio
async def test_async_generator_agent_name_does_not_leak_after_exhaustion(exporter):
    """Same scoping guarantee for the async-generator path (_ahandle_generator)."""

    @agent(name="astreamer")
    async def streaming_agent():
        _make_child_span("astream.child")
        yield 1
        yield 2

    collected = [item async for item in streaming_agent()]
    assert collected == [1, 2]

    assert context_api.get_value("agent_name") is None

    _make_child_span("aafter.plain")

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert "astreamer.agent" in by_name, "agent span never ended"
    assert by_name["astream.child"].attributes[GEN_AI_AGENT_NAME] == "astreamer"
    assert GEN_AI_AGENT_NAME not in by_name["aafter.plain"].attributes


def test_generator_span_not_current_after_exhaustion(exporter):
    """_handle_generator attaches the entity context (SPAN_KEY included) only while
    the generator body runs, so the generator's span is current inside the body
    and is not left current afterwards.
    """

    seen_in_body = []

    @task(name="gen_task")
    def gen_task():
        seen_in_body.append(trace.get_current_span().get_span_context().span_id)
        yield 1
        seen_in_body.append(trace.get_current_span().get_span_context().span_id)
        yield 2

    assert list(gen_task()) == [1, 2]
    current_after = trace.get_current_span().get_span_context().span_id

    # A plain span created afterwards must NOT be parented to the generator.
    _make_child_span("after.plain")

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    gen_span_id = by_name["gen_task.task"].get_span_context().span_id
    # While the body runs, on every step, the generator's span is the current one.
    assert seen_in_body == [gen_span_id, gen_span_id]
    assert current_after != gen_span_id, (
        "generator span is still current after exhaustion"
    )
    after = by_name["after.plain"]
    after_parent_id = after.parent.span_id if after.parent else None
    assert after_parent_id != gen_span_id, (
        "plain span after generator exhaustion is mis-parented to the generator span"
    )


@pytest.mark.asyncio
async def test_async_generator_early_exit_is_clean_under_aclosing(exporter):
    """Abandoning an async-gen @agent is only deterministic under `aclosing()`.

    `async_gen_wrap` closes the inner generator in a finally, so an explicit close
    ends the span and detaches the tokens on the caller's context. A bare `break`
    cannot get this guarantee: Python defers finalizing the wrapper to the event
    loop, so the detach runs against the finalizer's own contextvars copy and the
    caller's context keeps the name. `aclosing()` is the documented workaround.
    """
    import contextlib

    @agent(name="early_exit")
    async def streaming_agent():
        yield 1
        yield 2

    async with contextlib.aclosing(streaming_agent()) as gen:
        async for _ in gen:
            break

    assert context_api.get_value("agent_name") is None

    _make_child_span("after.aclosing")
    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert "early_exit.agent" in by_name, "agent span never ended"
    assert GEN_AI_AGENT_NAME not in by_name["after.aclosing"].attributes


def _assert_cleanup_ran_inside_agent_span(by_name, agent_span_name, cleanup_span_name, agent_name):
    agent_span = by_name[agent_span_name]
    cleanup = by_name[cleanup_span_name]
    assert cleanup.attributes[GEN_AI_AGENT_NAME] == agent_name
    assert cleanup.parent.span_id == agent_span.get_span_context().span_id
    # The user's cleanup finished before the agent span ended.
    assert cleanup.end_time <= agent_span.end_time


def test_sync_generator_agent_name_detached_after_close(exporter):
    """An explicit close() after one item closes the user's generator inside the
    agent span, then ends the span and leaves the caller's context clean."""

    @agent(name="streamer")
    def streaming_agent():
        try:
            yield 1
            yield 2
        finally:
            _make_child_span("streamer.cleanup")

    @task(name="after_close")
    def task_after_close():
        pass

    gen = streaming_agent()
    assert next(gen) == 1
    gen.close()

    assert context_api.get_value("agent_name") is None
    task_after_close()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert "streamer.agent" in by_name, "agent span never ended"
    _assert_cleanup_ran_inside_agent_span(by_name, "streamer.agent", "streamer.cleanup", "streamer")
    assert GEN_AI_AGENT_NAME not in by_name["after_close.task"].attributes


@pytest.mark.asyncio
async def test_async_generator_agent_cleanup_runs_inside_agent_span(exporter):
    """Async version: aclose() after one item runs the user's cleanup inside the
    agent span, before the span ends."""

    @agent(name="astreamer")
    async def streaming_agent():
        try:
            yield 1
            yield 2
        finally:
            _make_child_span("astreamer.cleanup")

    gen = streaming_agent()
    assert await gen.__anext__() == 1
    await gen.aclose()

    assert context_api.get_value("agent_name") is None

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert "astreamer.agent" in by_name, "agent span never ended"
    _assert_cleanup_ran_inside_agent_span(by_name, "astreamer.agent", "astreamer.cleanup", "astreamer")


def test_sync_generator_agent_closed_before_first_item_does_not_leak(exporter):
    """Closing or dropping a generator @agent before its first item must not leave
    its name on the caller's context."""

    @agent(name="never_started")
    def streaming_agent():
        yield 1

    @task(name="after_unstarted")
    def task_after_unstarted():
        pass

    streaming_agent().close()
    dropped = streaming_agent()
    del dropped

    assert context_api.get_value("agent_name") is None
    task_after_unstarted()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert GEN_AI_AGENT_NAME not in by_name["after_unstarted.task"].attributes


@pytest.mark.asyncio
async def test_async_generator_agent_closed_before_first_item_does_not_leak(exporter):
    """Async version: aclose() before the first item leaves the context clean."""

    @agent(name="never_started")
    async def streaming_agent():
        yield 1

    @task(name="after_unstarted")
    async def task_after_unstarted():
        pass

    await streaming_agent().aclose()

    assert context_api.get_value("agent_name") is None
    await task_after_unstarted()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert GEN_AI_AGENT_NAME not in by_name["after_unstarted.task"].attributes


def test_two_open_generator_agents_keep_their_own_names(exporter):
    """Two generator @agents created up front, then consumed one after the other
    and interleaved: each body sees its own name and neither name leaks."""

    @agent(name="agent_a")
    def agent_a():
        _make_child_span("a.step1")
        yield 1
        _make_child_span("a.step2")
        yield 2

    @agent(name="agent_b")
    def agent_b():
        _make_child_span("b.step1")
        yield 1
        _make_child_span("b.step2")
        yield 2

    @task(name="after_both")
    def task_after_both():
        pass

    # Consumed one after the other (the reported case).
    a, b = agent_a(), agent_b()
    assert list(a) == [1, 2]
    assert list(b) == [1, 2]
    assert context_api.get_value("agent_name") is None

    # Interleaved steps.
    a, b = agent_a(), agent_b()
    next(a)
    next(b)
    assert list(a) == [2]
    assert list(b) == [2]
    assert context_api.get_value("agent_name") is None

    task_after_both()

    spans = exporter.get_finished_spans()
    for span in spans:
        if span.name.startswith("a.step"):
            assert span.attributes[GEN_AI_AGENT_NAME] == "agent_a"
        elif span.name.startswith("b.step"):
            assert span.attributes[GEN_AI_AGENT_NAME] == "agent_b"
    assert sum(span.name.endswith(".step2") for span in spans) == 4
    after = next(span for span in spans if span.name == "after_both.task")
    assert GEN_AI_AGENT_NAME not in after.attributes


@pytest.mark.asyncio
async def test_async_two_open_generator_agents_keep_their_own_names(exporter):
    """Async version: two generator @agents created up front, consumed in turn."""

    @agent(name="agent_a")
    async def agent_a():
        _make_child_span("a.step")
        yield 1

    @agent(name="agent_b")
    async def agent_b():
        _make_child_span("b.step")
        yield 1

    a, b = agent_a(), agent_b()
    assert [item async for item in a] == [1]
    assert [item async for item in b] == [1]

    assert context_api.get_value("agent_name") is None

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert by_name["a.step"].attributes[GEN_AI_AGENT_NAME] == "agent_a"
    assert by_name["b.step"].attributes[GEN_AI_AGENT_NAME] == "agent_b"


def test_sync_generator_agent_iterated_in_fresh_context_copies(exporter):
    """Each next() runs in a fresh copy of the caller's context, as Starlette's
    iterate_in_threadpool does for a sync StreamingResponse. Every step of the
    body must still run inside the agent span and carry the agent name."""
    import contextvars

    @agent(name="streamer")
    def streaming_agent():
        _make_child_span("step1")
        yield 1
        _make_child_span("step2")
        yield 2

    base = contextvars.copy_context()
    gen = base.run(streaming_agent)
    items = []
    while True:
        try:
            items.append(base.copy().run(next, gen))
        except StopIteration:
            break

    assert items == [1, 2]
    by_name = {span.name: span for span in exporter.get_finished_spans()}
    agent_span_id = by_name["streamer.agent"].get_span_context().span_id
    for step in ("step1", "step2"):
        assert by_name[step].attributes[GEN_AI_AGENT_NAME] == "streamer"
        assert by_name[step].parent.span_id == agent_span_id


# --- Issue #4378: @task spans after a completed @agent ------------------------


def test_sibling_task_after_agent_in_workflow_has_no_agent_name(exporter):
    """A sibling @task after an @agent keeps the workflow name, not the agent name."""

    @agent(name="planner")
    def planner_agent():
        _make_child_span("planner.child")

    @task(name="after_agent")
    def task_after_agent():
        pass

    @workflow(name="rag")
    def rag_workflow():
        planner_agent()
        task_after_agent()

    rag_workflow()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    after = by_name["after_agent.task"]

    assert by_name["planner.child"].attributes[GEN_AI_AGENT_NAME] == "planner"
    assert after.attributes[SpanAttributes.TRACELOOP_WORKFLOW_NAME] == "rag"
    assert GEN_AI_AGENT_NAME not in after.attributes


@pytest.mark.asyncio
async def test_async_sibling_task_after_agent_in_workflow_has_no_agent_name(exporter):
    """Async version of the issue's workflow reproduction."""

    @agent(name="planner")
    async def planner_agent():
        _make_child_span("planner.child")

    @task(name="after_agent")
    async def task_after_agent():
        pass

    @workflow(name="rag")
    async def rag_workflow():
        await planner_agent()
        await task_after_agent()

    await rag_workflow()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    after = by_name["after_agent.task"]

    assert by_name["planner.child"].attributes[GEN_AI_AGENT_NAME] == "planner"
    assert after.attributes[SpanAttributes.TRACELOOP_WORKFLOW_NAME] == "rag"
    assert GEN_AI_AGENT_NAME not in after.attributes


class _AgentError(Exception):
    pass


def test_agent_name_detached_after_agent_raises(exporter):
    """The error exit detaches the agent name before re-raising."""

    @agent(name="failing")
    def failing_agent():
        raise _AgentError("boom")

    @task(name="after_error")
    def task_after_error():
        pass

    with pytest.raises(_AgentError, match="boom"):
        failing_agent()

    assert context_api.get_value("agent_name") is None
    task_after_error()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert by_name["failing.agent"].status.status_code == trace.StatusCode.ERROR
    assert GEN_AI_AGENT_NAME not in by_name["after_error.task"].attributes


@pytest.mark.asyncio
async def test_async_agent_name_detached_after_agent_raises(exporter):
    """The async error exit detaches the agent name before re-raising."""

    @agent(name="failing")
    async def failing_agent():
        raise _AgentError("boom")

    @task(name="after_error")
    async def task_after_error():
        pass

    with pytest.raises(_AgentError, match="boom"):
        await failing_agent()

    assert context_api.get_value("agent_name") is None
    await task_after_error()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert by_name["failing.agent"].status.status_code == trace.StatusCode.ERROR
    assert GEN_AI_AGENT_NAME not in by_name["after_error.task"].attributes


def test_agent_name_detached_after_generator_agent_raises(exporter):
    """A @agent generator that raises mid-iteration hits _handle_generator's
    except branch: the span is marked ERROR and the agent name is detached."""

    @agent(name="failing_stream")
    def failing_stream():
        yield 1
        raise _AgentError("boom")

    @task(name="after_stream_error")
    def task_after_stream_error():
        pass

    gen = failing_stream()
    assert next(gen) == 1
    with pytest.raises(_AgentError, match="boom"):
        next(gen)

    assert context_api.get_value("agent_name") is None
    task_after_stream_error()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert by_name["failing_stream.agent"].status.status_code == trace.StatusCode.ERROR
    assert GEN_AI_AGENT_NAME not in by_name["after_stream_error.task"].attributes


@pytest.mark.asyncio
async def test_async_agent_name_detached_after_generator_agent_raises(exporter):
    """Async version: _ahandle_generator's except branch marks the span ERROR and
    detaches the agent name."""

    @agent(name="failing_stream")
    async def failing_stream():
        yield 1
        raise _AgentError("boom")

    @task(name="after_stream_error")
    async def task_after_stream_error():
        pass

    gen = failing_stream()
    assert await gen.__anext__() == 1
    with pytest.raises(_AgentError, match="boom"):
        await gen.__anext__()

    assert context_api.get_value("agent_name") is None
    await task_after_stream_error()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert by_name["failing_stream.agent"].status.status_code == trace.StatusCode.ERROR
    assert GEN_AI_AGENT_NAME not in by_name["after_stream_error.task"].attributes


# --- Context set inside a generator step, and set by the caller between steps --


def test_sync_generator_keeps_context_set_by_its_body_across_yield(exporter):
    """Context the generator body attaches (association properties, a span that
    stays open across a ``yield``) is still current when the body resumes."""
    from traceloop.sdk import Traceloop

    tracer = trace.get_tracer(__name__)

    @agent(name="streamer")
    def streaming_agent():
        Traceloop.set_association_properties({"user_id": "u-1"})
        with tracer.start_as_current_span("nested"):
            yield 1
            _make_child_span("after_yield")
        yield 2

    assert list(streaming_agent()) == [1, 2]
    assert context_api.get_value("agent_name") is None
    assert context_api.get_value("association_properties") is None

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    after_yield = by_name["after_yield"]
    assert after_yield.parent.span_id == by_name["nested"].get_span_context().span_id
    assert after_yield.attributes[GEN_AI_AGENT_NAME] == "streamer"
    assert (
        after_yield.attributes[f"{SpanAttributes.TRACELOOP_ASSOCIATION_PROPERTIES}.user_id"]
        == "u-1"
    )


@pytest.mark.asyncio
async def test_async_generator_keeps_context_set_by_its_body_across_yield(exporter):
    """Async version: body-attached context survives a ``yield``."""
    from traceloop.sdk import Traceloop

    tracer = trace.get_tracer(__name__)

    @agent(name="astreamer")
    async def streaming_agent():
        Traceloop.set_association_properties({"user_id": "u-1"})
        with tracer.start_as_current_span("nested"):
            yield 1
            _make_child_span("after_yield")
        yield 2

    assert [item async for item in streaming_agent()] == [1, 2]
    assert context_api.get_value("agent_name") is None
    assert context_api.get_value("association_properties") is None

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    after_yield = by_name["after_yield"]
    assert after_yield.parent.span_id == by_name["nested"].get_span_context().span_id
    assert after_yield.attributes[GEN_AI_AGENT_NAME] == "astreamer"
    assert (
        after_yield.attributes[f"{SpanAttributes.TRACELOOP_ASSOCIATION_PROPERTIES}.user_id"]
        == "u-1"
    )


def _suppressed_step(seen):
    seen.append(
        (
            context_api.get_value(context_api._SUPPRESS_INSTRUMENTATION_KEY),
            context_api.get_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY),
        )
    )


def _suppress():
    ctx = context_api.set_value(context_api._SUPPRESS_INSTRUMENTATION_KEY, True)
    ctx = context_api.set_value(SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY, True, ctx)
    return context_api.attach(ctx)


def test_sync_generator_sees_suppression_set_after_it_was_created(exporter):
    """Suppression the caller sets between creating the generator and a step is
    visible to that step only."""
    seen = []

    @agent(name="streamer")
    def streaming_agent():
        _suppressed_step(seen)
        yield 1
        _suppressed_step(seen)
        yield 2

    gen = streaming_agent()
    token = _suppress()
    assert next(gen) == 1
    context_api.detach(token)
    assert next(gen) == 2
    gen.close()

    assert seen == [(True, True), (None, None)]


@pytest.mark.asyncio
async def test_async_generator_sees_suppression_set_after_it_was_created(exporter):
    """Async version: caller-set suppression is visible to that step only."""
    seen = []

    @agent(name="astreamer")
    async def streaming_agent():
        _suppressed_step(seen)
        yield 1
        _suppressed_step(seen)
        yield 2

    gen = streaming_agent()
    assert await gen.__anext__() == 1
    token = _suppress()
    assert await gen.__anext__() == 2
    context_api.detach(token)
    await gen.aclose()

    assert seen == [(None, None), (True, True)]


@pytest.mark.asyncio
async def test_async_generator_agents_interleaved_in_one_task(exporter):
    """Two async generator @agents stepped alternately in the same task: each
    step sees its own agent, and the caller's context is clean between steps."""

    @agent(name="agent_a")
    async def agent_a():
        _make_child_span("a.step1")
        yield 1
        _make_child_span("a.step2")
        yield 2

    @agent(name="agent_b")
    async def agent_b():
        _make_child_span("b.step1")
        yield 1
        _make_child_span("b.step2")
        yield 2

    @task(name="after_both")
    async def task_after_both():
        pass

    a, b = agent_a(), agent_b()
    for gen in (a, b, a, b):
        await gen.__anext__()
        assert context_api.get_value("agent_name") is None
    for gen in (a, b):
        with pytest.raises(StopAsyncIteration):
            await gen.__anext__()
    assert context_api.get_value("agent_name") is None
    await task_after_both()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    for step in ("a.step1", "a.step2"):
        assert by_name[step].attributes[GEN_AI_AGENT_NAME] == "agent_a"
        assert by_name[step].parent.span_id == by_name["agent_a.agent"].get_span_context().span_id
    for step in ("b.step1", "b.step2"):
        assert by_name[step].attributes[GEN_AI_AGENT_NAME] == "agent_b"
        assert by_name[step].parent.span_id == by_name["agent_b.agent"].get_span_context().span_id
    assert GEN_AI_AGENT_NAME not in by_name["after_both.task"].attributes


# --- Span lifecycle edge cases -------------------------------------------------


def test_sync_generator_agent_span_ends_when_closed_or_dropped_unstarted(exporter):
    """The sync agent span starts at call time, so closing or dropping the
    generator before its first item must still end it."""

    @agent(name="never_started")
    def streaming_agent():
        yield 1

    streaming_agent().close()
    assert [span.name for span in exporter.get_finished_spans()] == ["never_started.agent"]

    exporter.clear()
    dropped = streaming_agent()
    del dropped
    assert [span.name for span in exporter.get_finished_spans()] == ["never_started.agent"]


def test_sync_generator_cleanup_error_is_recorded(exporter):
    """An exception raised by the generator's own cleanup on close() is recorded
    on the agent span and re-raised."""

    @agent(name="bad_cleanup")
    def streaming_agent():
        try:
            yield 1
            yield 2
        finally:
            raise _AgentError("cleanup failed")

    gen = streaming_agent()
    assert next(gen) == 1
    with pytest.raises(_AgentError, match="cleanup failed"):
        gen.close()

    assert context_api.get_value("agent_name") is None
    span = next(s for s in exporter.get_finished_spans() if s.name == "bad_cleanup.agent")
    assert span.status.status_code == trace.StatusCode.ERROR
    assert any(event.name == "exception" for event in span.events)


@pytest.mark.asyncio
async def test_async_generator_cleanup_error_is_recorded(exporter):
    """Async version: an exception raised by the generator's cleanup on aclose()
    is recorded on the agent span and re-raised."""

    @agent(name="bad_cleanup")
    async def streaming_agent():
        try:
            yield 1
            yield 2
        finally:
            raise _AgentError("cleanup failed")

    gen = streaming_agent()
    assert await gen.__anext__() == 1
    with pytest.raises(_AgentError, match="cleanup failed"):
        await gen.aclose()

    assert context_api.get_value("agent_name") is None
    span = next(s for s in exporter.get_finished_spans() if s.name == "bad_cleanup.agent")
    assert span.status.status_code == trace.StatusCode.ERROR
    assert any(event.name == "exception" for event in span.events)


@pytest.mark.asyncio
async def test_async_generator_agent_abandoned_without_aclose_does_not_leak(exporter):
    """Breaking out of an async generator @agent without aclose() leaves the
    caller's context clean: nothing stays attached between steps."""

    @agent(name="abandoned")
    async def streaming_agent():
        yield 1
        yield 2

    @task(name="after_abandon")
    async def task_after_abandon():
        pass

    async for _ in streaming_agent():
        break

    assert context_api.get_value("agent_name") is None
    await task_after_abandon()

    by_name = {span.name: span for span in exporter.get_finished_spans()}
    assert GEN_AI_AGENT_NAME not in by_name["after_abandon.task"].attributes
