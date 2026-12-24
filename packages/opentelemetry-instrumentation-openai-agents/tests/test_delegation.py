"""Opt-in delegation / authority attributes on agent and handoff spans."""

import asyncio
import contextvars

import pytest
from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

# Same key the opentelemetry.semconv_ai.delegation helper writes to. Set directly so
# the test also runs against semconv-ai releases that predate the helper.
DELEGATION_KEY = "traceloop.delegation"
DELEGATION = {
    "traceloop.delegation.root_principal": "user:42",
    "traceloop.delegation.chain_id": "dlg_7f3a",
    "traceloop.delegation.depth": 1,
    "traceloop.delegation.scope_hash": "sha256:" + "ab" * 32,
    "traceloop.delegation.actor": "agent:router",
    "traceloop.delegation.chain_hash": "sha256:" + "cd" * 32,
    "traceloop.delegation.parent_scope_hash": "sha256:" + "ef" * 32,
    "traceloop.delegation.credential_ref": "spiffe://example.org/agent/router",
}


class MockSpan:
    """Minimal stand-in for an Agents SDK span."""

    def __init__(self, span_data, trace_id="t1"):
        """Wrap ``span_data`` the way the SDK does."""
        self.span_data = span_data
        self.trace_id = trace_id
        self.error = None


@pytest.fixture
def processor_and_exporter():
    """Return a tracing processor wired to an in-memory exporter."""
    from opentelemetry.instrumentation.openai_agents._hooks import OpenTelemetryTracingProcessor

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return OpenTelemetryTracingProcessor(provider.get_tracer("test-delegation")), exporter


@pytest.fixture
def delegation_context():
    """Put the sample delegation attributes in the context for one test."""
    token = context_api.attach(context_api.set_value(DELEGATION_KEY, dict(DELEGATION)))
    yield
    context_api.detach(token)


@pytest.fixture(autouse=True)
def no_context_leaks():
    """Fail a test that leaves a span or a delegation current for the next test."""
    yield
    assert not trace_api.get_current_span().get_span_context().is_valid
    assert context_api.get_value(DELEGATION_KEY) is None
    assert context_api.get_value("traceloop.delegation.handoff_carrier") is None


def _delegation_attrs(span):
    """Return only the delegation attributes recorded on ``span``."""
    return {k: v for k, v in span.attributes.items() if k.startswith("traceloop.delegation.")}


def _run_handoff_flow(processor):
    """Simulate Triage handing off to Billing, which then calls a tool."""
    from agents import AgentSpanData, FunctionSpanData, HandoffSpanData

    triage = MockSpan(AgentSpanData(name="Triage", handoffs=["Billing"], tools=[], output_type=""))
    handoff = MockSpan(HandoffSpanData(from_agent="Triage", to_agent="Billing"))
    billing = MockSpan(AgentSpanData(name="Billing", handoffs=[], tools=[], output_type=""))
    tool = MockSpan(FunctionSpanData(name="refund", input="{}", output="ok"))
    for span in (triage, handoff):
        processor.on_span_start(span)
    processor.on_span_end(handoff)
    processor.on_span_end(triage)
    processor.on_span_start(billing)
    processor.on_span_start(tool)
    processor.on_span_end(tool)
    processor.on_span_end(billing)


def test_agent_and_handoff_spans_record_delegation(processor_and_exporter, delegation_context):
    """Agent and handoff spans carry the delegation attributes; tool spans don't."""
    processor, exporter = processor_and_exporter
    _run_handoff_flow(processor)

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert _delegation_attrs(spans["Triage.agent"]) == DELEGATION
    assert _delegation_attrs(spans["Billing.agent"]) == DELEGATION
    handoff = spans["Triage → Billing.handoff"]
    assert _delegation_attrs(handoff) == DELEGATION
    assert handoff.attributes["gen_ai.handoff.from_agent"] == "Triage"
    assert handoff.attributes["gen_ai.handoff.to_agent"] == "Billing"
    # Tool spans aren't stamped; they inherit the authority from their agent span.
    assert not _delegation_attrs(spans["refund.tool"])


def test_no_delegation_attributes_without_opt_in(processor_and_exporter):
    """Without opt-in no span carries delegation attributes."""
    processor, exporter = processor_and_exporter
    _run_handoff_flow(processor)

    spans = exporter.get_finished_spans()
    assert len(spans) == 4
    assert all(not _delegation_attrs(s) for s in spans)


def test_foreign_or_malformed_values_are_ignored(processor_and_exporter):
    """Foreign keys and non str/int values never reach the span."""
    from agents import AgentSpanData

    processor, exporter = processor_and_exporter
    value = {
        "traceloop.delegation.root_principal": "user:1",
        "authorization": "Bearer secret",
        "traceloop.delegation.depth": False,
        "traceloop.delegation.chain_id": ["x"],
    }
    token = context_api.attach(context_api.set_value(DELEGATION_KEY, value))
    try:
        span = MockSpan(AgentSpanData(name="A", handoffs=[], tools=[], output_type=""))
        processor.on_span_start(span)
        processor.on_span_end(span)
    finally:
        context_api.detach(token)

    (agent_span,) = exporter.get_finished_spans()
    assert _delegation_attrs(agent_span) == {"traceloop.delegation.root_principal": "user:1"}
    assert "authorization" not in agent_span.attributes


def test_credential_shaped_values_never_reach_the_span(processor_and_exporter):
    """Values that break the delegation contract are dropped before recording."""
    from agents import AgentSpanData

    processor, exporter = processor_and_exporter
    value = {
        "traceloop.delegation.root_principal": "user:1",
        "traceloop.delegation.chain_id": "Bearer secret",
        "traceloop.delegation.actor": "has whitespace",
        "traceloop.delegation.scope_hash": "crm:read",
        "traceloop.delegation.chain_hash": "sha256:" + "cd" * 32 + "\n",
        "traceloop.delegation.depth": -1,
        "traceloop.delegation.token": "unknown-name",
    }
    token = context_api.attach(context_api.set_value(DELEGATION_KEY, value))
    try:
        span = MockSpan(AgentSpanData(name="A", handoffs=[], tools=[], output_type=""))
        processor.on_span_start(span)
        processor.on_span_end(span)
    finally:
        context_api.detach(token)

    (agent_span,) = exporter.get_finished_spans()
    assert _delegation_attrs(agent_span) == {"traceloop.delegation.root_principal": "user:1"}


def test_nothing_recorded_without_a_valid_root_principal(processor_and_exporter):
    """A credential-shaped root principal drops the whole mapping."""
    from agents import AgentSpanData

    processor, exporter = processor_and_exporter
    value = {"traceloop.delegation.root_principal": "Bearer secret", "traceloop.delegation.depth": 1}
    token = context_api.attach(context_api.set_value(DELEGATION_KEY, value))
    try:
        span = MockSpan(AgentSpanData(name="A", handoffs=[], tools=[], output_type=""))
        processor.on_span_start(span)
        processor.on_span_end(span)
    finally:
        context_api.detach(token)

    (agent_span,) = exporter.get_finished_spans()
    assert not _delegation_attrs(agent_span)


def test_non_mapping_value_is_ignored(processor_and_exporter):
    """A non-mapping value under the context key is ignored."""
    from agents import AgentSpanData

    processor, exporter = processor_and_exporter
    token = context_api.attach(context_api.set_value(DELEGATION_KEY, "user:1"))
    try:
        span = MockSpan(AgentSpanData(name="A", handoffs=[], tools=[], output_type=""))
        processor.on_span_start(span)
        processor.on_span_end(span)
    finally:
        context_api.detach(token)

    (agent_span,) = exporter.get_finished_spans()
    assert not _delegation_attrs(agent_span)


# ---------------------------------------------------------------------------
# Narrowing the delegation inside an on_handoff callback that runs in its own
# asyncio task (the Agents SDK wraps handoff hooks with asyncio.gather /
# gather_with_cancel, i.e. one Task per coroutine). Per PEP 567 the Task works
# on a copy of the context, so the instrumentation has to carry the value over.
# ---------------------------------------------------------------------------

semconv_delegation = pytest.importorskip("opentelemetry.semconv_ai.delegation")

OUTER_SCOPE = semconv_delegation.hash_scope(["crm:read", "email:send", "billing:refund"])
NARROW_SCOPE = semconv_delegation.hash_scope(["billing:refund"])
OUTER = {
    "traceloop.delegation.root_principal": "user:42",
    "traceloop.delegation.chain_id": "dlg_7f3a",
    "traceloop.delegation.depth": 1,
    "traceloop.delegation.scope_hash": OUTER_SCOPE,
    "traceloop.delegation.actor": "agent:triage",
}
NARROWED = {
    "traceloop.delegation.root_principal": "user:42",
    "traceloop.delegation.chain_id": "dlg_7f3a",
    "traceloop.delegation.depth": 2,
    "traceloop.delegation.scope_hash": NARROW_SCOPE,
    "traceloop.delegation.parent_scope_hash": OUTER_SCOPE,
    "traceloop.delegation.actor": "agent:billing",
    "traceloop.delegation.credential_ref": "txn:billing-1",
}


def _outer_delegation():
    return semconv_delegation.delegation(
        "user:42", chain_id="dlg_7f3a", depth=1, scope_hash=OUTER_SCOPE, actor="agent:triage"
    )


def _attach_narrowed(scope_hash=NARROW_SCOPE, credential_ref="txn:billing-1"):
    """What an application's on_handoff hook does: attach a narrower grant (no detach)."""
    return semconv_delegation.attach_delegation(
        "user:42",
        chain_id="dlg_7f3a",
        depth=2,
        scope_hash=scope_hash,
        actor="agent:billing",
        credential_ref=credential_ref,
    )


async def _simulate_sdk_handoff(processor, hook, trace_id="t1", spawn=asyncio.ensure_future):
    """Drive the processor the way execute_handoffs does, with ``hook`` in a child Task.

    Triage runs, the handoff span opens in the run-loop task, the on_handoff hook
    runs as its own Task (``spawn``), the handoff and Triage spans end, then the
    Billing agent span starts back in the run-loop task and calls a tool.
    """
    from agents import AgentSpanData, FunctionSpanData, HandoffSpanData

    triage = MockSpan(AgentSpanData(name="Triage", handoffs=["Billing"], tools=[], output_type=""), trace_id)
    # The SDK opens the handoff span before it knows the target agent.
    handoff = MockSpan(HandoffSpanData(from_agent="Triage", to_agent=None), trace_id)
    billing = MockSpan(AgentSpanData(name="Billing", handoffs=[], tools=[], output_type=""), trace_id)
    tool = MockSpan(FunctionSpanData(name="refund", input="{}", output="ok"), trace_id)

    processor.on_span_start(triage)
    processor.on_span_start(handoff)
    handoff.span_data.to_agent = "Billing"
    await spawn(hook())
    processor.on_span_end(handoff)
    processor.on_span_end(triage)
    processor.on_span_start(billing)
    processor.on_span_start(tool)
    processor.on_span_end(tool)
    processor.on_span_end(billing)


@pytest.mark.asyncio
@pytest.mark.parametrize("spawn", [asyncio.ensure_future, asyncio.create_task])
async def test_delegation_narrowed_in_child_task_reaches_next_agent(processor_and_exporter, spawn):
    """A delegation attached in an on_handoff hook Task lands on the next agent's span."""
    processor, exporter = processor_and_exporter
    seen_in_hook = {}

    async def on_handoff():
        _attach_narrowed()
        seen_in_hook.update(semconv_delegation.get_delegation_attributes())

    with _outer_delegation():
        await _simulate_sdk_handoff(processor, on_handoff, spawn=spawn)
        # PEP 567: the hook's attach stayed in the child task's context copy.
        assert dict(semconv_delegation.get_delegation_attributes()) == OUTER

    assert seen_in_hook == NARROWED
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert _delegation_attrs(spans["Triage.agent"]) == OUTER
    # The handoff span records the authority in effect when the handoff started.
    (handoff_span,) = [s for name, s in spans.items() if name.endswith(".handoff")]
    assert _delegation_attrs(handoff_span) == OUTER
    assert _delegation_attrs(spans["Billing.agent"]) == NARROWED
    assert not _delegation_attrs(spans["refund.tool"])
    # Nothing is left behind for later agents or traces.
    assert processor._pending_delegations == {}
    assert processor._handoff_carriers == {}
    assert semconv_delegation.get_delegation_attributes() == {}


@pytest.mark.asyncio
async def test_without_narrowing_next_agent_keeps_outer_delegation(processor_and_exporter):
    """A hook that attaches nothing leaves the inherited delegation in place."""
    processor, exporter = processor_and_exporter

    async def on_handoff():
        return None

    with _outer_delegation():
        await _simulate_sdk_handoff(processor, on_handoff)

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert _delegation_attrs(spans["Billing.agent"]) == OUTER


@pytest.mark.asyncio
async def test_scoped_delegation_block_inside_hook_is_not_handed_off(processor_and_exporter):
    """A ``with delegation(...)`` block that ends inside the hook is withdrawn on exit."""
    processor, exporter = processor_and_exporter

    async def on_handoff():
        with semconv_delegation.delegation("user:42", actor="agent:scratch"):
            await asyncio.sleep(0)

    with _outer_delegation():
        await _simulate_sdk_handoff(processor, on_handoff)

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert _delegation_attrs(spans["Billing.agent"]) == OUTER


@pytest.mark.asyncio
async def test_handed_off_delegation_is_parent_of_the_next_hop(processor_and_exporter):
    """The narrowed value is current for the target agent, so its own handoffs chain from it."""
    from agents import AgentSpanData, HandoffSpanData

    processor, exporter = processor_and_exporter

    async def to_billing():
        _attach_narrowed()

    narrowest = semconv_delegation.hash_scope(["billing:refund:small"])

    async def to_refunds():
        semconv_delegation.attach_delegation("user:42", depth=3, scope_hash=narrowest, actor="agent:refunds")

    with _outer_delegation():
        await _simulate_sdk_handoff(processor, to_billing)
        # _simulate_sdk_handoff ended Billing; run a second hop Billing -> Refunds by hand.
        billing = MockSpan(AgentSpanData(name="Billing", handoffs=["Refunds"], tools=[], output_type=""))
        processor._pending_delegations[("t1", "Billing")] = dict(NARROWED)
        processor.on_span_start(billing)
        handoff = MockSpan(HandoffSpanData(from_agent="Billing", to_agent="Refunds"))
        processor.on_span_start(handoff)
        await asyncio.ensure_future(to_refunds())
        processor.on_span_end(handoff)
        processor.on_span_end(billing)
        refunds = MockSpan(AgentSpanData(name="Refunds", handoffs=[], tools=[], output_type=""))
        processor.on_span_start(refunds)
        processor.on_span_end(refunds)

    spans = [s for s in exporter.get_finished_spans() if s.name == "Billing → Refunds.handoff"]
    assert _delegation_attrs(spans[0]) == NARROWED
    (refunds_span,) = [s for s in exporter.get_finished_spans() if s.name == "Refunds.agent"]
    assert _delegation_attrs(refunds_span) == {
        "traceloop.delegation.root_principal": "user:42",
        "traceloop.delegation.depth": 3,
        "traceloop.delegation.scope_hash": narrowest,
        "traceloop.delegation.parent_scope_hash": NARROW_SCOPE,
        "traceloop.delegation.actor": "agent:refunds",
    }


@pytest.mark.asyncio
async def test_concurrent_traces_never_see_each_others_narrowing(processor_and_exporter):
    """Two runs handing off to the same agent concurrently keep their own values."""
    processor, exporter = processor_and_exporter
    scope_a = semconv_delegation.hash_scope(["a"])
    scope_b = semconv_delegation.hash_scope(["b"])
    both_attached = asyncio.Event()
    attached = []

    def hook(scope_hash, credential_ref):
        async def on_handoff():
            _attach_narrowed(scope_hash=scope_hash, credential_ref=credential_ref)
            attached.append(credential_ref)
            if len(attached) == 2:
                both_attached.set()
            await both_attached.wait()  # interleave the two handoffs

        return on_handoff

    async def run(trace_id, root, scope_hash, credential_ref):
        with semconv_delegation.delegation(root, scope_hash=OUTER_SCOPE):
            await _simulate_sdk_handoff(processor, hook(scope_hash, credential_ref), trace_id=trace_id)

    await asyncio.gather(
        run("trace-a", "user:a", scope_a, "txn:a"),
        run("trace-b", "user:b", scope_b, "txn:b"),
    )

    billing = {
        s.attributes["traceloop.delegation.credential_ref"]: _delegation_attrs(s)
        for s in exporter.get_finished_spans()
        if s.name == "Billing.agent"
    }
    assert billing["txn:a"]["traceloop.delegation.scope_hash"] == scope_a
    assert billing["txn:b"]["traceloop.delegation.scope_hash"] == scope_b
    assert set(billing) == {"txn:a", "txn:b"}
    assert processor._pending_delegations == {}


def test_overlapping_handoffs_to_the_same_agent_in_one_trace_are_dropped(processor_and_exporter):
    """When two pending values compete for one agent, neither is attributed."""
    from agents import AgentSpanData, HandoffSpanData

    processor, exporter = processor_and_exporter

    def handoff_and_narrow(credential_ref):
        # Like a hook, attach and never detach; run in a context copy so nothing leaks.
        handoff = MockSpan(HandoffSpanData(from_agent="Triage", to_agent="Billing"))
        processor.on_span_start(handoff)
        _attach_narrowed(credential_ref=credential_ref)
        processor.on_span_end(handoff)

    with _outer_delegation():
        for credential_ref in ("txn:1", "txn:2"):
            contextvars.copy_context().run(handoff_and_narrow, credential_ref)
        billing = MockSpan(AgentSpanData(name="Billing", handoffs=[], tools=[], output_type=""))
        processor.on_span_start(billing)
        processor.on_span_end(billing)

    (billing_span,) = [s for s in exporter.get_finished_spans() if s.name == "Billing.agent"]
    assert _delegation_attrs(billing_span) == OUTER


def test_attach_after_the_handoff_ended_is_ignored(processor_and_exporter):
    """A task that outlives the handoff can't change the next agent's authority."""
    from agents import HandoffSpanData

    processor, _ = processor_and_exporter
    handoff = MockSpan(HandoffSpanData(from_agent="Triage", to_agent="Billing"))
    processor.on_span_start(handoff)
    carrier = context_api.get_value("traceloop.delegation.handoff_carrier")
    processor.on_span_end(handoff)
    carrier.record(object(), dict(NARROWED))
    assert processor._pending_delegations == {}
    assert carrier.close() == {}


def test_pending_delegation_is_dropped_when_its_trace_ends(processor_and_exporter):
    """A narrowed value whose target never started does not outlive the trace."""
    from agents import HandoffSpanData

    processor, _ = processor_and_exporter

    class Trace:
        trace_id = "t1"

    processor.on_trace_start(Trace())

    def handoff_and_narrow():
        handoff = MockSpan(HandoffSpanData(from_agent="Triage", to_agent="Billing"))
        processor.on_span_start(handoff)
        _attach_narrowed()
        processor.on_span_end(handoff)

    contextvars.copy_context().run(handoff_and_narrow)
    assert ("t1", "Billing") in processor._pending_delegations
    processor.on_trace_end(Trace())
    assert processor._pending_delegations == {}


def test_carrier_validates_what_it_hands_off():
    """A value reported to the carrier passes the delegation contract before use."""
    from opentelemetry.instrumentation.openai_agents.utils import DelegationHandoffCarrier

    carrier = DelegationHandoffCarrier()
    carrier.record(object(), {"traceloop.delegation.root_principal": "user:1", "authorization": "Bearer x"})
    assert carrier.close() == {"traceloop.delegation.root_principal": "user:1"}

    carrier = DelegationHandoffCarrier()
    carrier.record(object(), {"traceloop.delegation.root_principal": "Bearer secret"})
    assert carrier.close() == {}


# ---------------------------------------------------------------------------
# End to end through Runner.run with a scripted model: the hook really runs in
# the SDK's own child Task.
# ---------------------------------------------------------------------------


def _scripted_model(outputs):
    """Return an Agents SDK Model that replays ``outputs`` one turn at a time."""
    from agents.items import ModelResponse
    from agents.models.interface import Model
    from agents.usage import Usage

    class ScriptedModel(Model):
        def __init__(self):
            self._outputs = list(outputs)

        async def get_response(self, *args, **kwargs):
            return ModelResponse(output=[self._outputs.pop(0)], usage=Usage(), response_id=None)

        def stream_response(self, *args, **kwargs):  # pragma: no cover - not used
            raise NotImplementedError

    return ScriptedModel()


def _transfer_call(tool_name):
    """A model output item that calls the handoff tool ``tool_name``."""
    from openai.types.responses import ResponseFunctionToolCall

    return ResponseFunctionToolCall(
        id="fc_1", call_id="call_1", name=tool_name, arguments="{}", type="function_call", status="completed"
    )


def _handoff_agents(on_handoff=None):
    """Return (Triage, Billing) agents whose scripted models hand off and then reply."""
    from agents import Agent, handoff
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    reply = ResponseOutputMessage(
        id="msg_1",
        content=[ResponseOutputText(text="Refund issued.", type="output_text", annotations=[])],
        role="assistant",
        status="completed",
        type="message",
    )
    billing = Agent(name="Billing", instructions="Refunds.", model=_scripted_model([reply]))
    to_billing = handoff(billing, on_handoff=on_handoff) if on_handoff else handoff(billing)
    triage = Agent(
        name="Triage",
        instructions="Route.",
        handoffs=[to_billing],
        model=_scripted_model([_transfer_call(to_billing.tool_name)]),
    )
    return triage, billing


def _run_spans(exporter):
    return {s.name: s for s in exporter.get_finished_spans()}


@pytest.mark.asyncio
async def test_runner_run_hooks_on_handoff_narrowing_reaches_next_agent(exporter):
    """RunHooks.on_handoff (run by the SDK in its own Task) narrows the next agent's delegation."""
    from agents import RunHooks, Runner

    hook_tasks = []

    class Hooks(RunHooks):
        async def on_handoff(self, context, from_agent, to_agent):
            hook_tasks.append(asyncio.current_task())
            _attach_narrowed()

    triage, _ = _handoff_agents()
    with _outer_delegation():
        runner_task = asyncio.current_task()
        result = await Runner.run(triage, "Refund order 1234", hooks=Hooks())
        assert dict(semconv_delegation.get_delegation_attributes()) == OUTER

    assert result.final_output == "Refund issued."
    # The hook really ran in a different Task than the run loop.
    assert hook_tasks and hook_tasks[0] is not runner_task
    spans = _run_spans(exporter)
    assert _delegation_attrs(spans["Triage.agent"]) == OUTER
    assert _delegation_attrs(spans["Billing.agent"]) == NARROWED
    handoff_span = next(s for name, s in spans.items() if name.endswith(".handoff"))
    assert _delegation_attrs(handoff_span) == OUTER
    assert not _delegation_attrs(spans["Agent Workflow"])


@pytest.mark.asyncio
async def test_runner_agent_hooks_on_handoff_narrowing_reaches_next_agent(exporter):
    """AgentHooks.on_handoff (also run in its own Task) narrows the next agent's delegation."""
    from agents import AgentHooks, Runner

    class TriageHooks(AgentHooks):
        async def on_handoff(self, context, agent, source):
            _attach_narrowed()

    triage, _ = _handoff_agents()
    # execute_handoffs calls AgentHooks.on_handoff on the agent handing off.
    triage.hooks = TriageHooks()
    with _outer_delegation():
        await Runner.run(triage, "Refund order 1234")

    spans = _run_spans(exporter)
    assert _delegation_attrs(spans["Triage.agent"]) == OUTER
    assert _delegation_attrs(spans["Billing.agent"]) == NARROWED


@pytest.mark.asyncio
async def test_runner_handoff_on_handoff_callback_narrowing_reaches_next_agent(exporter):
    """The handoff(on_handoff=...) callback (run inline by the SDK) is covered too."""
    from agents import Runner

    def on_handoff(ctx):
        _attach_narrowed()

    triage, _ = _handoff_agents(on_handoff=on_handoff)
    with _outer_delegation():
        await Runner.run(triage, "Refund order 1234")

    spans = _run_spans(exporter)
    assert _delegation_attrs(spans["Billing.agent"]) == NARROWED


@pytest.mark.asyncio
async def test_concurrent_runner_runs_keep_their_own_narrowing(exporter):
    """Concurrent runs (separate traces) never pick up each other's narrowed delegation."""
    from agents import RunHooks, Runner

    class Hooks(RunHooks):
        def __init__(self, credential_ref):
            self.credential_ref = credential_ref

        async def on_handoff(self, context, from_agent, to_agent):
            await asyncio.sleep(0)
            _attach_narrowed(credential_ref=self.credential_ref)

    async def run(root, credential_ref):
        triage, _ = _handoff_agents()
        with semconv_delegation.delegation(root, scope_hash=OUTER_SCOPE):
            await Runner.run(triage, "Refund", hooks=Hooks(credential_ref))

    await asyncio.gather(run("user:a", "txn:a"), run("user:b", "txn:b"), run("user:c", "txn:c"))

    billing_spans = [s for s in exporter.get_finished_spans() if s.name == "Billing.agent"]
    assert sorted(s.attributes["traceloop.delegation.credential_ref"] for s in billing_spans) == [
        "txn:a",
        "txn:b",
        "txn:c",
    ]
    for span in billing_spans:
        assert span.attributes["traceloop.delegation.scope_hash"] == NARROW_SCOPE
        assert span.attributes["traceloop.delegation.parent_scope_hash"] == OUTER_SCOPE
