import builtins
import json
from threading import Event

import pytest
from opentelemetry import context as context_api
from opentelemetry.sdk.trace import ConcurrentMultiSpanProcessor, TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from opentelemetry.instrumentation.pydantic_ai import (
    NativeRequestTracer,
    PydanticAIInstrumentor,
)
from opentelemetry.instrumentation.pydantic_ai.span_processor import (
    PYDANTIC_AI_SCOPE_NAME,
    PydanticAISpanProcessor,
)
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as GenAIAttributes
from opentelemetry.semconv_ai import (
    PYDANTIC_AI_NATIVE_REQUEST_CONTEXT_KEY,
    SpanAttributes,
    TraceloopSpanKindValues,
)


def _spans_by_op(spans, op_name):
    return [s for s in spans if s.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME) == op_name]


def _assert_run_content_policy(spans, prompt, completion, include_content):
    agent_span = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value)[0]
    chat_span = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.CHAT.value)[0]

    if include_content:
        assert prompt in str(chat_span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
        assert completion in str(chat_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
        assert prompt in str(agent_span.attributes["pydantic_ai.all_messages"])
        assert completion in str(agent_span.attributes["final_result"])
    else:
        exported_attributes = repr([dict(span.attributes) for span in spans])
        assert prompt not in exported_attributes
        assert completion not in exported_attributes


@pytest.fixture
def instrumentor(tracer_provider):
    inst = PydanticAIInstrumentor()
    inst.instrument(tracer_provider=tracer_provider)
    yield inst
    inst.uninstrument()


def test_basic_run_sync(instrumentor, span_exporter):
    agent = Agent(
        TestModel(custom_output_text="Hello sync!"),
        name="sync_agent",
        instructions="Be helpful.",
    )
    result = agent.run_sync("Hi!")
    assert result.output == "Hello sync!"

    spans = span_exporter.get_finished_spans()
    agent_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value)
    chat_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.CHAT.value)

    assert len(agent_spans) == 1
    assert len(chat_spans) == 1

    agent_span = agent_spans[0]
    assert agent_span.instrumentation_scope.name == PYDANTIC_AI_SCOPE_NAME
    assert agent_span.attributes[SpanAttributes.TRACELOOP_SPAN_KIND] == TraceloopSpanKindValues.AGENT.value
    assert agent_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "test"
    assert agent_span.attributes[GenAIAttributes.GEN_AI_AGENT_NAME] == "sync_agent"
    assert agent_span.attributes[SpanAttributes.TRACELOOP_ENTITY_NAME] == "sync_agent"
    assert agent_span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT] == "Hello sync!"

    in_tok = agent_span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
    out_tok = agent_span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
    assert agent_span.attributes[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS] == in_tok + out_tok

    chat_span = chat_spans[0]
    assert chat_span.parent.span_id == agent_span.context.span_id
    c_in = chat_span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
    c_out = chat_span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
    assert chat_span.attributes[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS] == c_in + c_out


@pytest.mark.asyncio
async def test_basic_run_async(instrumentor, span_exporter):
    agent = Agent(
        TestModel(custom_output_text="Hello async!"),
        name="async_agent",
    )
    result = await agent.run("Hello?")
    assert result.output == "Hello async!"

    spans = span_exporter.get_finished_spans()
    agent_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value)
    assert len(agent_spans) == 1
    assert agent_spans[0].attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT] == "Hello async!"


def test_enrichment_precedes_concurrent_export():
    export_finished = Event()

    class SnapshottingExporter(InMemorySpanExporter):
        def __init__(self):
            super().__init__()
            self.exported_attributes = []

        def export(self, spans):
            self.exported_attributes.extend(dict(span.attributes) for span in spans)
            export_finished.set()
            return super().export(spans)

    exporter = SnapshottingExporter()
    provider = TracerProvider(
        active_span_processor=ConcurrentMultiSpanProcessor(num_threads=2),
        shutdown_on_exit=False,
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    inst = PydanticAIInstrumentor()
    inst.instrument(tracer_provider=provider)

    original_on_end = inst._processor.on_end

    def wait_for_export(span):
        export_finished.wait(timeout=2)
        original_on_end(span)

    inst._processor.on_end = wait_for_export
    try:
        Agent(TestModel(custom_output_text="Concurrent export"), name="concurrent_agent").run_sync("Hi")
    finally:
        inst.uninstrument()
        provider.shutdown()

    chat_exports = [
        attributes
        for attributes in exporter.exported_attributes
        if attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME) == GenAIAttributes.GenAiOperationNameValues.CHAT.value
    ]
    assert len(chat_exports) == 1
    chat = chat_exports[0]
    assert chat[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS] == (
        chat[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] + chat[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
    )


def test_native_request_context_survives_sampled_out_span():
    provider = TracerProvider(sampler=ALWAYS_OFF, shutdown_on_exit=False)
    tracer = NativeRequestTracer(provider.get_tracer("pydantic-ai"))

    with tracer.start_as_current_span("chat gpt-4o-mini") as span:
        assert not span.is_recording()
        assert context_api.get_value(PYDANTIC_AI_NATIVE_REQUEST_CONTEXT_KEY) is True

    assert context_api.get_value(PYDANTIC_AI_NATIVE_REQUEST_CONTEXT_KEY) is None
    provider.shutdown()


def test_enrichment_restores_frozen_span_attributes(tracer_provider):
    tracer = tracer_provider.get_tracer(PYDANTIC_AI_SCOPE_NAME)
    span = tracer.start_span(
        "chat gpt-4o-mini",
        attributes={
            GenAIAttributes.GEN_AI_OPERATION_NAME: GenAIAttributes.GenAiOperationNameValues.CHAT.value,
            GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS: 3,
            GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS: 2,
        },
    )
    attributes = span._attributes
    attributes._immutable = True

    PydanticAISpanProcessor()._on_ending(span)

    assert attributes[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS] == 5
    assert attributes._immutable is True


@pytest.mark.asyncio
async def test_tools_run(instrumentor, span_exporter):
    agent = Agent(TestModel(), name="tool_agent", instructions="Use tools.")

    @agent.tool_plain
    def get_weather(city: str) -> str:
        """Get weather for a city."""
        return f"Sunny in {city}"

    await agent.run("Weather in Paris?")

    spans = span_exporter.get_finished_spans()
    agent_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value)
    tool_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.EXECUTE_TOOL.value)
    chat_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.CHAT.value)

    assert len(agent_spans) == 1
    assert len(tool_spans) == 1
    assert len(chat_spans) == 2

    tool_span = tool_spans[0]
    assert tool_span.parent.span_id == agent_spans[0].context.span_id
    assert tool_span.attributes[SpanAttributes.TRACELOOP_SPAN_KIND] == TraceloopSpanKindValues.TOOL.value
    assert tool_span.attributes[SpanAttributes.TRACELOOP_ENTITY_NAME] == "get_weather"
    assert SpanAttributes.TRACELOOP_ENTITY_INPUT in tool_span.attributes
    assert tool_span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT] == "Sunny in a"

    agent_span = agent_spans[0]
    assert agent_span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == sum(
        s.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] for s in chat_spans
    )
    assert agent_span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == sum(
        s.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] for s in chat_spans
    )


@pytest.mark.asyncio
async def test_structured_output(instrumentor, span_exporter):
    class Answer(BaseModel):
        value: int
        explanation: str

    agent = Agent(TestModel(), name="struct_agent", output_type=Answer)
    result = await agent.run("Give me an answer.")
    assert isinstance(result.output, Answer)

    spans = span_exporter.get_finished_spans()
    agent_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value)
    assert len(agent_spans) == 1

    output_attr = agent_spans[0].attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]
    parsed = json.loads(output_attr)
    assert "value" in parsed and "explanation" in parsed


@pytest.mark.asyncio
async def test_streaming_run(instrumentor, span_exporter):
    agent = Agent(TestModel(custom_output_text="Streaming output!"), name="stream_agent")
    async with agent.run_stream("Stream something") as response:
        text = await response.get_output()
    assert text == "Streaming output!"

    spans = span_exporter.get_finished_spans()
    agent_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value)
    chat_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.CHAT.value)

    assert len(agent_spans) == 1
    assert len(chat_spans) == 1
    assert agent_spans[0].attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT] == "Streaming output!"
    assert SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS in chat_spans[0].attributes


def test_no_content_capture(monkeypatch, tracer_provider, span_exporter):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    inst = PydanticAIInstrumentor()
    inst.instrument(tracer_provider=tracer_provider)
    try:
        agent = Agent(TestModel(custom_output_text="secret answer"), name="private_agent")
        agent.run_sync("secret prompt")
    finally:
        inst.uninstrument()

    spans = span_exporter.get_finished_spans()
    agent_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value)
    chat_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.CHAT.value)

    assert len(agent_spans) == 1
    assert SpanAttributes.TRACELOOP_ENTITY_OUTPUT not in agent_spans[0].attributes
    # pydantic-ai with include_content=False keeps structural message skeletons without content values.
    assert "secret prompt" not in str(chat_spans[0].attributes.get(GenAIAttributes.GEN_AI_INPUT_MESSAGES, ""))
    assert "secret answer" not in str(chat_spans[0].attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES, ""))
    assert "secret answer" not in str(dict(agent_spans[0].attributes))


@pytest.mark.parametrize(("initial_content", "run_content"), [(True, False), (False, True)])
def test_sync_run_uses_effective_content_policy(
    monkeypatch, tracer_provider, span_exporter, initial_content, run_content
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", str(initial_content).lower())
    prompt = "policy sync prompt"
    completion = "policy sync completion"
    inst = PydanticAIInstrumentor()
    inst.instrument(tracer_provider=tracer_provider)
    token = context_api.attach(context_api.set_value("override_enable_content_tracing", run_content))
    try:
        Agent(TestModel(custom_output_text=completion), name="policy_sync_agent").run_sync(prompt)
    finally:
        context_api.detach(token)
        inst.uninstrument()

    _assert_run_content_policy(span_exporter.get_finished_spans(), prompt, completion, run_content)


@pytest.mark.asyncio
@pytest.mark.parametrize(("initial_content", "run_content"), [(True, False), (False, True)])
async def test_async_run_uses_effective_content_policy(
    monkeypatch, tracer_provider, span_exporter, initial_content, run_content
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", str(initial_content).lower())
    prompt = "policy async prompt"
    completion = "policy async completion"
    inst = PydanticAIInstrumentor()
    inst.instrument(tracer_provider=tracer_provider)
    token = context_api.attach(context_api.set_value("override_enable_content_tracing", run_content))
    try:
        await Agent(TestModel(custom_output_text=completion), name="policy_async_agent").run(prompt)
    finally:
        context_api.detach(token)
        inst.uninstrument()

    _assert_run_content_policy(span_exporter.get_finished_spans(), prompt, completion, run_content)


@pytest.mark.parametrize("concurrent", [False, True])
@pytest.mark.parametrize("allow_content", [False, True])
def test_content_policy_survives_processor_dispatch(monkeypatch, concurrent, allow_content):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    exporter = InMemorySpanExporter()
    if concurrent:
        provider = TracerProvider(
            active_span_processor=ConcurrentMultiSpanProcessor(num_threads=2),
            shutdown_on_exit=False,
        )
    else:
        provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    inst = PydanticAIInstrumentor()
    inst.instrument(tracer_provider=provider)

    token = None
    if allow_content:
        token = context_api.attach(context_api.set_value("override_enable_content_tracing", True))
    try:
        agent = Agent(TestModel(custom_output_text="policy output"), name="policy_agent")

        @agent.tool_plain
        def get_weather(city: str) -> str:
            """Get weather for a city."""
            return "Sunny"

        result = agent.run_sync("Weather in Paris?")
        assert result.output == "policy output"
    finally:
        if token is not None:
            context_api.detach(token)
        inst.uninstrument()
        provider.shutdown()

    spans = exporter.get_finished_spans()
    agent_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value)
    tool_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.EXECUTE_TOOL.value)
    assert len(agent_spans) == 1
    assert len(tool_spans) == 1

    if allow_content:
        assert agent_spans[0].attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT] == "policy output"
        assert SpanAttributes.TRACELOOP_ENTITY_INPUT in tool_spans[0].attributes
        assert SpanAttributes.TRACELOOP_ENTITY_OUTPUT in tool_spans[0].attributes
    else:
        assert SpanAttributes.TRACELOOP_ENTITY_OUTPUT not in agent_spans[0].attributes
        assert SpanAttributes.TRACELOOP_ENTITY_INPUT not in tool_spans[0].attributes
        assert SpanAttributes.TRACELOOP_ENTITY_OUTPUT not in tool_spans[0].attributes


def test_idempotent_instrument(tracer_provider, span_exporter):
    inst = PydanticAIInstrumentor()
    inst.instrument(tracer_provider=tracer_provider)
    inst.instrument(tracer_provider=tracer_provider)
    try:
        processors = tracer_provider._active_span_processor._span_processors
        pydantic_processors = [p for p in processors if isinstance(p, PydanticAISpanProcessor)]
        assert len(pydantic_processors) == 1

        agent = Agent(TestModel(custom_output_text="once"), name="idem_agent")
        agent.run_sync("go")

        spans = span_exporter.get_finished_spans()
        agent_spans = _spans_by_op(spans, GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value)
        assert len(agent_spans) == 1
    finally:
        inst.uninstrument()


def test_fresh_constructors_preserve_instrumentation_state(tracer_provider):
    previous_setting = Agent._instrument_default
    Agent.instrument_all(True)
    try:
        PydanticAIInstrumentor().instrument(tracer_provider=tracer_provider)
        first_processor = PydanticAIInstrumentor()._processor
        assert first_processor is not None
        PydanticAIInstrumentor().uninstrument()

        assert Agent._instrument_default is True
        assert first_processor not in tracer_provider._active_span_processor._span_processors

        PydanticAIInstrumentor().instrument(tracer_provider=tracer_provider)
        pydantic_processors = [
            processor
            for processor in tracer_provider._active_span_processor._span_processors
            if isinstance(processor, PydanticAISpanProcessor)
        ]
        assert len(pydantic_processors) == 1
    finally:
        PydanticAIInstrumentor().uninstrument()
        Agent.instrument_all(previous_setting)


def test_uninstrument_removes_processor_and_disables_spans(tracer_provider, span_exporter):
    inst = PydanticAIInstrumentor()
    inst.instrument(tracer_provider=tracer_provider)

    agent = Agent(TestModel(custom_output_text="before"), name="uninst_agent")
    agent.run_sync("first")
    assert len(span_exporter.get_finished_spans()) == 2

    span_exporter.clear()
    inst.uninstrument()

    processors = tracer_provider._active_span_processor._span_processors
    assert not any(isinstance(p, PydanticAISpanProcessor) for p in processors)

    agent.run_sync("second")
    assert len(span_exporter.get_finished_spans()) == 0


def test_does_not_wrap_agent_entry_points(tracer_provider):
    before = {name: getattr(Agent, name) for name in ("run", "run_sync", "run_stream", "iter")}
    inst = PydanticAIInstrumentor()
    inst.instrument(tracer_provider=tracer_provider)
    try:
        for method_name, original in before.items():
            assert getattr(Agent, method_name) is original, f"Agent.{method_name} must not be wrapped"
    finally:
        inst.uninstrument()


def test_graceful_skip_when_pydantic_ai_instrumented_missing(monkeypatch, tracer_provider):
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "pydantic_ai.models.instrumented":
            raise ImportError("simulated old pydantic-ai")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    inst = PydanticAIInstrumentor()
    inst.instrument(tracer_provider=tracer_provider)
    try:
        assert inst._processor is None
    finally:
        inst.uninstrument()
