import pytest
from textwrap import dedent
from types import SimpleNamespace
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.team import Team
from opentelemetry.instrumentation.agno import _TeamARunWrapper, _TeamRunWrapper
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import SpanAttributes, TraceloopSpanKindValues


@pytest.mark.vcr
def test_team_discussion(instrument, span_exporter, reader):
    """Test team with multiple agents having a discussion."""
    technical_expert = Agent(
        name="TechnicalExpert",
        role="Technical perspective",
        model=OpenAIChat(id="gpt-4o-mini"),
        add_name_to_context=True,
        instructions=dedent("""
        Provide technical perspective. Keep responses brief.
        """),
    )

    business_expert = Agent(
        name="BusinessExpert",
        role="Business perspective",
        model=OpenAIChat(id="gpt-4o-mini"),
        add_name_to_context=True,
        instructions=dedent("""
        Provide business perspective. Keep responses brief.
        """),
    )

    discussion_team = Team(
        name="DiscussionTeam",
        delegate_to_all_members=True,
        model=OpenAIChat(id="gpt-4o-mini"),
        members=[technical_expert, business_expert],
        instructions=[
            "Gather perspectives from all members.",
            "Provide a brief synthesis.",
        ],
        markdown=True,
    )

    discussion_team.run("Should we use microservices? Brief answer only.")

    spans = span_exporter.get_finished_spans()
    assert len(spans) >= 1

    team_span = spans[-1]
    assert team_span.name == "DiscussionTeam.team"
    assert team_span.attributes.get(GenAIAttributes.GEN_AI_SYSTEM) == "agno"


@pytest.mark.vcr
def test_team_basic(instrument, span_exporter, reader):
    """Test basic team functionality."""
    agent1 = Agent(
        name="Agent1",
        model=OpenAIChat(id="gpt-4o-mini"),
        description="First agent",
    )

    agent2 = Agent(
        name="Agent2",
        model=OpenAIChat(id="gpt-4o-mini"),
        description="Second agent",
    )

    team = Team(
        name="BasicTeam",
        members=[agent1, agent2],
        model=OpenAIChat(id="gpt-4o-mini"),
    )

    team.run("What is 1 + 1?")

    spans = span_exporter.get_finished_spans()
    assert len(spans) >= 1

    team_span = spans[-1]
    assert team_span.name == "BasicTeam.team"
    assert team_span.attributes.get(GenAIAttributes.GEN_AI_SYSTEM) == "agno"


def _team_events(words):
    return [SimpleNamespace(event="TeamRunContent", content=word) for word in words]


async def _async_iter(items):
    for item in items:
        yield item


def _team_wrapper(wrapper_cls, tracer_provider, meter_provider):
    meter = meter_provider.get_meter("test")
    return wrapper_cls(
        tracer_provider.get_tracer("test"),
        meter.create_histogram("gen_ai.client.operation.duration"),
        meter.create_histogram("gen_ai.client.token.usage"),
    )


def _duration_span_kinds(reader):
    return [
        dp.attributes.get(SpanAttributes.TRACELOOP_SPAN_KIND)
        for rm in reader.get_metrics_data().resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
        if metric.name == "gen_ai.client.operation.duration"
        for dp in metric.data.data_points
    ]


def test_team_run_streaming_span_covers_the_stream(tracer_provider, meter_provider, span_exporter, reader):
    """Team.run(stream=True) runs the team while the caller reads the stream, so
    the team span must stay open until the stream is done."""
    wrapper = _team_wrapper(_TeamRunWrapper, tracer_provider, meter_provider)
    words = ["Two ", "plus ", "two"]

    stream = wrapper(
        lambda *a, **kw: iter(_team_events(words)),
        SimpleNamespace(name="StreamTeam"),
        ("What is 2 + 2?",),
        {"stream": True},
    )

    assert span_exporter.get_finished_spans() == ()
    assert [event.content for event in stream] == words
    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["StreamTeam.team"]
    assert spans[0].attributes.get(SpanAttributes.TRACELOOP_SPAN_KIND) == TraceloopSpanKindValues.WORKFLOW.value
    assert spans[0].attributes.get(SpanAttributes.TRACELOOP_ENTITY_INPUT) == "What is 2 + 2?"
    assert _duration_span_kinds(reader) == [TraceloopSpanKindValues.WORKFLOW.value]


@pytest.mark.asyncio
async def test_team_arun_streaming_returns_async_iterator(tracer_provider, meter_provider, span_exporter, reader):
    """Team.arun(stream=True) returns an async iterator, not a coroutine, so the
    wrapper must hand one back: `async for event in team.arun(..., stream=True)`."""
    wrapper = _team_wrapper(_TeamARunWrapper, tracer_provider, meter_provider)
    words = ["Two ", "plus ", "two"]

    stream = wrapper(
        lambda *a, **kw: _async_iter(_team_events(words)),
        SimpleNamespace(name="StreamTeam"),
        ("What is 2 + 2?",),
        {"stream": True},
    )

    assert span_exporter.get_finished_spans() == ()
    assert [event.content async for event in stream] == words
    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == ["StreamTeam.team"]
    assert spans[0].attributes.get(SpanAttributes.TRACELOOP_SPAN_KIND) == TraceloopSpanKindValues.WORKFLOW.value
    assert _duration_span_kinds(reader) == [TraceloopSpanKindValues.WORKFLOW.value]
