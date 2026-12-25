"""Failed CrewAI operations record the exception type on their spans."""

from types import SimpleNamespace

import pytest
from crewai import Agent, Crew, Task
from crewai.llms.base_llm import BaseLLM
from opentelemetry.instrumentation.crewai import CrewAIInstrumentor
from opentelemetry.instrumentation.crewai.instrumentation import wrap_llm_call
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode


class FailingLLM(BaseLLM):
    """LLM whose calls fail before any provider request is made."""

    def call(self, *args, **kwargs):
        raise RuntimeError("llm boom")


def _tracer_and_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def test_failed_crew_records_error_type():
    provider, exporter = _tracer_and_exporter()
    instrumentor = CrewAIInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    try:
        agent = Agent(
            role="Researcher",
            goal="Find facts",
            backstory="Careful.",
            llm=FailingLLM(model="stub-model"),
        )
        task = Task(description="Find one fact", expected_output="A fact", agent=agent)
        crew = Crew(agents=[agent], tasks=[task], tracing=False)
        with pytest.raises(RuntimeError):
            crew.kickoff()
    finally:
        instrumentor.uninstrument()

    error_spans = [span for span in exporter.get_finished_spans() if span.status.status_code is StatusCode.ERROR]
    names = {span.name for span in error_spans}
    assert "crewai.workflow" in names
    assert any(name.endswith(".agent") for name in names)
    assert any(name.endswith(".task") for name in names)
    for span in error_spans:
        assert span.attributes[ERROR_TYPE] == "RuntimeError"


def _failing(error):
    def call(*args, **kwargs):
        raise error

    return call


def test_failed_llm_call_records_error_type():
    provider, exporter = _tracer_and_exporter()
    wrapper = wrap_llm_call(provider.get_tracer(__name__), None, None)
    with pytest.raises(RuntimeError):
        wrapper(_failing(RuntimeError("boom")), SimpleNamespace(), (), {})

    (span,) = exporter.get_finished_spans()
    assert span.name == "llm.llm"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "RuntimeError"
