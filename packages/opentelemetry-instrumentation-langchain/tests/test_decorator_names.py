"""LangChain spans inside a Traceloop @workflow or @task keep the decorator's names.

The decorators put ``workflow_name`` and ``entity_path`` on the OTel context. These
tests attach the same values the way traceloop-sdk does, so they need no SDK and no
cassettes: the chains run on a fake LLM.
"""

from contextlib import contextmanager

import pytest
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
from opentelemetry import context as context_api
from opentelemetry.semconv_ai import SpanAttributes


@contextmanager
def decorated(workflow_name=None, entity_path=None):
    """Attach the context a Traceloop @workflow (and an inner @task) would."""
    tokens = []
    if workflow_name is not None:
        tokens.append(context_api.attach(context_api.set_value("workflow_name", workflow_name)))
    if entity_path is not None:
        tokens.append(context_api.attach(context_api.set_value("entity_path", entity_path)))
    try:
        yield
    finally:
        for token in reversed(tokens):
            context_api.detach(token)


def simple_chain():
    prompt = PromptTemplate.from_template("Say {word}")
    return prompt | FakeListLLM(responses=["hello"]) | StrOutputParser()


def nested_chain():
    inner = (PromptTemplate.from_template("Say {word}") | FakeListLLM(responses=["hello"])).with_config(
        run_name="inner"
    )
    return RunnableParallel(text=inner).with_config(run_name="outer")


def chain_spans(span_exporter):
    spans = span_exporter.get_finished_spans()
    return {
        span.name: span
        for span in spans
        if span.attributes.get(SpanAttributes.TRACELOOP_SPAN_KIND) in ("workflow", "task")
    }


def names(span):
    return (
        span.attributes.get(SpanAttributes.TRACELOOP_WORKFLOW_NAME),
        span.attributes.get(SpanAttributes.TRACELOOP_ENTITY_PATH),
    )


def test_workflow_keeps_decorator_name(instrument_legacy, span_exporter):
    span_exporter.clear()
    with decorated(workflow_name="my_workflow"):
        assert simple_chain().invoke({"word": "hi"}) == "hello"

    spans = chain_spans(span_exporter)
    assert names(spans["RunnableSequence.workflow"]) == ("my_workflow", "")
    assert names(spans["execute_task PromptTemplate"]) == ("my_workflow", "RunnableSequence")
    assert names(spans["execute_task StrOutputParser"]) == ("my_workflow", "RunnableSequence")


@pytest.mark.asyncio
async def test_workflow_keeps_decorator_name_async(instrument_legacy, span_exporter):
    span_exporter.clear()
    with decorated(workflow_name="my_workflow"):
        assert await simple_chain().ainvoke({"word": "hi"}) == "hello"

    spans = chain_spans(span_exporter)
    assert names(spans["RunnableSequence.workflow"]) == ("my_workflow", "")
    assert names(spans["execute_task PromptTemplate"]) == ("my_workflow", "RunnableSequence")


def test_task_continues_decorator_path(instrument_legacy, span_exporter):
    span_exporter.clear()
    with decorated(workflow_name="my_workflow", entity_path="my_task"):
        simple_chain().invoke({"word": "hi"})

    spans = chain_spans(span_exporter)
    assert names(spans["RunnableSequence.workflow"]) == ("my_workflow", "my_task")
    assert names(spans["execute_task PromptTemplate"]) == (
        "my_workflow",
        "my_task.RunnableSequence",
    )


@pytest.mark.asyncio
async def test_task_continues_decorator_path_async(instrument_legacy, span_exporter):
    span_exporter.clear()
    with decorated(workflow_name="my_workflow", entity_path="my_task"):
        await simple_chain().ainvoke({"word": "hi"})

    spans = chain_spans(span_exporter)
    assert names(spans["RunnableSequence.workflow"]) == ("my_workflow", "my_task")
    assert names(spans["execute_task StrOutputParser"]) == (
        "my_workflow",
        "my_task.RunnableSequence",
    )


def test_nested_chain_keeps_langchain_nesting_below_decorator(instrument_legacy, span_exporter):
    span_exporter.clear()
    with decorated(workflow_name="my_workflow", entity_path="my_task"):
        nested_chain().invoke({"word": "hi"})

    spans = chain_spans(span_exporter)
    assert names(spans["outer.workflow"]) == ("my_workflow", "my_task")
    assert names(spans["execute_task inner"]) == ("my_workflow", "my_task.outer")
    assert names(spans["execute_task PromptTemplate"]) == ("my_workflow", "my_task.outer.inner")


def test_standalone_chain_is_unchanged(instrument_legacy, span_exporter):
    span_exporter.clear()
    simple_chain().invoke({"word": "hi"})

    spans = chain_spans(span_exporter)
    assert names(spans["RunnableSequence.workflow"]) == ("RunnableSequence", "")
    assert names(spans["execute_task PromptTemplate"]) == ("RunnableSequence", "")
