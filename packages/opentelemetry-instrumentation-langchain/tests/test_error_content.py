"""An error's text can repeat the user's input, so it follows TRACELOOP_TRACE_CONTENT."""

import pytest
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from opentelemetry.instrumentation.langchain.patch import (
    create_async_middleware_hook_wrapper,
    create_middleware_hook_wrapper,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode
from typing_extensions import TypedDict

PRIVATE = "my card number is 4242"


class State(TypedDict):
    question: str


@tool
def lookup(question: str) -> str:
    """Look something up."""
    raise ValueError(f"no answer for: {question}")


class FailingChatModel(FakeListChatModel):
    """A provider that rejects the request and quotes the prompt."""

    responses: list[str] = []

    def _call(self, messages, *args, **kwargs):
        raise ValueError(f"no answer for: {messages[0].content}")


def fail(state: State):
    raise ValueError(f"no answer for: {state['question']}")


async def fail_async(state: State):
    fail(state)


def failing_graph():
    graph = StateGraph(State)
    graph.add_node("answer", fail)
    graph.add_edge(START, "answer")
    graph.add_edge("answer", END)
    return graph.compile()


async def run(where: str, tracer_provider):
    state = {"question": PRIVATE}
    tracer = tracer_provider.get_tracer(__name__)
    with pytest.raises(ValueError, match=PRIVATE):
        if where == "tool":
            lookup.invoke(state)
        elif where == "chat model":
            FailingChatModel().invoke(PRIVATE)
        elif where == "graph":
            failing_graph().invoke(state)
        elif where == "async graph":
            await failing_graph().ainvoke(state)
        elif where == "middleware":
            create_middleware_hook_wrapper(tracer, "before_model")(fail, AgentMiddleware(), (state,), {})
        else:
            await create_async_middleware_hook_wrapper(tracer, "abefore_model")(
                fail_async, AgentMiddleware(), (state,), {}
            )


def failed_spans(span_exporter):
    spans = [s for s in span_exporter.get_finished_spans() if s.status.status_code == StatusCode.ERROR]
    assert spans
    return spans


WHERE = ["tool", "chat model", "graph", "async graph", "middleware", "async middleware"]


@pytest.mark.asyncio
@pytest.mark.parametrize("where", WHERE)
async def test_error_text_is_left_out_when_content_is_off(
    where, instrument_with_no_content, tracer_provider, span_exporter
):
    await run(where, tracer_provider)

    for span in failed_spans(span_exporter):
        assert PRIVATE not in span.to_json(), span.name
        # What failed, and where, is still there to debug with.
        (event,) = span.events
        assert event.attributes["exception.type"] == "ValueError"
        assert f'File "{__file__}"' in event.attributes["exception.stacktrace"]


@pytest.mark.asyncio
@pytest.mark.parametrize("where", WHERE)
async def test_error_text_is_recorded_when_content_is_on(
    where, instrument_with_content, tracer_provider, span_exporter
):
    await run(where, tracer_provider)

    for span in failed_spans(span_exporter):
        assert PRIVATE in span.status.description
        (event,) = span.events
        assert PRIVATE in event.attributes["exception.message"]
        assert PRIVATE in event.attributes["exception.stacktrace"]


@pytest.mark.asyncio
async def test_error_type_is_kept_when_content_is_off(instrument_with_no_content, tracer_provider, span_exporter):
    await run("tool", tracer_provider)

    (span,) = failed_spans(span_exporter)
    assert span.attributes[ERROR_TYPE] == "ValueError"
