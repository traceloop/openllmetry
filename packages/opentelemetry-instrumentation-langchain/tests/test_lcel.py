import datetime
import json
import asyncio
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk, ChatResult, LLMResult
from langchain_core.output_parsers.openai_functions import JsonOutputFunctionsParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_community.utils.openai_functions import (
    convert_pydantic_to_openai_function,
)
from langchain_openai import ChatOpenAI
from opentelemetry.sdk._logs import ReadableLogRecord
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics as GenAIMetrics
from opentelemetry.semconv_ai import Meters, SpanAttributes
from opentelemetry.instrumentation.langchain import callback_handler as callback_handler_module
from opentelemetry.instrumentation.langchain.callback_handler import TraceloopCallbackHandler
from opentelemetry.instrumentation.langchain.span_utils import SpanHolder
from pydantic import BaseModel, Field


class FakeStreamingChatModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "fake-streaming"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(
            generations=[ChatGenerationChunk(message=AIMessageChunk(content="complete"))]
        )

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content=""))
        time.sleep(0.03)
        yield ChatGenerationChunk(message=AIMessageChunk(content=" "))
        time.sleep(0.01)
        yield ChatGenerationChunk(message=AIMessageChunk(content="hello"))
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=" world",
                usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
            )
        )

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content=""))
        await asyncio.sleep(0.03)
        yield ChatGenerationChunk(message=AIMessageChunk(content=" "))
        await asyncio.sleep(0.01)
        yield ChatGenerationChunk(message=AIMessageChunk(content="hello"))
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=" world",
                usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
            )
        )


def assert_lcel_streaming_metrics(reader, minimum_first_token_time=0):
    data = reader.get_metrics_data()
    metrics = {
        metric.name: metric
        for rm in data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
    }

    first_token_metric = metrics[GenAIMetrics.GEN_AI_SERVER_TIME_TO_FIRST_TOKEN]
    generate_metric = metrics[Meters.LLM_STREAMING_TIME_TO_GENERATE]
    first_token_points = first_token_metric.data.data_points
    generate_points = generate_metric.data.data_points
    assert len(first_token_points) == 1
    assert len(generate_points) == 1
    assert first_token_points[0].attributes == generate_points[0].attributes
    assert first_token_points[0].sum >= minimum_first_token_time
    assert generate_points[0].sum > 0
    for point in (first_token_points[0], generate_points[0]):
        assert point.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "langchain"
        assert point.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
        assert point.attributes[SpanAttributes.GEN_AI_IS_STREAMING] is True

    duration_points = metrics[Meters.LLM_OPERATION_DURATION].data.data_points
    assert len(duration_points) == 1
    assert duration_points[0].sum > 0
    token_points = metrics[Meters.LLM_TOKEN_USAGE].data.data_points
    assert len(token_points) == 2
    assert {point.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE] for point in token_points} == {
        "input",
        "output",
    }
    assert all(point.sum > 0 for point in token_points)


def test_lcel_streaming_metrics_ignore_empty_first_chunk(instrument_legacy, reader):
    reader.get_metrics_data()
    prompt = PromptTemplate.from_template("say {message}")
    runnable = prompt | FakeStreamingChatModel() | StrOutputParser()

    list(runnable.stream({"message": "hello"}))

    # The empty first chunk is followed by a 30ms delay. A 20ms floor shows
    # it did not start the first-token timer; whitespace remains a valid token.
    assert_lcel_streaming_metrics(reader, minimum_first_token_time=0.02)


@pytest.mark.asyncio
async def test_lcel_async_streaming_metrics_ignore_empty_first_chunk(
    instrument_legacy, reader, monkeypatch
):
    reader.get_metrics_data()
    prompt = PromptTemplate.from_template("say {message}")
    runnable = prompt | FakeStreamingChatModel() | StrOutputParser()

    async def parse_inline(_executor, func, *args, **kwargs):
        return func(*args, **kwargs)

    # StrOutputParser delegates its pure parse_result work to the loop's
    # default executor; inline it here to avoid a Python 3.11 executor shutdown
    # hang after the LCEL stream and callbacks have completed.
    monkeypatch.setattr(
        "langchain_core.output_parsers.transform.run_in_executor", parse_inline
    )

    chunks = [chunk async for chunk in runnable.astream({"message": "hello"})]
    assert chunks

    assert_lcel_streaming_metrics(reader, minimum_first_token_time=0.02)


def test_whitespace_token_starts_first_token_timer(monkeypatch):
    run_id = uuid4()
    span = SimpleNamespace(attributes={})
    handler = TraceloopCallbackHandler(None, None, None)
    handler.spans[run_id] = SpanHolder(
        span=span,
        token=None,
        context=None,
        children=[],
        workflow_name="",
        entity_name="",
        entity_path="",
        start_time=10.0,
    )
    monkeypatch.setattr(
        callback_handler_module,
        "time",
        SimpleNamespace(time=lambda: 12.5),
    )

    handler.on_llm_new_token("", run_id=run_id)
    assert handler.spans[run_id].first_token_time is None

    handler.on_llm_new_token(" ", run_id=run_id)
    assert handler.spans[run_id].first_token_time == 12.5


class RecordingHistogram:
    def __init__(self):
        self.records = []

    def record(self, value, attributes):
        self.records.append((value, attributes))


def make_llm_end_handler(model_attributes=None):
    run_id = uuid4()
    span = SimpleNamespace(
        attributes=model_attributes or {},
        set_attribute=lambda key, value: span.attributes.__setitem__(key, value),
    )
    duration = RecordingHistogram()
    first_token = RecordingHistogram()
    generate = RecordingHistogram()
    handler = TraceloopCallbackHandler(None, duration, RecordingHistogram(), first_token, generate)
    handler.spans[run_id] = SpanHolder(
        span=span,
        token=None,
        context=None,
        children=[],
        workflow_name="",
        entity_name="",
        entity_path="",
        start_time=0,
        first_token_time=10,
        request_model="requested-model",
    )
    handler._end_span = lambda *_args: None
    return handler, run_id, duration, first_token, generate


def stub_llm_end_processing(monkeypatch):
    monkeypatch.setattr(callback_handler_module, "set_chat_response_usage", lambda *_args: None)
    monkeypatch.setattr(callback_handler_module, "set_chat_response", lambda *_args: None)
    monkeypatch.setattr(callback_handler_module, "should_emit_events", lambda: False)


def test_streaming_generation_uses_completion_time_before_response_processing(monkeypatch):
    handler, run_id, _, _, generate = make_llm_end_handler()
    stub_llm_end_processing(monkeypatch)
    now = [20.0]
    monkeypatch.setattr(callback_handler_module, "time", SimpleNamespace(time=lambda: now[0]))

    def process_usage(*_args):
        now[0] = 30.0

    monkeypatch.setattr(callback_handler_module, "set_chat_response_usage", process_usage)
    handler.on_llm_end(LLMResult(generations=[], llm_output=None), run_id=run_id)

    assert len(generate.records) == 1
    assert generate.records[0][0] == 10.0


def test_streaming_metrics_fall_back_when_association_model_is_unknown(monkeypatch):
    known_model = "requested-model"
    handler, run_id, _, first_token, generate = make_llm_end_handler(
        {GenAIAttributes.GEN_AI_RESPONSE_MODEL: known_model}
    )
    stub_llm_end_processing(monkeypatch)
    monkeypatch.setattr(callback_handler_module, "time", SimpleNamespace(time=lambda: 20.0))
    monkeypatch.setattr(
        callback_handler_module,
        "_extract_model_name_from_association_metadata",
        lambda _metadata: "unknown",
    )
    handler.on_llm_end(LLMResult(generations=[], llm_output=None), run_id=run_id)

    assert first_token.records[0][1][GenAIAttributes.GEN_AI_RESPONSE_MODEL] == known_model
    assert generate.records[0][1][GenAIAttributes.GEN_AI_RESPONSE_MODEL] == known_model


@pytest.mark.vcr
def test_simple_lcel(instrument_legacy, span_exporter, log_exporter):
    class Joke(BaseModel):
        """Joke to tell user."""

        setup: str = Field(description="question to set up a joke")
        punchline: str = Field(description="answer to resolve the joke")

    openai_functions = [convert_pydantic_to_openai_function(Joke)]

    prompt = ChatPromptTemplate.from_messages(
        [("system", "You are helpful assistant"), ("user", "{input}")]
    )
    model = ChatOpenAI(model="gpt-3.5-turbo")
    output_parser = JsonOutputFunctionsParser()

    chain = (
        prompt | model.bind(functions=openai_functions) | output_parser
    ).with_config({"run_name": "ThisIsATestChain", "tags": ["test_tag"]})
    chain.invoke({"input": "tell me a short joke"})

    spans = span_exporter.get_finished_spans()

    assert set(
        [
            "execute_task ChatPromptTemplate",
            "execute_task JsonOutputFunctionsParser",
            "ChatOpenAI.chat",
            "ThisIsATestChain.workflow",
        ]
    ) == set([span.name for span in spans])

    workflow_span = next(
        span for span in spans if span.name == "ThisIsATestChain.workflow"
    )
    prompt_task_span = next(
        span for span in spans if span.name == "execute_task ChatPromptTemplate"
    )
    chat_openai_task_span = next(
        span for span in spans if span.name == "ChatOpenAI.chat"
    )
    output_parser_task_span = next(
        span for span in spans if span.name == "execute_task JsonOutputFunctionsParser"
    )

    assert prompt_task_span.parent.span_id == workflow_span.context.span_id
    assert chat_openai_task_span.parent.span_id == workflow_span.context.span_id
    assert output_parser_task_span.parent.span_id == workflow_span.context.span_id

    assert json.loads(
        workflow_span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT]
    ) == {
        "inputs": {"input": "tell me a short joke"},
        "tags": ["test_tag"],
        "metadata": {},
        "kwargs": {"name": "ThisIsATestChain"},
    }
    assert json.loads(
        workflow_span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]
    ) == {
        "outputs": {
            "setup": "Why couldn't the bicycle stand up by itself?",
            "punchline": "It was two tired!",
        },
        "kwargs": {"tags": ["test_tag"]},
    }
    assert json.loads(
        prompt_task_span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT]
    ) == {
        "inputs": {"input": "tell me a short joke"},
        "tags": ["seq:step:1", "test_tag"],
        "metadata": {},
        "kwargs": {
            "run_type": "prompt",
            "name": "ChatPromptTemplate",
        },
    }
    assert json.loads(
        prompt_task_span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]
    ) == {
        "kwargs": {"tags": ["seq:step:1", "test_tag"]},
        "outputs": {
            "id": ["langchain", "prompts", "chat", "ChatPromptValue"],
            "kwargs": {
                "messages": [
                    {
                        "id": ["langchain", "schema", "messages", "SystemMessage"],
                        "kwargs": {
                            "content": "You are helpful " "assistant",
                            "type": "system",
                        },
                        "lc": 1,
                        "type": "constructor",
                    },
                    {
                        "id": ["langchain", "schema", "messages", "HumanMessage"],
                        "kwargs": {
                            "content": "tell me a short " "joke",
                            "type": "human",
                        },
                        "lc": 1,
                        "type": "constructor",
                    },
                ]
            },
            "lc": 1,
            "type": "constructor",
        },
    }

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_simple_lcel_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter
):
    class Joke(BaseModel):
        """Joke to tell user."""

        setup: str = Field(description="question to set up a joke")
        punchline: str = Field(description="answer to resolve the joke")

    openai_functions = [convert_pydantic_to_openai_function(Joke)]

    prompt = ChatPromptTemplate.from_messages(
        [("system", "You are helpful assistant"), ("user", "{input}")]
    )
    model = ChatOpenAI(model="gpt-3.5-turbo")
    output_parser = JsonOutputFunctionsParser()

    chain = (
        prompt | model.bind(functions=openai_functions) | output_parser
    ).with_config({"run_name": "ThisIsATestChain", "tags": ["test_tag"]})
    chain.invoke({"input": "tell me a short joke"})

    spans = span_exporter.get_finished_spans()

    assert set(
        [
            "execute_task ChatPromptTemplate",
            "execute_task JsonOutputFunctionsParser",
            "ChatOpenAI.chat",
            "ThisIsATestChain.workflow",
        ]
    ) == set([span.name for span in spans])

    workflow_span = next(
        span for span in spans if span.name == "ThisIsATestChain.workflow"
    )
    prompt_task_span = next(
        span for span in spans if span.name == "execute_task ChatPromptTemplate"
    )
    chat_openai_task_span = next(
        span for span in spans if span.name == "ChatOpenAI.chat"
    )
    output_parser_task_span = next(
        span for span in spans if span.name == "execute_task JsonOutputFunctionsParser"
    )

    assert prompt_task_span.parent.span_id == workflow_span.context.span_id
    assert chat_openai_task_span.parent.span_id == workflow_span.context.span_id
    assert output_parser_task_span.parent.span_id == workflow_span.context.span_id

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    # Validate system message Event
    assert_message_in_logs(
        logs[0], "gen_ai.system.message", {"content": "You are helpful assistant"}
    )

    # Validate user message Event
    assert_message_in_logs(
        logs[1], "gen_ai.user.message", {"content": "tell me a short joke"}
    )

    # Validate AI choice Event
    _choice_event = {
        "index": 0,
        "finish_reason": "tool_call",
        "message": {"content": ""},
        "tool_calls": [
            {
                "id": "",
                "function": {
                    "name": "Joke",
                    "arguments": '{"setup":"Why couldn\'t the bicycle stand up by itself?","punchline":"It was two '
                    'tired!"}',
                },
                "type": "function",
            }
        ],
    }
    assert_message_in_logs(logs[2], "gen_ai.choice", _choice_event)


@pytest.mark.vcr
def test_simple_lcel_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter
):
    class Joke(BaseModel):
        """Joke to tell user."""

        setup: str = Field(description="question to set up a joke")
        punchline: str = Field(description="answer to resolve the joke")

    openai_functions = [convert_pydantic_to_openai_function(Joke)]

    prompt = ChatPromptTemplate.from_messages(
        [("system", "You are helpful assistant"), ("user", "{input}")]
    )
    model = ChatOpenAI(model="gpt-3.5-turbo")
    output_parser = JsonOutputFunctionsParser()

    chain = (
        prompt | model.bind(functions=openai_functions) | output_parser
    ).with_config({"run_name": "ThisIsATestChain", "tags": ["test_tag"]})
    chain.invoke({"input": "tell me a short joke"})

    spans = span_exporter.get_finished_spans()

    assert set(
        [
            "execute_task ChatPromptTemplate",
            "execute_task JsonOutputFunctionsParser",
            "ChatOpenAI.chat",
            "ThisIsATestChain.workflow",
        ]
    ) == set([span.name for span in spans])

    workflow_span = next(
        span for span in spans if span.name == "ThisIsATestChain.workflow"
    )
    prompt_task_span = next(
        span for span in spans if span.name == "execute_task ChatPromptTemplate"
    )
    chat_openai_task_span = next(
        span for span in spans if span.name == "ChatOpenAI.chat"
    )
    output_parser_task_span = next(
        span for span in spans if span.name == "execute_task JsonOutputFunctionsParser"
    )

    assert prompt_task_span.parent.span_id == workflow_span.context.span_id
    assert chat_openai_task_span.parent.span_id == workflow_span.context.span_id
    assert output_parser_task_span.parent.span_id == workflow_span.context.span_id

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    # Validate system message Event
    assert_message_in_logs(logs[0], "gen_ai.system.message", {})

    # Validate user message Event
    assert_message_in_logs(logs[1], "gen_ai.user.message", {})

    # Validate AI choice Event
    _choice_event = {
        "index": 0,
        "finish_reason": "tool_call",
        "message": {},
        "tool_calls": [{"function": {"name": "Joke"}, "id": "", "type": "function"}],
    }
    assert_message_in_logs(logs[2], "gen_ai.choice", _choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_lcel(instrument_legacy, span_exporter, log_exporter):
    chat = ChatOpenAI(
        model="gpt-4",
        temperature=0,
    )

    prompt = PromptTemplate.from_template(
        "write 10 lines of random text about ${product}"
    )
    runnable = prompt | chat | StrOutputParser()
    response = await runnable.ainvoke({"product": "colorful socks"})

    spans = span_exporter.get_finished_spans()

    assert {
        "execute_task PromptTemplate",
        "ChatOpenAI.chat",
        "execute_task StrOutputParser",
        "RunnableSequence.workflow",
    } == set([span.name for span in spans])

    workflow_span = next(
        span for span in spans if span.name == "RunnableSequence.workflow"
    )
    chat_openai_task_span = next(
        span for span in spans if span.name == "ChatOpenAI.chat"
    )
    output_parser_task_span = next(
        span for span in spans if span.name == "execute_task StrOutputParser"
    )

    assert chat_openai_task_span.parent.span_id == workflow_span.context.span_id
    assert output_parser_task_span.parent.span_id == workflow_span.context.span_id

    assert json.loads(
        workflow_span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT]
    ) == {
        "inputs": {"product": "colorful socks"},
        "tags": [],
        "metadata": {},
        "kwargs": {"name": "RunnableSequence"},
    }
    assert json.loads(
        workflow_span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]
    ) == {
        "outputs": response,
        "kwargs": {"tags": []},
    }

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_lcel_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter
):
    chat = ChatOpenAI(
        model="gpt-4",
        temperature=0,
    )

    prompt_template = "write 10 lines of random text about ${product}"
    prompt = PromptTemplate.from_template(prompt_template)
    runnable = prompt | chat | StrOutputParser()
    response = await runnable.ainvoke({"product": "colorful socks"})

    spans = span_exporter.get_finished_spans()

    assert {
        "execute_task PromptTemplate",
        "ChatOpenAI.chat",
        "execute_task StrOutputParser",
        "RunnableSequence.workflow",
    } == set([span.name for span in spans])

    workflow_span = next(
        span for span in spans if span.name == "RunnableSequence.workflow"
    )
    chat_openai_task_span = next(
        span for span in spans if span.name == "ChatOpenAI.chat"
    )
    output_parser_task_span = next(
        span for span in spans if span.name == "execute_task StrOutputParser"
    )

    assert chat_openai_task_span.parent.span_id == workflow_span.context.span_id
    assert output_parser_task_span.parent.span_id == workflow_span.context.span_id

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    assert_message_in_logs(
        logs[0],
        "gen_ai.user.message",
        {"content": prompt_template.format(product="colorful socks")},
    )

    assert response != ""

    # Validate AI choice Event
    _choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {"content": response},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", _choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_lcel_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter
):
    chat = ChatOpenAI(
        model="gpt-4",
        temperature=0,
    )

    prompt = PromptTemplate.from_template(
        "write 10 lines of random text about ${product}"
    )
    runnable = prompt | chat | StrOutputParser()
    await runnable.ainvoke({"product": "colorful socks"})

    spans = span_exporter.get_finished_spans()

    assert {
        "execute_task PromptTemplate",
        "ChatOpenAI.chat",
        "execute_task StrOutputParser",
        "RunnableSequence.workflow",
    } == set([span.name for span in spans])

    workflow_span = next(
        span for span in spans if span.name == "RunnableSequence.workflow"
    )
    chat_openai_task_span = next(
        span for span in spans if span.name == "ChatOpenAI.chat"
    )
    output_parser_task_span = next(
        span for span in spans if span.name == "execute_task StrOutputParser"
    )

    assert chat_openai_task_span.parent.span_id == workflow_span.context.span_id
    assert output_parser_task_span.parent.span_id == workflow_span.context.span_id

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    assert_message_in_logs(logs[0], "gen_ai.user.message", {})

    # Validate AI choice Event
    _choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", _choice_event)


@pytest.mark.vcr
def test_invoke(instrument_legacy, span_exporter, log_exporter):
    chat = ChatOpenAI(
        model="gpt-4",
        temperature=0,
        streaming=True,
    )

    prompt = PromptTemplate.from_template(
        "write 10 lines of random text about ${product}"
    )
    runnable = prompt | chat | StrOutputParser()
    runnable.invoke({"product": "colorful socks"})

    spans = span_exporter.get_finished_spans()

    assert [
        "execute_task PromptTemplate",
        "ChatOpenAI.chat",
        "execute_task StrOutputParser",
        "RunnableSequence.workflow",
    ] == [span.name for span in spans]

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_invoke_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter
):
    chat = ChatOpenAI(
        model="gpt-4",
        temperature=0,
        streaming=True,
    )

    prompt_template = "write 10 lines of random text about ${product}"
    prompt = PromptTemplate.from_template(prompt_template)
    runnable = prompt | chat | StrOutputParser()
    response = runnable.invoke({"product": "colorful socks"})

    spans = span_exporter.get_finished_spans()

    assert [
        "execute_task PromptTemplate",
        "ChatOpenAI.chat",
        "execute_task StrOutputParser",
        "RunnableSequence.workflow",
    ] == [span.name for span in spans]

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    assert_message_in_logs(
        logs[0],
        "gen_ai.user.message",
        {"content": prompt_template.format(product="colorful socks")},
    )

    # Validate AI choice Event
    _choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {"content": response},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", _choice_event)


@pytest.mark.vcr
def test_invoke_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter
):
    chat = ChatOpenAI(
        model="gpt-4",
        temperature=0,
        streaming=True,
    )

    prompt = PromptTemplate.from_template(
        "write 10 lines of random text about ${product}"
    )
    runnable = prompt | chat | StrOutputParser()
    runnable.invoke({"product": "colorful socks"})

    spans = span_exporter.get_finished_spans()

    assert [
        "execute_task PromptTemplate",
        "ChatOpenAI.chat",
        "execute_task StrOutputParser",
        "RunnableSequence.workflow",
    ] == [span.name for span in spans]

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    assert_message_in_logs(logs[0], "gen_ai.user.message", {})

    # Validate AI choice Event
    _choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", _choice_event)


@pytest.mark.vcr
def test_stream(instrument_legacy, span_exporter, log_exporter):
    chat = ChatOpenAI(
        model="gpt-4",
        temperature=0,
    )

    prompt = PromptTemplate.from_template(
        "write 10 lines of random text about ${product}"
    )
    runnable = prompt | chat | StrOutputParser()
    res = runnable.stream(
        input={"product": "colorful socks"},
        config={"configurable": {"session_id": 1234}},
    )
    for _ in res:
        pass

    spans = span_exporter.get_finished_spans()

    assert [
        "execute_task PromptTemplate",
        "ChatOpenAI.chat",
        "execute_task StrOutputParser",
        "RunnableSequence.workflow",
    ] == [span.name for span in spans]

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_stream_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter
):
    chat = ChatOpenAI(
        model="gpt-4",
        temperature=0,
    )

    prompt_template = "write 10 lines of random text about ${product}"
    prompt = PromptTemplate.from_template(prompt_template)
    runnable = prompt | chat | StrOutputParser()
    res = runnable.stream(
        input={"product": "colorful socks"},
        config={"configurable": {"session_id": 1234}},
    )
    chunks = [s for s in res]

    spans = span_exporter.get_finished_spans()

    assert [
        "execute_task PromptTemplate",
        "ChatOpenAI.chat",
        "execute_task StrOutputParser",
        "RunnableSequence.workflow",
    ] == [span.name for span in spans]

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    assert_message_in_logs(
        logs[0],
        "gen_ai.user.message",
        {"content": prompt_template.format(product="colorful socks")},
    )

    # Validate AI choice Event
    _choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {"content": "".join(chunks)},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", _choice_event)


@pytest.mark.vcr
def test_stream_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter
):
    chat = ChatOpenAI(
        model="gpt-4",
        temperature=0,
    )

    prompt = PromptTemplate.from_template(
        "write 10 lines of random text about ${product}"
    )
    runnable = prompt | chat | StrOutputParser()
    res = runnable.stream(
        input={"product": "colorful socks"},
        config={"configurable": {"session_id": 1234}},
    )
    for _ in res:
        pass

    spans = span_exporter.get_finished_spans()

    assert [
        "execute_task PromptTemplate",
        "ChatOpenAI.chat",
        "execute_task StrOutputParser",
        "RunnableSequence.workflow",
    ] == [span.name for span in spans]

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    assert_message_in_logs(logs[0], "gen_ai.user.message", {})

    # Validate AI choice Event
    _choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", _choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_invoke(instrument_legacy, span_exporter, log_exporter):
    chat = ChatOpenAI(
        model="gpt-4",
        temperature=0,
        streaming=True,
    )

    prompt = PromptTemplate.from_template(
        "write 10 lines of random text about ${product}"
    )
    runnable = prompt | chat | StrOutputParser()
    await runnable.ainvoke({"product": "colorful socks"})

    spans = span_exporter.get_finished_spans()

    assert [
        "execute_task PromptTemplate",
        "ChatOpenAI.chat",
        "execute_task StrOutputParser",
        "RunnableSequence.workflow",
    ] == [span.name for span in spans]

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_invoke_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter
):
    chat = ChatOpenAI(
        model="gpt-4",
        temperature=0,
        streaming=True,
    )

    prompt_template = "write 10 lines of random text about ${product}"
    prompt = PromptTemplate.from_template(prompt_template)
    runnable = prompt | chat | StrOutputParser()
    response = await runnable.ainvoke({"product": "colorful socks"})

    spans = span_exporter.get_finished_spans()

    assert [
        "execute_task PromptTemplate",
        "ChatOpenAI.chat",
        "execute_task StrOutputParser",
        "RunnableSequence.workflow",
    ] == [span.name for span in spans]

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    assert_message_in_logs(
        logs[0],
        "gen_ai.user.message",
        {"content": prompt_template.format(product="colorful socks")},
    )

    # Validate AI choice Event
    _choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {"content": response},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", _choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_invoke_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter
):
    chat = ChatOpenAI(
        model="gpt-4",
        temperature=0,
        streaming=True,
    )

    prompt = PromptTemplate.from_template(
        "write 10 lines of random text about ${product}"
    )
    runnable = prompt | chat | StrOutputParser()
    await runnable.ainvoke({"product": "colorful socks"})

    spans = span_exporter.get_finished_spans()

    assert [
        "execute_task PromptTemplate",
        "ChatOpenAI.chat",
        "execute_task StrOutputParser",
        "RunnableSequence.workflow",
    ] == [span.name for span in spans]

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    assert_message_in_logs(logs[0], "gen_ai.user.message", {})

    # Validate AI choice Event
    _choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", _choice_event)


@pytest.mark.vcr
def test_lcel_with_datetime(instrument_legacy, span_exporter, log_exporter):
    test_date = datetime.datetime(2023, 5, 17, 12, 34, 56)

    class Joke(BaseModel):
        """Joke to tell user."""

        setup: str = Field(description="question to set up a joke")
        punchline: str = Field(description="answer to resolve the joke")

    openai_functions = [convert_pydantic_to_openai_function(Joke)]

    prompt = ChatPromptTemplate.from_messages(
        [("system", "You are helpful assistant"), ("user", "{input}")]
    )
    model = ChatOpenAI(model="gpt-3.5-turbo")
    output_parser = JsonOutputFunctionsParser()

    chain = (
        prompt | model.bind(functions=openai_functions) | output_parser
    ).with_config(
        {
            "run_name": "DateTimeTestChain",
            "tags": ["datetime_test"],
            "metadata": {"timestamp": test_date, "test_name": "datetime_test"},
        }
    )

    chain.invoke({"input": "tell me a short joke"})

    spans = span_exporter.get_finished_spans()

    workflow_span = next(
        span for span in spans if span.name == "DateTimeTestChain.workflow"
    )

    entity_input = json.loads(
        workflow_span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT]
    )

    assert entity_input["metadata"]["timestamp"] == "2023-05-17T12:34:56"
    assert entity_input["metadata"]["test_name"] == "datetime_test"

    assert set(
        [
            "execute_task ChatPromptTemplate",
            "execute_task JsonOutputFunctionsParser",
            "ChatOpenAI.chat",
            "DateTimeTestChain.workflow",
        ]
    ) == set([span.name for span in spans])

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_lcel_with_datetime_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter
):
    test_date = datetime.datetime(2023, 5, 17, 12, 34, 56)

    class Joke(BaseModel):
        """Joke to tell user."""

        setup: str = Field(description="question to set up a joke")
        punchline: str = Field(description="answer to resolve the joke")

    openai_functions = [convert_pydantic_to_openai_function(Joke)]

    prompt = ChatPromptTemplate.from_messages(
        [("system", "You are helpful assistant"), ("user", "{input}")]
    )
    model = ChatOpenAI(model="gpt-3.5-turbo")
    output_parser = JsonOutputFunctionsParser()

    chain = (
        prompt | model.bind(functions=openai_functions) | output_parser
    ).with_config(
        {
            "run_name": "DateTimeTestChain",
            "tags": ["datetime_test"],
            "metadata": {"timestamp": test_date, "test_name": "datetime_test"},
        }
    )

    chain.invoke({"input": "tell me a short joke"})

    spans = span_exporter.get_finished_spans()

    assert set(
        [
            "execute_task ChatPromptTemplate",
            "execute_task JsonOutputFunctionsParser",
            "ChatOpenAI.chat",
            "DateTimeTestChain.workflow",
        ]
    ) == set([span.name for span in spans])

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    # Validate system message Event
    assert_message_in_logs(
        logs[0], "gen_ai.system.message", {"content": "You are helpful assistant"}
    )

    # Validate user message Event
    assert_message_in_logs(
        logs[1], "gen_ai.user.message", {"content": "tell me a short joke"}
    )

    # Validate AI choice Event
    _choice_event = {
        "index": 0,
        "finish_reason": "tool_call",
        "message": {"content": ""},
        "tool_calls": [
            {
                "id": "",
                "function": {
                    "name": "Joke",
                    "arguments": '{"setup":"Why couldn\'t the bicycle stand up by '
                    'itself?","punchline":"Because it was two tired!"}',
                },
                "type": "function",
            }
        ],
    }
    assert_message_in_logs(logs[2], "gen_ai.choice", _choice_event)


@pytest.mark.vcr
def test_lcel_with_datetime_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter
):
    test_date = datetime.datetime(2023, 5, 17, 12, 34, 56)

    class Joke(BaseModel):
        """Joke to tell user."""

        setup: str = Field(description="question to set up a joke")
        punchline: str = Field(description="answer to resolve the joke")

    openai_functions = [convert_pydantic_to_openai_function(Joke)]

    prompt = ChatPromptTemplate.from_messages(
        [("system", "You are helpful assistant"), ("user", "{input}")]
    )
    model = ChatOpenAI(model="gpt-3.5-turbo")
    output_parser = JsonOutputFunctionsParser()

    chain = (
        prompt | model.bind(functions=openai_functions) | output_parser
    ).with_config(
        {
            "run_name": "DateTimeTestChain",
            "tags": ["datetime_test"],
            "metadata": {"timestamp": test_date, "test_name": "datetime_test"},
        }
    )

    chain.invoke({"input": "tell me a short joke"})

    spans = span_exporter.get_finished_spans()

    assert set(
        [
            "execute_task ChatPromptTemplate",
            "execute_task JsonOutputFunctionsParser",
            "ChatOpenAI.chat",
            "DateTimeTestChain.workflow",
        ]
    ) == set([span.name for span in spans])

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    # Validate system message Event
    assert_message_in_logs(logs[0], "gen_ai.system.message", {})

    # Validate user message Event
    assert_message_in_logs(logs[1], "gen_ai.user.message", {})

    # Validate AI choice Event
    _choice_event = {
        "index": 0,
        "finish_reason": "tool_call",
        "message": {},
        "tool_calls": [{"function": {"name": "Joke"}, "id": "", "type": "function"}],
    }
    assert_message_in_logs(logs[2], "gen_ai.choice", _choice_event)


def assert_message_in_logs(log: ReadableLogRecord, event_name: str, expected_content: dict):
    assert log.log_record.event_name == event_name
    assert log.log_record.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME) == "langchain"

    if not expected_content:
        assert not log.log_record.body
    else:
        assert log.log_record.body
        assert dict(log.log_record.body) == expected_content
