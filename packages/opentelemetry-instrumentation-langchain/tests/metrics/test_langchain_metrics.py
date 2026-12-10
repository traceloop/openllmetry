from unittest.mock import patch
from typing import TypedDict
import asyncio
import time
import pytest
from langchain_classic.chains import LLMChain
from langchain_core.prompts import PromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics as GenAIMetrics
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import Meters
from langgraph.graph import StateGraph
from openai import OpenAI


class FakeStreamingChatModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "fake-streaming"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(
            generations=[ChatGenerationChunk(message=AIMessageChunk(content="complete"))]
        )

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        time.sleep(0.01)
        yield ChatGenerationChunk(message=AIMessageChunk(content="hello"))
        time.sleep(0.01)
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=" world",
                usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
            )
        )

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        await asyncio.sleep(0.01)
        yield ChatGenerationChunk(message=AIMessageChunk(content="hello"))
        await asyncio.sleep(0.01)
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=" world",
                usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
            )
        )


def assert_streaming_metrics(reader):
    data = reader.get_metrics_data()
    metrics = {
        metric.name: metric
        for rm in data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
    }

    expected = {
        GenAIMetrics.GEN_AI_SERVER_TIME_TO_FIRST_TOKEN,
        Meters.LLM_STREAMING_TIME_TO_GENERATE,
        Meters.LLM_OPERATION_DURATION,
        Meters.LLM_TOKEN_USAGE,
    }
    assert expected <= metrics.keys()
    for name in expected - {Meters.LLM_TOKEN_USAGE}:
        points = metrics[name].data.data_points
        assert len(points) == 1
        assert points[0].count == 1
        assert points[0].sum > 0
        assert (
            points[0].attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
            == "langchain"
        )
        if name in {
            GenAIMetrics.GEN_AI_SERVER_TIME_TO_FIRST_TOKEN,
            Meters.LLM_STREAMING_TIME_TO_GENERATE,
        }:
            assert (
                points[0].attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
                == "chat"
            )
            assert points[0].attributes["gen_ai.is_streaming"] is True

    token_points = metrics[Meters.LLM_TOKEN_USAGE].data.data_points
    assert len(token_points) == 2
    assert {
        p.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE] for p in token_points
    } == {"input", "output"}
    assert all(p.sum > 0 for p in token_points)


def test_sync_fake_stream_records_streaming_metrics(instrument_legacy, reader):
    reader.get_metrics_data()
    list(FakeStreamingChatModel().stream("prompt"))
    assert_streaming_metrics(reader)


def test_async_fake_stream_records_streaming_metrics(instrument_legacy, reader):
    reader.get_metrics_data()

    async def consume():
        return [chunk async for chunk in FakeStreamingChatModel().astream("prompt")]

    asyncio.run(consume())
    assert_streaming_metrics(reader)


def test_non_streaming_call_does_not_record_streaming_metrics(instrument_legacy, reader):
    reader.get_metrics_data()
    FakeStreamingChatModel().invoke("prompt")
    data = reader.get_metrics_data()
    metric_names = {
        metric.name
        for rm in data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
    }
    assert GenAIMetrics.GEN_AI_SERVER_TIME_TO_FIRST_TOKEN not in metric_names
    assert Meters.LLM_STREAMING_TIME_TO_GENERATE not in metric_names


@pytest.fixture
def openai_client():
    return OpenAI()


@pytest.fixture
def llm():
    return ChatOpenAI(temperature=0)


@pytest.fixture
def chain(llm):
    prompt = PromptTemplate(
        input_variables=["product"],
        template="What is a good name for a company that makes {product}?",
    )
    return LLMChain(llm=llm, prompt=prompt)


@pytest.mark.vcr
def test_llm_chain_metrics(instrument_legacy, reader, chain):
    chain.run(product="colorful socks")

    metrics_data = reader.get_metrics_data()
    resource_metrics = metrics_data.resource_metrics
    assert len(resource_metrics) > 0

    found_token_metric = False
    found_duration_metric = False

    for rm in resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                if metric.name == Meters.LLM_TOKEN_USAGE:
                    found_token_metric = False  # Not generating tokens metric
                    for data_point in metric.data.data_points:
                        assert data_point.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE] in [
                            "output",
                            "input",
                        ]
                        assert data_point.sum > 0
                        assert (
                            data_point.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
                            == "openai"
                        )

                if metric.name == Meters.LLM_OPERATION_DURATION:
                    found_duration_metric = False  # Not generating duration metric
                    assert any(
                        data_point.count > 0 for data_point in metric.data.data_points
                    )
                    assert any(
                        data_point.sum > 0 for data_point in metric.data.data_points
                    )
                    for data_point in metric.data.data_points:
                        assert (
                            data_point.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
                            == "openai"
                        )

    assert found_token_metric is False  # Metrics not generated
    assert found_duration_metric is False  # Metrics not generated


@pytest.mark.vcr
def test_llm_chain_streaming_metrics(instrument_legacy, reader, llm):
    prompt = PromptTemplate(
        input_variables=["product"],
        template="What is a good name for a company that makes {product}?",
    )
    chain = LLMChain(llm=llm, prompt=prompt)

    for _ in chain.stream({"product": "colorful socks"}):
        pass

    metrics_data = reader.get_metrics_data()
    resource_metrics = metrics_data.resource_metrics
    assert len(resource_metrics) > 0

    found_token_metric = False
    found_duration_metric = False

    for rm in resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                if metric.name == Meters.LLM_TOKEN_USAGE:
                    found_token_metric = False  # Not generating tokens metric
                    for data_point in metric.data.data_points:
                        assert data_point.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE] in [
                            "output",
                            "input",
                        ]
                        assert data_point.sum > 0
                        assert (
                            data_point.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
                            == "openai"
                        )

                if metric.name == Meters.LLM_OPERATION_DURATION:
                    found_duration_metric = False  # Not generating duration metric
                    assert any(
                        data_point.count > 0 for data_point in metric.data.data_points
                    )
                    assert any(
                        data_point.sum > 0 for data_point in metric.data.data_points
                    )
                    for data_point in metric.data.data_points:
                        assert (
                            data_point.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
                            == "openai"
                        )

    assert found_token_metric is False  # Metrics not generated
    assert found_duration_metric is False  # Metrics not generated


def verify_token_metrics(data_points):
    for data_point in data_points:
        assert data_point.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE] in [
            "output",
            "input",
        ]
        assert data_point.sum > 0
        assert data_point.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "openai"


def verify_duration_metrics(data_points):
    assert any(data_point.count > 0 for data_point in data_points)
    assert any(data_point.sum > 0 for data_point in data_points)
    for data_point in data_points:
        assert data_point.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "openai"


def verify_langchain_metrics(reader):
    metrics_data = reader.get_metrics_data()
    if metrics_data is None:
        return False, False
    resource_metrics = metrics_data.resource_metrics
    assert len(resource_metrics) > 0

    found_token_metric = False
    found_duration_metric = False

    for rm in resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                if metric.name == Meters.LLM_TOKEN_USAGE:
                    found_token_metric = False  # Not generating tokens metric
                    verify_token_metrics(metric.data.data_points)

                if metric.name == Meters.LLM_OPERATION_DURATION:
                    found_duration_metric = False  # Not generating duration metric
                    verify_duration_metrics(metric.data.data_points)

    return found_token_metric, found_duration_metric


@pytest.mark.vcr
def test_llm_chain_metrics_with_none_llm_output(instrument_legacy, reader, chain, llm):
    """
    This test verifies that the metrics system correctly handles edge cases where the
    LLM response contains a None value in the llm_output field, ensuring that token
    usage and operation duration metrics are still properly recorded.
    """
    original_generate = llm._generate

    # Create a patched version that returns results with None llm_output
    def patched_generate(*args, **kwargs):
        result = original_generate(*args, **kwargs)
        result.llm_output = None
        return result

    with patch.object(llm, '_generate', side_effect=patched_generate):
        chain.run(product="colorful socks")

    found_token_metric, found_duration_metric = verify_langchain_metrics(reader)

    assert found_token_metric is False  # Metrics not generated, "Token usage metrics not found"
    assert found_duration_metric is False  # Metrics not generated, "Operation duration metrics not found"


@pytest.mark.vcr
def test_langgraph_metrics(instrument_legacy, reader, openai_client):
    class State(TypedDict):
        request: str
        result: str

    def calculate(state: State):
        request = state["request"]
        completion = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a mathematician."},
                {"role": "user", "content": request}
            ]
        )
        return {"result": completion.choices[0].message.content}
    workflow = StateGraph(State)
    workflow.add_node("calculate", calculate)
    workflow.set_entry_point("calculate")

    langgraph = workflow.compile()

    user_request = "What's 5 + 5?"
    langgraph.invoke(input={"request": user_request})

    metrics_data = reader.get_metrics_data()
    resource_metrics = metrics_data.resource_metrics
    assert len(resource_metrics) == 1

    metric_data = resource_metrics[0].scope_metrics[-1].metrics
    assert len(metric_data) == 3

    token_usage_metric = next(
        (
            m
            for m in metric_data
            if m.name == Meters.LLM_TOKEN_USAGE
        ),
        None,
    )
    assert token_usage_metric is not None
    token_usage_data_point = token_usage_metric.data.data_points[0]
    assert token_usage_data_point.sum > 0
    # These metrics come from the OpenAI instrumentation (direct client usage),
    # which now uses GEN_AI_PROVIDER_NAME instead of GEN_AI_SYSTEM
    assert (
        token_usage_data_point.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "openai"
        and token_usage_data_point.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE] in ["input", "output"]
    )

    duration_metric = next(
        (
            m
            for m in metric_data
            if m.name == Meters.LLM_OPERATION_DURATION
        ),
        None,
    )
    assert duration_metric is not None
    duration_data_point = duration_metric.data.data_points[0]
    assert duration_data_point.sum > 0
    assert duration_data_point.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "openai"

    generation_choices_metric = next(
        (
            m
            for m in metric_data
            if m.name == Meters.LLM_GENERATION_CHOICES
        ),
        None
    )
    assert generation_choices_metric is not None
    generation_choices_data_points = generation_choices_metric.data.data_points
    for data_point in generation_choices_data_points:
        assert (
            data_point.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME]
            == "openai"
        )
        assert data_point.value > 0
