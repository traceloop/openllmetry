"""End-to-end tests: a response with parallel tool calls is one output message.

The agent runs against recorded OpenAI Responses API traffic, through the
sync, async and streamed Runner entry points.  The first model turn calls
both tools in one response; its span must carry a single assistant message
holding both tool_call parts, finishing with "tool_call".
"""

import json

import pytest
from agents import Agent, ModelSettings, Runner, function_tool
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

QUERY = "What is the weather and the local time in London? Call both tools at once."


@function_tool
def get_weather(city: str) -> str:
    """Gets the current weather for a city."""
    return "Cloudy, 15C"


@function_tool
def get_time(city: str) -> str:
    """Gets the current local time in a city."""
    return "14:05"


@pytest.fixture
def parallel_tools_agent():
    return Agent(
        name="ParallelToolsAgent",
        instructions="Answer using the tools. Call every tool you need in a single turn.",
        model="gpt-4.1",
        tools=[get_weather, get_time],
        model_settings=ModelSettings(parallel_tool_calls=True, temperature=0),
    )


def _response_spans(exporter):
    spans = [s for s in exporter.get_finished_spans() if s.name == "openai.response"]
    return sorted(spans, key=lambda s: s.start_time)


def _assert_parallel_calls_in_one_message(exporter):
    response_spans = _response_spans(exporter)
    assert len(response_spans) == 2, [s.name for s in exporter.get_finished_spans()]
    tool_turn, answer_turn = response_spans

    messages = json.loads(tool_turn.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert len(messages) == 1
    message = messages[0]
    assert message["role"] == "assistant"
    assert message["finish_reason"] == "tool_call"
    assert [p["type"] for p in message["parts"]] == ["tool_call", "tool_call"]
    assert sorted(p["name"] for p in message["parts"]) == ["get_time", "get_weather"]
    assert all(p["arguments"] == {"city": "London"} for p in message["parts"])
    assert len({p["id"] for p in message["parts"]}) == 2
    assert tool_turn.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("tool_call",)

    answer = json.loads(answer_turn.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert len(answer) == 1
    assert answer[0]["finish_reason"] == "stop"
    assert [p["type"] for p in answer[0]["parts"]] == ["text"]
    assert answer_turn.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)


@pytest.mark.vcr
def test_parallel_tool_calls_sync(exporter, parallel_tools_agent):
    Runner.run_sync(parallel_tools_agent, QUERY)

    _assert_parallel_calls_in_one_message(exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_parallel_tool_calls_async(exporter, parallel_tools_agent):
    await Runner.run(parallel_tools_agent, QUERY)

    _assert_parallel_calls_in_one_message(exporter)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_parallel_tool_calls_streamed(exporter, parallel_tools_agent):
    result = Runner.run_streamed(parallel_tools_agent, QUERY)
    async for _ in result.stream_events():
        pass

    _assert_parallel_calls_in_one_message(exporter)
