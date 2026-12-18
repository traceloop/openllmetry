"""
Test for the fix of the issue where assistant message content is missing
when tool calls are present in LangGraph/LangChain instrumentation.

This test reproduces the issue reported in GitHub where gen_ai.input_messages
attributes were missing content for assistant messages that contained tool_calls.
"""

import json

import pytest
from unittest.mock import Mock
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from opentelemetry.instrumentation.langchain.span_utils import set_chat_request
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


def test_assistant_message_with_tool_calls_includes_content():
    """
    Test that when an assistant message has both content and tool_calls,
    both the content and tool_calls are included in the span attributes.

    This addresses the issue where content was missing when tool_calls were present.
    """
    mock_span = Mock()
    mock_span.set_attribute = Mock()
    mock_span_holder = Mock()
    mock_span_holder.request_model = None
    messages = [
        [
            HumanMessage(content="what is the current time? First greet me."),
            AIMessage(
                content="Hello! Let me check the current time for you.",
                tool_calls=[
                    {
                        "id": "call_qU7pH3EdQvzwkPyKPOdpgaKA",
                        "name": "get_current_time",
                        "args": {},
                    }
                ],
            ),
            ToolMessage(
                content="2025-08-15 08:15:21",
                tool_call_id="call_qU7pH3EdQvzwkPyKPOdpgaKA",
            ),
            AIMessage(content="The current time is 2025-08-15 08:15:21"),
        ]
    ]

    set_chat_request(mock_span, {}, messages, {}, mock_span_holder)

    call_args = [call[0] for call in mock_span.set_attribute.call_args_list]
    attributes = {args[0]: args[1] for args in call_args}

    input_messages = json.loads(attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])

    # Message 0: user message
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["type"] == "text"
    assert (
        input_messages[0]["parts"][0]["content"]
        == "what is the current time? First greet me."
    )

    # Message 1: assistant message with content and tool_calls
    assert input_messages[1]["role"] == "assistant"
    assert input_messages[1]["parts"][0]["type"] == "text"
    assert (
        input_messages[1]["parts"][0]["content"]
        == "Hello! Let me check the current time for you."
    )
    assert input_messages[1]["parts"][1]["type"] == "tool_call"
    assert input_messages[1]["parts"][1]["id"] == "call_qU7pH3EdQvzwkPyKPOdpgaKA"
    assert input_messages[1]["parts"][1]["name"] == "get_current_time"

    # Message 2: tool response message
    assert input_messages[2]["role"] == "tool"
    assert input_messages[2]["parts"][0]["type"] == "tool_call_response"
    assert input_messages[2]["parts"][0]["id"] == "call_qU7pH3EdQvzwkPyKPOdpgaKA"
    assert input_messages[2]["parts"][0]["response"] == "2025-08-15 08:15:21"

    # Message 3: assistant message with only content
    assert input_messages[3]["role"] == "assistant"
    assert input_messages[3]["parts"][0]["type"] == "text"
    assert (
        input_messages[3]["parts"][0]["content"]
        == "The current time is 2025-08-15 08:15:21"
    )


def test_assistant_message_with_only_tool_calls_no_content():
    """
    Test that when an assistant message has only tool_calls and no content,
    the tool_calls are still included and no text part is set.
    """
    mock_span = Mock()
    mock_span.set_attribute = Mock()
    mock_span_holder = Mock()
    mock_span_holder.request_model = None

    messages = [
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call_123", "name": "some_tool", "args": {"param": "value"}}
                ],
            )
        ]
    ]

    set_chat_request(mock_span, {}, messages, {}, mock_span_holder)

    call_args = [call[0] for call in mock_span.set_attribute.call_args_list]
    attributes = {args[0]: args[1] for args in call_args}

    input_messages = json.loads(attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])

    assert input_messages[0]["role"] == "assistant"
    # No text part since content is empty; only tool_call parts
    tool_call_parts = [p for p in input_messages[0]["parts"] if p["type"] == "tool_call"]
    assert len(tool_call_parts) == 1
    assert tool_call_parts[0]["id"] == "call_123"
    assert tool_call_parts[0]["name"] == "some_tool"

    text_parts = [p for p in input_messages[0]["parts"] if p["type"] == "text"]
    assert len(text_parts) == 0


def test_assistant_message_with_only_content_no_tool_calls():
    """
    Test that when an assistant message has only content and no tool_calls,
    the content is included and no tool_call parts are set.
    """
    mock_span = Mock()
    mock_span.set_attribute = Mock()
    mock_span_holder = Mock()
    mock_span_holder.request_model = None

    messages = [[AIMessage(content="Just a regular response with no tool calls")]]

    set_chat_request(mock_span, {}, messages, {}, mock_span_holder)

    call_args = [call[0] for call in mock_span.set_attribute.call_args_list]
    attributes = {args[0]: args[1] for args in call_args}

    input_messages = json.loads(attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])

    assert input_messages[0]["role"] == "assistant"
    assert input_messages[0]["parts"][0]["type"] == "text"
    assert (
        input_messages[0]["parts"][0]["content"]
        == "Just a regular response with no tool calls"
    )

    tool_call_parts = [p for p in input_messages[0]["parts"] if p["type"] == "tool_call"]
    assert len(tool_call_parts) == 0


# Anthropic returns tool calls as "tool_use" content blocks, and langchain-anthropic
# also parses them into message.tool_calls. Each call must become one tool_call part,
# not a tool_call part plus the raw block dumped as a JSON text part.

_TOOL_USE_BLOCK = {
    "type": "tool_use",
    "id": "toolu_01",
    "name": "get_weather",
    "input": {"city": "Valencia"},
}
_TOOL_CALL = {"id": "toolu_01", "name": "get_weather", "args": {"city": "Valencia"}}


def _input_messages(messages):
    mock_span = Mock()
    mock_span.set_attribute = Mock()
    mock_span_holder = Mock()
    mock_span_holder.request_model = None
    set_chat_request(mock_span, {}, [messages], {}, mock_span_holder)
    attributes = {c[0][0]: c[0][1] for c in mock_span.set_attribute.call_args_list}
    return json.loads(attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])


def _assert_single_tool_call(parts):
    tool_call_parts = [p for p in parts if p["type"] == "tool_call"]
    assert len(tool_call_parts) == 1
    assert tool_call_parts[0]["id"] == "toolu_01"
    assert tool_call_parts[0]["name"] == "get_weather"
    assert tool_call_parts[0]["arguments"] == {"city": "Valencia"}
    assert not any("tool_use" in p.get("content", "") for p in parts if p["type"] == "text")


def test_anthropic_tool_use_only_history_message_has_one_tool_call_part():
    messages = [
        HumanMessage(content="Weather in Valencia?"),
        AIMessage(content=[_TOOL_USE_BLOCK], tool_calls=[_TOOL_CALL]),
    ]

    input_messages = _input_messages(messages)

    assert input_messages[1]["role"] == "assistant"
    assert input_messages[1]["parts"] == [
        {"type": "tool_call", "id": "toolu_01", "name": "get_weather", "arguments": {"city": "Valencia"}}
    ]


def test_anthropic_text_and_tool_use_history_message_keeps_text():
    messages = [
        AIMessage(
            content=[{"type": "text", "text": "Let me check."}, _TOOL_USE_BLOCK],
            tool_calls=[_TOOL_CALL],
        ),
    ]

    parts = _input_messages(messages)[0]["parts"]

    assert parts[0] == {"type": "text", "content": "Let me check."}
    assert len(parts) == 2
    _assert_single_tool_call(parts)


def _anthropic_like_tool_model():
    from langchain_core.language_models import BaseChatModel
    from langchain_core.outputs import ChatGeneration, ChatResult

    class AnthropicLikeToolModel(BaseChatModel):
        """Replies with a tool call the way langchain-anthropic does."""

        @property
        def _llm_type(self) -> str:
            return "anthropic-like"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            message = AIMessage(content=[_TOOL_USE_BLOCK], tool_calls=[_TOOL_CALL])
            return ChatResult(generations=[ChatGeneration(message=message)])

    return AnthropicLikeToolModel()


def _chat_span_output_parts(span_exporter):
    chat_spans = [
        s for s in span_exporter.get_finished_spans()
        if s.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME) == "chat"
    ]
    assert len(chat_spans) == 1
    output = json.loads(chat_spans[0].attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    return output[0]["parts"]


def test_anthropic_tool_use_reply_has_one_tool_call_part_on_invoke(instrument_legacy, span_exporter):
    _anthropic_like_tool_model().invoke("Weather in Valencia?")
    parts = _chat_span_output_parts(span_exporter)
    assert len(parts) == 1
    _assert_single_tool_call(parts)


@pytest.mark.asyncio
async def test_anthropic_tool_use_reply_has_one_tool_call_part_on_ainvoke(instrument_legacy, span_exporter):
    await _anthropic_like_tool_model().ainvoke("Weather in Valencia?")
    parts = _chat_span_output_parts(span_exporter)
    assert len(parts) == 1
    _assert_single_tool_call(parts)


def test_tool_use_block_without_parsed_tool_call_is_kept():
    """A hand-built or imported message can carry a tool_use block with no
    tool_calls entry. The call must not be dropped."""
    messages = [AIMessage(content=[_TOOL_USE_BLOCK])]

    parts = _input_messages(messages)[0]["parts"]

    assert len(parts) == 1
    assert parts[0]["type"] == "text"
    assert json.loads(parts[0]["content"])["id"] == "toolu_01"


def test_only_tool_use_blocks_matching_a_tool_call_are_skipped():
    other_block = dict(_TOOL_USE_BLOCK, id="toolu_02")
    messages = [AIMessage(content=[_TOOL_USE_BLOCK, other_block], tool_calls=[_TOOL_CALL])]

    parts = _input_messages(messages)[0]["parts"]

    _assert_single_tool_call([p for p in parts if p["type"] == "tool_call"])
    text_parts = [p for p in parts if p["type"] == "text"]
    assert len(text_parts) == 1
    assert json.loads(text_parts[0]["content"])["id"] == "toolu_02"


def test_tool_use_block_with_non_string_id_is_kept_without_error():
    odd_block = dict(_TOOL_USE_BLOCK, id=["toolu_01"])
    messages = [AIMessage(content=[odd_block], tool_calls=[_TOOL_CALL])]

    parts = _input_messages(messages)[0]["parts"]

    _assert_single_tool_call([p for p in parts if p["type"] == "tool_call"])
    text_parts = [p for p in parts if p["type"] == "text"]
    assert len(text_parts) == 1
    assert json.loads(text_parts[0]["content"])["id"] == ["toolu_01"]
