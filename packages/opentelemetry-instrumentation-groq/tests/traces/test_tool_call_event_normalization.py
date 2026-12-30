"""Tool calls from Groq SDK responses and stream accumulators must reach log bodies as
plain OpenAI-shaped dicts so argument stripping and serialization never fail."""

import json
from unittest.mock import MagicMock, patch

from groq.types.chat import ChatCompletion, ChatCompletionMessageToolCall
from groq.types.chat.chat_completion_message_tool_call import Function

from opentelemetry import context as context_api
from opentelemetry.instrumentation.groq.event_emitter import (
    emit_choice_events,
    emit_message_events,
    emit_streaming_response_events,
)
from opentelemetry.instrumentation.groq.utils import TRACELOOP_TRACE_CONTENT


def _tool_call_model(call_id="call_123", name="get_weather", arguments='{"city": "Paris"}'):
    return ChatCompletionMessageToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=arguments),
    )


def _chat_completion(tool_calls=None):
    message = {"role": "assistant", "content": None}
    if tool_calls is not None:
        message["tool_calls"] = [tc.model_dump() for tc in tool_calls]
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "llama-3.3-70b-versatile",
            "choices": [{"index": 0, "finish_reason": "tool_calls" if tool_calls else "stop", "message": message}],
        }
    )


def _logger():
    logger = MagicMock()
    logger.emit = MagicMock()
    return logger


def _bodies(logger):
    return [call.args[0].body for call in logger.emit.call_args_list]


class _ContentTracing:
    def __init__(self, enabled):
        self.enabled = enabled
        self._ctx = None
        self._patch_env = None
        self._patch_events = None

    def __enter__(self):
        self._patch_env = patch.dict("os.environ", {TRACELOOP_TRACE_CONTENT: "true" if self.enabled else "false"})
        self._patch_env.start()
        self._patch_events = patch(
            "opentelemetry.instrumentation.groq.event_emitter.should_emit_events", return_value=True
        )
        self._patch_events.start()
        ctx = context_api.set_value("override_enable_content_tracing", False, context_api.get_current())
        self._ctx = context_api.attach(ctx)
        return self

    def __exit__(self, *exc):
        context_api.detach(self._ctx)
        self._patch_events.stop()
        self._patch_env.stop()


def test_non_streaming_choice_tool_calls_are_dicts():
    logger = _logger()
    with _ContentTracing(True):
        emit_choice_events(_chat_completion([_tool_call_model()]), logger)

    bodies = _bodies(logger)
    assert len(bodies) == 1
    tool_calls = bodies[0]["tool_calls"]
    assert isinstance(tool_calls, list)
    assert isinstance(tool_calls[0], dict)
    assert tool_calls == [
        {
            "id": "call_123",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
    ]
    # Must survive JSON serialization for OTLP log export
    json.dumps(bodies[0])


def test_non_streaming_choice_tool_calls_stripped_but_emitted_when_content_disabled():
    logger = _logger()
    with _ContentTracing(False):
        emit_choice_events(_chat_completion([_tool_call_model()]), logger)

    bodies = _bodies(logger)
    # The choice event must still be emitted (only content/arguments stripped), not dropped by dont_throw
    assert len(bodies) == 1
    body = bodies[0]
    assert "content" not in body["message"]
    assert body["tool_calls"] == [{"id": "call_123", "type": "function", "function": {"name": "get_weather"}}]


def test_streaming_index_keyed_tool_calls_emitted_as_ordered_list():
    logger = _logger()
    # _accumulate_tool_calls in __init__.py builds {index: {"id", "function": {...}}} (not a list)
    accumulated = {
        1: {"id": "call_b", "type": "function", "function": {"name": "second", "arguments": "{}"}},
        0: {"id": "call_a", "type": "function", "function": {"name": "first", "arguments": '{"x":'}},
    }
    with _ContentTracing(True):
        emit_streaming_response_events("hello", "tool_calls", logger, tool_calls=accumulated)

    bodies = _bodies(logger)
    assert len(bodies) == 1
    assert bodies[0]["tool_calls"] == [
        {"id": "call_a", "type": "function", "function": {"name": "first", "arguments": '{"x":'}},
        {"id": "call_b", "type": "function", "function": {"name": "second", "arguments": "{}"}},
    ]


def test_streaming_tool_calls_stripped_but_emitted_when_content_disabled():
    logger = _logger()
    accumulated = {
        0: {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
    }
    with _ContentTracing(False):
        emit_streaming_response_events("", "tool_calls", logger, tool_calls=accumulated)

    bodies = _bodies(logger)
    assert len(bodies) == 1
    assert bodies[0]["tool_calls"] == [{"id": "call_a", "type": "function", "function": {"name": "get_weather"}}]


def test_prompt_message_with_sdk_tool_call_objects_strips_arguments_without_dropping_event():
    logger = _logger()
    # Multi-turn callers frequently pass SDK message.tool_calls objects straight back into messages
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [_tool_call_model()],
    }
    with _ContentTracing(False):
        emit_message_events({"messages": [message]}, logger)

    bodies = _bodies(logger)
    assert len(bodies) == 1
    assert bodies[0]["tool_calls"] == [{"id": "call_123", "type": "function", "function": {"name": "get_weather"}}]
    # Caller's input dict is never mutated
    assert message["tool_calls"][0] == _tool_call_model()
