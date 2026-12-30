from dataclasses import asdict
from enum import Enum
from typing import Union

from opentelemetry.instrumentation.cohere._logs_compat import Logger, LogRecord
from opentelemetry.instrumentation.cohere.event_models import ChoiceEvent, MessageEvent
from opentelemetry.instrumentation.cohere.utils import (
    should_emit_events,
    should_send_prompts,
    to_dict,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import (
    LLMRequestTypeValues,
)


class Roles(Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


VALID_MESSAGE_ROLES = {role.value for role in Roles}
"""The valid roles for naming the message event."""

EVENT_ATTRIBUTES = {
    GenAIAttributes.GEN_AI_SYSTEM: GenAIAttributes.GenAiSystemValues.COHERE.value
}
"""The attributes to be used for the event."""


def emit_input_event(event_logger, llm_request_type: str, kwargs):
    if not should_emit_events() or event_logger is None:
        return
    event_params = {}

    if llm_request_type == LLMRequestTypeValues.CHAT:
        event_params = {"content": kwargs.get("message", kwargs.get("messages")), "role": "user"}
    elif llm_request_type == LLMRequestTypeValues.RERANK:
        event_params = {
            "content": {
                "query": kwargs.get("query"),
                "documents": kwargs.get("documents"),
            },
            "role": "user",
        }
    elif llm_request_type == LLMRequestTypeValues.COMPLETION:
        event_params = {"content": kwargs.get("prompt"), "role": "user"}

    emit_event(MessageEvent(**event_params), event_logger)


def emit_response_events(event_logger, llm_request_type: str, response):
    if not should_emit_events() or event_logger is None or response is None:
        return

    if llm_request_type == LLMRequestTypeValues.EMBEDDING:
        # An embedding has no message or finish reason, so a choice event would carry nothing.
        return

    if llm_request_type == LLMRequestTypeValues.COMPLETION:
        for index, generation in enumerate(response.generations):
            emit_event(
                _parse_response_event(index, llm_request_type, generation),
                event_logger,
            )
    else:
        emit_event(_parse_response_event(0, llm_request_type, response), event_logger)


def emit_event(
    event: Union[MessageEvent, ChoiceEvent], event_logger: Union[Logger, None]
) -> None:
    """
    Emit an event to the OpenTelemetry SDK.

    Args:
        event: The event to emit.
    """
    if not should_emit_events() or event_logger is None:
        return

    if isinstance(event, MessageEvent):
        _emit_message_event(event, event_logger)
    elif isinstance(event, ChoiceEvent):
        _emit_choice_event(event, event_logger)
    else:
        raise TypeError("Unsupported event type")


def _emit_message_event(event: MessageEvent, event_logger: Logger) -> None:
    body = asdict(event)

    if event.role in VALID_MESSAGE_ROLES:
        name = "gen_ai.{}.message".format(event.role)
        # According to the semantic conventions, the role is conditionally required if available
        # and not equal to the "role" in the message name. So, remove the role from the body if
        # it is the same as the in the event name.
        body.pop("role", None)
    else:
        name = "gen_ai.user.message"

    # According to the semantic conventions, only the assistant role has tool call
    if event.role != Roles.ASSISTANT.value and event.tool_calls is not None:
        del body["tool_calls"]
    elif event.tool_calls is None:
        del body["tool_calls"]

    if not should_send_prompts():
        del body["content"]
        if body.get("tool_calls") is not None:
            for tool_call in body["tool_calls"]:
                tool_call["function"].pop("arguments", None)

    log_record = LogRecord(
        body=body,
        attributes=EVENT_ATTRIBUTES,
        event_name=name
    )
    event_logger.emit(log_record)


def _emit_choice_event(event: ChoiceEvent, event_logger: Logger) -> None:
    body = asdict(event)
    if event.message.get("role") == Roles.ASSISTANT.value:
        # According to the semantic conventions, the role is conditionally required if available
        # and not equal to "assistant", so remove the role from the body if it is "assistant".
        body["message"].pop("role", None)

    if event.tool_calls is None:
        del body["tool_calls"]

    if not should_send_prompts():
        body["message"].pop("content", None)
        if body.get("tool_calls") is not None:
            for tool_call in body["tool_calls"]:
                tool_call["function"].pop("arguments", None)

    log_record = LogRecord(
        body=body,
        attributes=EVENT_ATTRIBUTES,
        event_name="gen_ai.choice"

    )
    event_logger.emit(log_record)


def _parse_response_event(index: int, llm_request_type: str, response) -> ChoiceEvent:
    event_params = {"index": index, "message": {}, "finish_reason": "unknown"}
    response_dict = to_dict(response)

    if llm_request_type == LLMRequestTypeValues.RERANK:
        if isinstance(response_dict, dict):
            results = response_dict.get("results") or []
        else:
            results = getattr(response, "results", None) or []
        event_params["message"] = {
            "content": [
                {
                    "index": result.get("index"),
                    "document": result.get("document"),
                    "relevance_score": result.get("relevance_score"),
                }
                if isinstance(result, dict)
                else {
                    "index": result.index,
                    "document": result.document,
                    "relevance_score": result.relevance_score,
                }
                for result in results
            ],
            "role": "assistant",
        }
    elif llm_request_type in (
        LLMRequestTypeValues.CHAT,
        LLMRequestTypeValues.COMPLETION,
    ):
        if isinstance(response_dict, dict) and "message" in response_dict:
            message = to_dict(response_dict.get("message")) or {}
            event_params["message"] = {"content": message.get("content"), "role": "assistant"}
            event_params["finish_reason"] = response_dict.get("finish_reason") or "unknown"
        else:
            event_params["message"] = {"content": response.text, "role": "assistant"}
            event_params["finish_reason"] = response.finish_reason

    return ChoiceEvent(**event_params)
