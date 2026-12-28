import logging
import pydantic
import re
import threading
import time
from typing import Any, Optional, Union
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import nullcontext

from openai import AsyncStream, Stream
from openai._legacy_response import LegacyAPIResponse
from openai._response import APIResponse, AsyncAPIResponse
from opentelemetry import context as context_api, trace
from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
    openai_attributes as OpenAIAttributes,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import (
    SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY,
    SpanAttributes,
)
from opentelemetry.trace import SpanKind, Span, StatusCode, Tracer
from typing_extensions import NotRequired
from wrapt import ObjectProxy

from opentelemetry.instrumentation.openai.shared import (
    _build_tool_def_dict,
    _extract_model_name_from_provider_format,
    _get_openai_base_url,
    _parse_arguments,
    _set_request_attributes,
    _set_span_attribute,
    _set_tool_definitions_json,
    metric_shared_attributes,
    model_as_dict,
)
from opentelemetry.instrumentation.openai.shared.config import Config

from opentelemetry.instrumentation.openai.utils import (
    _with_responses_telemetry_wrapper,
    dont_throw,
    json_dumps,
    should_send_prompts,
)


def _get_openai_not_given_types() -> tuple:
    try:
        from openai import NotGiven
        return (NotGiven,)
    except ImportError:
        return ()


def _get_openai_sentinel_types() -> tuple:
    """Dynamically discover OpenAI sentinel types available in this SDK version.

    OpenAI SDK uses sentinel objects (NOT_GIVEN, Omit) for unset optional parameters.
    These types may not exist in older SDK versions, so we discover them at runtime.
    """
    sentinel_types = list(_get_openai_not_given_types())
    try:
        from openai import Omit
        sentinel_types.append(Omit)
    except ImportError:
        pass
    return tuple(sentinel_types)


# Tuples of OpenAI sentinel types for isinstance() checks (empty if none available)
_OPENAI_NOT_GIVEN_TYPES: tuple = _get_openai_not_given_types()
_OPENAI_SENTINEL_TYPES: tuple = _get_openai_sentinel_types()

# Conditional imports for backward compatibility
try:
    from openai.types.responses import (
        FunctionToolParam,
        Response,
        ResponseInputItemParam,
        ResponseInputParam,
        ResponseOutputItem,
        ResponseUsage,
        ToolParam,
    )
    from openai.types.responses.response_output_message_param import (
        ResponseOutputMessageParam,
    )
    RESPONSES_AVAILABLE = True
except ImportError:
    # Fallback types for older OpenAI SDK versions
    from typing import Dict, List

    # Create basic fallback types
    FunctionToolParam = Dict[str, Any]
    Response = Any
    ResponseInputItemParam = Dict[str, Any]
    ResponseInputParam = Union[str, List[Dict[str, Any]]]
    ResponseOutputItem = Dict[str, Any]
    ResponseUsage = Dict[str, Any]
    ToolParam = Dict[str, Any]
    ResponseOutputMessageParam = Dict[str, Any]
    RESPONSES_AVAILABLE = False

logger = logging.getLogger(__name__)

SPAN_NAME = "openai.response"


def _sanitize_sentinel_values(kwargs: dict) -> dict:
    """Remove OpenAI sentinel values (NOT_GIVEN, Omit) from kwargs.

    OpenAI SDK uses sentinel objects for unset optional parameters.
    These don't have dict methods like .get(), causing errors when
    code chains calls like kwargs.get("reasoning", {}).get("summary").

    This removes sentinel values so the default (e.g., {}) is used instead
    when calling .get() on the sanitized dict.

    If no sentinel types are available (older SDK), returns kwargs unchanged.
    """
    if not _OPENAI_SENTINEL_TYPES:
        return kwargs
    return {k: v for k, v in kwargs.items()
            if not isinstance(v, _OPENAI_SENTINEL_TYPES)}


def prepare_input_param(input_param: ResponseInputItemParam) -> ResponseInputItemParam:
    """
    Looks like OpenAI API infers the type "message" if the shape is correct,
    but type is not specified.
    It is marked as required on the message types. We add this to our
    traced data to make it work.
    """
    try:
        d = model_as_dict(input_param)
        if "type" not in d:
            d["type"] = "message"
        if RESPONSES_AVAILABLE:
            return ResponseInputItemParam(**d)
        else:
            return d
    except Exception:
        return input_param


def process_input(inp: ResponseInputParam) -> ResponseInputParam:
    if not isinstance(inp, list):
        return inp
    return [prepare_input_param(item) for item in inp]


def is_validator_iterator(content):
    """
    Some OpenAI objects contain fields typed as Iterable, which pydantic
    internally converts to a ValidatorIterator, and they cannot be trivially
    serialized without consuming the iterator to, for example, a list.

    See: https://github.com/pydantic/pydantic/issues/9541#issuecomment-2189045051
    """
    return re.search(r"pydantic.*ValidatorIterator'>$", str(type(content)))


# OpenAI API accepts output messages without an ID in its inputs, but
# the ID is marked as required in the output type.
if RESPONSES_AVAILABLE:
    class ResponseOutputMessageParamWithoutId(ResponseOutputMessageParam):
        id: NotRequired[str]
else:
    # Fallback for older SDK versions
    ResponseOutputMessageParamWithoutId = dict


class TracedData(pydantic.BaseModel):
    start_time: float  # time.time_ns()
    response_id: str
    # actually Union[str, list[Union[ResponseInputItemParam, ResponseOutputMessageParamWithoutId]]],
    # but this only works properly in Python 3.10+ / newer pydantic
    input: Any
    # system message
    instructions: Optional[str] = pydantic.Field(default=None)
    # TODO: remove Any with newer Python / pydantic
    tools: Optional[list[Union[Any, ToolParam]]] = pydantic.Field(default=None)
    output_blocks: Optional[dict[str, ResponseOutputItem]] = pydantic.Field(
        default=None
    )
    usage: Optional[ResponseUsage] = pydantic.Field(default=None)
    output_text: Optional[str] = pydantic.Field(default=None)
    request_model: Optional[str] = pydantic.Field(default=None)
    response_model: Optional[str] = pydantic.Field(default=None)

    # Reasoning attributes
    request_reasoning_summary: Optional[str] = pydantic.Field(default=None)
    request_reasoning_effort: Optional[str] = pydantic.Field(default=None)
    response_reasoning_effort: Optional[str] = pydantic.Field(default=None)

    # OpenAI service tier
    request_service_tier: Optional[str] = pydantic.Field(default=None)
    response_service_tier: Optional[str] = pydantic.Field(default=None)

    # Response status from Responses API ("completed", "incomplete", "failed", etc.)
    response_status: Optional[str] = pydantic.Field(default=None)
    # Reason from incomplete_details when status is "incomplete"
    incomplete_reason: Optional[str] = pydantic.Field(default=None)

    # Trace context - to maintain trace continuity across async operations
    trace_context: Any = pydantic.Field(default=None)

    # True only when this process created the response. One first seen by a retrieve(), e.g. another worker's,
    # is not ours to record metrics for. False by default, so a path that forgets to set it can't double count.
    started_here: bool = pydantic.Field(default=False)

    # Whether the create streamed, so a retrieve() that finishes a background stream keeps its stream label
    is_streaming: bool = pydantic.Field(default=False)

    class Config:
        arbitrary_types_allowed = True


responses: dict[str, TracedData] = {}

# Statuses after which a response never changes again, so its entry can be freed and its span emitted.
_TERMINAL_STATUSES = frozenset({"completed", "incomplete", "failed", "cancelled"})

# IDs whose finished span was already emitted, so a later retrieve() doesn't emit a degraded duplicate.
_MAX_TRACKED_COMPLETED_RESPONSES = 2048
_completed_response_ids: "OrderedDict[str, None]" = OrderedDict()
_completed_response_ids_lock = threading.Lock()


def _mark_response_completed(response_id: str) -> None:
    """Record response_id as finished, evicting the oldest IDs past the cap.

    Caller must hold _completed_response_ids_lock.
    """
    _completed_response_ids[response_id] = None
    while len(_completed_response_ids) > _MAX_TRACKED_COMPLETED_RESPONSES:
        _completed_response_ids.popitem(last=False)


def _record_traced_data(response_id: str, traced_data: TracedData, finished: bool) -> bool:
    """Store an unfinished response, or mark it finished and drop its entry, in one locked step.

    Returns True only for the first caller finishing response_id, which then emits its span.
    Doing the write under the same lock stops a slower poll restoring stale data after completion.
    """
    with _completed_response_ids_lock:
        if response_id in _completed_response_ids:
            _completed_response_ids.move_to_end(response_id)
            responses.pop(response_id, None)
            return False
        if not finished:
            responses[response_id] = traced_data
            return False
        _mark_response_completed(response_id)
        responses.pop(response_id, None)
        return True


def _mark_single_call_completed(response_id: str) -> None:
    """Mark response_id completed unless an in-flight background entry already owns it."""
    with _completed_response_ids_lock:
        if response_id not in responses:
            if response_id in _completed_response_ids:
                _completed_response_ids.move_to_end(response_id)
            else:
                _mark_response_completed(response_id)


def _store_unfinished_single_call(response_id: str, traced_data: TracedData) -> None:
    """Store an unfinished response for follow-up retrieve() without overwriting an existing entry."""
    with _completed_response_ids_lock:
        if response_id in _completed_response_ids:
            _completed_response_ids.move_to_end(response_id)
            return
        if response_id not in responses:
            responses[response_id] = traced_data


def _claim_cancelled_response(response_id: str) -> Optional[TracedData]:
    """Pop the entry for a cancelled response and mark it finished, so a later retrieve() can't restore it."""
    with _completed_response_ids_lock:
        if response_id in _completed_response_ids:
            _completed_response_ids.move_to_end(response_id)
        else:
            _mark_response_completed(response_id)
        return responses.pop(response_id, None)


def _was_response_already_completed(response_id: str) -> bool:
    """Return True if response_id's finished span was already emitted."""
    with _completed_response_ids_lock:
        return response_id in _completed_response_ids


def _derive_finish_reason(traced_data: TracedData) -> str:
    """Derive finish_reason from response.status instead of fabricating from block types.

    Mapping:
      completed + tool calls → "tool_call"
      completed + no tool calls → "stop"
      incomplete + max_output_tokens → "length"
      incomplete + content_filter → "content_filter"
      incomplete + other → "length"
      failed → "error"
      None/unknown → ""
    """
    status = traced_data.response_status
    if not status:
        return ""
    if status == "completed":
        if traced_data.output_blocks:
            for block in traced_data.output_blocks.values():
                block_dict = model_as_dict(block)
                if block_dict.get("type") in (
                    "function_call", "file_search_call", "web_search_call",
                    "computer_call", "code_interpreter_call",
                ):
                    return "tool_call"
        return "stop"
    if status == "incomplete":
        reason = traced_data.incomplete_reason
        if reason == "content_filter":
            return "content_filter"
        return "length"
    if status in ("failed", "cancelled"):
        return "error"
    return ""


def parse_response(response: Union[LegacyAPIResponse, APIResponse, Response]) -> Response:
    if isinstance(response, (LegacyAPIResponse, APIResponse)):
        return response.parse()
    return response


async def async_parse_response(response: Union[LegacyAPIResponse, APIResponse, AsyncAPIResponse, Response]) -> Response:
    if isinstance(response, AsyncAPIResponse):
        return await response.parse()
    return parse_response(response)


def _report_unparseable_response(e: Exception) -> None:
    """The instrumentation couldn't parse a raw response, so the call goes untraced.
    Report it like `dont_throw` does, without marking the (successful) API call as an error."""
    logger.debug("OpenLLMetry failed to parse the raw response; leaving the call untraced: %s", e)
    try:
        if Config.exception_logger:
            Config.exception_logger(e)
    except Exception:
        pass  # a failing callback must not reach the caller either


def get_tools_from_kwargs(kwargs: dict) -> list[ToolParam]:
    tools_input = kwargs.get("tools", [])
    # Handle case where tools key exists but value is None
    # (e.g., when wrappers like openai-guardrails pass tools=None)
    if tools_input is None:
        tools_input = []
    tools = []

    for tool in tools_input:
        if tool.get("type") == "function":
            if RESPONSES_AVAILABLE:
                tools.append(FunctionToolParam(**tool))
            else:
                tools.append(tool)

    return tools


def process_content_block(
    block: dict[str, Any],
) -> dict[str, Any]:
    block_type = block.get("type")
    if block_type in ["text", "input_text", "output_text"]:
        return {"type": "text", "text": block.get("text")}
    elif block_type in ["image", "input_image", "output_image"]:
        return {
            "type": "image",
            "image_url": block.get("image_url"),
            "detail": block.get("detail"),
            "file_id": block.get("file_id"),
        }
    elif block_type in ["file", "input_file", "output_file"]:
        return {
            "type": "file",
            "file_id": block.get("file_id"),
            "filename": block.get("filename"),
            "file_data": block.get("file_data"),
        }
    return block


@dont_throw
def prepare_kwargs_for_shared_attributes(kwargs):
    """
    Prepare kwargs for the shared _set_request_attributes function.
    Maps responses API specific parameters to the common format.
    """
    prepared_kwargs = kwargs.copy()

    # Map max_output_tokens to max_tokens for the shared function
    if "max_output_tokens" in kwargs:
        prepared_kwargs["max_tokens"] = kwargs["max_output_tokens"]

    return prepared_kwargs


def _set_responses_json_messages(traced_response: TracedData, span: Span):
    """Set gen_ai.input.messages and gen_ai.output.messages as JSON.

    finish_reason is derived from response.status via _derive_finish_reason(),
    not fabricated from output block types.
    """
    # Build input messages
    input_messages = []
    if traced_response.instructions:
        input_messages.append({
            "role": "system",
            "parts": [{"type": "text", "content": traced_response.instructions}],
        })
    if isinstance(traced_response.input, str):
        input_messages.append({
            "role": "user",
            "parts": [{"type": "text", "content": traced_response.input}],
        })
    elif traced_response.input:
        for block in traced_response.input:
            block_dict = model_as_dict(block)
            block_type = block_dict.get("type", "message")
            if block_type == "message":
                content = block_dict.get("content")
                if is_validator_iterator(content):
                    content = [process_content_block(b) for b in content]
                parts = []
                if isinstance(content, str):
                    parts.append({"type": "text", "content": content})
                elif isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict):
                            item_type = item.get("type", "")
                            if item_type in ("text", "input_text", "output_text"):
                                parts.append({"type": "text", "content": item.get("text", "")})
                            elif item_type in ("image", "input_image", "output_image"):
                                if item.get("image_url"):
                                    parts.append({"type": "uri", "modality": "image", "uri": item.get("image_url")})
                                elif item.get("file_id"):
                                    parts.append({"type": "file", "modality": "image", "file_id": item.get("file_id")})
                            elif item_type in ("file", "input_file", "output_file"):
                                parts.append({
                                    "type": "file",
                                    "file_id": item.get("file_id"),
                                    "filename": item.get("filename"),
                                })
                            else:
                                # GenericPart for unrecognized types — preserve type, wrap content
                                parts.append({"type": item_type or "unknown", "content": item})
                        else:
                            parts.append({"type": "text", "content": str(item)})
                input_messages.append({
                    "role": block_dict.get("role", "user"),
                    "parts": parts,
                })
            elif block_type == "function_call":
                input_messages.append({
                    "role": "assistant",
                    "parts": [{
                        "type": "tool_call",
                        "name": block_dict.get("name"),
                        "id": block_dict.get("call_id") or block_dict.get("id"),
                        "arguments": _parse_arguments(block_dict.get("arguments")),
                    }],
                })
            elif block_type == "function_call_output":
                input_messages.append({
                    "role": "tool",
                    "parts": [{
                        "type": "tool_call_response",
                        "id": block_dict.get("call_id"),
                        "response": block_dict.get("output", ""),
                    }],
                })

    _set_span_attribute(span, GenAIAttributes.GEN_AI_INPUT_MESSAGES, json_dumps(input_messages))

    # Build output messages
    output_messages = []
    if traced_response.output_blocks:
        parts = []
        if traced_response.output_text:
            parts.append({"type": "text", "content": traced_response.output_text})
        for block in traced_response.output_blocks.values():
            block_dict = model_as_dict(block)
            block_type = block_dict.get("type")
            if block_type == "function_call":
                parts.append({
                    "type": "tool_call",
                    "name": block_dict.get("name"),
                    # call_id, not the item id: function_call_output refers to the call by call_id
                    "id": block_dict.get("call_id") or block_dict.get("id"),
                    "arguments": _parse_arguments(block_dict.get("arguments")),
                })
            elif block_type == "reasoning":
                summary = block_dict.get("summary")
                if summary is not None and summary != []:
                    if isinstance(summary, (dict, list)):
                        parts.append({"type": "reasoning", "content": json_dumps(summary)})
                    else:
                        parts.append({"type": "reasoning", "content": summary})
        if parts:
            output_messages.append({
                "role": "assistant",
                "parts": parts,
                "finish_reason": _derive_finish_reason(traced_response),
            })

    _set_span_attribute(span, GenAIAttributes.GEN_AI_OUTPUT_MESSAGES, json_dumps(output_messages))

    # Tool definitions as JSON
    if traced_response.tools:
        tool_defs = [
            d for tp in traced_response.tools
            if (d := _build_tool_def_dict(model_as_dict(tp)))
        ]
        _set_tool_definitions_json(span, tool_defs)


def set_data_attributes(traced_response: TracedData, span: Span):
    _set_span_attribute(span, GenAIAttributes.GEN_AI_OPERATION_NAME, "chat")
    _set_span_attribute(span, GenAIAttributes.GEN_AI_RESPONSE_ID, traced_response.response_id)

    response_model = _extract_model_name_from_provider_format(traced_response.response_model)
    _set_span_attribute(span, GenAIAttributes.GEN_AI_RESPONSE_MODEL, response_model)

    _set_span_attribute(span, OpenAIAttributes.OPENAI_RESPONSE_SERVICE_TIER, traced_response.response_service_tier)
    if usage := traced_response.usage:
        _set_span_attribute(span, GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, usage.input_tokens)
        _set_span_attribute(span, GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, usage.output_tokens)
        _set_span_attribute(span, SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS, usage.total_tokens)

        if usage.input_tokens_details:
            _set_span_attribute(
                span,
                GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
                usage.input_tokens_details.cached_tokens,
            )

        reasoning_tokens = None
        tokens_details = (
            usage.get("output_tokens_details") if isinstance(usage, dict)
            else getattr(usage, "output_tokens_details", None)
        )
        if tokens_details:
            reasoning_tokens = (
                tokens_details.get("reasoning_tokens") if isinstance(tokens_details, dict)
                else getattr(tokens_details, "reasoning_tokens", None)
            )
        _set_span_attribute(span, SpanAttributes.GEN_AI_USAGE_REASONING_TOKENS, reasoning_tokens)

    _set_span_attribute(
        span,
        SpanAttributes.GEN_AI_REQUEST_REASONING_SUMMARY,
        traced_response.request_reasoning_summary,
    )
    _set_span_attribute(
        span,
        SpanAttributes.GEN_AI_REQUEST_REASONING_EFFORT,
        traced_response.request_reasoning_effort,
    )
    _set_span_attribute(
        span,
        SpanAttributes.GEN_AI_RESPONSE_REASONING_EFFORT,
        traced_response.response_reasoning_effort,
    )

    finish_reason = _derive_finish_reason(traced_response)
    if finish_reason:
        _set_span_attribute(
            span,
            GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS,
            (finish_reason,),
        )

    if should_send_prompts():
        _set_responses_json_messages(traced_response, span)


@dont_throw
def _record_metrics(
    token_histogram,
    duration_histogram,
    instance,
    start_time: int,
    response_model: Optional[str],
    usage=None,
    is_streaming: bool = False,
    error_type: Optional[str] = None,
):
    """Record one operation's duration (with error.type on failure) and its input/output token usage."""
    attributes = metric_shared_attributes(
        response_model=response_model,
        operation="chat",
        server_address=_get_openai_base_url(instance),
        is_streaming=is_streaming,
    )
    if error_type:
        attributes[ERROR_TYPE] = error_type
    if duration_histogram:
        duration_histogram.record((time.time_ns() - start_time) / 1e9, attributes=attributes)
    if usage and token_histogram:
        for token_type, count in (("input", usage.input_tokens), ("output", usage.output_tokens)):
            token_histogram.record(
                count, attributes={**attributes, GenAIAttributes.GEN_AI_TOKEN_TYPE: token_type}
            )


def _find_header_value(headers, target_lower: str):
    """Return (found, value) for the last case-insensitive match in a Mapping."""
    if not isinstance(headers, Mapping):
        return False, None
    found = False
    matched_value = None
    for key, value in headers.items():
        if isinstance(key, str) and key.lower() == target_lower:
            found = True
            matched_value = value
    return found, matched_value


def _is_raw_response_call(kwargs: dict, instance=None) -> bool:
    found, value = _find_header_value(kwargs.get("extra_headers"), "x-stainless-raw-response")
    if found and not isinstance(value, _OPENAI_NOT_GIVEN_TYPES):
        return bool(value) and not isinstance(value, _OPENAI_SENTINEL_TYPES)
    client = getattr(instance, "_client", None)
    client_headers = getattr(client, "_custom_headers", None)
    if not isinstance(client_headers, Mapping):
        client_headers = getattr(client, "default_headers", None)
    found, value = _find_header_value(client_headers, "x-stainless-raw-response")
    return found and bool(value) and not isinstance(value, _OPENAI_SENTINEL_TYPES)


def _is_background_call(kwargs: dict) -> bool:
    extra_body = kwargs.get("extra_body")
    if isinstance(extra_body, Mapping) and "background" in extra_body:
        background = extra_body["background"]
        if not isinstance(background, _OPENAI_NOT_GIVEN_TYPES):
            return bool(background) and not isinstance(background, _OPENAI_SENTINEL_TYPES)
    background = kwargs.get("background")
    return bool(background) and not isinstance(background, _OPENAI_SENTINEL_TYPES)


def _start_active_span(tracer: Tracer, start_time: int, non_sentinel_kwargs: dict, instance) -> Optional[Span]:
    try:
        span = tracer.start_span(
            SPAN_NAME, kind=SpanKind.CLIENT, start_time=start_time, context=context_api.get_current()
        )
    except Exception:
        logger.debug("OpenLLMetry failed to start responses span", exc_info=True)
        return None
    try:
        _set_request_attributes(span, prepare_kwargs_for_shared_attributes(non_sentinel_kwargs), instance)
    except Exception:
        logger.debug("OpenLLMetry failed to set responses request attributes", exc_info=True)
    except BaseException:
        try:
            if span.is_recording():
                span.end()
        except Exception:
            pass
        raise
    return span


class _ActiveSpan:
    """Manages a pre-started single-call span so it ends at most once and never leaks."""

    __slots__ = ("activated", "span")

    def __init__(
        self, tracer: Tracer, start_time: int, kwargs: dict, non_sentinel_kwargs: dict, instance, is_poll: bool
    ):
        self.activated = (
            not is_poll
            and not _is_background_call(kwargs)
            and not _is_raw_response_call(kwargs, instance)
        )
        self.span = (
            _start_active_span(tracer, start_time, non_sentinel_kwargs, instance)
            if self.activated
            else None
        )

    def activate(self):
        if self.span is None:
            return nullcontext()
        return trace.use_span(
            self.span, end_on_exit=False, record_exception=False, set_status_on_exception=False
        )

    def hand_off(self) -> None:
        self.span = None

    def end(self) -> None:
        span = self.span
        self.span = None
        if span is not None:
            try:
                if span.is_recording():
                    span.end()
            except Exception:
                pass


def _hand_off_stream(
    active_span: _ActiveSpan, response, start_time: int, request_kwargs: dict, tracer: Tracer, started_here: bool
):
    if active_span.span is None:
        return response
    try:
        stream = ResponseStream(
            span=active_span.span,
            response=response,
            start_time=start_time,
            request_kwargs=request_kwargs,
            tracer=tracer,
            started_here=started_here,
        )
    except Exception:
        logger.debug("OpenLLMetry failed to wrap responses stream", exc_info=True)
        return response
    active_span.hand_off()
    return stream


def _finish_active_error_span(
    active_span: _ActiveSpan,
    token_histogram,
    duration_histogram,
    instance,
    start_time: int,
    non_sentinel_kwargs: dict,
    traced_data: Optional[TracedData],
    error: Exception,
) -> None:
    span = active_span.span
    if span is not None:
        try:
            if span.is_recording():
                span.set_attribute(ERROR_TYPE, error.__class__.__name__)
                span.record_exception(error)
                span.set_status(StatusCode.ERROR, str(error))
                if traced_data:
                    set_data_attributes(traced_data, span)
        except Exception:
            logger.debug("OpenLLMetry failed to record responses error span", exc_info=True)
        finally:
            active_span.end()
    try:
        _record_metrics(
            token_histogram,
            duration_histogram,
            instance,
            start_time,
            non_sentinel_kwargs.get("model"),
            is_streaming=bool(non_sentinel_kwargs.get("stream")),
            error_type=error.__class__.__name__,
        )
    except Exception:
        logger.debug("OpenLLMetry failed to record responses error metrics", exc_info=True)


def _finish_active_completed_span(
    active_span: _ActiveSpan,
    token_histogram,
    duration_histogram,
    instance,
    traced_data: TracedData,
    *,
    record_metrics: bool = True,
) -> None:
    span = active_span.span
    if span is not None:
        try:
            if span.is_recording():
                set_data_attributes(traced_data, span)
        except Exception:
            logger.debug("OpenLLMetry failed to set responses span attributes", exc_info=True)
        finally:
            active_span.end()
    if record_metrics and traced_data.started_here:
        try:
            _record_metrics(
                token_histogram,
                duration_histogram,
                instance,
                int(traced_data.start_time),
                traced_data.response_model,
                traced_data.usage,
                is_streaming=traced_data.is_streaming,
            )
        except Exception:
            logger.debug("OpenLLMetry failed to record responses metrics", exc_info=True)


@dont_throw
@_with_responses_telemetry_wrapper
def responses_get_or_create_wrapper(
    tracer: Tracer, token_histogram, duration_histogram, wrapped, instance, args, kwargs, is_poll=False
):
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) or context_api.get_value(
        SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
    ):
        return wrapped(*args, **kwargs)
    start_time = time.time_ns()

    # Remove OpenAI sentinel values (NOT_GIVEN, Omit) to allow chained .get() calls
    non_sentinel_kwargs = _sanitize_sentinel_values(kwargs)
    active_span = _ActiveSpan(tracer, start_time, kwargs, non_sentinel_kwargs, instance, is_poll)
    try:
        return _responses_get_or_create_impl(
            tracer, token_histogram, duration_histogram, wrapped, instance, args, kwargs,
            is_poll, start_time, non_sentinel_kwargs, active_span,
        )
    finally:
        active_span.end()


def _responses_get_or_create_impl(
    tracer: Tracer, token_histogram, duration_histogram, wrapped, instance, args, kwargs,
    is_poll, start_time, non_sentinel_kwargs, active_span: _ActiveSpan,
):
    try:
        with active_span.activate():
            response = wrapped(*args, **kwargs)
        if isinstance(response, Stream):
            if active_span.activated:
                return _hand_off_stream(
                    active_span, response, start_time, non_sentinel_kwargs, tracer, not is_poll
                )
            # Capture current trace context to maintain trace continuity
            ctx = context_api.get_current()
            span = tracer.start_span(
                SPAN_NAME,
                kind=SpanKind.CLIENT,
                start_time=start_time,
                context=ctx,
            )
            _set_request_attributes(span, prepare_kwargs_for_shared_attributes(non_sentinel_kwargs), instance)

            return ResponseStream(
                span=span,
                response=response,
                start_time=start_time,
                request_kwargs=non_sentinel_kwargs,
                tracer=tracer,
                started_here=not is_poll,
            )
    except Exception as e:
        try:
            response_id = non_sentinel_kwargs.get("response_id") if is_poll else None
            existing = responses.get(response_id) if response_id else None
            existing_data = existing.model_dump() if existing is not None else {}
            traced_data = TracedData(
                start_time=existing_data.get("start_time", start_time),
                response_id=response_id or "",
                input=process_input(
                    non_sentinel_kwargs.get("input", existing_data.get("input", []))
                ),
                instructions=non_sentinel_kwargs.get(
                    "instructions", existing_data.get("instructions")
                ),
                tools=get_tools_from_kwargs(non_sentinel_kwargs) or existing_data.get("tools", []),
                output_blocks=existing_data.get("output_blocks", {}),
                usage=existing_data.get("usage"),
                output_text=non_sentinel_kwargs.get(
                    "output_text", existing_data.get("output_text", "")
                ),
                request_model=non_sentinel_kwargs.get(
                    "model", existing_data.get("request_model", "")
                ),
                response_model=existing_data.get("response_model", ""),
                # Reasoning attributes
                request_reasoning_summary=(
                    non_sentinel_kwargs.get("reasoning", {}).get(
                        "summary", existing_data.get("request_reasoning_summary")
                    )
                ),
                request_reasoning_effort=(
                    non_sentinel_kwargs.get("reasoning", {}).get(
                        "effort", existing_data.get("request_reasoning_effort")
                    )
                ),
                response_reasoning_effort=non_sentinel_kwargs.get("reasoning", {}).get("effort"),
                request_service_tier=non_sentinel_kwargs.get("service_tier"),
                response_service_tier=existing_data.get("response_service_tier"),
                # Capture trace context to maintain continuity
                trace_context=existing_data.get("trace_context", context_api.get_current()),
            )
        except Exception:
            traced_data = None

        if active_span.activated:
            _finish_active_error_span(
                active_span, token_histogram, duration_histogram, instance,
                start_time, non_sentinel_kwargs, traced_data, e,
            )
            raise

        # Restore the original trace context to maintain trace continuity
        ctx = (traced_data.trace_context if traced_data and traced_data.trace_context
               else context_api.get_current())
        span = tracer.start_span(
            SPAN_NAME,
            kind=SpanKind.CLIENT,
            start_time=(
                start_time if traced_data is None else int(traced_data.start_time)
            ),
            context=ctx,
        )
        _set_request_attributes(span, prepare_kwargs_for_shared_attributes(non_sentinel_kwargs), instance)
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        span.record_exception(e)
        span.set_status(StatusCode.ERROR, str(e))
        if traced_data:
            set_data_attributes(traced_data, span)
        span.end()
        # A failed retrieve() poll is not the operation; it is counted once it reaches a terminal status.
        if not is_poll:
            _record_metrics(
                token_histogram,
                duration_histogram,
                instance,
                start_time,
                non_sentinel_kwargs.get("model"),
                is_streaming=bool(non_sentinel_kwargs.get("stream")),
                error_type=e.__class__.__name__,
            )
        raise
    try:
        parsed_response = parse_response(response)
    except Exception as e:
        # A raw response whose body can't be parsed goes untraced; the caller decides
        # whether to `.parse()` it.
        _report_unparseable_response(e)
        return response
    if isinstance(parsed_response, Stream):
        # `.with_raw_response.create(stream=True, ...)`: `response` is a raw-response
        # wrapper (e.g. LegacyAPIResponse) whose `.parse()` returns the `Stream` itself
        # rather than a parsed `Response`, so there's no `.id`/`.output`/etc. to build a
        # trace from here. The pre-parse `isinstance(response, Stream)` check above only
        # catches the direct `.create(stream=True)` case; this call goes untraced instead
        # of crashing.
        return response

    response_id = getattr(parsed_response, "id", None)
    if not isinstance(response_id, str):
        return response

    existing_data = responses.get(response_id) if is_poll else None
    if is_poll and existing_data is None and _was_response_already_completed(response_id):
        return response

    try:
        existing_data = {} if existing_data is None else existing_data.model_dump()
        request_tools = get_tools_from_kwargs(non_sentinel_kwargs)
        merged_tools = (existing_data.get("tools") or []) + request_tools

        parsed_response_output_text = None
        if hasattr(parsed_response, "output_text"):
            parsed_response_output_text = parsed_response.output_text
        else:
            try:
                parsed_response_output_text = parsed_response.output[0].content[0].text
            except Exception:
                pass
        traced_data = TracedData(
            start_time=existing_data.get("start_time", start_time),
            response_id=response_id,
            input=process_input(existing_data.get("input", non_sentinel_kwargs.get("input"))),
            instructions=existing_data.get("instructions", non_sentinel_kwargs.get("instructions")),
            tools=merged_tools,
            output_blocks={block.id: block for block in parsed_response.output}
            | existing_data.get("output_blocks", {}),
            # A queued background create stores usage=None, so take the polled usage then.
            usage=existing_data.get("usage") or parsed_response.usage,
            output_text=existing_data.get("output_text", parsed_response_output_text),
            request_model=existing_data.get("request_model", non_sentinel_kwargs.get("model")),
            response_model=existing_data.get("response_model", parsed_response.model),
            # Reasoning attributes
            request_reasoning_summary=(
                non_sentinel_kwargs.get("reasoning", {}).get(
                    "summary", existing_data.get("request_reasoning_summary")
                )
            ),
            request_reasoning_effort=(
                non_sentinel_kwargs.get("reasoning", {}).get(
                    "effort", existing_data.get("request_reasoning_effort")
                )
            ),
            response_reasoning_effort=non_sentinel_kwargs.get("reasoning", {}).get("effort"),
            request_service_tier=existing_data.get("request_service_tier", non_sentinel_kwargs.get("service_tier")),
            response_service_tier=existing_data.get("response_service_tier", parsed_response.service_tier),
            response_status=parsed_response.status,
            incomplete_reason=(
                getattr(parsed_response.incomplete_details, "reason", None)
                if getattr(parsed_response, "incomplete_details", None) else None
            ),
            # Capture trace context to maintain continuity across async operations
            trace_context=existing_data.get("trace_context", context_api.get_current()),
            started_here=existing_data.get("started_here", not is_poll),
            is_streaming=existing_data.get("is_streaming", False),
        )
    except Exception:
        return response

    if active_span.activated:
        if parsed_response.status in _TERMINAL_STATUSES:
            _mark_single_call_completed(response_id)
            _finish_active_completed_span(
                active_span, token_histogram, duration_histogram, instance, traced_data
            )
        else:
            _store_unfinished_single_call(response_id, traced_data)
            _finish_active_completed_span(
                active_span, token_histogram, duration_histogram, instance, traced_data, record_metrics=False
            )
        return response

    if _record_traced_data(response_id, traced_data, parsed_response.status in _TERMINAL_STATUSES):
        # Restore the original trace context to maintain trace continuity
        ctx = traced_data.trace_context if traced_data.trace_context else context_api.get_current()
        span = tracer.start_span(
            SPAN_NAME,
            kind=SpanKind.CLIENT,
            start_time=int(traced_data.start_time),
            context=ctx,
        )
        _set_request_attributes(span, prepare_kwargs_for_shared_attributes(non_sentinel_kwargs), instance)
        set_data_attributes(traced_data, span)
        span.end()
        if traced_data.started_here:
            _record_metrics(
                token_histogram,
                duration_histogram,
                instance,
                int(traced_data.start_time),
                traced_data.response_model,
                traced_data.usage,
                is_streaming=traced_data.is_streaming,
            )

    return response


@dont_throw
@_with_responses_telemetry_wrapper
async def async_responses_get_or_create_wrapper(
    tracer: Tracer, token_histogram, duration_histogram, wrapped, instance, args, kwargs, is_poll=False
):
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) or context_api.get_value(
        SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
    ):
        return await wrapped(*args, **kwargs)
    start_time = time.time_ns()

    # Remove OpenAI sentinel values (NOT_GIVEN, Omit) to allow chained .get() calls
    non_sentinel_kwargs = _sanitize_sentinel_values(kwargs)
    active_span = _ActiveSpan(tracer, start_time, kwargs, non_sentinel_kwargs, instance, is_poll)
    try:
        return await _async_responses_get_or_create_impl(
            tracer, token_histogram, duration_histogram, wrapped, instance, args, kwargs,
            is_poll, start_time, non_sentinel_kwargs, active_span,
        )
    finally:
        active_span.end()


async def _async_responses_get_or_create_impl(
    tracer: Tracer, token_histogram, duration_histogram, wrapped, instance, args, kwargs,
    is_poll, start_time, non_sentinel_kwargs, active_span: _ActiveSpan,
):
    try:
        with active_span.activate():
            response = await wrapped(*args, **kwargs)
        if isinstance(response, (Stream, AsyncStream)):
            if active_span.activated:
                return _hand_off_stream(
                    active_span, response, start_time, non_sentinel_kwargs, tracer, not is_poll
                )
            # Capture current trace context to maintain trace continuity
            ctx = context_api.get_current()
            span = tracer.start_span(
                SPAN_NAME,
                kind=SpanKind.CLIENT,
                start_time=start_time,
                context=ctx,
            )
            _set_request_attributes(span, prepare_kwargs_for_shared_attributes(non_sentinel_kwargs), instance)

            return ResponseStream(
                span=span,
                response=response,
                start_time=start_time,
                request_kwargs=non_sentinel_kwargs,
                tracer=tracer,
                started_here=not is_poll,
            )
    except Exception as e:
        try:
            response_id = non_sentinel_kwargs.get("response_id") if is_poll else None
            existing = responses.get(response_id) if response_id else None
            existing_data = existing.model_dump() if existing is not None else {}
            traced_data = TracedData(
                start_time=existing_data.get("start_time", start_time),
                response_id=response_id or "",
                input=process_input(
                    non_sentinel_kwargs.get("input", existing_data.get("input", []))
                ),
                instructions=non_sentinel_kwargs.get(
                    "instructions", existing_data.get("instructions", "")
                ),
                tools=get_tools_from_kwargs(non_sentinel_kwargs) or existing_data.get("tools", []),
                output_blocks=existing_data.get("output_blocks", {}),
                usage=existing_data.get("usage"),
                output_text=non_sentinel_kwargs.get("output_text", existing_data.get("output_text")),
                request_model=non_sentinel_kwargs.get("model", existing_data.get("request_model")),
                response_model=existing_data.get("response_model"),
                # Reasoning attributes
                request_reasoning_summary=(
                    non_sentinel_kwargs.get("reasoning", {}).get(
                        "summary", existing_data.get("request_reasoning_summary")
                    )
                ),
                request_reasoning_effort=(
                    non_sentinel_kwargs.get("reasoning", {}).get(
                        "effort", existing_data.get("request_reasoning_effort")
                    )
                ),
                response_reasoning_effort=non_sentinel_kwargs.get("reasoning", {}).get("effort"),
                request_service_tier=non_sentinel_kwargs.get("service_tier"),
                response_service_tier=existing_data.get("response_service_tier"),
                # Capture trace context to maintain continuity
                trace_context=existing_data.get("trace_context", context_api.get_current()),
            )
        except Exception:
            traced_data = None

        if active_span.activated:
            _finish_active_error_span(
                active_span, token_histogram, duration_histogram, instance,
                start_time, non_sentinel_kwargs, traced_data, e,
            )
            raise

        # Restore the original trace context to maintain trace continuity
        ctx = (traced_data.trace_context if traced_data and traced_data.trace_context
               else context_api.get_current())
        span = tracer.start_span(
            SPAN_NAME,
            kind=SpanKind.CLIENT,
            start_time=(
                start_time if traced_data is None else int(traced_data.start_time)
            ),
            context=ctx,
        )
        _set_request_attributes(span, prepare_kwargs_for_shared_attributes(non_sentinel_kwargs), instance)
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        span.record_exception(e)
        span.set_status(StatusCode.ERROR, str(e))
        if traced_data:
            set_data_attributes(traced_data, span)
        span.end()
        # A failed retrieve() poll is not the operation; it is counted once it reaches a terminal status.
        if not is_poll:
            _record_metrics(
                token_histogram,
                duration_histogram,
                instance,
                start_time,
                non_sentinel_kwargs.get("model"),
                is_streaming=bool(non_sentinel_kwargs.get("stream")),
                error_type=e.__class__.__name__,
            )
        raise
    try:
        parsed_response = await async_parse_response(response)
    except Exception as e:
        # A raw response whose body can't be parsed goes untraced; the caller decides
        # whether to `.parse()` it.
        _report_unparseable_response(e)
        return response
    if isinstance(parsed_response, (Stream, AsyncStream)):
        # `.with_raw_response.create(stream=True, ...)`: `response` is a raw-response
        # wrapper (e.g. LegacyAPIResponse/AsyncAPIResponse) whose `.parse()` returns the
        # `Stream`/`AsyncStream` itself rather than a parsed `Response`, so there's no
        # `.id`/`.output`/etc. to build a trace from here. The pre-parse
        # `isinstance(response, (Stream, AsyncStream))` check above only catches the
        # direct `.create(stream=True)` case; this call goes untraced instead of
        # crashing. See https://github.com/traceloop/openllmetry/issues/4476.
        return response

    response_id = getattr(parsed_response, "id", None)
    if not isinstance(response_id, str):
        return response

    existing_data = responses.get(response_id) if is_poll else None
    if is_poll and existing_data is None and _was_response_already_completed(response_id):
        return response

    try:
        existing_data = {} if existing_data is None else existing_data.model_dump()
        request_tools = get_tools_from_kwargs(non_sentinel_kwargs)
        merged_tools = (existing_data.get("tools") or []) + request_tools

        parsed_response_output_text = None
        if hasattr(parsed_response, "output_text"):
            parsed_response_output_text = parsed_response.output_text
        else:
            try:
                parsed_response_output_text = parsed_response.output[0].content[0].text
            except Exception:
                pass

        traced_data = TracedData(
            start_time=existing_data.get("start_time", start_time),
            response_id=response_id,
            input=process_input(existing_data.get("input", non_sentinel_kwargs.get("input"))),
            instructions=existing_data.get("instructions", non_sentinel_kwargs.get("instructions")),
            tools=merged_tools,
            output_blocks={block.id: block for block in parsed_response.output}
            | existing_data.get("output_blocks", {}),
            # A queued background create stores usage=None, so take the polled usage then.
            usage=existing_data.get("usage") or parsed_response.usage,
            output_text=existing_data.get("output_text", parsed_response_output_text),
            request_model=existing_data.get("request_model", non_sentinel_kwargs.get("model")),
            response_model=existing_data.get("response_model", parsed_response.model),
            # Reasoning attributes
            request_reasoning_summary=(
                non_sentinel_kwargs.get("reasoning", {}).get(
                    "summary", existing_data.get("request_reasoning_summary")
                )
            ),
            request_reasoning_effort=(
                non_sentinel_kwargs.get("reasoning", {}).get(
                    "effort", existing_data.get("request_reasoning_effort")
                )
            ),
            response_reasoning_effort=non_sentinel_kwargs.get("reasoning", {}).get("effort"),
            request_service_tier=existing_data.get("request_service_tier", non_sentinel_kwargs.get("service_tier")),
            response_service_tier=existing_data.get("response_service_tier", parsed_response.service_tier),
            response_status=parsed_response.status,
            incomplete_reason=(
                getattr(parsed_response.incomplete_details, "reason", None)
                if getattr(parsed_response, "incomplete_details", None) else None
            ),
            # Capture trace context to maintain continuity across async operations
            trace_context=existing_data.get("trace_context", context_api.get_current()),
            started_here=existing_data.get("started_here", not is_poll),
            is_streaming=existing_data.get("is_streaming", False),
        )
    except Exception:
        return response

    if active_span.activated:
        if parsed_response.status in _TERMINAL_STATUSES:
            _mark_single_call_completed(response_id)
            _finish_active_completed_span(
                active_span, token_histogram, duration_histogram, instance, traced_data
            )
        else:
            _store_unfinished_single_call(response_id, traced_data)
            _finish_active_completed_span(
                active_span, token_histogram, duration_histogram, instance, traced_data, record_metrics=False
            )
        return response

    if _record_traced_data(response_id, traced_data, parsed_response.status in _TERMINAL_STATUSES):
        # Restore the original trace context to maintain trace continuity
        ctx = traced_data.trace_context if traced_data.trace_context else context_api.get_current()
        span = tracer.start_span(
            SPAN_NAME,
            kind=SpanKind.CLIENT,
            start_time=int(traced_data.start_time),
            context=ctx,
        )
        _set_request_attributes(span, prepare_kwargs_for_shared_attributes(non_sentinel_kwargs), instance)
        set_data_attributes(traced_data, span)
        span.end()
        if traced_data.started_here:
            _record_metrics(
                token_histogram,
                duration_histogram,
                instance,
                int(traced_data.start_time),
                traced_data.response_model,
                traced_data.usage,
                is_streaming=traced_data.is_streaming,
            )

    return response


@dont_throw
@_with_responses_telemetry_wrapper
def responses_cancel_wrapper(
    tracer: Tracer, token_histogram, duration_histogram, wrapped, instance, args, kwargs, is_poll=False
):
    # is_poll is unused: a cancel always ends the operation.
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) or context_api.get_value(
        SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
    ):
        return wrapped(*args, **kwargs)

    non_sentinel_kwargs = _sanitize_sentinel_values(kwargs)

    response = wrapped(*args, **kwargs)
    if isinstance(response, Stream):
        return response
    try:
        parsed_response = parse_response(response)
    except Exception as e:
        _report_unparseable_response(e)
        return response
    existing_data = _claim_cancelled_response(parsed_response.id)
    if existing_data is not None:
        # Restore the original trace context to maintain trace continuity
        ctx = existing_data.trace_context if existing_data.trace_context else context_api.get_current()
        span = tracer.start_span(
            SPAN_NAME,
            kind=SpanKind.CLIENT,
            start_time=existing_data.start_time,
            record_exception=True,
            context=ctx,
        )
        _set_request_attributes(span, prepare_kwargs_for_shared_attributes(non_sentinel_kwargs), instance)
        span.record_exception(Exception("Response cancelled"))
        set_data_attributes(existing_data, span)
        span.end()
        if existing_data.started_here:
            _record_metrics(
                token_histogram,
                duration_histogram,
                instance,
                int(existing_data.start_time),
                existing_data.response_model or parsed_response.model,
                # The response may have finished just before the cancel, so take the usage it returned
                existing_data.usage or parsed_response.usage,
                is_streaming=existing_data.is_streaming,
            )
    return response


@dont_throw
@_with_responses_telemetry_wrapper
async def async_responses_cancel_wrapper(
    tracer: Tracer, token_histogram, duration_histogram, wrapped, instance, args, kwargs, is_poll=False
):
    # is_poll is unused: a cancel always ends the operation.
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) or context_api.get_value(
        SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
    ):
        return await wrapped(*args, **kwargs)

    non_sentinel_kwargs = _sanitize_sentinel_values(kwargs)

    response = await wrapped(*args, **kwargs)
    if isinstance(response, (Stream, AsyncStream)):
        return response
    try:
        parsed_response = await async_parse_response(response)
    except Exception as e:
        _report_unparseable_response(e)
        return response
    existing_data = _claim_cancelled_response(parsed_response.id)
    if existing_data is not None:
        # Restore the original trace context to maintain trace continuity
        ctx = existing_data.trace_context if existing_data.trace_context else context_api.get_current()
        span = tracer.start_span(
            SPAN_NAME,
            kind=SpanKind.CLIENT,
            start_time=existing_data.start_time,
            record_exception=True,
            context=ctx,
        )
        _set_request_attributes(span, prepare_kwargs_for_shared_attributes(non_sentinel_kwargs), instance)
        span.record_exception(Exception("Response cancelled"))
        set_data_attributes(existing_data, span)
        span.end()
        if existing_data.started_here:
            _record_metrics(
                token_histogram,
                duration_histogram,
                instance,
                int(existing_data.start_time),
                existing_data.response_model or parsed_response.model,
                # The response may have finished just before the cancel, so take the usage it returned
                existing_data.usage or parsed_response.usage,
                is_streaming=existing_data.is_streaming,
            )
    return response


class ResponseStream(ObjectProxy):
    """Proxy class for streaming responses to capture telemetry data"""

    _span = None
    _start_time = None
    _request_kwargs = None
    _tracer = None
    _traced_data = None

    def __init__(
        self,
        span,
        response,
        start_time=None,
        request_kwargs=None,
        tracer=None,
        traced_data=None,
        started_here=False,
    ):
        super().__init__(response)
        self._span = span
        self._start_time = start_time
        # Filter sentinel values (defensive, in case called directly without prior filtering)
        self._request_kwargs = _sanitize_sentinel_values(request_kwargs or {})
        self._tracer = tracer
        self._traced_data = traced_data or TracedData(
            start_time=start_time,
            response_id="",
            input=process_input(self._request_kwargs.get("input", [])),
            instructions=self._request_kwargs.get("instructions"),
            tools=get_tools_from_kwargs(self._request_kwargs),
            output_blocks={},
            usage=None,
            output_text="",
            request_model=self._request_kwargs.get("model", ""),
            response_model="",
            request_reasoning_summary=self._request_kwargs.get("reasoning", {}).get(
                "summary"
            ),
            request_reasoning_effort=self._request_kwargs.get("reasoning", {}).get(
                "effort"
            ),
            response_reasoning_effort=None,
            request_service_tier=self._request_kwargs.get("service_tier"),
            response_service_tier=None,
            started_here=started_here,
            is_streaming=True,
        )

        self._complete_response_data = None
        self._output_text = ""

        self._cleanup_completed = False
        self._cleanup_lock = threading.Lock()

    def __del__(self):
        """Cleanup when object is garbage collected"""
        if hasattr(self, "_cleanup_completed") and not self._cleanup_completed:
            self._ensure_cleanup()

    def __enter__(self):
        """Context manager entry"""
        if hasattr(self.__wrapped__, "__enter__"):
            self.__wrapped__.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        suppress = False
        try:
            if exc_type is not None:
                self._handle_exception(exc_val)
            else:
                self._process_complete_response()
        finally:
            if hasattr(self.__wrapped__, "__exit__"):
                suppress = bool(self.__wrapped__.__exit__(exc_type, exc_val, exc_tb))
        return suppress

    async def __aenter__(self):
        """Async context manager entry"""
        if hasattr(self.__wrapped__, "__aenter__"):
            await self.__wrapped__.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        suppress = False
        try:
            if exc_type is not None:
                self._handle_exception(exc_val)
            else:
                self._process_complete_response()
        finally:
            if hasattr(self.__wrapped__, "__aexit__"):
                suppress = bool(await self.__wrapped__.__aexit__(exc_type, exc_val, exc_tb))
        return suppress

    def close(self):
        self._ensure_cleanup()
        if hasattr(self.__wrapped__, "close"):
            return self.__wrapped__.close()

    async def aclose(self):
        self._ensure_cleanup()
        if hasattr(self.__wrapped__, "aclose"):
            return await self.__wrapped__.aclose()

    def __iter__(self):
        """Synchronous iterator"""
        return self

    def __next__(self):
        """Synchronous iteration"""
        try:
            chunk = self.__wrapped__.__next__()
        except StopIteration:
            self._process_complete_response()
            raise
        except Exception as e:
            self._handle_exception(e)
            raise
        else:
            self._process_chunk(chunk)
            return chunk

    def __aiter__(self):
        """Async iterator"""
        return self

    async def __anext__(self):
        """Async iteration"""
        try:
            chunk = await self.__wrapped__.__anext__()
        except StopAsyncIteration:
            self._process_complete_response()
            raise
        except Exception as e:
            self._handle_exception(e)
            raise
        else:
            self._process_chunk(chunk)
            return chunk

    def _process_chunk(self, chunk):
        """Process a streaming chunk"""
        if hasattr(chunk, "type"):
            if chunk.type == "response.output_text.delta":
                if hasattr(chunk, "delta") and chunk.delta:
                    self._output_text += chunk.delta
            elif chunk.type == "response.completed" and hasattr(chunk, "response"):
                self._complete_response_data = chunk.response

        if hasattr(chunk, "delta"):
            if hasattr(chunk.delta, "text") and chunk.delta.text:
                self._output_text += chunk.delta.text

        if hasattr(chunk, "response") and chunk.response:
            self._complete_response_data = chunk.response

    @dont_throw
    def _process_complete_response(self):
        """Process the complete response and emit span"""
        with self._cleanup_lock:
            if self._cleanup_completed:
                return

            try:
                if self._complete_response_data:
                    parsed_response = parse_response(self._complete_response_data)

                    self._traced_data.response_id = parsed_response.id
                    self._traced_data.response_model = parsed_response.model
                    self._traced_data.output_text = self._output_text
                    self._traced_data.response_status = parsed_response.status
                    self._traced_data.incomplete_reason = (
                        getattr(parsed_response.incomplete_details, "reason", None)
                        if getattr(parsed_response, "incomplete_details", None) else None
                    )

                    if parsed_response.usage:
                        self._traced_data.usage = parsed_response.usage

                    if parsed_response.output:
                        self._traced_data.output_blocks = {
                            block.id: block for block in parsed_response.output
                        }

                    # Only an unfinished background stream keeps its entry, so a later retrieve() can merge
                    # the original request; nothing can resume any other stream.
                    finished = (
                        parsed_response.status in _TERMINAL_STATUSES
                        or not self._request_kwargs.get("background")
                    )
                    _record_traced_data(parsed_response.id, self._traced_data, finished)

                set_data_attributes(self._traced_data, self._span)
                self._span.set_status(StatusCode.OK)
                self._span.end()
                self._cleanup_completed = True

            except Exception as e:
                if self._span and self._span.is_recording():
                    self._span.set_attribute(ERROR_TYPE, e.__class__.__name__)
                    self._span.set_status(StatusCode.ERROR, str(e))
                    self._span.end()
                self._cleanup_completed = True

    @dont_throw
    def _handle_exception(self, exception):
        """Handle exceptions during streaming"""
        with self._cleanup_lock:
            if self._cleanup_completed:
                return

            if self._span and self._span.is_recording():
                self._span.set_attribute(ERROR_TYPE, exception.__class__.__name__)
                self._span.record_exception(exception)
                self._span.set_status(StatusCode.ERROR, str(exception))
                self._span.end()

            self._cleanup_completed = True

    @dont_throw
    def _ensure_cleanup(self):
        """Ensure cleanup happens even if stream is not fully consumed"""
        with self._cleanup_lock:
            if self._cleanup_completed:
                return

            try:
                if self._span and self._span.is_recording():
                    set_data_attributes(self._traced_data, self._span)
                    self._span.set_status(StatusCode.OK)
                    self._span.end()

                self._cleanup_completed = True

            except Exception:
                self._cleanup_completed = True
