"""Hook-based instrumentation for OpenAI Agents using the SDK's native callback system."""

from typing import Dict, Any
import json
import time
from collections import OrderedDict
from enum import Enum
from opentelemetry.trace import (
    Tracer,
    Status,
    StatusCode,
    SpanKind,
    get_current_span,
    set_span_in_context,
)
from opentelemetry import context
from opentelemetry.semconv_ai import SpanAttributes, TraceloopSpanKindValues
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from agents.tracing.processors import TracingProcessor

from .utils import (
    should_send_prompts,
    dont_throw,
    get_delegation_attributes,
    DelegationHandoffCarrier,
    DELEGATION_CONTEXT_KEY,
    DELEGATION_HANDOFF_CARRIER_KEY,
    GEN_AI_HANDOFF_FROM_AGENT,
    GEN_AI_HANDOFF_TO_AGENT,
    GEN_AI_HANDOFF_PARENT_AGENT,
    OPENAI_AGENT_HANDOFFS,
)

try:
    # Attempt to import once, so that we aren't looking for it repeatedly.
    # Each failed lookup is somewhat expensive as it has to walk the path.
    from traceloop.sdk.tracing import set_agent_name
except ModuleNotFoundError:
    set_agent_name = None

# Import realtime span types at module level to avoid repeated lookups
try:
    from agents import SpeechSpanData, TranscriptionSpanData, SpeechGroupSpanData

    _has_realtime_spans = True
except ImportError:
    _has_realtime_spans = False
    SpeechSpanData = None
    TranscriptionSpanData = None
    SpeechGroupSpanData = None


def _safe_detach(token) -> None:
    """Detach a context token, ignoring the cross-Context detach failure.

    OTel context lives in contextvars, copied per asyncio-task/thread (PEP 567).
    When a span ends on a different task/thread than the one that attached the
    token, detach raises ValueError; the stale token is harmless to skip.
    See https://github.com/open-telemetry/opentelemetry-python/issues/2606
    """
    if token is None:
        return
    try:
        context.detach(token)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Finish-reason mapping: OpenAI → OTel GenAI semconv
# ---------------------------------------------------------------------------
_FINISH_REASON_MAP = {
    "stop": "stop",
    "tool_calls": "tool_call",    # plural → singular per OTel spec
    "function_call": "tool_call",  # legacy → OTel value
    "length": "length",
    "content_filter": "content_filter",
    "error": "error",
    # Responses API uses status instead of finish_reason
    "completed": "stop",
    "failed": "error",
    "cancelled": "cancelled",  # distinct from error; preserved as extension string
    "incomplete": "incomplete",  # may be content_filter or token limit; preserve semantics
}


def _map_finish_reason(raw):
    """Map a provider-specific finish reason to the OTel enum value."""
    if raw is None:
        return None
    return _FINISH_REASON_MAP.get(raw, raw)


# Finish reasons that give way to "tool_call" when the turn called a tool the
# client must run: a normal finish, or no reason at all.  Any other reason
# (length, error, in_progress, a provider's own truncation reason, ...) means
# the turn did not finish normally, so it is kept.
_TOOL_CALL_OVERRIDABLE_FINISH_REASONS = frozenset({None, "", "stop"})

# Responses API output items that are tool calls the client must run (or, for
# mcp_approval_request, approve).  The turn stops so the client can act on
# them, so it finishes with "tool_call".  Their *_output counterparts are
# results, not calls.  A tool_search_call is one too when its execution is
# "client", and a shell_call when it does not run in a container OpenAI hosts
# (see _is_client_tool_call).
_CLIENT_TOOL_CALL_ITEM_TYPES = frozenset({
    "function_call",
    "custom_tool_call",
    "computer_call",
    "local_shell_call",
    "apply_patch_call",
    "mcp_approval_request",
})

# Responses API output items that are tool calls OpenAI runs itself within the
# same response (tool_search_call only when its execution is not "client",
# shell_call only when it runs in a container OpenAI hosts).
# They are recorded as server_tool_call parts, not tool_call parts, and leave
# the finish reason alone: nothing is left for the client to run, and the
# model can still give its final answer in that response.
_SERVER_TOOL_CALL_ITEM_TYPES = frozenset({
    "web_search_call",
    "file_search_call",
    "code_interpreter_call",
    "image_generation_call",
    "mcp_call",
    "tool_search_call",
    "shell_call",
})

# Input fields of the server tool calls above, recorded on their
# server_tool_call part when present.  Results (outputs, search results,
# generated images) are not inputs and are left out.
_SERVER_TOOL_CALL_INPUT_FIELDS = ("action", "queries", "code", "arguments", "server_label")

# server_tool_call.type for server tool types that semantic conventions do not
# document (none of OpenAI's are); the wire type goes in type_original.
_OTHER_SERVER_TOOL_CALL_TYPE = "_OTHER"


def _to_plain(value):
    """Unwrap SDK objects (pydantic or plain) inside value into dicts and lists."""
    if isinstance(value, dict):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    if isinstance(value, type):
        return value
    if hasattr(value, "model_dump"):
        return _to_plain(value.model_dump(exclude_none=True))
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "__dict__") and not callable(value):
        return _to_plain(vars(value))
    return value


def _object_to_dict(value):
    """Best-effort conversion of an SDK object (pydantic or plain) to a JSON-safe dict.

    Values JSON cannot hold (datetimes, bytes, ...) become strings, and a
    value that cannot be serialised at all (e.g. a circular reference) becomes
    ``{"_raw": str(value)}``, so the result can always be serialised into
    gen_ai.output.messages.
    """
    if value is None:
        return None
    try:
        plain = _to_plain(value)
        if not isinstance(plain, dict):
            return {"_raw": str(value)}
        return json.loads(json.dumps(plain, default=str))
    except (TypeError, ValueError, RecursionError):
        return {"_raw": str(value)}


def _runs_in_hosted_container(output) -> bool:
    """Whether a shell_call runs in a container OpenAI hosts, not on the client."""
    environment = getattr(output, "environment", None)
    if isinstance(environment, dict):
        env_type = environment.get("type")
    else:
        env_type = getattr(environment, "type", None)
    return env_type == "container_reference"


def _is_client_tool_call(output, item_type) -> bool:
    """Whether a Responses API output item is a tool call the client must act on."""
    if item_type in _CLIENT_TOOL_CALL_ITEM_TYPES:
        return True
    if item_type == "tool_search_call":
        return getattr(output, "execution", None) == "client"
    if item_type == "shell_call":
        return not _runs_in_hosted_container(output)
    return item_type is None and bool(getattr(output, "call_id", None))


def _output_tool_call_arguments(output, item_type):
    """The input of a client tool-call output item, as a dict, or None."""
    if item_type == "custom_tool_call":
        # Free-form text, not JSON arguments: never parse it.
        raw = getattr(output, "input", None)
        return None if raw is None else {"_raw": raw}
    if item_type == "apply_patch_call":
        return _object_to_dict(getattr(output, "operation", None))
    if getattr(output, "arguments", None) is not None:
        return _parse_arguments(output.arguments)
    if getattr(output, "input", None) is not None:
        return _parse_arguments(output.input)
    action = getattr(output, "action", None)
    if action is not None:
        return _object_to_dict(action)
    # computer_call items for batched computer use carry their steps in
    # actions instead of a single action.
    actions = getattr(output, "actions", None)
    if actions:
        return _object_to_dict({"actions": actions})
    return None


def _output_tool_call_name(output, item_type) -> str:
    """Tool name of a Responses API tool-call output item, from its type if it has no name."""
    name = getattr(output, "name", None)
    if name:
        return name
    if item_type and item_type.endswith("_call") and item_type != "function_call":
        return item_type[: -len("_call")]
    return "unknown_tool"


def _output_tool_call_id(output):
    return getattr(output, "call_id", None) or getattr(output, "id", None)


def _output_tool_call_part(output, item_type) -> dict:
    """Build an OTel tool_call part from a Responses API tool-call output item."""
    part: dict = {"type": "tool_call", "name": _output_tool_call_name(output, item_type)}

    tool_call_id = _output_tool_call_id(output)
    if tool_call_id:
        part["id"] = tool_call_id

    arguments = _output_tool_call_arguments(output, item_type)
    if arguments is not None:
        part["arguments"] = arguments
    return part


def _output_server_tool_call_part(output, item_type) -> dict:
    """Build an OTel server_tool_call part from a tool call OpenAI ran itself."""
    part: dict = {
        "type": "server_tool_call",
        "name": _output_tool_call_name(output, item_type),
    }

    tool_call_id = _output_tool_call_id(output)
    if tool_call_id:
        part["id"] = tool_call_id

    call: dict = {"type": _OTHER_SERVER_TOOL_CALL_TYPE, "type_original": item_type}
    for field in _SERVER_TOOL_CALL_INPUT_FIELDS:
        value = getattr(output, field, None)
        if value is None:
            continue
        call[field] = _parse_arguments(value) if field == "arguments" else value
    part["server_tool_call"] = _object_to_dict(call)
    return part


def _join_reasoning_texts(items) -> str:
    """Join the text of reasoning summary/content items, skipping items with no text."""
    texts = (_reasoning_text(item) for item in items)
    return " ".join(text for text in texts if isinstance(text, str) and text)


def _reasoning_item_text(output) -> str:
    """Text of a top-level reasoning output item: its summary, else its reasoning_text content."""
    summary = getattr(output, "summary", None)
    if isinstance(summary, list):
        text = _join_reasoning_texts(summary)
        if text:
            return text
    elif isinstance(summary, str) and summary:
        return summary
    content = getattr(output, "content", None)
    if isinstance(content, list):
        return _join_reasoning_texts(content)
    return ""


def _parse_arguments(args):
    """Best-effort parse of tool-call arguments to a dict (object) or None.

    Per OTel spec, arguments must be objects, never raw JSON strings.
    Falls back to ``{"_raw": args}`` when the string is not valid JSON
    or parses to a non-dict type.
    """
    if args is None:
        return None
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        if not args.strip():
            return None
        try:
            parsed = json.loads(args)
            if isinstance(parsed, dict):
                return parsed
            # Parsed OK but not a dict (e.g. array, scalar) – wrap
            return {"_raw": args}
        except (json.JSONDecodeError, ValueError):
            return {"_raw": args}
    return {"_raw": str(args)}


def _normalize_tool_call(tool_call):
    """Normalize a tool call (object or dict) into a flat {id, name, arguments} dict."""
    if isinstance(tool_call, dict):
        tc = dict(tool_call)
        if "function" in tc:
            function = tc["function"]
            if isinstance(function, dict):
                tc = {
                    "id": tc.get("id"),
                    "name": function.get("name"),
                    "arguments": function.get("arguments"),
                }
            else:
                tc = {
                    "id": tc.get("id"),
                    "name": getattr(function, "name", None),
                    "arguments": getattr(function, "arguments", None),
                }
        return tc
    # Object with attributes
    tc_dict: dict = {}
    if hasattr(tool_call, "id"):
        tc_dict["id"] = tool_call.id
    if hasattr(tool_call, "function"):
        func = tool_call.function
        if hasattr(func, "name"):
            tc_dict["name"] = func.name
        if hasattr(func, "arguments"):
            tc_dict["arguments"] = func.arguments
    elif hasattr(tool_call, "name"):
        tc_dict["name"] = tool_call.name
    if hasattr(tool_call, "arguments") and "arguments" not in tc_dict:
        tc_dict["arguments"] = tool_call.arguments
    return tc_dict


_MESSAGE_ATTRS = (
    "role", "content", "tool_call_id", "tool_calls",
    "type", "name", "arguments", "call_id", "output",
)


def _msg_to_dict(message) -> dict:
    """Normalize a message (dict or SDK object) into a plain dict."""
    if isinstance(message, dict):
        return message
    return {
        attr: getattr(message, attr)
        for attr in _MESSAGE_ATTRS
        if hasattr(message, attr)
    }


def _stringify_content(content) -> str:
    """Coerce non-string content to a string for simple text parts."""
    if isinstance(content, str):
        return content
    return json.dumps(content)


def _reasoning_text(s):
    """Extract text from a reasoning summary item (object or dict)."""
    if isinstance(s, dict):
        return s.get("text", "")
    return getattr(s, "text", str(s))


def _content_block_to_part(block) -> dict:
    """Convert a single multimodal content block to an OTel part.

    Handles dict blocks (OpenAI chat format) and SDK objects.
    """
    if isinstance(block, str):
        return {"type": "text", "content": block}

    if isinstance(block, dict):
        return _dict_block_to_part(block)

    return _object_block_to_part(block)


def _url_to_part(url: str) -> dict:
    """Dispatch an image URL to UriPart or BlobPart depending on scheme.

    data: URLs carry inline base64 content and must be BlobPart per OTel spec.
    All other URLs (https:, http:, gs:, …) become UriPart.
    """
    if url.startswith("data:"):
        # data:<mime>;base64,<content>  or  data:<mime>,<content>
        header, _, content = url.partition(",")
        mime: str | None = None
        if header.startswith("data:"):
            mime_part = header[5:]  # strip "data:"
            mime = mime_part.split(";")[0] or None
        part: dict = {"type": "blob", "modality": "image", "content": content}
        if mime:
            part["mime_type"] = mime
        return part
    return {"type": "uri", "modality": "image", "uri": url}


_AUDIO_MIME: dict = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
    "webm": "audio/webm",
    "m4a": "audio/mp4",
}


def _audio_blob_part(data: str, fmt: str | None) -> dict:
    """Build a BlobPart for audio data, including mime_type when format is known."""
    part: dict = {"type": "blob", "modality": "audio", "content": data}
    if fmt:
        mime = _AUDIO_MIME.get(fmt) or f"audio/{fmt}"
        part["mime_type"] = mime
    return part


def _dict_block_to_part(block: dict) -> dict:
    """Map a dict-based content block (OpenAI format) to an OTel part.

    Spec mapping (openllmetry-semconv-review.md §1 / Part Types):
      OpenAI image_url data URL → OTel BlobPart {type:blob, modality:image, ...}
      OpenAI image_url https URL → OTel UriPart  {type:uri, modality:image, uri:...}
      OpenAI input_audio → OTel BlobPart {type:blob, modality:audio, mime_type:...}
    """
    btype = block.get("type", "text")
    if btype in ("text", "input_text", "output_text"):
        return {"type": "text", "content": block.get("text", "")}
    if btype == "image_url":
        url_info = block.get("image_url", {})
        url = (
            url_info.get("url", "")
            if isinstance(url_info, dict)
            else str(url_info)
        )
        return _url_to_part(url)
    if btype == "input_audio":
        audio_info = block.get("input_audio", {})
        if isinstance(audio_info, dict):
            data = audio_info.get("data", "")
            fmt = audio_info.get("format")
        else:
            data = str(audio_info)
            fmt = None
        return _audio_blob_part(data, fmt)
    return {"type": btype, **{k: v for k, v in block.items() if k != "type"}}


def _object_block_to_part(block) -> dict:
    """Map an SDK-object content block via getattr."""
    btype = getattr(block, "type", "text")
    if btype in ("text", "input_text", "output_text"):
        return {
            "type": "text",
            "content": getattr(block, "text", str(block)),
        }
    if btype == "image_url":
        url_obj = getattr(block, "image_url", None)
        url = getattr(url_obj, "url", str(url_obj)) if url_obj else ""
        return _url_to_part(url)
    if btype == "input_audio":
        audio_obj = getattr(block, "input_audio", None)
        data = getattr(audio_obj, "data", str(audio_obj)) if audio_obj else ""
        fmt = getattr(audio_obj, "format", None) if audio_obj else None
        return _audio_blob_part(data, fmt)
    return {"type": btype, "content": str(block)}


def _content_to_parts(content) -> list:
    """Convert message content (str | list | scalar) into a list of OTel parts."""
    if isinstance(content, str):
        return [{"type": "text", "content": content}]
    if isinstance(content, list):
        return [_content_block_to_part(block) for block in content]
    return [{"type": "text", "content": str(content)}]


def _tool_call_to_part(tool_call) -> dict:
    """Convert a single tool call to an OTel tool_call part."""
    tc = _normalize_tool_call(tool_call)
    part: dict = {"type": "tool_call"}
    if tc.get("id"):
        part["id"] = tc["id"]
    # name is required by OTel ToolCallRequestPart; fall back to "" rather than omit
    part["name"] = tc.get("name") or ""
    if tc.get("arguments") is not None:
        part["arguments"] = _parse_arguments(tc["arguments"])
    return part


def _build_tool_response_part(call_id, content) -> dict:
    """Build a tool_call_response part from an id and optional content."""
    part: dict = {"type": "tool_call_response"}
    if call_id is not None:
        part["id"] = call_id
    if content is None:
        part["response"] = ""
    elif isinstance(content, (dict, list)):
        part["response"] = content
    else:
        part["response"] = _stringify_content(content)
    return part


def _convert_chat_message(msg: dict):
    """Convert a role-based chat message to (role, parts) or None."""
    role = msg["role"]
    content = msg.get("content")
    tool_call_id = msg.get("tool_call_id")
    tool_calls = msg.get("tool_calls")

    if role == "tool" and tool_call_id:
        return role, [_build_tool_response_part(tool_call_id, content)]

    parts = []
    if tool_calls:
        if content is not None:
            if isinstance(content, list):
                parts.extend(_content_to_parts(content))
            else:
                text = _stringify_content(content)
                if text:
                    parts.append({"type": "text", "content": text})
        parts.extend(_tool_call_to_part(tc) for tc in tool_calls)
    elif content is not None:
        parts = _content_to_parts(content)

    return role, parts


def _convert_agents_sdk_message(msg: dict):
    """Convert an Agents SDK type-based message to (role, parts) or None."""
    msg_type = msg["type"]
    if msg_type == "function_call":
        part: dict = {"type": "tool_call", "name": msg.get("name", "")}
        call_id = msg.get("id")
        if call_id:
            part["id"] = call_id
        if msg.get("arguments") is not None:
            part["arguments"] = _parse_arguments(msg["arguments"])
        return "assistant", [part]

    if msg_type == "function_call_output":
        part = _build_tool_response_part(
            msg.get("call_id"),
            msg.get("output"),
        )
        return "tool", [part]

    return None, []


def _extract_prompt_attributes(otel_span, input_data, trace_content: bool):
    """Set ``gen_ai.input.messages`` using the OTel parts-based schema.

    Handles both OpenAI chat format (role/content) and Agents SDK format
    (type/function_call/function_call_output).

    Only emitted when *trace_content* is True (opt-in content attribute).
    """
    if not input_data or not trace_content:
        return

    messages = []
    for message in input_data:
        msg = _msg_to_dict(message)

        if "role" in msg:
            role, parts = _convert_chat_message(msg)
        elif "type" in msg:
            role, parts = _convert_agents_sdk_message(msg)
        else:
            continue

        if role and parts:
            messages.append({"role": role, "parts": parts})

    if messages:
        otel_span.set_attribute(
            GenAIAttributes.GEN_AI_INPUT_MESSAGES, json.dumps(messages)
        )


def _extract_response_attributes(otel_span, response, trace_content: bool):
    """
    Extract model settings, completions, and usage from a response object
    and set them as span attributes using the OTel parts-based schema.

    Returns a dict of model_settings for potential use by parent spans.
    """
    if not response:
        return {}

    model_settings = {}

    # Extract model settings
    if hasattr(response, "temperature") and response.temperature is not None:
        model_settings["temperature"] = response.temperature
        otel_span.set_attribute(
            GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE, response.temperature
        )

    if (
        hasattr(response, "max_output_tokens")
        and response.max_output_tokens is not None
    ):
        model_settings["max_tokens"] = response.max_output_tokens
        otel_span.set_attribute(
            GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS, response.max_output_tokens
        )

    if hasattr(response, "top_p") and response.top_p is not None:
        model_settings["top_p"] = response.top_p
        otel_span.set_attribute(GenAIAttributes.GEN_AI_REQUEST_TOP_P, response.top_p)

    if hasattr(response, "model") and response.model:
        model_settings["model"] = response.model
        otel_span.set_attribute(GenAIAttributes.GEN_AI_RESPONSE_MODEL, response.model)

    if hasattr(response, "id") and response.id:
        otel_span.set_attribute(GenAIAttributes.GEN_AI_RESPONSE_ID, response.id)

    if (
        hasattr(response, "frequency_penalty")
        and response.frequency_penalty is not None
    ):
        model_settings["frequency_penalty"] = response.frequency_penalty
        otel_span.set_attribute(
            GenAIAttributes.GEN_AI_REQUEST_FREQUENCY_PENALTY,
            response.frequency_penalty,
        )

    # Map finish reason (top-level fallback)
    raw_finish_reason = getattr(response, "finish_reason", None)
    if raw_finish_reason is None:
        raw_finish_reason = getattr(response, "status", None)
    mapped_finish_reason = _map_finish_reason(raw_finish_reason)

    # Extract completions from response.output.
    # One response is one assistant turn, so its text, refusal and reasoning
    # output and all its tool calls (see _CLIENT_TOOL_CALL_ITEM_TYPES and
    # _SERVER_TOOL_CALL_ITEM_TYPES) become parts of a single assistant message,
    # in output order.  Other item types (e.g. *_call_output results,
    # mcp_list_tools) add no part.
    # gen_ai.response.finish_reasons is Recommended metadata (not opt-in content),
    # so we always iterate output items to discover tool calls, even when
    # trace_content=False.  Message content is only serialised when trace_content
    # is True.
    if hasattr(response, "output") and response.output:
        parts = []
        has_tool_call = False
        has_message_item = False

        for output in response.output:
            item_type = getattr(output, "type", None)

            if _is_client_tool_call(output, item_type):
                has_tool_call = True

                if trace_content:
                    parts.append(_output_tool_call_part(output, item_type))

            elif item_type in _SERVER_TOOL_CALL_ITEM_TYPES:
                # OpenAI already ran it, so it does not make the turn a
                # "tool_call" one; it is still part of the assistant message.
                has_message_item = True

                if trace_content:
                    parts.append(_output_server_tool_call_part(output, item_type))

            elif item_type == "reasoning":
                if trace_content:
                    reasoning = _reasoning_item_text(output)
                    if reasoning:
                        has_message_item = True
                        parts.append({"type": "reasoning", "content": reasoning})

            elif hasattr(output, "content") and output.content:
                # Text message with content array (ResponseOutputMessage)
                has_message_item = True

                if trace_content:
                    for content_item in output.content:
                        ci_type = getattr(content_item, "type", None)
                        # Check known types first; use hasattr(.text) only as last resort
                        # to avoid misclassifying reasoning/refusal items that also carry .text
                        if ci_type == "output_text":
                            parts.append({
                                "type": "text",
                                "content": getattr(content_item, "text", ""),
                            })
                        elif ci_type == "refusal":
                            parts.append({
                                "type": "refusal",
                                "content": getattr(content_item, "refusal", ""),
                            })
                        elif ci_type == "reasoning":
                            summary = getattr(content_item, "summary", None)
                            text = ""
                            if isinstance(summary, list):
                                text = _join_reasoning_texts(summary)
                            elif summary:
                                text = str(summary)
                            parts.append({"type": "reasoning", "content": text})
                        elif ci_type is not None:
                            parts.append({
                                "type": ci_type,
                                "content": str(content_item),
                            })
                        elif hasattr(content_item, "text") and content_item.text:
                            parts.append({
                                "type": "text",
                                "content": content_item.text,
                            })

            elif hasattr(output, "text"):
                # Direct text content
                has_message_item = True

                if trace_content and output.text:
                    parts.append({"type": "text", "content": output.text})

        # A turn that called tools the client must run finished with
        # "tool_call" when the response-level status maps to "stop" or is
        # empty.  Any other reason (incomplete, error, in_progress, ...) means
        # the turn did not finish normally, so it is kept.
        if has_tool_call and mapped_finish_reason in _TOOL_CALL_OVERRIDABLE_FINISH_REASONS:
            finish_reason = _map_finish_reason("tool_calls")
        else:
            finish_reason = mapped_finish_reason or ""

        if trace_content and (has_tool_call or has_message_item):
            output_messages = [{
                "role": "assistant",
                "parts": parts,
                "finish_reason": finish_reason,
            }]
            otel_span.set_attribute(
                GenAIAttributes.GEN_AI_OUTPUT_MESSAGES, json.dumps(output_messages)
            )

        if finish_reason:
            otel_span.set_attribute(
                GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS,
                (finish_reason,),
            )
    else:
        if mapped_finish_reason is not None:
            otel_span.set_attribute(
                GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS,
                (mapped_finish_reason,),
            )

    # Extract usage data
    if hasattr(response, "usage") and response.usage:
        usage = response.usage
        if hasattr(usage, "input_tokens") and usage.input_tokens is not None:
            otel_span.set_attribute(
                GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, usage.input_tokens
            )
        elif hasattr(usage, "prompt_tokens") and usage.prompt_tokens is not None:
            otel_span.set_attribute(
                GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, usage.prompt_tokens
            )

        if hasattr(usage, "output_tokens") and usage.output_tokens is not None:
            otel_span.set_attribute(
                GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, usage.output_tokens
            )
        elif (
            hasattr(usage, "completion_tokens") and usage.completion_tokens is not None
        ):
            otel_span.set_attribute(
                GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, usage.completion_tokens
            )

        if hasattr(usage, "total_tokens") and usage.total_tokens is not None:
            otel_span.set_attribute(
                SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS, usage.total_tokens
            )

        input_details = getattr(usage, "input_tokens_details", None)
        if input_details is not None:
            cached_tokens = getattr(input_details, "cached_tokens", None)
            if cached_tokens is not None:
                otel_span.set_attribute(
                    GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS, cached_tokens
                )

        output_details = getattr(usage, "output_tokens_details", None)
        if output_details is not None:
            reasoning_tokens = getattr(output_details, "reasoning_tokens", None)
            if reasoning_tokens is not None:
                otel_span.set_attribute(
                    SpanAttributes.GEN_AI_USAGE_REASONING_TOKENS, reasoning_tokens
                )

    return model_settings


def _extract_tool_definitions(tools):
    """Extract tool/function specs into a JSON-serializable list.

    Handles both function-wrapped tools (tool.function.name) and
    direct function tools (tool.name).
    """
    if not tools:
        return []
    tool_defs = []
    for tool in tools:
        if hasattr(tool, "function"):
            function = tool.function
            func_def = {
                "name": getattr(function, "name", ""),
                "description": getattr(function, "description", ""),
            }
            if hasattr(function, "parameters"):
                func_def["parameters"] = function.parameters
            tool_def = {
                "type": getattr(tool, "type", "function"),
                "function": func_def,
            }
            tool_defs.append(tool_def)
        elif hasattr(tool, "name"):
            func_def = {"name": tool.name}
            if hasattr(tool, "description"):
                func_def["description"] = tool.description
            if hasattr(tool, "parameters"):
                func_def["parameters"] = tool.parameters
            tool_defs.append({"type": "function", "function": func_def})
    return tool_defs


class OpenTelemetryTracingProcessor(TracingProcessor):
    """
    A tracing processor that creates OpenTelemetry spans for OpenAI Agents.

    This processor uses the OpenAI Agents SDK's native callback system to create
    proper OpenTelemetry spans with correct hierarchy and lifecycle management.
    """

    def __init__(self, tracer: Tracer):
        self.tracer = tracer
        self._root_spans: Dict[str, Any] = {}  # trace_id -> root span
        self._otel_spans: Dict[str, Any] = {}  # agents span -> otel span
        self._span_contexts: Dict[str, Any] = {}  # agents span -> context token
        # agents span -> token from set_agent_name(); detached in on_span_end so the
        # agent name does not leak onto sibling/parent agent spans.
        self._agent_name_tokens: Dict[str, Any] = {}
        self._reverse_handoffs_dict: OrderedDict[str, str] = OrderedDict()
        # agents handoff span -> carrier collecting a delegation attached while
        # the handoff (and the on_handoff hook tasks it spawns) runs.
        self._handoff_carriers: Dict[Any, DelegationHandoffCarrier] = {}
        # (trace_id, target agent name) -> delegation narrowed during the handoff,
        # waiting for the target agent's span. None marks an ambiguous key (two
        # handoffs in one trace to the same agent overlapped), which is dropped.
        self._pending_delegations: OrderedDict[tuple, Any] = OrderedDict()

    @dont_throw
    def on_trace_start(self, trace):
        """Called when a new trace starts - create workflow span."""
        # Create a root "Agent Workflow" span for the entire trace
        workflow_span = self.tracer.start_span(
            "Agent Workflow",
            kind=SpanKind.INTERNAL,
            attributes={
                SpanAttributes.TRACELOOP_SPAN_KIND: TraceloopSpanKindValues.WORKFLOW.value,
                GenAIAttributes.GEN_AI_PROVIDER_NAME: "openai",
                SpanAttributes.TRACELOOP_WORKFLOW_NAME: "Agent Workflow",
            },
        )
        self._root_spans[trace.trace_id] = workflow_span

    @dont_throw
    def on_trace_end(self, trace):
        """Called when a trace ends - clean up workflow span."""
        if trace.trace_id in self._root_spans:
            workflow_span = self._root_spans[trace.trace_id]
            workflow_span.set_status(Status(StatusCode.OK))
            workflow_span.end()
            del self._root_spans[trace.trace_id]
        # A narrowed delegation never outlives its trace.
        for key in [k for k in self._pending_delegations if k[0] == trace.trace_id]:
            del self._pending_delegations[key]

    @dont_throw
    def on_span_start(self, span):
        """Called when a span starts - create appropriate OpenTelemetry span."""
        from agents import (
            AgentSpanData,
            HandoffSpanData,
            FunctionSpanData,
            GenerationSpanData,
        )

        if not span or not hasattr(span, "span_data"):
            return

        span_data = getattr(span, "span_data", None)
        if not span_data:
            return
        trace_id = getattr(span, "trace_id", None)
        parent_context = None
        if trace_id and trace_id in self._root_spans:
            workflow_span = self._root_spans[trace_id]
            parent_context = set_span_in_context(workflow_span)

        otel_span = None
        # Detach token for the agent name attached by _start_agent_span, if any.
        name_token = None
        # Extra values to put in the context while this span is current.
        context_values = {}

        if isinstance(span_data, AgentSpanData):
            agent_name = getattr(span_data, "name", None) or "unknown_agent"
            handed_off = self._pop_handoff_delegation(agent_name, trace_id)
            otel_span, name_token = self._start_agent_span(
                span_data, parent_context, trace_id, delegation_attributes=handed_off
            )
            if handed_off:
                # Make the narrowed delegation current for everything this agent
                # does (including its own later handoffs, whose parent_scope_hash
                # then points at this hop's scope). Detached with the span.
                context_values[DELEGATION_CONTEXT_KEY] = handed_off

        elif isinstance(span_data, HandoffSpanData):
            otel_span = self._start_handoff_span(span_data, parent_context, trace_id)
            carrier = DelegationHandoffCarrier()
            self._handoff_carriers[span] = carrier
            context_values[DELEGATION_HANDOFF_CARRIER_KEY] = carrier

        elif isinstance(span_data, FunctionSpanData):
            agent_ctx = self._resolve_agent_parent(parent_context)
            otel_span = self._start_function_span(span_data, agent_ctx)

        elif (
            type(span_data).__name__ == "ResponseSpanData"
            or isinstance(span_data, GenerationSpanData)
        ):
            agent_ctx = self._resolve_agent_parent(parent_context)
            otel_span = self._start_generation_span(agent_ctx, span_data)

        elif (
            _has_realtime_spans
            and SpeechSpanData
            and isinstance(span_data, SpeechSpanData)
        ):
            agent_ctx = self._resolve_agent_parent(parent_context)
            otel_span = self._start_realtime_span(
                span_data, agent_ctx, "openai.realtime.speech", "speech",
            )

        elif (
            _has_realtime_spans
            and TranscriptionSpanData
            and isinstance(span_data, TranscriptionSpanData)
        ):
            agent_ctx = self._resolve_agent_parent(parent_context)
            otel_span = self._start_realtime_span(
                span_data, agent_ctx, "openai.realtime.transcription", "transcription",
            )

        elif (
            _has_realtime_spans
            and SpeechGroupSpanData
            and isinstance(span_data, SpeechGroupSpanData)
        ):
            agent_ctx = self._resolve_agent_parent(parent_context)
            otel_span = self._start_realtime_span(
                span_data, agent_ctx, "openai.realtime.speech_group", "speech_group",
            )

        if otel_span:
            self._otel_spans[span] = otel_span
            # Key the agent-name token to this SDK span so on_span_end detaches it.
            if name_token is not None:
                self._agent_name_tokens[span] = name_token
            # Set as current span
            span_context = set_span_in_context(otel_span)
            for key, value in context_values.items():
                span_context = context.set_value(key, value, span_context)
            token = context.attach(span_context)
            self._span_contexts[span] = token
        elif name_token is not None:
            # No otel span was created, so on_span_end will never run for it —
            # detach the name now to avoid stranding it on the context.
            _safe_detach(name_token)

    @dont_throw
    def on_span_end(self, span):
        """Called when a span ends - finish OpenTelemetry span."""
        if not span or not hasattr(span, "span_data"):
            return

        if span in self._handoff_carriers:
            self._close_handoff_carrier(span)

        if span in self._otel_spans:
            otel_span = self._otel_spans[span]
            # Recording attributes can fail on unexpected data; the span must
            # still end and its context tokens be detached, so that runs in
            # finally.  The error still reaches @dont_throw, which logs it.
            try:
                self._set_end_attributes(otel_span, span)
            finally:
                self._finish_span(otel_span, span)

    def _close_handoff_carrier(self, span):
        """Hand a delegation narrowed during a handoff on to its target agent.

        The value is keyed by the SDK trace id and the target agent's name, the
        same way ``_reverse_handoffs_dict`` links a handoff to the next agent
        span, so it can only reach the next agent of the same trace. When two
        handoffs in one trace to the same agent overlap, the key is marked
        ambiguous and neither value is applied: no authority is attributed to
        the wrong agent.
        """
        carrier = self._handoff_carriers.pop(span)
        attributes = carrier.close()
        if not attributes:
            return
        trace_id = getattr(span, "trace_id", None)
        to_agent = getattr(getattr(span, "span_data", None), "to_agent", None)
        if not trace_id or not to_agent or to_agent == "unknown":
            return
        key = (trace_id, to_agent)
        if key in self._pending_delegations:
            self._pending_delegations[key] = None
        else:
            self._pending_delegations[key] = attributes
        if len(self._pending_delegations) > 1000:
            self._pending_delegations.popitem(last=False)

    def _pop_handoff_delegation(self, agent_name, trace_id):
        """Return (and forget) the delegation handed to ``agent_name`` in ``trace_id``."""
        if not trace_id:
            return None
        return self._pending_delegations.pop((trace_id, agent_name), None)

    def _set_end_attributes(self, otel_span, span):
        """Record the attributes known once an Agents SDK span ends."""
        from agents import FunctionSpanData, GenerationSpanData

        span_data = getattr(span, "span_data", None)
        trace_content = should_send_prompts()
        if span_data and (
            type(span_data).__name__ == "ResponseSpanData"
            or isinstance(span_data, GenerationSpanData)
        ):
            self._end_generation_span(otel_span, span_data, trace_content)

        elif span_data and isinstance(span_data, FunctionSpanData):
            self._end_function_span(otel_span, span_data, trace_content)

        elif trace_content and span_data and _has_realtime_spans:
            if SpeechSpanData and isinstance(span_data, SpeechSpanData):
                self._set_realtime_io_attributes(otel_span, span_data, has_output=True)
            elif TranscriptionSpanData and isinstance(span_data, TranscriptionSpanData):
                self._set_realtime_io_attributes(otel_span, span_data, has_output=True)
            elif SpeechGroupSpanData and isinstance(span_data, SpeechGroupSpanData):
                self._set_realtime_io_attributes(otel_span, span_data, has_output=False)

    def _finish_span(self, otel_span, span):
        """Set the span status, end it, and detach the context tokens attached for it."""
        if hasattr(span, "error") and span.error:
            otel_span.set_status(Status(StatusCode.ERROR, str(span.error)))
        else:
            otel_span.set_status(Status(StatusCode.OK))

        otel_span.end()
        del self._otel_spans[span]
        # Detach via _safe_detach so a failure detaching the span-context token
        # (e.g. cross-task/thread end) can't abort before the agent-name token
        # is detached and leave the name leaking onto later spans.
        if span in self._span_contexts:
            _safe_detach(self._span_contexts[span])
            del self._span_contexts[span]
        # Detach the agent name attached in _start_agent_span so it does not
        # leak onto sibling/parent agent spans later in the trace.
        if span in self._agent_name_tokens:
            _safe_detach(self._agent_name_tokens[span])
            del self._agent_name_tokens[span]

    # ------------------------------------------------------------------
    # on_span_start handlers (extracted from the former if-elif chain)
    # ------------------------------------------------------------------

    def _resolve_agent_parent(self, fallback_context):
        """Resolve parent context, preferring the current agent span."""
        current = self._find_current_agent_span()
        if current:
            return set_span_in_context(current)
        return fallback_context

    def _start_agent_span(self, span_data, parent_context, trace_id, delegation_attributes=None):
        """Create an OTel span for an AgentSpanData.

        ``delegation_attributes`` is the delegation narrowed during the handoff
        to this agent, if any; otherwise the delegation in the current context
        is recorded.

        Returns ``(span, name_token)``. ``name_token`` is the detach token from
        ``set_agent_name`` (None if the SDK isn't installed); ``on_span_start``
        keys it to the SDK span so ``on_span_end`` can detach it. Without that
        detach the agent name sticks on the context and leaks onto later spans.

        The token is returned rather than stashed on ``self`` so two agent spans
        starting concurrently cannot clobber each other's token.
        """
        agent_name = getattr(span_data, "name", None) or "unknown_agent"

        name_token = set_agent_name(agent_name) if set_agent_name is not None else None

        # Everything after the attach can raise (json.dumps, should_send_prompts,
        # start_span). If it does, detach the name we just attached before letting
        # the error propagate — otherwise @dont_throw swallows it at on_span_start
        # and the name is stranded on the context, leaking onto later spans.
        try:
            handoff_parent = None
            if trace_id:
                handoff_key = f"{agent_name}:{trace_id}"
                if parent_agent_name := self._reverse_handoffs_dict.pop(
                    handoff_key, None
                ):
                    handoff_parent = parent_agent_name

            attributes = {
                SpanAttributes.TRACELOOP_SPAN_KIND: TraceloopSpanKindValues.AGENT.value,
                GenAIAttributes.GEN_AI_AGENT_NAME: agent_name,
                GenAIAttributes.GEN_AI_PROVIDER_NAME: "openai",
                GenAIAttributes.GEN_AI_OPERATION_NAME: "invoke_agent",
            }

            if handoff_parent:
                attributes[GEN_AI_HANDOFF_PARENT_AGENT] = handoff_parent

            # Opt-in delegation / authority info supplied by the application.
            if delegation_attributes:
                attributes.update(delegation_attributes)
            else:
                attributes.update(get_delegation_attributes())

            if hasattr(span_data, "handoffs") and span_data.handoffs:
                handoffs_list = []
                trace_content = should_send_prompts()
                for handoff_agent in span_data.handoffs:
                    handoff = {"name": getattr(handoff_agent, "name", "unknown")}
                    if trace_content:
                        handoff["instructions"] = getattr(
                            handoff_agent, "instructions", "No instructions"
                        )
                    handoffs_list.append(handoff)
                attributes[OPENAI_AGENT_HANDOFFS] = json.dumps(handoffs_list)

            span = self.tracer.start_span(
                f"{agent_name}.agent",
                kind=SpanKind.INTERNAL,
                context=parent_context,
                attributes=attributes,
            )
        except Exception:
            _safe_detach(name_token)
            raise
        return span, name_token

    def _start_handoff_span(self, span_data, parent_context, trace_id):
        """Create an OTel span for a HandoffSpanData."""
        from_agent = getattr(span_data, "from_agent", None) or "unknown"
        to_agent = getattr(span_data, "to_agent", None) or "unknown"

        if to_agent and to_agent != "unknown" and trace_id:
            handoff_key = f"{to_agent}:{trace_id}"
            self._reverse_handoffs_dict[handoff_key] = from_agent

            if len(self._reverse_handoffs_dict) > 1000:
                self._reverse_handoffs_dict.popitem(last=False)

        from_agent_span = self._find_agent_span(from_agent)
        if from_agent_span:
            parent_context = set_span_in_context(from_agent_span)

        handoff_attributes = {
            SpanAttributes.TRACELOOP_SPAN_KIND: "handoff",
            GenAIAttributes.GEN_AI_PROVIDER_NAME: "openai",
            GenAIAttributes.GEN_AI_OPERATION_NAME: "handoff",
        }

        if from_agent and from_agent != "unknown":
            handoff_attributes[GEN_AI_HANDOFF_FROM_AGENT] = from_agent
            handoff_attributes[GenAIAttributes.GEN_AI_AGENT_NAME] = from_agent
        if to_agent and to_agent != "unknown":
            handoff_attributes[GEN_AI_HANDOFF_TO_AGENT] = to_agent

        # Record the authority in effect when the handoff starts. A narrower
        # delegation attached during the handoff (e.g. in an on_handoff hook) is
        # recorded on the target agent's span, with this one as its parent scope.
        handoff_attributes.update(get_delegation_attributes())

        return self.tracer.start_span(
            f"{from_agent} → {to_agent}.handoff",
            kind=SpanKind.INTERNAL,
            context=parent_context,
            attributes=handoff_attributes,
        )

    def _start_function_span(self, span_data, parent_context):
        """Create an OTel span for a FunctionSpanData."""
        tool_name = getattr(span_data, "name", None) or "unknown_tool"

        tool_attributes = {
            SpanAttributes.TRACELOOP_SPAN_KIND: TraceloopSpanKindValues.TOOL.value,
            GenAIAttributes.GEN_AI_TOOL_NAME: tool_name,
            GenAIAttributes.GEN_AI_TOOL_TYPE: "function",
            GenAIAttributes.GEN_AI_PROVIDER_NAME: "openai",
            GenAIAttributes.GEN_AI_OPERATION_NAME: "execute_tool",
        }

        if hasattr(span_data, "description") and span_data.description:
            # Only use description if it's not a generic class description
            desc = span_data.description
            if desc and not desc.startswith("Represents a Function Span"):
                tool_attributes[GenAIAttributes.GEN_AI_TOOL_DESCRIPTION] = desc

        return self.tracer.start_span(
            f"{tool_name}.tool",
            kind=SpanKind.INTERNAL,
            context=parent_context,
            attributes=tool_attributes,
        )

    def _start_generation_span(self, parent_context, span_data=None):
        """Create an OTel span for a GenerationSpanData or ResponseSpanData."""
        attributes = {
            GenAIAttributes.GEN_AI_OPERATION_NAME: "chat",
            GenAIAttributes.GEN_AI_PROVIDER_NAME: "openai",
        }
        model = getattr(span_data, "model", None) if span_data else None
        if model:
            attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] = model
        return self.tracer.start_span(
            "openai.response",
            kind=SpanKind.CLIENT,
            context=parent_context,
            attributes=attributes,
            start_time=time.time_ns(),
        )

    def _start_realtime_span(self, span_data, parent_context, span_name, operation):
        """Create an OTel span for a realtime span (Speech/Transcription/SpeechGroup).

        NOTE: "speech", "transcription", "speech_group" are OpenAI
        Realtime API-specific operations with no well-known OTel
        equivalents.  Kept as custom operation names intentionally.
        """
        attributes = {
            GenAIAttributes.GEN_AI_OPERATION_NAME: operation,
            GenAIAttributes.GEN_AI_PROVIDER_NAME: "openai",
        }

        model = getattr(span_data, "model", None)
        if model:
            attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] = model

        return self.tracer.start_span(
            span_name,
            kind=SpanKind.CLIENT,
            context=parent_context,
            attributes=attributes,
            start_time=time.time_ns(),
        )

    # ------------------------------------------------------------------
    # on_span_end helpers (extracted from the former if-elif chain)
    # ------------------------------------------------------------------

    def _end_generation_span(self, otel_span, span_data, trace_content):
        """Handle on_span_end logic for generation/response spans."""
        input_data = getattr(span_data, "input", [])
        response = getattr(span_data, "response", None)
        if trace_content and response and getattr(response, "instructions", None):
            existing = input_data if isinstance(input_data, list) else []
            input_data = [{"role": "system", "content": response.instructions}] + existing
        _extract_prompt_attributes(otel_span, input_data, trace_content)

        tools = getattr(span_data, "tools", None) or (
            getattr(response, "tools", None) if response else None
        )
        if trace_content and tools:
            tool_defs = _extract_tool_definitions(tools)
            if tool_defs:
                otel_span.set_attribute(
                    GenAIAttributes.GEN_AI_TOOL_DEFINITIONS, json.dumps(tool_defs)
                )

        if response:
            _extract_response_attributes(otel_span, response, trace_content)

    def _end_function_span(self, otel_span, span_data, trace_content):
        """Handle on_span_end logic for function/tool spans.

        Sets ``gen_ai.tool.call.arguments`` and ``gen_ai.tool.call.result``
        from ``FunctionSpanData.input`` / ``.output``.  Both are content
        attributes and are only emitted when *trace_content* is True.
        """
        if not trace_content:
            return

        tool_input = getattr(span_data, "input", None)
        if tool_input is not None:
            otel_span.set_attribute(
                GenAIAttributes.GEN_AI_TOOL_CALL_ARGUMENTS,
                tool_input if isinstance(tool_input, str) else json.dumps(tool_input),
            )

        tool_output = getattr(span_data, "output", None)
        if tool_output is not None:
            otel_span.set_attribute(
                GenAIAttributes.GEN_AI_TOOL_CALL_RESULT,
                tool_output if isinstance(tool_output, str) else json.dumps(tool_output),
            )

    def _set_realtime_io_attributes(self, otel_span, span_data, has_output=True):
        """Set input/output message attributes for realtime spans."""
        input_val = getattr(span_data, "input", None)
        if input_val and not isinstance(input_val, (bytes, bytearray)):
            otel_span.set_attribute(
                GenAIAttributes.GEN_AI_INPUT_MESSAGES,
                json.dumps([{"role": "user", "parts": [{"type": "text", "content": str(input_val)}]}]),
            )

        if not has_output:
            return

        output_val = getattr(span_data, "output", None)
        if output_val and not isinstance(output_val, (bytes, bytearray)):
            out_msg = {
                "role": "assistant",
                "parts": [{"type": "text", "content": str(output_val)}],
                "finish_reason": "",
            }
            otel_span.set_attribute(
                GenAIAttributes.GEN_AI_OUTPUT_MESSAGES,
                json.dumps([out_msg]),
            )

    # ------------------------------------------------------------------
    # Span lookup helpers
    # ------------------------------------------------------------------

    def _find_agent_span(self, agent_name: str):
        """Find the OpenTelemetry span for a given agent."""
        for agents_span, otel_span in self._otel_spans.items():
            span_data = getattr(agents_span, "span_data", None)
            if span_data and getattr(span_data, "name", None) == agent_name:
                return otel_span
        return None

    def _find_current_agent_span(self):
        """Find the currently active agent span."""
        # This would need more sophisticated logic to find the current agent context
        # For now, return the current span if it's an agent span
        current = get_current_span()
        try:
            if (
                current
                and hasattr(current, "name")
                and current.name
                and current.name.endswith(".agent")
            ):
                return current
        except (AttributeError, TypeError):
            pass
        return None

    def force_flush(self):
        """Force flush any pending spans."""
        pass

    def shutdown(self):
        """Shutdown the processor and clean up resources."""
        # End any remaining spans
        for otel_span in self._otel_spans.values():
            if otel_span.is_recording():
                otel_span.end()

        # Clean up tracking dictionaries
        self._otel_spans.clear()
        self._span_contexts.clear()
        self._root_spans.clear()
        self._reverse_handoffs_dict.clear()
        for carrier in self._handoff_carriers.values():
            carrier.close()
        self._handoff_carriers.clear()
        self._pending_delegations.clear()
