"""OpenTelemetry Mistral AI instrumentation"""

import json
import logging
from typing import Collection, Union

from opentelemetry import context as context_api
from opentelemetry._logs import get_logger
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.mistralai.config import Config
from opentelemetry.instrumentation.mistralai.event_emitter import emit_event
from opentelemetry.instrumentation.mistralai.event_models import (
    ChoiceEvent,
    MessageEvent,
    ToolCall,
)
from opentelemetry.instrumentation.mistralai.utils import (
    dont_throw,
    should_emit_events,
    should_send_prompts,
)
from opentelemetry.instrumentation.mistralai.version import __version__
from opentelemetry.instrumentation.utils import (
    _SUPPRESS_INSTRUMENTATION_KEY,
    unwrap,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import (
    SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY,
    LLMRequestTypeValues,
    SpanAttributes,
)
from opentelemetry.trace import SpanKind, get_tracer
from opentelemetry.trace.status import Status, StatusCode
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from wrapt import wrap_function_wrapper

from mistralai.models import (
    ChatCompletionResponse,
    ChatCompletionChoice,
    AssistantMessage,
    UserMessage,
    SystemMessage,
    UsageInfo,
    EmbeddingResponse,
)

logger = logging.getLogger(__name__)

_instruments = ("mistralai >= 1.0.0",)

WRAPPED_METHODS = [
    {
        "method": "complete",
        "module": "chat",
        "span_name": "mistralai.chat",
        "streaming": False,
    },
    {
        "method": "stream",
        "module": "chat",
        "span_name": "mistralai.chat",
        "streaming": True,
    },
    {
        "method": "create",
        "module": "embeddings",
        "span_name": "mistralai.embeddings",
        "streaming": False,
    },
]


def _set_span_attribute(span, name, value):
    if value is not None:
        if value != "":
            span.set_attribute(name, value)
    return


@dont_throw
def _set_input_attributes(span, llm_request_type, to_wrap, kwargs):
    if not span.is_recording():
        return
    if should_send_prompts():
        if llm_request_type == LLMRequestTypeValues.CHAT:
            _set_span_attribute(span, f"{GenAIAttributes.GEN_AI_PROMPT}.0.role", "user")
            for index, message in enumerate(kwargs.get("messages")):
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_PROMPT}.{index}.content",
                    message.content,
                )
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_PROMPT}.{index}.role",
                    message.role,
                )
        else:
            input = kwargs.get("input") or kwargs.get("inputs")

            if isinstance(input, str):
                _set_span_attribute(
                    span, f"{GenAIAttributes.GEN_AI_PROMPT}.0.role", "user"
                )
                _set_span_attribute(
                    span, f"{GenAIAttributes.GEN_AI_PROMPT}.0.content", input
                )
            elif input:
                for index, prompt in enumerate(input):
                    _set_span_attribute(
                        span,
                        f"{GenAIAttributes.GEN_AI_PROMPT}.{index}.role",
                        "user",
                    )
                    _set_span_attribute(
                        span,
                        f"{GenAIAttributes.GEN_AI_PROMPT}.{index}.content",
                        prompt,
                    )


@dont_throw
def _set_model_input_attributes(span, to_wrap, kwargs):
    if not span.is_recording():
        return
    _set_span_attribute(span, GenAIAttributes.GEN_AI_REQUEST_MODEL, kwargs.get("model"))
    _set_span_attribute(
        span,
        SpanAttributes.LLM_IS_STREAMING,
        to_wrap.get("streaming"),
    )


def _content_as_str(content):
    # Reasoning models answer with a list of content chunks, which are SDK models
    # rather than plain dicts, so they are dumped before being serialised.
    if content is None or isinstance(content, str):
        return content
    return json.dumps(
        [
            chunk.model_dump(mode="json", exclude_none=True)
            if hasattr(chunk, "model_dump")
            else chunk
            for chunk in content
        ]
    )


@dont_throw
def _set_response_attributes(span, llm_request_type, response):
    if llm_request_type == LLMRequestTypeValues.EMBEDDING or not span.is_recording():
        return

    if should_send_prompts():
        for index, choice in enumerate(response.choices):
            prefix = f"{GenAIAttributes.GEN_AI_COMPLETION}.{index}"
            _set_span_attribute(
                span,
                f"{prefix}.finish_reason",
                choice.finish_reason,
            )
            _set_span_attribute(
                span,
                f"{prefix}.content",
                _content_as_str(choice.message.content),
            )
            _set_span_attribute(
                span,
                f"{prefix}.role",
                choice.message.role,
            )
            for call_index, tool_call in enumerate(_parse_tool_calls(choice.message.tool_calls) or []):
                call_prefix = f"{prefix}.tool_calls.{call_index}"
                function = tool_call["function"]
                _set_span_attribute(span, f"{call_prefix}.id", tool_call["id"])
                _set_span_attribute(span, f"{call_prefix}.name", function["name"])
                arguments = function["arguments"]
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments)
                _set_span_attribute(span, f"{call_prefix}.arguments", arguments)


@dont_throw
def _set_model_response_attributes(span, llm_request_type, response):
    if not span.is_recording():
        return

    _set_span_attribute(span, GenAIAttributes.GEN_AI_RESPONSE_ID, response.id)

    if llm_request_type == LLMRequestTypeValues.EMBEDDING:
        return

    _set_span_attribute(span, GenAIAttributes.GEN_AI_RESPONSE_MODEL, response.model)

    if not response.usage:
        return

    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens or 0
    total_tokens = response.usage.total_tokens

    _set_span_attribute(
        span,
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS,
        total_tokens,
    )
    _set_span_attribute(
        span,
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS,
        output_tokens,
    )
    _set_span_attribute(
        span,
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS,
        input_tokens,
    )

    prompt_tokens_details = (
        getattr(response.usage, "prompt_tokens_details", None)
        or getattr(response.usage, "additional_properties", {}).get(
            "prompt_tokens_details"
        )
    )
    if prompt_tokens_details:
        cached_tokens = (
            prompt_tokens_details.get("cached_tokens")
            if isinstance(prompt_tokens_details, dict)
            else getattr(prompt_tokens_details, "cached_tokens", None)
        )
        if cached_tokens is not None:
            _set_span_attribute(
                span,
                GenAIAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
                cached_tokens,
            )


def _append_chunk(chunks, chunk):
    # A delta that continues the trailing chunk of the same type extends it, so a
    # streamed answer ends up with the same chunks as the non-streamed one.
    last = chunks[-1] if chunks else None
    if last is not None and last.get("type") == chunk.get("type"):
        if chunk.get("type") == "text":
            last["text"] = last.get("text", "") + chunk.get("text", "")
            return
        if chunk.get("type") == "thinking":
            thoughts = last.setdefault("thinking", [])
            for thought in chunk.get("thinking") or []:
                if (
                    thoughts
                    and thoughts[-1].get("type") == "text"
                    and thought.get("type") == "text"
                ):
                    thoughts[-1]["text"] = thoughts[-1].get("text", "") + thought.get(
                        "text", ""
                    )
                else:
                    thoughts.append(dict(thought))
            return
    chunks.append(dict(chunk))


def _merge_delta_content(current, delta):
    # Text deltas are joined as before. Reasoning models stream lists of chunks,
    # which are collected as plain data so the whole answer can be serialised.
    if not delta:
        return current
    if isinstance(delta, str):
        if isinstance(current, list):
            _append_chunk(current, {"type": "text", "text": delta})
            return current
        return (current or "") + delta
    chunks = current if isinstance(current, list) else []
    if isinstance(current, str) and current:
        chunks = [{"type": "text", "text": current}]
    for chunk in delta:
        _append_chunk(
            chunks,
            chunk.model_dump(mode="json", exclude_none=True)
            if hasattr(chunk, "model_dump")
            else chunk,
        )
    return chunks


def _merge_streaming_tool_calls(current, delta_calls):
    """Accumulate streamed tool-call deltas by their index.

    Telemetry only: a failure here must not interrupt the caller's iteration,
    so it keeps whatever was merged so far.
    """
    merged = [
        dict(call) if isinstance(call, dict) else call.model_dump()
        for call in (current or [])
    ]
    try:
        for delta_call in delta_calls or []:
            position = int(getattr(delta_call, "index", 0) or 0)
            while len(merged) <= position:
                merged.append({"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            entry = merged[position]

            # The SDK defaults an omitted id to the string "null", which would
            # otherwise overwrite the id the first delta carried.
            delta_id = getattr(delta_call, "id", None)
            if delta_id and delta_id != "null":
                entry["id"] = delta_id

            function = getattr(delta_call, "function", None)
            if function is None:
                continue
            name = getattr(function, "name", None)
            if name:
                entry["function"]["name"] = name
            arguments = getattr(function, "arguments", None)
            # An empty object is a valid value the SDK can send; only a missing
            # argument should leave the entry untouched.
            if arguments is not None:
                existing = entry["function"].get("arguments")
                if isinstance(existing, dict) and isinstance(arguments, dict):
                    entry["function"]["arguments"] = {**existing, **arguments}
                elif isinstance(existing, dict):
                    # A complete object must not be overwritten by a later
                    # string fragment.
                    pass
                elif isinstance(existing, str) and isinstance(arguments, str):
                    entry["function"]["arguments"] = existing + arguments
                else:
                    entry["function"]["arguments"] = arguments
    except Exception:  # noqa: BLE001 - instrumentation must not break the caller
        pass
    return merged


def _accumulate_streaming_response(span, event_logger, llm_request_type, response):
    accumulated_response = ChatCompletionResponse(
        id="",
        object="",
        created=0,
        model="",
        choices=[],
        usage=UsageInfo(prompt_tokens=0, total_tokens=0, completion_tokens=0),
    )

    for res in response:
        yield res

        # Handle new CompletionEvent structure with .data attribute
        chunk_data = res.data if hasattr(res, 'data') else res
        if chunk_data.model:
            accumulated_response.model = chunk_data.model
        if chunk_data.usage:
            accumulated_response.usage = chunk_data.usage
        # Id is the same for all chunks, so it's safe to overwrite it every time
        if chunk_data.id:
            accumulated_response.id = chunk_data.id

        for idx, choice in enumerate(chunk_data.choices):
            if len(accumulated_response.choices) <= idx:
                accumulated_response.choices.append(
                    ChatCompletionChoice(
                        index=idx,
                        message=AssistantMessage(role="assistant", content=""),
                        finish_reason=None,
                    )
                )

            accumulated_response.choices[idx].finish_reason = choice.finish_reason
            accumulated_response.choices[idx].message.content = _merge_delta_content(
                accumulated_response.choices[idx].message.content, choice.delta.content
            )
            if choice.delta.tool_calls:
                message = accumulated_response.choices[idx].message
                accumulated_response.choices[idx].message = message.model_copy(
                    update={
                        "tool_calls": _merge_streaming_tool_calls(
                            message.tool_calls, choice.delta.tool_calls
                        )
                    }
                )
            if choice.delta.role:

                accumulated_response.choices[idx].message.role = choice.delta.role

    _handle_response(span, event_logger, llm_request_type, accumulated_response)

    span.end()


async def _aaccumulate_streaming_response(
    span, event_logger, llm_request_type, response
):
    accumulated_response = ChatCompletionResponse(
        id="",
        object="",
        created=0,
        model="",
        choices=[],
        usage=UsageInfo(prompt_tokens=0, total_tokens=0, completion_tokens=0),
    )

    async for res in response:
        yield res

        # Handle new CompletionEvent structure with .data attribute
        chunk_data = res.data if hasattr(res, 'data') else res
        if chunk_data.model:
            accumulated_response.model = chunk_data.model
        if chunk_data.usage:
            accumulated_response.usage = chunk_data.usage
        # Id is the same for all chunks, so it's safe to overwrite it every time
        if chunk_data.id:
            accumulated_response.id = chunk_data.id

        for idx, choice in enumerate(chunk_data.choices):
            if len(accumulated_response.choices) <= idx:
                accumulated_response.choices.append(
                    ChatCompletionChoice(
                        index=idx,
                        message=AssistantMessage(role="assistant", content=""),
                        finish_reason=None,
                    )
                )

            accumulated_response.choices[idx].finish_reason = choice.finish_reason
            accumulated_response.choices[idx].message.content = _merge_delta_content(
                accumulated_response.choices[idx].message.content, choice.delta.content
            )
            if choice.delta.tool_calls:
                message = accumulated_response.choices[idx].message
                accumulated_response.choices[idx].message = message.model_copy(
                    update={
                        "tool_calls": _merge_streaming_tool_calls(
                            message.tool_calls, choice.delta.tool_calls
                        )
                    }
                )
            if choice.delta.role:

                accumulated_response.choices[idx].message.role = choice.delta.role

    _handle_response(span, event_logger, llm_request_type, accumulated_response)

    span.end()


def _with_tracer_wrapper(func):
    """Helper for providing tracer for wrapper functions."""

    def _with_tracer(tracer, event_logger, to_wrap):
        def wrapper(wrapped, instance, args, kwargs):
            return func(tracer, event_logger, to_wrap, wrapped, instance, args, kwargs)

        return wrapper

    return _with_tracer


def _llm_request_type_by_method(method_name):
    if method_name == "complete" or method_name == "stream":
        return LLMRequestTypeValues.CHAT
    elif method_name == "create":
        return LLMRequestTypeValues.EMBEDDING
    else:
        return LLMRequestTypeValues.UNKNOWN


@dont_throw
def _emit_message_events(method_wrapped: str, args, kwargs, event_logger):
    # Handle chat events
    if method_wrapped == "mistralai.chat":
        messages = args[0] if len(args) > 0 else kwargs.get("messages", [])
        for message in messages:
            if isinstance(message, (UserMessage, AssistantMessage, SystemMessage)):
                role = message.role
                content = message.content
            elif isinstance(message, dict):
                role = message.get("role", "unknown")
                content = message.get("content")
            emit_event(
                MessageEvent(content=content, role=role or "unknown"), event_logger
            )

    # Handle embedding events
    elif method_wrapped == "mistralai.embeddings":
        embedding_input = args[0] if len(args) > 0 else (kwargs.get("input") or kwargs.get("inputs", []))
        if isinstance(embedding_input, str):
            emit_event(MessageEvent(content=embedding_input, role="user"), event_logger)
        elif isinstance(embedding_input, list):
            for prompt in embedding_input:
                emit_event(MessageEvent(content=prompt, role="user"), event_logger)


def _parse_tool_calls(tool_calls):
    """Convert the SDK tool calls into the event model's ToolCall shape."""
    if not tool_calls:
        return None

    parsed = []
    for tool_call in tool_calls:
        data = tool_call.model_dump(mode="json") if hasattr(tool_call, "model_dump") else dict(tool_call)
        function = data.get("function") or {}
        arguments = function.get("arguments")
        parsed.append(
            ToolCall(
                id=data.get("id") or "",
                function={
                    "name": function.get("name") or "",
                    # An empty object is a valid value, so only None falls back.
                    "arguments": "" if arguments is None else arguments,
                },
                type=data.get("type") or "function",
            )
        )
    return parsed or None


def _emit_choice_events(
    response: Union[ChatCompletionResponse, EmbeddingResponse], event_logger
):
    # Handle chat events
    if isinstance(response, ChatCompletionResponse):
        for choice in response.choices:
            emit_event(
                ChoiceEvent(
                    index=choice.index,
                    message={
                        "content": _content_as_str(choice.message.content),
                        "role": choice.message.role or "assistant",
                    },
                    finish_reason=choice.finish_reason or "unknown",
                    tool_calls=_parse_tool_calls(choice.message.tool_calls),
                ),
                event_logger,
            )

    # Handle embedding events
    elif isinstance(response, EmbeddingResponse):
        for embedding in response.data:
            emit_event(
                ChoiceEvent(
                    index=embedding.index,
                    message={
                        "content": embedding.embedding,
                        "role": "assistant",
                    },
                    finish_reason="unknown",
                ),
                event_logger,
            )


def _handle_input(span, event_logger, args, kwargs, to_wrap):
    name = to_wrap.get("span_name")
    llm_request_type = _llm_request_type_by_method(to_wrap.get("method"))

    _set_model_input_attributes(span, to_wrap, kwargs)

    if should_emit_events() and event_logger:
        _emit_message_events(name, args, kwargs, event_logger)
    else:
        _set_input_attributes(span, llm_request_type, to_wrap, kwargs)


def _handle_response(span, event_logger, llm_request_type, response):
    _set_model_response_attributes(span, llm_request_type, response)

    if should_emit_events() and event_logger:
        _emit_choice_events(response, event_logger)
    else:
        _set_response_attributes(span, llm_request_type, response)


@_with_tracer_wrapper
def _wrap(
    tracer,
    event_logger,
    to_wrap,
    wrapped,
    instance,
    args,
    kwargs,
):
    """Instruments and calls every function defined in TO_WRAP."""
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) or context_api.get_value(
        SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
    ):
        return wrapped(*args, **kwargs)

    name = to_wrap.get("span_name")
    llm_request_type = _llm_request_type_by_method(to_wrap.get("method"))
    span = tracer.start_span(
        name,
        kind=SpanKind.CLIENT,
        attributes={
            GenAIAttributes.GEN_AI_SYSTEM: "MistralAI",
            SpanAttributes.LLM_REQUEST_TYPE: llm_request_type.value,
        },
    )

    _handle_input(span, event_logger, args, kwargs, to_wrap)

    try:
        response = wrapped(*args, **kwargs)
    except Exception as e:
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        span.record_exception(e)
        span.set_status(Status(StatusCode.ERROR, str(e)))
        span.end()
        raise

    if response:
        if to_wrap.get("streaming"):
            return _accumulate_streaming_response(
                span, event_logger, llm_request_type, response
            )

        _handle_response(span, event_logger, llm_request_type, response)

        if span.is_recording():
            span.set_status(Status(StatusCode.OK))

    span.end()
    return response


@_with_tracer_wrapper
async def _awrap(
    tracer,
    event_logger,
    to_wrap,
    wrapped,
    instance,
    args,
    kwargs,
):
    """Instruments and calls every function defined in TO_WRAP."""
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) or context_api.get_value(
        SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
    ):
        return await wrapped(*args, **kwargs)

    name = to_wrap.get("span_name")
    llm_request_type = _llm_request_type_by_method(to_wrap.get("method"))
    span = tracer.start_span(
        name,
        kind=SpanKind.CLIENT,
        attributes={
            GenAIAttributes.GEN_AI_SYSTEM: "MistralAI",
            SpanAttributes.LLM_REQUEST_TYPE: llm_request_type.value,
        },
    )

    _handle_input(span, event_logger, args, kwargs, to_wrap)

    try:
        response = await wrapped(*args, **kwargs)
    except Exception as e:
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        span.record_exception(e)
        span.set_status(Status(StatusCode.ERROR, str(e)))
        span.end()
        raise

    if response:
        if to_wrap.get("streaming"):
            return _aaccumulate_streaming_response(
                span, event_logger, llm_request_type, response
            )

        _handle_response(span, event_logger, llm_request_type, response)

        if span.is_recording():
            span.set_status(Status(StatusCode.OK))

    span.end()
    return response


class MistralAiInstrumentor(BaseInstrumentor):
    """An instrumentor for Mistral AI's client library."""

    def __init__(self, exception_logger=None, use_legacy_attributes=True):
        super().__init__()
        Config.exception_logger = exception_logger
        Config.use_legacy_attributes = use_legacy_attributes

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs):
        tracer_provider = kwargs.get("tracer_provider")
        tracer = get_tracer(__name__, __version__, tracer_provider)

        event_logger = None
        if not Config.use_legacy_attributes:
            logger_provider = kwargs.get("logger_provider")
            event_logger = get_logger(
                __name__, __version__, logger_provider=logger_provider
            )

        for wrapped_method in WRAPPED_METHODS:
            wrap_method = wrapped_method.get("method")
            module_name = wrapped_method.get("module")
            # Wrap sync methods on the class
            wrap_function_wrapper(
                f"mistralai.{module_name}",
                f"{module_name.capitalize()}.{wrap_method}",
                _wrap(tracer, event_logger, wrapped_method),
            )
            # Wrap async methods on the class
            wrap_function_wrapper(
                f"mistralai.{module_name}",
                f"{module_name.capitalize()}.{wrap_method}_async",
                _awrap(tracer, event_logger, wrapped_method),
            )

    def _uninstrument(self, **kwargs):
        for wrapped_method in WRAPPED_METHODS:
            wrap_method = wrapped_method.get("method")
            module_name = wrapped_method.get("module")
            unwrap(f"mistralai.{module_name}.{module_name.capitalize()}", wrap_method)
            unwrap(f"mistralai.{module_name}.{module_name.capitalize()}", f"{wrap_method}_async")
