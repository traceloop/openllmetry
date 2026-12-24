"""OpenTelemetry Mistral AI instrumentation"""

import json
import logging
from typing import Collection, Union

from opentelemetry import context as context_api
from opentelemetry.instrumentation.mistralai._logs_compat import get_logger
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.mistralai.config import Config
from opentelemetry.instrumentation.mistralai.event_emitter import emit_event
from opentelemetry.instrumentation.mistralai.event_models import (
    ChoiceEvent,
    MessageEvent,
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
from wrapt import ObjectProxy, wrap_function_wrapper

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
                # Messages may be SDK models or plain dicts, which the client accepts too.
                if isinstance(message, dict):
                    content = message.get("content")
                    role = message.get("role")
                else:
                    content = message.content
                    role = message.role
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_PROMPT}.{index}.content",
                    _content_as_str(content),
                )
                _set_span_attribute(
                    span,
                    f"{GenAIAttributes.GEN_AI_PROMPT}.{index}.role",
                    role,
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
    _set_span_attribute(
        span, GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE, kwargs.get("temperature")
    )
    _set_span_attribute(span, GenAIAttributes.GEN_AI_REQUEST_TOP_P, kwargs.get("top_p"))
    _set_span_attribute(
        span, GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS, kwargs.get("max_tokens")
    )
    _set_span_attribute(
        span, GenAIAttributes.GEN_AI_REQUEST_SEED, kwargs.get("random_seed")
    )
    _set_span_attribute(
        span,
        GenAIAttributes.GEN_AI_REQUEST_PRESENCE_PENALTY,
        kwargs.get("presence_penalty"),
    )
    _set_span_attribute(
        span,
        GenAIAttributes.GEN_AI_REQUEST_FREQUENCY_PENALTY,
        kwargs.get("frequency_penalty"),
    )
    stop = kwargs.get("stop")
    if isinstance(stop, str):
        stop = [stop] if stop else None
    if stop:
        _set_span_attribute(
            span, GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES, tuple(stop)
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


def _tool_call_arguments_as_str(arguments):
    if arguments is None or isinstance(arguments, str):
        return arguments
    return json.dumps(arguments)


def _tool_calls_as_dicts(tool_calls):
    result = []
    for tool_call in tool_calls or []:
        function = getattr(tool_call, "function", None)
        result.append(
            {
                "id": getattr(tool_call, "id", None),
                "type": getattr(tool_call, "type", None) or "function",
                "name": getattr(function, "name", None),
                "arguments": _tool_call_arguments_as_str(
                    getattr(function, "arguments", None)
                ),
            }
        )
    return result


def _merge_delta_tool_calls(current, delta):
    # Tool calls streamed for the same index are merged, so arguments sent in
    # fragments end up as one call, as in the non-streamed response.
    if not delta:
        return current
    try:
        return _merged_tool_calls(current, delta)
    except Exception:  # telemetry must never break the caller's stream
        logger.debug("Failed to merge streamed Mistral tool calls", exc_info=True)
        return current


def _merged_tool_calls(current, delta):
    merged = list(current or [])
    for tool_call in delta:
        index = getattr(tool_call, "index", None)
        existing = next(
            (
                call
                for call in merged
                if index is not None and getattr(call, "index", None) == index
            ),
            None,
        )
        if existing is None:
            merged.append(tool_call.model_copy(deep=True))
            continue
        if tool_call.id and tool_call.id != "null":
            existing.id = tool_call.id
        if tool_call.function.name:
            existing.function.name = tool_call.function.name
        arguments = tool_call.function.arguments
        if isinstance(arguments, str) and isinstance(existing.function.arguments, str):
            existing.function.arguments += arguments
        elif arguments:
            existing.function.arguments = arguments
    return merged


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
            for tool_index, tool_call in enumerate(
                _tool_calls_as_dicts(choice.message.tool_calls)
            ):
                tool_prefix = f"{prefix}.tool_calls.{tool_index}"
                _set_span_attribute(span, f"{tool_prefix}.id", tool_call["id"])
                _set_span_attribute(span, f"{tool_prefix}.name", tool_call["name"])
                _set_span_attribute(
                    span, f"{tool_prefix}.arguments", tool_call["arguments"]
                )


@dont_throw
def _set_model_response_attributes(span, llm_request_type, response):
    if not span.is_recording():
        return

    _set_span_attribute(span, GenAIAttributes.GEN_AI_RESPONSE_ID, response.id)

    if llm_request_type == LLMRequestTypeValues.EMBEDDING:
        return

    _set_span_attribute(span, GenAIAttributes.GEN_AI_RESPONSE_MODEL, response.model)

    finish_reasons = tuple(
        choice.finish_reason for choice in response.choices if choice.finish_reason
    )
    if finish_reasons:
        _set_span_attribute(
            span, GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS, finish_reasons
        )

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
            accumulated_response.choices[idx].message.tool_calls = (
                _merge_delta_tool_calls(
                    accumulated_response.choices[idx].message.tool_calls,
                    choice.delta.tool_calls,
                )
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
            accumulated_response.choices[idx].message.tool_calls = (
                _merge_delta_tool_calls(
                    accumulated_response.choices[idx].message.tool_calls,
                    choice.delta.tool_calls,
                )
            )
            if choice.delta.role:
                accumulated_response.choices[idx].message.role = choice.delta.role

    _handle_response(span, event_logger, llm_request_type, accumulated_response)

    span.end()


class _StreamWrapper(ObjectProxy):
    """Keeps the SDK stream's context manager while iteration records the span."""

    def __init__(self, stream, generator, span):
        super().__init__(stream)
        self._self_generator = generator
        self._self_span = span

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._self_generator)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._self_generator.close()
        # Leaving the block before the stream is exhausted must still end the span.
        if self._self_span.is_recording():
            self._self_span.end()
        return self.__wrapped__.__exit__(exc_type, exc_value, traceback)


class _AsyncStreamWrapper(ObjectProxy):
    """Async counterpart of _StreamWrapper, for `async with` on the SDK stream."""

    def __init__(self, stream, generator, span):
        super().__init__(stream)
        self._self_generator = generator
        self._self_span = span

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self._self_generator.__anext__()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self._self_generator.aclose()
        if self._self_span.is_recording():
            self._self_span.end()
        return await self.__wrapped__.__aexit__(exc_type, exc_value, traceback)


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
                    tool_calls=[
                        {
                            "id": tool_call["id"],
                            "function": {
                                "name": tool_call["name"],
                                "arguments": tool_call["arguments"],
                            },
                            "type": tool_call["type"],
                        }
                        for tool_call in _tool_calls_as_dicts(
                            choice.message.tool_calls
                        )
                    ]
                    or None,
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
            return _StreamWrapper(
                response,
                _accumulate_streaming_response(
                    span, event_logger, llm_request_type, response
                ),
                span,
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
            return _AsyncStreamWrapper(
                response,
                _aaccumulate_streaming_response(
                    span, event_logger, llm_request_type, response
                ),
                span,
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
