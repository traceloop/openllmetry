"""OpenTelemetry DeepSeek instrumentation"""

import asyncio
import logging
import os
import time
import warnings
from collections.abc import Iterator
from typing import Callable, Collection, Optional, Union

from opentelemetry import context as context_api
from opentelemetry._logs import Logger, get_logger
from opentelemetry.instrumentation.deepseek.config import Config
from opentelemetry.instrumentation.deepseek.event_emitter import (
    emit_choice_events,
    emit_message_events,
    emit_streaming_response_events,
)
from opentelemetry.instrumentation.deepseek.span_utils import (
    _map_deepseek_finish_reason,
    set_input_attributes,
    set_model_input_attributes,
    set_model_response_attributes,
    set_model_streaming_response_attributes,
    set_response_attributes,
    set_streaming_response_attributes,
)
from opentelemetry.instrumentation.deepseek.streaming import (
    TracedAsyncStream,
    TracedRawResponse,
    TracedStream,
    end_span,
    is_streaming_response,
)
from opentelemetry.instrumentation.deepseek.utils import (
    dont_throw,
    error_metrics_attributes,
    model_as_dict,
    shared_metrics_attributes,
    should_emit_events,
    streaming_metrics_attributes,
)
from opentelemetry.instrumentation.deepseek.version import __version__
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY, unwrap
from opentelemetry.metrics import Counter, Histogram, Meter, get_meter
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import (
    SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY,
    Meters,
    SpanAttributes,
)
from opentelemetry.trace import Span, SpanKind, Tracer, get_tracer, use_span
from opentelemetry.trace.status import Status, StatusCode
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from wrapt import wrap_function_wrapper

from openai.types.completion_usage import CompletionUsage

logger = logging.getLogger(__name__)

_instruments = ("openai >= 1.0.0",)

_DEEPSEEK = GenAIAttributes.GenAiProviderNameValues.DEEPSEEK.value
_CHAT = GenAIAttributes.GenAiOperationNameValues.CHAT.value

WRAPPED_METHODS = [
    {
        "package": "openai.resources.chat.completions",
        "object": "Completions",
        "method": "create",
    },
]
WRAPPED_AMETHODS = [
    {
        "package": "openai.resources.chat.completions",
        "object": "AsyncCompletions",
        "method": "create",
    },
]


def _is_deepseek_client(instance) -> bool:
    """DeepSeek is accessed via the OpenAI SDK pointed at a custom base_url.

    Only instrument calls made through a client configured for the DeepSeek API,
    so this instrumentation can be safely enabled alongside the OpenAI instrumentation.
    """
    client = getattr(instance, "_client", None)
    base_url = getattr(client, "base_url", "") if client else ""
    return "deepseek" in str(base_url).lower()


def _with_chat_telemetry_wrapper(func):
    """Helper for providing tracer for wrapper functions. Includes metric collectors."""

    def _with_chat_telemetry(
        tracer,
        token_histogram,
        choice_counter,
        duration_histogram,
        event_logger,
        to_wrap,
    ):
        def wrapper(wrapped, instance, args, kwargs):
            return func(
                tracer,
                token_histogram,
                choice_counter,
                duration_histogram,
                event_logger,
                to_wrap,
                wrapped,
                instance,
                args,
                kwargs,
            )

        return wrapper

    return _with_chat_telemetry


def _create_metrics(meter: Meter):
    token_histogram = meter.create_histogram(
        name=Meters.LLM_TOKEN_USAGE,
        unit="token",
        description="Measures number of input and output tokens used",
    )

    choice_counter = meter.create_counter(
        name=Meters.LLM_GENERATION_CHOICES,
        unit="choice",
        description="Number of choices returned by chat completions call",
    )

    duration_histogram = meter.create_histogram(
        name=Meters.LLM_OPERATION_DURATION,
        unit="s",
        description="GenAI operation duration",
    )

    return token_histogram, choice_counter, duration_histogram


def _process_streaming_chunk(chunk):
    """Extract content, reasoning_content, tool_calls_delta, finish_reasons and usage from a streaming chunk."""
    # DeepSeek may send usage with the last choice, or on a final chunk without choices
    # when stream_options={"include_usage": True}.
    usage = getattr(chunk, "usage", None) or None

    if not chunk.choices:
        return None, "", [], [], usage

    content = ""
    reasoning_content = ""
    tool_calls_delta = []
    finish_reasons = []
    for choice in chunk.choices:
        delta = choice.delta
        if delta.content:
            content += delta.content
        # DeepSeek-R1 (deepseek-reasoner) streams chain-of-thought via `delta.reasoning_content`.
        delta_reasoning_content = getattr(delta, "reasoning_content", None)
        if delta_reasoning_content:
            reasoning_content += delta_reasoning_content
        if delta.tool_calls:
            tool_calls_delta.extend(delta.tool_calls)
        if choice.finish_reason:
            finish_reasons.append(choice.finish_reason)

    return content, reasoning_content, tool_calls_delta, finish_reasons, usage


def _accumulate_tool_calls(accumulated: dict, tool_calls_delta: list) -> None:
    """Merge a list of streaming tool_call delta objects into the accumulator dict.

    The accumulator maps tool call index → {id, function: {name, arguments}}.
    Arguments arrive as JSON fragments and are concatenated across chunks.
    """
    for tc in tool_calls_delta:
        idx = tc.index or 0
        tc_id = tc.id or ""
        fn = tc.function
        fn_name = (fn.name or "") if fn else ""
        fn_args = (fn.arguments or "") if fn else ""

        if idx not in accumulated:
            accumulated[idx] = {"id": tc_id, "function": {"name": fn_name, "arguments": ""}}
        else:
            if tc_id:
                accumulated[idx]["id"] = tc_id
            if fn_name:
                accumulated[idx]["function"]["name"] = fn_name
        accumulated[idx]["function"]["arguments"] += fn_args


def _handle_streaming_response(
    span: Span,
    accumulated_content: str,
    accumulated_reasoning: str,
    tool_calls: dict,
    finish_reasons: list[str],
    usage: Union[CompletionUsage, None],
    event_logger: Union[Logger, None],
) -> None:
    # finish_reasons is a list; use first entry for message-level finish_reason
    finish_reason = finish_reasons[0] if finish_reasons else None
    set_model_streaming_response_attributes(span, usage, finish_reasons)
    if should_emit_events() and event_logger:
        with use_span(span):
            emit_streaming_response_events(accumulated_content, finish_reason, event_logger, tool_calls=tool_calls)
    else:
        set_streaming_response_attributes(
            span,
            accumulated_content,
            finish_reason,
            tool_calls=tool_calls,
            accumulated_reasoning=accumulated_reasoning,
        )


@dont_throw
def _record_error_duration(duration_histogram, start_time, exception) -> None:
    """Record how long a failed call took. Guarded, as it runs while the caller's error propagates."""
    if duration_histogram and start_time is not None:
        duration_histogram.record(time.time() - start_time, attributes=error_metrics_attributes(exception))


@dont_throw
def _record_choices(choice_counter, finish_reasons, metric_attributes) -> None:
    """Count the returned choices, given the finish reason of each."""
    for finish_reason in finish_reasons:
        attributes = dict(metric_attributes)
        if finish_reason:
            attributes[SpanAttributes.GEN_AI_RESPONSE_FINISH_REASON] = _map_deepseek_finish_reason(finish_reason)
        choice_counter.add(1, attributes=attributes)


@dont_throw
def _record_response_choices(choice_counter, response, metric_attributes) -> None:
    if choice_counter:
        choices = model_as_dict(response).get("choices") or []
        _record_choices(choice_counter, [choice.get("finish_reason") for choice in choices], metric_attributes)


@dont_throw
def _record_streaming_metrics(
    usage,
    finish_reasons,
    token_histogram,
    choice_counter,
    duration_histogram,
    start_time,
    llm_model,
    response_model,
) -> None:
    """Record the metrics of a stream that was read to the end."""
    metric_attributes = streaming_metrics_attributes(response_model or llm_model)

    if duration_histogram and start_time is not None:
        duration_histogram.record(time.time() - start_time, attributes=metric_attributes)

    if choice_counter:
        _record_choices(choice_counter, finish_reasons, metric_attributes)

    if usage and token_histogram:
        for token_type, count in (("input", usage.prompt_tokens), ("output", usage.completion_tokens)):
            if count is not None:
                token_histogram.record(
                    count,
                    attributes={
                        **metric_attributes,
                        GenAIAttributes.GEN_AI_OPERATION_NAME: _CHAT,
                        GenAIAttributes.GEN_AI_REQUEST_MODEL: llm_model,
                        GenAIAttributes.GEN_AI_TOKEN_TYPE: token_type,
                    },
                )


def _create_stream_processor(
    response,
    span,
    event_logger,
    token_histogram=None,
    choice_counter=None,
    duration_histogram=None,
    start_time=None,
    llm_model=None,
):
    """Create a generator that processes a stream while collecting telemetry."""
    accumulated_content = ""
    accumulated_reasoning = ""
    accumulated_tool_calls: dict = {}
    accumulated_finish_reasons: list = []
    usage = None
    response_model = None

    try:
        for chunk in response:
            content, reasoning_content, tool_calls_delta, chunk_finish_reasons, chunk_usage = (
                _process_streaming_chunk(chunk)
            )
            if content:
                accumulated_content += content
            if reasoning_content:
                accumulated_reasoning += reasoning_content
            if tool_calls_delta:
                _accumulate_tool_calls(accumulated_tool_calls, tool_calls_delta)
            accumulated_finish_reasons.extend(chunk_finish_reasons)
            if chunk_usage:
                usage = chunk_usage
            response_model = getattr(chunk, "model", None) or response_model
            yield chunk
    except Exception as e:
        _record_error_duration(duration_histogram, start_time, e)
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        span.record_exception(e)
        span.set_status(Status(StatusCode.ERROR, str(e)))
        raise
    else:
        tool_calls = [accumulated_tool_calls[i] for i in sorted(accumulated_tool_calls)] or None
        _handle_streaming_response(
            span,
            accumulated_content,
            accumulated_reasoning,
            tool_calls,
            accumulated_finish_reasons,
            usage,
            event_logger,
        )
        _record_streaming_metrics(
            usage,
            accumulated_finish_reasons,
            token_histogram,
            choice_counter,
            duration_histogram,
            start_time,
            llm_model,
            response_model,
        )
    finally:
        end_span(span)


async def _create_async_stream_processor(
    response,
    span,
    event_logger,
    token_histogram=None,
    choice_counter=None,
    duration_histogram=None,
    start_time=None,
    llm_model=None,
):
    """Create an async generator that processes a stream while collecting telemetry."""
    accumulated_content = ""
    accumulated_reasoning = ""
    accumulated_tool_calls: dict = {}
    accumulated_finish_reasons: list = []
    usage = None
    response_model = None

    try:
        async for chunk in response:
            content, reasoning_content, tool_calls_delta, chunk_finish_reasons, chunk_usage = (
                _process_streaming_chunk(chunk)
            )
            if content:
                accumulated_content += content
            if reasoning_content:
                accumulated_reasoning += reasoning_content
            if tool_calls_delta:
                _accumulate_tool_calls(accumulated_tool_calls, tool_calls_delta)
            accumulated_finish_reasons.extend(chunk_finish_reasons)
            if chunk_usage:
                usage = chunk_usage
            response_model = getattr(chunk, "model", None) or response_model
            yield chunk
    except (Exception, asyncio.CancelledError) as e:
        _record_error_duration(duration_histogram, start_time, e)
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        span.record_exception(e)
        span.set_status(Status(StatusCode.ERROR, str(e)))
        raise
    else:
        tool_calls = [accumulated_tool_calls[i] for i in sorted(accumulated_tool_calls)] or None
        _handle_streaming_response(
            span,
            accumulated_content,
            accumulated_reasoning,
            tool_calls,
            accumulated_finish_reasons,
            usage,
            event_logger,
        )
        _record_streaming_metrics(
            usage,
            accumulated_finish_reasons,
            token_histogram,
            choice_counter,
            duration_histogram,
            start_time,
            llm_model,
            response_model,
        )
    finally:
        end_span(span)


def _materialize_one_shot_iterables(kwargs):
    """Let telemetry and the SDK both read arguments that can be read only once, such as generators.

    Not guarded: an error raised by the application's own iterator must reach the application.
    """
    for key in ("messages", "tools", "functions"):
        if isinstance(kwargs.get(key), Iterator):
            # Copied as they are read, as the SDK does, in case the iterator reuses one dict.
            kwargs[key] = [dict(item) if isinstance(item, dict) else item for item in kwargs[key]]


def _handle_input(span, kwargs, event_logger):
    set_model_input_attributes(span, kwargs)
    if should_emit_events() and event_logger:
        # Events take their trace context from the current span.
        with use_span(span):
            emit_message_events(kwargs, event_logger)
    else:
        set_input_attributes(span, kwargs)


def _handle_response(span, response, token_histogram, event_logger):
    set_model_response_attributes(span, response, token_histogram)
    if should_emit_events() and event_logger:
        with use_span(span):
            emit_choice_events(response, event_logger)
    else:
        set_response_attributes(span, response)


@_with_chat_telemetry_wrapper
def _wrap(
    tracer: Tracer,
    token_histogram: Histogram,
    choice_counter: Counter,
    duration_histogram: Histogram,
    event_logger: Union[Logger, None],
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

    if not _is_deepseek_client(instance):
        return wrapped(*args, **kwargs)

    _materialize_one_shot_iterables(kwargs)
    llm_model = kwargs.get("model", "")
    span = tracer.start_span(
        f"{_CHAT} {llm_model}",
        kind=SpanKind.CLIENT,
        attributes={
            GenAIAttributes.GEN_AI_PROVIDER_NAME: _DEEPSEEK,
            GenAIAttributes.GEN_AI_OPERATION_NAME: _CHAT,
            GenAIAttributes.GEN_AI_REQUEST_MODEL: llm_model,
        },
    )

    _handle_input(span, kwargs, event_logger)

    start_time = time.time()
    try:
        response = wrapped(*args, **kwargs)
    except BaseException as e:
        # BaseException so the span also ends on KeyboardInterrupt.
        _record_error_duration(duration_histogram, start_time, e)
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        span.record_exception(e)
        span.set_status(Status(StatusCode.ERROR, str(e)))
        span.end()
        raise

    def trace_stream(stream):
        processor = _create_stream_processor(
            stream, span, event_logger, token_histogram, choice_counter, duration_histogram, start_time, llm_model
        )
        return TracedStream(stream, span, processor)

    if is_streaming_response(response):
        try:
            return trace_stream(response)
        except Exception as ex:
            logger.warning(
                "Failed to process streaming response for deepseek span, error: %s",
                str(ex),
            )
            span.set_status(Status(StatusCode.ERROR))
            span.end()
            raise
    elif kwargs.get("stream") and hasattr(response, "parse"):
        return TracedRawResponse(response, span, trace_stream)
    elif response:
        try:
            metric_attributes = shared_metrics_attributes(response)

            if duration_histogram:
                duration = time.time() - start_time
                duration_histogram.record(
                    duration,
                    attributes=metric_attributes,
                )
            _record_response_choices(choice_counter, response, metric_attributes)

            _handle_response(span, response, token_histogram, event_logger)

        except Exception as ex:
            logger.warning(
                "Failed to set response attributes for deepseek span, error: %s",
                str(ex),
            )

    span.end()
    return response


@_with_chat_telemetry_wrapper
async def _awrap(
    tracer,
    token_histogram: Histogram,
    choice_counter: Counter,
    duration_histogram: Histogram,
    event_logger: Union[Logger, None],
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

    if not _is_deepseek_client(instance):
        return await wrapped(*args, **kwargs)

    _materialize_one_shot_iterables(kwargs)
    llm_model = kwargs.get("model", "")
    span = tracer.start_span(
        f"{_CHAT} {llm_model}",
        kind=SpanKind.CLIENT,
        attributes={
            GenAIAttributes.GEN_AI_PROVIDER_NAME: _DEEPSEEK,
            GenAIAttributes.GEN_AI_OPERATION_NAME: _CHAT,
            GenAIAttributes.GEN_AI_REQUEST_MODEL: llm_model,
        },
    )

    _handle_input(span, kwargs, event_logger)

    start_time = time.time()

    try:
        response = await wrapped(*args, **kwargs)
    except BaseException as e:
        # BaseException so the span also ends on asyncio cancellation.
        _record_error_duration(duration_histogram, start_time, e)
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        span.record_exception(e)
        span.set_status(Status(StatusCode.ERROR, str(e)))
        span.end()
        raise

    def trace_stream(stream):
        processor = _create_async_stream_processor(
            stream, span, event_logger, token_histogram, choice_counter, duration_histogram, start_time, llm_model
        )
        return TracedAsyncStream(stream, span, processor)

    if is_streaming_response(response):
        try:
            return trace_stream(response)
        except Exception as ex:
            logger.warning(
                "Failed to process streaming response for deepseek span, error: %s",
                str(ex),
            )
            span.set_status(Status(StatusCode.ERROR))
            span.end()
            raise
    elif kwargs.get("stream") and hasattr(response, "parse"):
        return TracedRawResponse(response, span, trace_stream)
    elif response:
        try:
            metric_attributes = shared_metrics_attributes(response)

            if duration_histogram:
                duration = time.time() - start_time
                duration_histogram.record(
                    duration,
                    attributes=metric_attributes,
                )
            _record_response_choices(choice_counter, response, metric_attributes)

            _handle_response(span, response, token_histogram, event_logger)

        except Exception as ex:
            logger.warning(
                "Failed to set response attributes for deepseek span, error: %s",
                str(ex),
            )

    span.end()
    return response


def is_metrics_enabled() -> bool:
    return (os.getenv("TRACELOOP_METRICS_ENABLED") or "true").lower() == "true"


class DeepSeekInstrumentor(BaseInstrumentor):
    """An instrumentor for DeepSeek's chat completions API, accessed via the OpenAI SDK."""

    def __init__(
        self,
        exception_logger=None,
        use_attributes: Optional[bool] = None,
        get_common_metrics_attributes: Callable[[], dict] = lambda: {},
        use_legacy_attributes: Optional[bool] = None,
    ):
        super().__init__()
        if use_attributes is not None and use_legacy_attributes is not None:
            raise TypeError(
                "Cannot pass both `use_attributes` and `use_legacy_attributes`; "
                "`use_legacy_attributes` is deprecated, use `use_attributes` instead."
            )
        if use_legacy_attributes is not None:
            warnings.warn(
                "`use_legacy_attributes` is deprecated and will be removed in a "
                "future release; use `use_attributes` instead. The current OTel "
                "GenAI spec emits prompts/completions as span attributes "
                "(`gen_ai.input.messages` / `gen_ai.output.messages`), which is "
                "what `use_attributes=True` (the default) does. "
                "`use_attributes=False` opts into the events path instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            use_attributes = use_legacy_attributes
        if use_attributes is None:
            use_attributes = True
        Config.exception_logger = exception_logger
        Config.get_common_metrics_attributes = get_common_metrics_attributes
        Config.use_legacy_attributes = use_attributes

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs):
        tracer_provider = kwargs.get("tracer_provider")
        tracer = get_tracer(__name__, __version__, tracer_provider)

        # meter and counters are inited here
        meter_provider = kwargs.get("meter_provider")
        meter = get_meter(__name__, __version__, meter_provider)

        if is_metrics_enabled():
            (
                token_histogram,
                choice_counter,
                duration_histogram,
            ) = _create_metrics(meter)
        else:
            (
                token_histogram,
                choice_counter,
                duration_histogram,
            ) = (None, None, None)

        event_logger = None
        if not Config.use_legacy_attributes:
            logger_provider = kwargs.get("logger_provider")
            event_logger = get_logger(__name__, __version__, logger_provider=logger_provider)

        for wrapped_method in WRAPPED_METHODS:
            wrap_package = wrapped_method.get("package")
            wrap_object = wrapped_method.get("object")
            wrap_method = wrapped_method.get("method")

            try:
                wrap_function_wrapper(
                    wrap_package,
                    f"{wrap_object}.{wrap_method}",
                    _wrap(
                        tracer,
                        token_histogram,
                        choice_counter,
                        duration_histogram,
                        event_logger,
                        wrapped_method,
                    ),
                )
            except ModuleNotFoundError:
                pass  # that's ok, we don't want to fail if some methods do not exist

        for wrapped_method in WRAPPED_AMETHODS:
            wrap_package = wrapped_method.get("package")
            wrap_object = wrapped_method.get("object")
            wrap_method = wrapped_method.get("method")
            try:
                wrap_function_wrapper(
                    wrap_package,
                    f"{wrap_object}.{wrap_method}",
                    _awrap(
                        tracer,
                        token_histogram,
                        choice_counter,
                        duration_histogram,
                        event_logger,
                        wrapped_method,
                    ),
                )
            except ModuleNotFoundError:
                pass  # that's ok, we don't want to fail if some methods do not exist

    def _uninstrument(self, **kwargs):
        for wrapped_method in WRAPPED_METHODS:
            wrap_package = wrapped_method.get("package")
            wrap_object = wrapped_method.get("object")
            unwrap(
                f"{wrap_package}.{wrap_object}",
                wrapped_method.get("method"),
            )
        for wrapped_method in WRAPPED_AMETHODS:
            wrap_package = wrapped_method.get("package")
            wrap_object = wrapped_method.get("object")
            unwrap(
                f"{wrap_package}.{wrap_object}",
                wrapped_method.get("method"),
            )
