"""OpenTelemetry Groq instrumentation"""

import logging
import os
import time
import warnings
from typing import Callable, Collection, Optional, Union

from opentelemetry import context as context_api
from opentelemetry._logs import Logger, get_logger
from opentelemetry.instrumentation.groq.config import Config
from opentelemetry.instrumentation.groq.event_emitter import (
    emit_choice_events,
    emit_message_events,
    emit_streaming_response_events,
)
from opentelemetry.instrumentation.groq.span_utils import (
    set_input_attributes,
    set_model_input_attributes,
    set_model_response_attributes,
    set_model_streaming_response_attributes,
    set_response_attributes,
    set_streaming_response_attributes,
)
from opentelemetry.instrumentation.groq.utils import (
    dont_throw,
    error_metrics_attributes,
    shared_metrics_attributes,
    should_emit_events,
    streaming_metrics_attributes,
)
from opentelemetry.instrumentation.groq.version import __version__
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY, unwrap
from opentelemetry.metrics import Counter, Histogram, Meter, get_meter
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import (
    SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY,
    Meters,
)
from opentelemetry.trace import Span, SpanKind, Tracer, get_tracer
from opentelemetry.trace.status import Status, StatusCode
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from wrapt import ObjectProxy, wrap_function_wrapper

from groq._streaming import AsyncStream, Stream
from groq.types.completion_usage import CompletionUsage

logger = logging.getLogger(__name__)

_instruments = ("groq >= 0.9.0",)

_GROQ = GenAIAttributes.GenAiProviderNameValues.GROQ.value
_CHAT = GenAIAttributes.GenAiOperationNameValues.CHAT.value

WRAPPED_METHODS = [
    {
        "package": "groq.resources.chat.completions",
        "object": "Completions",
        "method": "create",
    },
]
WRAPPED_AMETHODS = [
    {
        "package": "groq.resources.chat.completions",
        "object": "AsyncCompletions",
        "method": "create",
    },
]


def is_streaming_response(response):
    return isinstance(response, Stream) or isinstance(response, AsyncStream)


class _GroqStream(ObjectProxy):
    """Wraps a groq ``Stream`` so it keeps its own interface (``with``, ``close()``,
    ``response``) while iteration goes through the telemetry processor."""

    def __init__(self, stream, processor, span):
        super().__init__(stream)
        self._self_processor = processor
        self._self_span = span

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._self_processor)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        # Closing the processor ends the span if iteration started; otherwise end it here.
        try:
            self._self_processor.close()
        except Exception as e:
            # e.g. another thread is mid-read; the response must still be closed.
            logger.debug("Failed to close the groq stream processor: %s", e)
        if self._self_span.is_recording():
            self._self_span.end()
        self.__wrapped__.close()


class _GroqAsyncStream(ObjectProxy):
    """Async counterpart of ``_GroqStream`` for groq ``AsyncStream``."""

    def __init__(self, stream, processor, span):
        super().__init__(stream)
        self._self_processor = processor
        self._self_span = span

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self._self_processor.__anext__()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self):
        try:
            await self._self_processor.aclose()
        except Exception as e:
            # e.g. another task is mid-read; the response must still be closed.
            logger.debug("Failed to close the groq stream processor: %s", e)
        if self._self_span.is_recording():
            self._self_span.end()
        await self.__wrapped__.close()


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
    """Extract content, tool_calls_delta, finish_reasons and usage from a streaming chunk."""
    if not chunk.choices:
        return None, [], [], None

    content = ""
    tool_calls_delta = []
    finish_reasons = []
    for choice in chunk.choices:
        delta = choice.delta
        if delta.content:
            content += delta.content
        if delta.tool_calls:
            tool_calls_delta.extend(delta.tool_calls)
        if choice.finish_reason:
            finish_reasons.append(choice.finish_reason)

    # Extract usage from x_groq if present in the final chunk
    usage = None
    if hasattr(chunk, "x_groq") and chunk.x_groq and chunk.x_groq.usage:
        usage = chunk.x_groq.usage

    return content, tool_calls_delta, finish_reasons, usage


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
    tool_calls: dict,
    finish_reasons: list[str],
    usage: Union[CompletionUsage, None],
    event_logger: Union[Logger, None],
) -> None:
    # finish_reasons is a list; use first entry for message-level finish_reason
    finish_reason = finish_reasons[0] if finish_reasons else None
    set_model_streaming_response_attributes(span, usage, finish_reasons)
    if should_emit_events() and event_logger:
        emit_streaming_response_events(accumulated_content, finish_reason, event_logger, tool_calls=tool_calls)
    else:
        set_streaming_response_attributes(span, accumulated_content, finish_reason, tool_calls=tool_calls)


@dont_throw
def _record_error_duration(
    duration_histogram: Optional[Histogram],
    start_time: Optional[float],
    exception: Exception,
) -> None:
    """Record how long a failed call took on the duration histogram.

    Shared by the stream processors and ``_wrap``/``_awrap`` so the four copies
    of this block can't drift apart.

    Guarded because it runs inside an ``except`` block: if ``record()`` raised,
    that new exception would replace the one the caller actually hit and they
    would see a telemetry failure instead of their own error.
    """
    if not duration_histogram or start_time is None:
        return
    duration_histogram.record(
        time.time() - start_time,
        attributes=error_metrics_attributes(exception),
    )


@dont_throw
def _record_streaming_metrics(
    usage,
    token_histogram,
    duration_histogram,
    start_time,
    llm_model,
    response_model=None,
) -> None:
    """Record token usage and duration metrics for a consumed streaming response.

    Called once the stream is fully drained; the final chunk carries usage data.

    Runs in the generator's ``else:`` block, so an exception here would surface
    in the caller's ``for`` loop *after* they consumed the whole stream - hence
    the guard, like every other telemetry helper in this package.
    """
    metric_attributes = streaming_metrics_attributes(response_model or llm_model)

    if duration_histogram and start_time is not None:
        duration_histogram.record(
            time.time() - start_time,
            attributes=metric_attributes,
        )

    if usage and token_histogram:
        # Token points carry the same attribute set as the non-streaming path so
        # dashboards grouping by operation/request model don't drop streaming calls.
        token_attributes = {
            **metric_attributes,
            GenAIAttributes.GEN_AI_OPERATION_NAME: GenAIAttributes.GenAiOperationNameValues.CHAT.value,
            GenAIAttributes.GEN_AI_REQUEST_MODEL: llm_model,
        }
        if usage.prompt_tokens is not None:
            token_histogram.record(
                usage.prompt_tokens,
                attributes={
                    **token_attributes,
                    GenAIAttributes.GEN_AI_TOKEN_TYPE: "input",
                },
            )
        if usage.completion_tokens is not None:
            token_histogram.record(
                usage.completion_tokens,
                attributes={
                    **token_attributes,
                    GenAIAttributes.GEN_AI_TOKEN_TYPE: "output",
                },
            )


def _create_stream_processor(
    response,
    span,
    event_logger,
    token_histogram=None,
    duration_histogram=None,
    start_time=None,
    llm_model=None,
):
    """Create a generator that processes a stream while collecting telemetry."""
    accumulated_content = ""
    accumulated_tool_calls: dict = {}
    accumulated_finish_reasons: list = []
    usage = None
    # Last model reported by the server; falls back to the requested model.
    response_model = llm_model

    try:
        for chunk in response:
            content, tool_calls_delta, chunk_finish_reasons, chunk_usage = _process_streaming_chunk(chunk)
            if content:
                accumulated_content += content
            if tool_calls_delta:
                _accumulate_tool_calls(accumulated_tool_calls, tool_calls_delta)
            accumulated_finish_reasons.extend(chunk_finish_reasons)
            if chunk_usage:
                usage = chunk_usage
            if getattr(chunk, "model", None):
                response_model = chunk.model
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
            span, accumulated_content, tool_calls, accumulated_finish_reasons, usage, event_logger
        )
        _record_streaming_metrics(
            usage, token_histogram, duration_histogram, start_time, llm_model, response_model
        )
        if span.is_recording():
            span.set_status(Status(StatusCode.OK))
    finally:
        span.end()


async def _create_async_stream_processor(
    response,
    span,
    event_logger,
    token_histogram=None,
    duration_histogram=None,
    start_time=None,
    llm_model=None,
):
    """Create an async generator that processes a stream while collecting telemetry."""
    accumulated_content = ""
    accumulated_tool_calls: dict = {}
    accumulated_finish_reasons: list = []
    usage = None
    # Last model reported by the server; falls back to the requested model.
    response_model = llm_model

    try:
        async for chunk in response:
            content, tool_calls_delta, chunk_finish_reasons, chunk_usage = _process_streaming_chunk(chunk)
            if content:
                accumulated_content += content
            if tool_calls_delta:
                _accumulate_tool_calls(accumulated_tool_calls, tool_calls_delta)
            accumulated_finish_reasons.extend(chunk_finish_reasons)
            if chunk_usage:
                usage = chunk_usage
            if getattr(chunk, "model", None):
                response_model = chunk.model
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
            span, accumulated_content, tool_calls, accumulated_finish_reasons, usage, event_logger
        )
        _record_streaming_metrics(
            usage, token_histogram, duration_histogram, start_time, llm_model, response_model
        )
        if span.is_recording():
            span.set_status(Status(StatusCode.OK))
    finally:
        span.end()


def _handle_input(span, kwargs, event_logger):
    set_model_input_attributes(span, kwargs)
    if should_emit_events() and event_logger:
        emit_message_events(kwargs, event_logger)
    else:
        set_input_attributes(span, kwargs)


def _handle_response(span, response, token_histogram, event_logger):
    set_model_response_attributes(span, response, token_histogram)
    if should_emit_events() and event_logger:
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

    llm_model = kwargs.get("model", "")
    span = tracer.start_span(
        f"{_CHAT} {llm_model}",
        kind=SpanKind.CLIENT,
        attributes={
            GenAIAttributes.GEN_AI_PROVIDER_NAME: _GROQ,
            GenAIAttributes.GEN_AI_OPERATION_NAME: _CHAT,
            GenAIAttributes.GEN_AI_REQUEST_MODEL: llm_model,
        },
    )

    _handle_input(span, kwargs, event_logger)

    start_time = time.time()
    try:
        response = wrapped(*args, **kwargs)
    except Exception as e:
        _record_error_duration(duration_histogram, start_time, e)
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        span.record_exception(e)
        span.set_status(Status(StatusCode.ERROR, str(e)))
        span.end()
        raise

    if is_streaming_response(response):
        try:
            return _GroqStream(
                response,
                _create_stream_processor(
                    response,
                    span,
                    event_logger,
                    token_histogram,
                    duration_histogram,
                    start_time,
                    llm_model,
                ),
                span,
            )
        except Exception as ex:
            logger.warning(
                "Failed to process streaming response for groq span, error: %s",
                str(ex),
            )
            span.set_status(Status(StatusCode.ERROR))
            span.end()
            raise
    elif response:
        try:
            metric_attributes = shared_metrics_attributes(response)

            if duration_histogram:
                duration = time.time() - start_time
                duration_histogram.record(
                    duration,
                    attributes=metric_attributes,
                )

            _handle_response(span, response, token_histogram, event_logger)

        except Exception as ex:
            logger.warning(
                "Failed to set response attributes for groq span, error: %s",
                str(ex),
            )

        if span.is_recording():
            span.set_status(Status(StatusCode.OK))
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

    llm_model = kwargs.get("model", "")
    span = tracer.start_span(
        f"{_CHAT} {llm_model}",
        kind=SpanKind.CLIENT,
        attributes={
            GenAIAttributes.GEN_AI_PROVIDER_NAME: _GROQ,
            GenAIAttributes.GEN_AI_OPERATION_NAME: _CHAT,
            GenAIAttributes.GEN_AI_REQUEST_MODEL: llm_model,
        },
    )

    _handle_input(span, kwargs, event_logger)

    start_time = time.time()

    try:
        response = await wrapped(*args, **kwargs)
    except Exception as e:
        _record_error_duration(duration_histogram, start_time, e)
        span.set_attribute(ERROR_TYPE, e.__class__.__name__)
        span.record_exception(e)
        span.set_status(Status(StatusCode.ERROR, str(e)))
        span.end()
        raise

    if is_streaming_response(response):
        try:
            return _GroqAsyncStream(
                response,
                _create_async_stream_processor(
                    response,
                    span,
                    event_logger,
                    token_histogram,
                    duration_histogram,
                    start_time,
                    llm_model,
                ),
                span,
            )
        except Exception as ex:
            logger.warning(
                "Failed to process streaming response for groq span, error: %s",
                str(ex),
            )
            span.set_status(Status(StatusCode.ERROR))
            span.end()
            raise
    elif response:
        try:
            metric_attributes = shared_metrics_attributes(response)

            if duration_histogram:
                duration = time.time() - start_time
                duration_histogram.record(
                    duration,
                    attributes=metric_attributes,
                )

            _handle_response(span, response, token_histogram, event_logger)

        except Exception as ex:
            logger.warning(
                "Failed to set response attributes for groq span, error: %s",
                str(ex),
            )

        if span.is_recording():
            span.set_status(Status(StatusCode.OK))
    span.end()
    return response


def is_metrics_enabled() -> bool:
    return (os.getenv("TRACELOOP_METRICS_ENABLED") or "true").lower() == "true"


class GroqInstrumentor(BaseInstrumentor):
    """An instrumentor for Groq's client library."""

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
