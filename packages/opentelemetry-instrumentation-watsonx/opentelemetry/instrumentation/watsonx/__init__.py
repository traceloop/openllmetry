"""OpenTelemetry IBM Watsonx AI instrumentation"""

import logging
import os
import time
import types
import warnings
from typing import Collection, Optional, Union

from opentelemetry import context as context_api
from opentelemetry.instrumentation.watsonx._logs_compat import Logger, get_logger
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.utils import (
    _SUPPRESS_INSTRUMENTATION_KEY,
    unwrap,
)
from opentelemetry.instrumentation.watsonx.config import Config
from opentelemetry.instrumentation.watsonx.event_emitter import (
    emit_event,
)
from opentelemetry.instrumentation.watsonx.event_models import ChoiceEvent, MessageEvent
from opentelemetry.instrumentation.watsonx.utils import (
    dont_throw,
    should_emit_events,
    should_send_prompts,
)
from opentelemetry.instrumentation.watsonx.version import __version__
from opentelemetry.metrics import Counter, Histogram, get_meter
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import (
    SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY,
    LLMRequestTypeValues,
    Meters,
    SpanAttributes,
)
from opentelemetry.trace import SpanKind, get_tracer
from opentelemetry.trace.status import Status, StatusCode
from wrapt import wrap_function_wrapper

logger = logging.getLogger(__name__)

_instruments = ("ibm-watson-machine-learning >= 1.0.333",)

WRAPPED_METHODS_WATSON_ML_VERSION_1 = [
    {
        "module": "ibm_watson_machine_learning.foundation_models.inference",
        "object": "ModelInference",
        "method": "__init__",
        "span_name": "watsonx.model_init",
    },
    {
        "module": "ibm_watson_machine_learning.foundation_models.inference",
        "object": "ModelInference",
        "method": "generate",
        "span_name": "watsonx.generate",
    },
    {
        "module": "ibm_watson_machine_learning.foundation_models.inference",
        "object": "ModelInference",
        "method": "generate_text_stream",
        "span_name": "watsonx.generate_text_stream",
    },
    {
        "module": "ibm_watson_machine_learning.foundation_models.inference",
        "object": "ModelInference",
        "method": "get_details",
        "span_name": "watsonx.get_details",
    },
]

WRAPPED_METHODS_WATSON_AI_VERSION_1 = [
    {
        "module": "ibm_watsonx_ai.foundation_models",
        "object": "ModelInference",
        "method": "__init__",
        "span_name": "watsonx.model_init",
    },
    {
        "module": "ibm_watsonx_ai.foundation_models",
        "object": "ModelInference",
        "method": "generate",
        "span_name": "watsonx.generate",
    },
    {
        "module": "ibm_watsonx_ai.foundation_models",
        "object": "ModelInference",
        "method": "generate_text_stream",
        "span_name": "watsonx.generate_text_stream",
    },
    {
        "module": "ibm_watsonx_ai.foundation_models",
        "object": "ModelInference",
        "method": "get_details",
        "span_name": "watsonx.get_details",
    },
    {
        "module": "ibm_watsonx_ai.foundation_models",
        "object": "ModelInference",
        "method": "chat",
        "span_name": "watsonx.chat",
    },
]

WATSON_MODULES = [
    WRAPPED_METHODS_WATSON_ML_VERSION_1,
    WRAPPED_METHODS_WATSON_AI_VERSION_1,
]


def _set_span_attribute(span, name, value):
    if value is not None:
        if value != "":
            span.set_attribute(name, value)
    return


def _set_api_attributes(span):
    if not span.is_recording():
        return
    _set_span_attribute(
        span,
        WatsonxSpanAttributes.WATSONX_API_BASE,
        "https://us-south.ml.cloud.ibm.com",
    )
    _set_span_attribute(span, WatsonxSpanAttributes.WATSONX_API_TYPE, "watsonx.ai")
    _set_span_attribute(span, WatsonxSpanAttributes.WATSONX_API_VERSION, "1.0")


def is_metrics_enabled() -> bool:
    return (os.getenv("TRACELOOP_METRICS_ENABLED") or "true").lower() == "true"


def _set_input_attributes(span, args=None, kwargs=None):
    if not span.is_recording():
        return

    args = args or ()
    kwargs = kwargs or {}
    prompt = kwargs.get("prompt")
    if not prompt and args:
        first_arg = args[0]
        if isinstance(first_arg, (str, list)):
            prompt = first_arg

    if not prompt:
        return

    if isinstance(prompt, list):
        for index, input_text in enumerate(prompt):
            _set_span_attribute(
                span,
                f"{SpanAttributes.GEN_AI_PROMPT}.{index}.user",
                str(input_text).strip(),
            )
    else:
        _set_span_attribute(
            span,
            f"{SpanAttributes.LLM_PROMPTS}.0.user",
            str(prompt).strip(),
        )


def set_model_input_attributes(span, instance):
    if not span.is_recording():
        return

    _set_span_attribute(span, GenAIAttributes.GEN_AI_REQUEST_MODEL, instance.model_id)
    # Set other attributes
    modelParameters = instance.params
    if modelParameters is not None:
        _set_span_attribute(
            span,
            SpanAttributes.LLM_DECODING_METHOD,
            modelParameters.get("decoding_method", None),
        )
        _set_span_attribute(
            span,
            SpanAttributes.LLM_RANDOM_SEED,
            modelParameters.get("random_seed", None),
        )
        _set_span_attribute(
            span,
            SpanAttributes.LLM_MAX_NEW_TOKENS,
            modelParameters.get("max_new_tokens", None),
        )
        _set_span_attribute(
            span,
            SpanAttributes.LLM_MIN_NEW_TOKENS,
            modelParameters.get("min_new_tokens", None),
        )
        _set_span_attribute(
            span, GenAIAttributes.GEN_AI_REQUEST_TOP_K, modelParameters.get("top_k", None)
        )
        _set_span_attribute(
            span,
            SpanAttributes.LLM_REPETITION_PENALTY,
            modelParameters.get("repetition_penalty", None),
        )
        _set_span_attribute(
            span,
            GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE,
            modelParameters.get("temperature", None),
        )
        _set_span_attribute(
            span, GenAIAttributes.GEN_AI_REQUEST_TOP_P, modelParameters.get("top_p", None)
        )


def _set_stream_response_attributes(span, stream_response):
    if not span.is_recording() or not should_send_prompts():
        return
    _set_span_attribute(
        span,
        f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content",
        stream_response.get("generated_text"),
    )


def _set_model_stream_response_attributes(span, stream_response):
    if not span.is_recording():
        return
    _set_span_attribute(
        span, GenAIAttributes.GEN_AI_RESPONSE_MODEL, stream_response.get("model_id")
    )
    _set_span_attribute(
        span,
        GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS,
        stream_response.get("input_token_count"),
    )
    _set_span_attribute(
        span,
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS,
        stream_response.get("generated_token_count"),
    )
    total_token = stream_response.get("input_token_count") + stream_response.get(
        "generated_token_count"
    )
    _set_span_attribute(
        span,
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS,
        total_token,
    )


def _set_completion_content_attributes(
    span, response, index, response_counter
) -> Optional[str]:
    if not isinstance(response, dict):
        return None

    if results := response.get("results"):
        if should_send_prompts():
            _set_span_attribute(
                span,
                f"{GenAIAttributes.GEN_AI_COMPLETION}.{index}.content",
                results[0]["generated_text"],
            )
        model_id = response.get("model_id")

        if response_counter:
            attributes_with_reason = {
                GenAIAttributes.GEN_AI_RESPONSE_MODEL: model_id,
                SpanAttributes.LLM_RESPONSE_STOP_REASON: results[0]["stop_reason"],
            }
            response_counter.add(1, attributes=attributes_with_reason)

        return model_id

    return None


def _token_usage_count(responses):
    prompt_token = 0
    completion_token = 0
    if isinstance(responses, list):
        for response in responses:
            prompt_token += response["results"][0]["input_token_count"]
            completion_token += response["results"][0]["generated_token_count"]
    elif isinstance(responses, dict):
        response = responses
        prompt_token = response["results"][0]["input_token_count"]
        completion_token = response["results"][0]["generated_token_count"]

    return prompt_token, completion_token


@dont_throw
def _set_response_attributes(
    span, responses, token_histogram, response_counter, duration_histogram, duration
):
    if not isinstance(responses, (list, dict)) or not span.is_recording():
        return

    if isinstance(responses, list):
        if len(responses) == 0:
            return
        for index, response in enumerate(responses):
            model_id = _set_completion_content_attributes(
                span, response, index, response_counter
            )
    elif isinstance(responses, dict):
        response = responses
        model_id = _set_completion_content_attributes(
            span, response, 0, response_counter
        )

    if model_id is None:
        return
    _set_span_attribute(span, GenAIAttributes.GEN_AI_RESPONSE_MODEL, model_id)

    shared_attributes = _metric_shared_attributes(response_model=model_id)

    prompt_token, completion_token = _token_usage_count(responses)

    if token_histogram:
        attributes_with_token_type = {
            **shared_attributes,
            GenAIAttributes.GEN_AI_TOKEN_TYPE: "output",
        }
        token_histogram.record(completion_token, attributes=attributes_with_token_type)
        attributes_with_token_type = {
            **shared_attributes,
            GenAIAttributes.GEN_AI_TOKEN_TYPE: "input",
        }
        token_histogram.record(prompt_token, attributes=attributes_with_token_type)

    if duration and isinstance(duration, (float, int)) and duration_histogram:
        duration_histogram.record(duration, attributes=shared_attributes)


def set_model_response_attributes(
    span, responses, token_histogram, duration_histogram, duration
):
    if not span.is_recording():
        return

    prompt_token, completion_token = _token_usage_count(responses)
    if (prompt_token + completion_token) != 0:
        _set_span_attribute(
            span,
            GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS,
            completion_token,
        )
        _set_span_attribute(
            span,
            GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS,
            prompt_token,
        )
        _set_span_attribute(
            span,
            SpanAttributes.LLM_USAGE_TOTAL_TOKENS,
            prompt_token + completion_token,
        )


def _emit_input_events(args, kwargs, event_logger):
    prompt = kwargs.get("prompt") or args[0]

    if isinstance(prompt, list):
        for message in prompt:
            emit_event(MessageEvent(content=message, role="user"), event_logger)

    elif isinstance(prompt, str):
        emit_event(MessageEvent(content=prompt, role="user"), event_logger)


def _emit_response_events(response: dict):
    for i, message in enumerate(response.get("results", [])):
        emit_event(
            ChoiceEvent(
                index=i,
                message={"content": message.get("generated_text"), "role": "assistant"},
                finish_reason=message.get("stop_reason", "unknown"),
            )
        )


def _build_and_set_stream_response(
    span,
    event_logger,
    response,
    raw_flag,
    token_histogram,
    response_counter,
    duration_histogram,
    start_time,
):
    stream_generated_text = ""
    stream_model_id = ""
    stream_stop_reason = ""
    stream_generated_token_count = 0
    stream_input_token_count = 0
    for item in response:
        stream_model_id = item["model_id"]
        stream_generated_text += item["results"][0]["generated_text"]
        stream_input_token_count += item["results"][0]["input_token_count"]
        stream_generated_token_count = item["results"][0]["generated_token_count"]
        stream_stop_reason = item["results"][0]["stop_reason"]

        if raw_flag:
            yield item
        else:
            yield item["results"][0]["generated_text"]

    shared_attributes = _metric_shared_attributes(
        response_model=stream_model_id, is_streaming=True
    )
    stream_response = {
        "model_id": stream_model_id,
        "generated_text": stream_generated_text,
        "generated_token_count": stream_generated_token_count,
        "input_token_count": stream_input_token_count,
    }
    _handle_stream_response(
        span, event_logger, stream_response, stream_generated_text, stream_stop_reason
    )
    # response counter
    if response_counter:
        attributes_with_reason = {
            **shared_attributes,
            SpanAttributes.LLM_RESPONSE_STOP_REASON: stream_stop_reason,
        }
        response_counter.add(1, attributes=attributes_with_reason)

    # token histogram
    if token_histogram:
        attributes_with_token_type = {
            **shared_attributes,
            GenAIAttributes.GEN_AI_TOKEN_TYPE: "output",
        }
        token_histogram.record(
            stream_generated_token_count, attributes=attributes_with_token_type
        )
        attributes_with_token_type = {
            **shared_attributes,
            GenAIAttributes.GEN_AI_TOKEN_TYPE: "input",
        }
        token_histogram.record(
            stream_input_token_count, attributes=attributes_with_token_type
        )

    # duration histogram
    if start_time and isinstance(start_time, (float, int)):
        duration = time.time() - start_time
    else:
        duration = None
    if duration and isinstance(duration, (float, int)) and duration_histogram:
        duration_histogram.record(duration, attributes=shared_attributes)

    span.set_status(Status(StatusCode.OK))
    span.end()


def _metric_shared_attributes(response_model: str, is_streaming: bool = False):
    return {
        GenAIAttributes.GEN_AI_RESPONSE_MODEL: response_model,
        GenAIAttributes.GEN_AI_SYSTEM: "watsonx",
        "stream": is_streaming,
    }


def _with_tracer_wrapper(func):
    """Helper for providing tracer for wrapper functions."""

    def _with_tracer(
        tracer,
        to_wrap,
        token_histogram,
        response_counter,
        duration_histogram,
        exception_counter,
        event_logger,
    ):
        def wrapper(wrapped, instance, args, kwargs):
            return func(
                tracer,
                to_wrap,
                token_histogram,
                response_counter,
                duration_histogram,
                exception_counter,
                event_logger,
                wrapped,
                instance,
                args,
                kwargs,
            )

        return wrapper

    return _with_tracer


@dont_throw
def _handle_input(span, event_logger, name, instance, args, kwargs):
    messages = None
    _set_api_attributes(span)
    if "generate" in name:
        set_model_input_attributes(span, instance)
        if should_send_prompts():
            _set_input_attributes(span, args=args, kwargs=kwargs)

    if "chat" in name:
        messages = kwargs.get("messages")
        if messages is None and args and isinstance(args[0], list):
            messages = args[0]
        if messages and span.is_recording():
            for index, msg in enumerate(messages):
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role")
                content = msg.get("content")
                if role and isinstance(content, str):
                    _set_span_attribute(
                        span,
                        f"{GenAIAttributes.GEN_AI_PROMPT}.{index}.{role}",
                        content.strip(),
                    )

    if should_emit_events() and event_logger:
        if "chat" in name and isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                emit_event(
                    MessageEvent(
                        content=msg.get("content"),
                        role=msg.get("role", "user"),
                    ),
                    event_logger,
                )
        else:
            _emit_input_events(args, kwargs, event_logger)


@dont_throw
def _handle_response(
    span,
    event_logger,
    responses,
    response_counter,
    token_histogram,
    duration_histogram,
    duration,
):
    set_model_response_attributes(
        span, responses, token_histogram, duration_histogram, duration
    )

    if should_emit_events() and event_logger:
        _emit_response_events(responses, event_logger)
    else:
        _set_response_attributes(
            span,
            responses,
            token_histogram,
            response_counter,
            duration_histogram,
            duration,
        )


@dont_throw
def _handle_stream_response(
    span, event_logger, stream_response, stream_generated_text, stream_stop_reason
):
    _set_model_stream_response_attributes(span, stream_response)

    if should_emit_events() and event_logger:
        _emit_response_events(
            {
                "results": [
                    {
                        "stop_reason": stream_stop_reason,
                        "generated_text": stream_generated_text,
                    }
                ]
            },
        )
    else:
        _set_stream_response_attributes(span, stream_response)


@dont_throw
def _handle_chat_response(
    span,
    event_logger,
    response,
    token_histogram,
    response_counter,
    duration_histogram,
    duration,
):
    if not span.is_recording() or not isinstance(response, dict):
        return

    model_id = response.get("model_id") or response.get("model") or "unknown"

    _set_span_attribute(span, GenAIAttributes.GEN_AI_RESPONSE_MODEL, model_id)

    # Content
    choices = response.get("choices") or []
    for index, choice in enumerate(choices):
        message = choice.get("message", {})
        content = message.get("content")
        finish_reason = choice.get("finish_reason") or "unknown"

        if should_emit_events() and event_logger:
            emit_event(
                ChoiceEvent(
                    index=index,
                    message=message,
                    finish_reason=finish_reason or "unknown",
                ),
                event_logger,
            )
        elif content and should_send_prompts():
            _set_span_attribute(
                span,
                f"{GenAIAttributes.GEN_AI_COMPLETION}.{index}.content",
                content,
            )

        if response_counter:
            attributes = {
                GenAIAttributes.GEN_AI_RESPONSE_MODEL: model_id,
                SpanAttributes.LLM_RESPONSE_STOP_REASON: finish_reason,
            }
            response_counter.add(1, attributes=attributes)

    # Usage
    usage = response.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)

    _set_span_attribute(span, GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, prompt_tokens)
    _set_span_attribute(span, GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, completion_tokens)
    _set_span_attribute(span, SpanAttributes.LLM_USAGE_TOTAL_TOKENS, total_tokens)

    shared_attributes = _metric_shared_attributes(response_model=model_id)

    if token_histogram:
        token_histogram.record(
            completion_tokens,
            attributes={**shared_attributes, GenAIAttributes.GEN_AI_TOKEN_TYPE: "output"},
        )
        token_histogram.record(
            prompt_tokens,
            attributes={**shared_attributes, GenAIAttributes.GEN_AI_TOKEN_TYPE: "input"},
        )

    if duration and duration_histogram:
        duration_histogram.record(duration, attributes=shared_attributes)


@_with_tracer_wrapper
def _wrap(
    tracer,
    to_wrap,
    token_histogram: Histogram,
    response_counter: Counter,
    duration_histogram: Histogram,
    exception_counter: Counter,
    event_logger: Union[Logger, None],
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

    span = tracer.start_span(
        name,
        kind=SpanKind.CLIENT,
        attributes={
            GenAIAttributes.GEN_AI_SYSTEM: "Watsonx",
            SpanAttributes.LLM_REQUEST_TYPE: LLMRequestTypeValues.COMPLETION.value,
        },
    )


    if "generate" in name or "chat" in name:
        if to_wrap.get("method") == "generate_text_stream":
            if (raw_flag := kwargs.get("raw_response", None)) is None:
                kwargs = {**kwargs, "raw_response": True}
            elif raw_flag is False:
                kwargs["raw_response"] = True

        if to_wrap.get("method") == "chat":
            if "prompt" in kwargs and "messages" not in kwargs:
                prompt = kwargs.pop("prompt")
                kwargs["messages"] = [
                    {"role": "user", "content": prompt}
                ]
    _handle_input(span, event_logger, name, instance, args, kwargs)

    try:
        start_time = time.time()
        response = wrapped(*args, **kwargs)
        end_time = time.time()
    except Exception as e:
        end_time = time.time()
        duration = end_time - start_time if "start_time" in locals() else 0

        attributes = {
            "error.type": e.__class__.__name__,
        }

        if duration > 0 and duration_histogram:
            duration_histogram.record(duration, attributes=attributes)
        if exception_counter:
            exception_counter.add(1, attributes=attributes)

        raise e

    if "generate" in name:
        if isinstance(response, types.GeneratorType):
            return _build_and_set_stream_response(
                span,
                event_logger,
                response,
                raw_flag,
                token_histogram,
                response_counter,
                duration_histogram,
                start_time,
            )
        else:
            duration = end_time - start_time
            _handle_response(
                span,
                event_logger,
                response,
                response_counter,
                token_histogram,
                duration_histogram,
                duration,
            )

    if "chat" in name:
        duration = end_time - start_time
        _handle_chat_response(
            span,
            event_logger,
            response,
            token_histogram,
            response_counter,
            duration_histogram,
            duration,
        )
    span.end()
    return response


class WatsonxSpanAttributes:
    WATSONX_API_VERSION = "watsonx.api_version"
    WATSONX_API_BASE = "watsonx.api_base"
    WATSONX_API_TYPE = "watsonx.api_type"


class WatsonxInstrumentor(BaseInstrumentor):
    """An instrumentor for Watsonx's client library."""

    def __init__(
        self,
        exception_logger=None,
        use_attributes: Optional[bool] = None,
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
        Config.use_legacy_attributes = use_attributes

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs):
        tracer_provider = kwargs.get("tracer_provider")
        tracer = get_tracer(__name__, __version__, tracer_provider)

        meter_provider = kwargs.get("meter_provider")
        meter = get_meter(__name__, __version__, meter_provider)

        if is_metrics_enabled():
            token_histogram = meter.create_histogram(
                name=Meters.LLM_TOKEN_USAGE,
                unit="token",
                description="Measures number of input and output tokens used",
            )

            response_counter = meter.create_counter(
                name=Meters.LLM_WATSONX_COMPLETIONS_RESPONSES,
                unit="response",
                description="Number of response returned by completions call",
            )

            duration_histogram = meter.create_histogram(
                name=Meters.LLM_OPERATION_DURATION,
                unit="s",
                description="GenAI operation duration",
            )

            exception_counter = meter.create_counter(
                name=Meters.LLM_WATSONX_COMPLETIONS_EXCEPTIONS,
                unit="time",
                description="Number of exceptions occurred during completions",
            )
        else:
            (
                token_histogram,
                response_counter,
                duration_histogram,
                exception_counter,
            ) = (
                None,
                None,
                None,
                None,
            )

        event_logger = None

        if not Config.use_legacy_attributes:
            logger_provider = kwargs.get("logger_provider")
            event_logger = get_logger(
                __name__, __version__, logger_provider=logger_provider
            )

        for wrapped_methods in WATSON_MODULES:
            for wrapped_method in wrapped_methods:
                wrap_module = wrapped_method.get("module")
                wrap_object = wrapped_method.get("object")
                wrap_method = wrapped_method.get("method")
                wrap_function_wrapper(
                    wrap_module,
                    f"{wrap_object}.{wrap_method}",
                    _wrap(
                        tracer,
                        wrapped_method,
                        token_histogram,
                        response_counter,
                        duration_histogram,
                        exception_counter,
                        event_logger,
                    ),
                )

    def _uninstrument(self, **kwargs):
        for wrapped_methods in WATSON_MODULES:
            for wrapped_method in wrapped_methods:
                wrap_module = wrapped_method.get("module")
                wrap_object = wrapped_method.get("object")
                unwrap(f"{wrap_module}.{wrap_object}", wrapped_method.get("method"))
