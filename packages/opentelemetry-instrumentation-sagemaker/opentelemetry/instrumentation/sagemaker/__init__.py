"""OpenTelemetry SageMaker instrumentation"""

import warnings
from functools import wraps
from typing import Collection, Optional

from opentelemetry import context as context_api
from opentelemetry.instrumentation.sagemaker._logs_compat import get_logger
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.sagemaker.config import Config
from opentelemetry.instrumentation.sagemaker.event_emitter import (
    emit_choice_events,
    emit_message_event,
)
from opentelemetry.instrumentation.sagemaker.reusable_streaming_body import (
    ReusableStreamingBody,
)
from opentelemetry.instrumentation.sagemaker.span_utils import (
    set_call_request_attributes,
    set_call_response_attributes,
    set_call_span_attributes,
    set_stream_response_attributes,
)
from opentelemetry.instrumentation.sagemaker.streaming_wrapper import StreamingWrapper
from opentelemetry.instrumentation.sagemaker.utils import dont_throw, should_emit_events
from opentelemetry.instrumentation.sagemaker.version import __version__
from opentelemetry.instrumentation.utils import (
    _SUPPRESS_INSTRUMENTATION_KEY,
    unwrap,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import (
    SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY,
)
from opentelemetry.trace import SpanKind, get_tracer
from opentelemetry.trace.status import Status, StatusCode
from wrapt import wrap_function_wrapper

_instruments = ("boto3 >= 1.28.57",)

WRAPPED_METHODS = [
    {
        "package": "botocore.client",
        "object": "ClientCreator",
        "method": "create_client",
    },
    {"package": "botocore.session", "object": "Session", "method": "create_client"},
]

SPAN_ATTRIBUTES = {GenAIAttributes.GEN_AI_PROVIDER_NAME: "sagemaker"}


def _with_tracer_wrapper(func):
    """Helper for providing tracer for wrapper functions."""

    def _with_tracer(tracer, event_logger, to_wrap):
        def wrapper(wrapped, instance, args, kwargs):
            return func(tracer, event_logger, to_wrap, wrapped, instance, args, kwargs)

        return wrapper

    return _with_tracer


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
    if kwargs.get("service_name") == "sagemaker-runtime":
        client = wrapped(*args, **kwargs)
        client.invoke_endpoint = _instrumented_endpoint_invoke(
            client.invoke_endpoint, tracer, event_logger
        )
        client.invoke_endpoint_with_response_stream = (
            _instrumented_endpoint_invoke_with_response_stream(
                client.invoke_endpoint_with_response_stream, tracer, event_logger
            )
        )

        return client

    return wrapped(*args, **kwargs)


def _is_suppressed():
    # Checked per call, not when the client is created: a client built under
    # suppression must still be traced later, and a call made under suppression
    # must not be.
    return context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) or context_api.get_value(
        SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
    )


def _instrumented_endpoint_invoke(fn, tracer, event_logger):
    @wraps(fn)
    def with_instrumentation(*args, **kwargs):
        if _is_suppressed():
            return fn(*args, **kwargs)

        with tracer.start_as_current_span(
            "sagemaker.completion", kind=SpanKind.CLIENT, attributes=SPAN_ATTRIBUTES,
            record_exception=False, set_status_on_exception=False,
        ) as span:
            try:
                response = fn(*args, **kwargs)
            except Exception as e:
                span.set_attribute(ERROR_TYPE, e.__class__.__name__)
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                raise
            _handle_call(span, event_logger, kwargs, response)

            return response

    return with_instrumentation


def _instrumented_endpoint_invoke_with_response_stream(fn, tracer, event_logger):
    @wraps(fn)
    def with_instrumentation(*args, **kwargs):
        if _is_suppressed():
            return fn(*args, **kwargs)

        span = tracer.start_span(
            "sagemaker.completion", kind=SpanKind.CLIENT, attributes=SPAN_ATTRIBUTES
        )

        try:
            response = fn(*args, **kwargs)
        except Exception as e:
            span.set_attribute(ERROR_TYPE, e.__class__.__name__)
            span.record_exception(e)
            span.set_status(Status(StatusCode.ERROR, str(e)))
            span.end()
            raise

        if span.is_recording():
            _handle_stream_call(span, event_logger, kwargs, response)

        return response

    return with_instrumentation


def _handle_stream_call(span, event_logger, kwargs, response):
    @dont_throw
    def set_stream_attributes(response_body):
        # Handle Request
        if should_emit_events() and event_logger is not None:
            emit_message_event(kwargs, event_logger)
        else:
            set_call_request_attributes(span, kwargs)

        set_call_span_attributes(span, kwargs, response)

        # Handle Response
        if should_emit_events() and event_logger is not None:
            emit_choice_events(response, event_logger)
        else:
            set_stream_response_attributes(span, response_body)

    def stream_done(response_body, error=None):
        try:
            set_stream_attributes(response_body)
            if error is not None:
                span.set_attribute(ERROR_TYPE, error.__class__.__name__)
                span.record_exception(error)
                span.set_status(Status(StatusCode.ERROR, str(error)))
        finally:
            span.end()

    response["Body"] = StreamingWrapper(response["Body"], stream_done)


@dont_throw
def _handle_call(span, event_logger, kwargs, response):
    # Handle Request
    if should_emit_events() and event_logger is not None:
        emit_message_event(kwargs, event_logger)
    else:
        set_call_request_attributes(span, kwargs)

    response["Body"] = ReusableStreamingBody(
        response["Body"]._raw_stream, response["Body"]._content_length
    )

    set_call_span_attributes(span, kwargs, response)

    # Handle Response
    if should_emit_events() and event_logger is not None:
        emit_choice_events(response, event_logger)
    else:
        raw_response = response["Body"].read()
        set_call_response_attributes(span, raw_response)


class SageMakerInstrumentor(BaseInstrumentor):
    """An instrumentor for Bedrock's client library."""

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

        event_logger = None

        if not Config.use_legacy_attributes:
            logger_provider = kwargs.get("logger_provider")
            event_logger = get_logger(
                __name__, __version__, logger_provider=logger_provider
            )

        for wrapped_method in WRAPPED_METHODS:
            wrap_package = wrapped_method.get("package")
            wrap_object = wrapped_method.get("object")
            wrap_method = wrapped_method.get("method")
            wrap_function_wrapper(
                wrap_package,
                f"{wrap_object}.{wrap_method}",
                _wrap(tracer, event_logger, wrapped_method),
            )

    def _uninstrument(self, **kwargs):
        for wrapped_method in WRAPPED_METHODS:
            wrap_package = wrapped_method.get("package")
            wrap_object = wrapped_method.get("object")
            unwrap(
                f"{wrap_package}.{wrap_object}",
                wrapped_method.get("method"),
            )
