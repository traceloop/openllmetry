"""OpenTelemetry RunPod instrumentation"""

import logging
from typing import Collection

from opentelemetry import context as context_api
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.runpod.config import Config
from opentelemetry.instrumentation.runpod.span_utils import (
    set_input_attributes,
    set_model_input_attributes,
    set_response_attributes,
)
from opentelemetry.instrumentation.runpod.utils import dont_throw
from opentelemetry.instrumentation.runpod.version import __version__
from opentelemetry.instrumentation.utils import (
    _SUPPRESS_INSTRUMENTATION_KEY,
    unwrap,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import LLMRequestTypeValues, SpanAttributes
from opentelemetry.trace import SpanKind, get_tracer
from opentelemetry.trace.status import Status, StatusCode
from wrapt import wrap_function_wrapper

logger = logging.getLogger(__name__)

_instruments = ("runpod >= 1.6.0",)

WRAPPED_METHODS = [
    {
        "module": "runpod.endpoint.runner",
        "method": "Endpoint.run_sync",
        "span_name": "runpod.endpoint.run_sync",
    },
    {
        "module": "runpod.endpoint.runner",
        "method": "Endpoint.run",
        "span_name": "runpod.endpoint.run",
    },
]


@dont_throw
def _handle_request(span, instance, args, kwargs):
    set_model_input_attributes(span, instance, args, kwargs)
    set_input_attributes(span, args, kwargs)


@dont_throw
def _handle_response(span, response):
    set_response_attributes(span, response)
    if span.is_recording():
        span.set_status(Status(StatusCode.OK))


def _with_tracer_wrapper(func):
    """Helper for providing tracer for wrapper functions."""

    def _with_tracer(tracer, to_wrap):
        def wrapper(wrapped, instance, args, kwargs):
            return func(tracer, to_wrap, wrapped, instance, args, kwargs)

        return wrapper

    return _with_tracer


@_with_tracer_wrapper
def _wrap(tracer, to_wrap, wrapped, instance, args, kwargs):
    """Instruments and calls every function defined in WRAPPED_METHODS."""
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
        return wrapped(*args, **kwargs)

    name = to_wrap.get("span_name")
    span = tracer.start_span(
        name,
        kind=SpanKind.CLIENT,
        attributes={
            GenAIAttributes.GEN_AI_SYSTEM: "RunPod",
            SpanAttributes.LLM_REQUEST_TYPE: LLMRequestTypeValues.COMPLETION.value,
        },
    )

    _handle_request(span, instance, args, kwargs)

    try:
        response = wrapped(*args, **kwargs)
    except Exception as exc:
        span.set_status(Status(StatusCode.ERROR, str(exc)))
        span.record_exception(exc)
        span.end()
        raise

    if response is not None:
        _handle_response(span, response)

    span.end()
    return response


class RunPodInstrumentor(BaseInstrumentor):
    """An instrumentor for RunPod's client library."""

    def __init__(self, exception_logger=None):
        super().__init__()
        Config.exception_logger = exception_logger

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs):
        tracer_provider = kwargs.get("tracer_provider")
        tracer = get_tracer(__name__, __version__, tracer_provider)
        for wrapped_method in WRAPPED_METHODS:
            wrap_function_wrapper(
                wrapped_method["module"],
                wrapped_method["method"],
                _wrap(tracer, wrapped_method),
            )

    def _uninstrument(self, **kwargs):
        for wrapped_method in WRAPPED_METHODS:
            module = wrapped_method["module"]
            method = wrapped_method["method"]
            unwrap(module, method)
