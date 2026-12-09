"""OpenTelemetry Pinecone instrumentation"""

import logging
import time
import importlib.util
import pinecone
from typing import Collection
from wrapt import wrap_function_wrapper

from opentelemetry import context as context_api
from opentelemetry.metrics import get_meter
from opentelemetry.trace import get_tracer, SpanKind
from opentelemetry.trace.status import Status, StatusCode
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE

from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.utils import (
    _SUPPRESS_INSTRUMENTATION_KEY,
    unwrap,
)
from opentelemetry.instrumentation.pinecone.config import Config
from opentelemetry.instrumentation.pinecone.utils import (
    dont_throw,
    is_metrics_enabled,
    set_span_attribute,
)
from opentelemetry.instrumentation.pinecone.version import __version__
from opentelemetry.instrumentation.pinecone.query_handlers import (
    set_query_input_attributes,
    set_query_response,
)
from opentelemetry.semconv.trace import SpanAttributes
from opentelemetry.semconv_ai import Meters, SpanAttributes as AISpanAttributes

logger = logging.getLogger(__name__)

_instruments = ("pinecone >= 5.1.0, <9",)

WRAPPED_METHODS = [
    {
        "object": "GRPCIndex",
        "method": "query",
        "span_name": "pinecone.query",
    },
    {
        "object": "GRPCIndex",
        "method": "upsert",
        "span_name": "pinecone.upsert",
    },
    {
        "object": "GRPCIndex",
        "method": "delete",
        "span_name": "pinecone.delete",
    },
    {
        "object": "Index",
        "method": "query",
        "span_name": "pinecone.query",
    },
    {
        "object": "Index",
        "method": "upsert",
        "span_name": "pinecone.upsert",
    },
    {
        "object": "Index",
        "method": "delete",
        "span_name": "pinecone.delete",
    },
    {
        "object": "PineconeInference",
        "method": "embed",
        "span_name": "pinecone.inference.embed",
    },
    {
        "object": "PineconeInference",
        "method": "rerank",
        "span_name": "pinecone.inference.rerank",
    },
]


@dont_throw
def _set_input_attributes(span, instance, kwargs):
    """Set span attributes for Pinecone Index operations."""
    set_span_attribute(span, SpanAttributes.SERVER_ADDRESS, instance._config.host)


@dont_throw
def _set_inference_input_attributes(span, kwargs):
    """Set span attributes for Pinecone Inference API calls."""
    model = kwargs.get("model")
    if model:
        set_span_attribute(span, AISpanAttributes.GEN_AI_REQUEST_MODEL, str(model))

    # For embed: inputs is a list of texts
    inputs = kwargs.get("inputs")
    if inputs is not None:
        if isinstance(inputs, list):
            set_span_attribute(
                span, AISpanAttributes.GEN_AI_USAGE_INPUT_COUNT, len(inputs)
            )
        else:
            set_span_attribute(span, AISpanAttributes.GEN_AI_USAGE_INPUT_COUNT, 1)

    # For rerank: query and documents
    query = kwargs.get("query")
    if query:
        set_span_attribute(span, AISpanAttributes.GEN_AI_INPUT_CONTENT, str(query))

    top_n = kwargs.get("top_n")
    if top_n is not None:
        set_span_attribute(span, AISpanAttributes.PINECONE_RERANK_TOP_N, top_n)


@dont_throw
def _set_inference_response_attributes(span, response):
    """Set span attributes for Pinecone Inference API responses."""
    if response is None:
        return

    # For embed responses
    if hasattr(response, "data") and response.data:
        set_span_attribute(
            span, AISpanAttributes.GEN_AI_USAGE_OUTPUT_COUNT, len(response.data)
        )
        # Embedding dimensions from first embedding
        first_emb = response.data[0]
        if hasattr(first_emb, "values") and first_emb.values:
            set_span_attribute(
                span,
                AISpanAttributes.PINECONE_EMBEDDING_DIMENSIONALITY,
                len(first_emb.values),
            )

    # For rerank responses
    if hasattr(response, "results") and response.results:
        set_span_attribute(
            span, AISpanAttributes.PINECONE_RERANK_RESULT_COUNT, len(response.results)
        )

    # Usage info
    usage = None
    if hasattr(response, "usage"):
        usage = response.usage
    elif isinstance(response, dict) and response.get("usage"):
        usage = response["usage"]

    if usage:
        read_units = getattr(usage, "read_units", None) or (
            usage.get("read_units") if isinstance(usage, dict) else None
        )
        if read_units:
            set_span_attribute(
                span, AISpanAttributes.PINECONE_USAGE_READ_UNITS, read_units
            )


@dont_throw
def _set_response_attributes(
    span, read_units_metric, write_units_metric, shared_attributes, response
):
    """Set span attributes for Pinecone DB query responses."""
    if response.get("usage"):
        read_units = response.get("usage").get("read_units") or 0
        write_units = response.get("usage").get("write_units") or 0

        read_units_metric.add(read_units, shared_attributes)
        span.set_attribute(AISpanAttributes.PINECONE_USAGE_READ_UNITS, read_units)

        write_units_metric.add(write_units, shared_attributes)
        span.set_attribute(AISpanAttributes.PINECONE_USAGE_WRITE_UNITS, write_units)


def _with_wrapper(func):
    """Helper for providing tracer for wrapper functions."""

    def _with_tracer(
        tracer,
        query_duration_metric,
        read_units_metric,
        write_units_metric,
        scores_metric,
        to_wrap,
    ):
        """Create a wrapper function with the given tracer and metrics."""
        def wrapper(wrapped, instance, args, kwargs):
            """Wrapper that calls the instrumented function."""
            return func(
                tracer,
                query_duration_metric,
                read_units_metric,
                write_units_metric,
                scores_metric,
                to_wrap,
                wrapped,
                instance,
                args,
                kwargs,
            )

        return wrapper

    return _with_tracer


@_with_wrapper
def _wrap(
    tracer,
    query_duration_metric,
    read_units_metric,
    write_units_metric,
    scores_metric,
    to_wrap,
    wrapped,
    instance,
    args,
    kwargs,
):
    """Instruments and calls every function defined in TO_WRAP."""
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY):
        return wrapped(*args, **kwargs)

    name = to_wrap.get("span_name")
    is_inference = name is not None and name.startswith("pinecone.inference.")

    span_attributes = {}
    if not is_inference:
        span_attributes[AISpanAttributes.VECTOR_DB_VENDOR] = "Pinecone"

    with tracer.start_as_current_span(
        name,
        kind=SpanKind.CLIENT,
        attributes=span_attributes,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        if span.is_recording():
            if is_inference:
                _set_inference_input_attributes(span, kwargs)
            else:
                _set_input_attributes(span, instance, kwargs)
                if to_wrap.get("method") == "query":
                    set_query_input_attributes(span, kwargs)

        shared_attributes = {}
        if hasattr(instance, "_config"):
            shared_attributes["server.address"] = instance._config.host

        start_time = time.time()
        try:
            response = wrapped(*args, **kwargs)
        except Exception as e:
            span.set_attribute(ERROR_TYPE, e.__class__.__name__)
            span.record_exception(e)
            span.set_status(Status(StatusCode.ERROR, str(e)))
            raise
        end_time = time.time()

        duration = end_time - start_time
        if duration > 0 and query_duration_metric and to_wrap.get("method") == "query":
            query_duration_metric.record(duration, shared_attributes)

        if response:
            if span.is_recording():
                if is_inference:
                    _set_inference_response_attributes(span, response)
                else:
                    if to_wrap.get("method") == "query":
                        set_query_response(
                            span, scores_metric, shared_attributes, response
                        )

                    _set_response_attributes(
                        span,
                        read_units_metric,
                        write_units_metric,
                        shared_attributes,
                        response,
                    )

                span.set_status(Status(StatusCode.OK))

        return response


class PineconeInstrumentor(BaseInstrumentor):
    """An instrumentor for Pinecone's client library."""

    def __init__(self, exception_logger=None):
        """Initialize the PineconeInstrumentor."""
        super().__init__()
        Config.exception_logger = exception_logger

    def instrumentation_dependencies(self) -> Collection[str]:
        """Return the instrumentation dependencies."""
        return _instruments

    def _instrument(self, **kwargs):
        """Instrument the Pinecone client library."""
        if is_metrics_enabled():
            meter_provider = kwargs.get("meter_provider")
            meter = get_meter(__name__, __version__, meter_provider)

            query_duration_metric = meter.create_histogram(
                Meters.PINECONE_DB_QUERY_DURATION,
                "s",
                "Duration of query operations to Pinecone",
            )
            read_units_metric = meter.create_counter(
                Meters.PINECONE_DB_USAGE_READ_UNITS,
                "unit",
                "Number of read units consumed in serverless calls",
            )
            write_units_metric = meter.create_counter(
                Meters.PINECONE_DB_USAGE_WRITE_UNITS,
                "unit",
                "Number of write units consumed in serverless calls",
            )
            scores_metric = meter.create_histogram(
                Meters.PINECONE_DB_QUERY_SCORES,
                "score",
                "Scores returned from Pinecone calls",
            )

        tracer_provider = kwargs.get("tracer_provider")
        tracer = get_tracer(__name__, __version__, tracer_provider)
        for wrapped_method in WRAPPED_METHODS:
            wrap_object = wrapped_method.get("object")
            wrap_method = wrapped_method.get("method")

            if wrap_object == "Index":
                try:
                    if importlib.util.find_spec("pinecone.db_data.index") is not None:
                        try:
                            wrap_function_wrapper(
                                "pinecone.db_data.index",
                                f"{wrap_object}.{wrap_method}",
                                _wrap(
                                    tracer,
                                    query_duration_metric,
                                    read_units_metric,
                                    write_units_metric,
                                    scores_metric,
                                    wrapped_method,
                                ),
                            )
                            continue
                        except (ImportError, AttributeError):
                            pass
                except (ModuleNotFoundError, ImportError):
                    pass

                if getattr(pinecone, wrap_object, None):
                    wrap_function_wrapper(
                        "pinecone",
                        f"{wrap_object}.{wrap_method}",
                        _wrap(
                            tracer,
                            query_duration_metric,
                            read_units_metric,
                            write_units_metric,
                            scores_metric,
                            wrapped_method,
                        ),
                    )
            elif wrap_object == "PineconeInference":
                # Pinecone Inference API (embed, rerank)
                # The inference module is at pinecone.inference
                try:
                    if getattr(pinecone, "inference", None):
                        wrap_function_wrapper(
                            "pinecone.inference",
                            f"{wrap_object}.{wrap_method}",
                            _wrap(
                                tracer,
                                query_duration_metric,
                                read_units_metric,
                                write_units_metric,
                                scores_metric,
                                wrapped_method,
                            ),
                        )
                except (ModuleNotFoundError, ImportError, AttributeError) as e:
                    logger.debug(
                        f"Failed to wrap pinecone.inference.{wrap_object}.{wrap_method}: {e}"
                    )

    def _uninstrument(self, **kwargs):
        """Uninstrument the Pinecone client library."""
        for wrapped_method in WRAPPED_METHODS:
            wrap_object = wrapped_method.get("object")
            wrap_method_name = wrapped_method.get("method")

            if wrap_object == "Index":
                try:
                    unwrap("pinecone.db_data.index.Index", wrap_method_name)
                except Exception as e:
                    logger.debug(
                        f"Failed to unwrap pinecone.db_data.index.Index.{wrap_method_name}: {e}"
                    )

            if wrap_object == "GRPCIndex":
                try:
                    unwrap("pinecone.db_data.index.GRPCIndex", wrap_method_name)
                except Exception as e:
                    logger.debug(
                        f"Failed to unwrap pinecone.db_data.index.GRPCIndex.{wrap_method_name}: {e}"
                    )

            if wrap_object == "PineconeInference":
                try:
                    unwrap(f"pinecone.inference.{wrap_object}", wrap_method_name)
                except Exception as e:
                    logger.debug(
                        f"Failed to unwrap pinecone.inference.{wrap_object}.{wrap_method_name}: {e}"
                    )

            try:
                unwrap(f"pinecone.{wrap_object}", wrap_method_name)
            except Exception as e:
                logger.debug(
                    f"Failed to unwrap pinecone.{wrap_object}.{wrap_method_name}: {e}"
                )
