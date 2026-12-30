import logging
import os
import traceback
from importlib.metadata import version
from urllib.parse import urlsplit

from opentelemetry import context as context_api
from opentelemetry.instrumentation.groq.config import Config
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes import server_attributes as ServerAttributes

_PYDANTIC_VERSION = version("pydantic")

TRACELOOP_TRACE_CONTENT = "TRACELOOP_TRACE_CONTENT"

_DEFAULT_PORTS = {"https": 443, "http": 80}


def server_attributes(instance):
    """`server.address` / `server.port` of the API host that the wrapped resource calls."""
    base_url = getattr(getattr(instance, "_client", None), "base_url", None)
    try:
        url = urlsplit(str(base_url or ""))
        port = url.port or _DEFAULT_PORTS.get(url.scheme)
    except ValueError:  # malformed URL
        return {}
    if not url.hostname:
        return {}
    attributes = {ServerAttributes.SERVER_ADDRESS: url.hostname}
    if port:
        attributes[ServerAttributes.SERVER_PORT] = port
    return attributes


def set_span_attribute(span, name, value):
    if value is not None and value != "":
        span.set_attribute(name, value)


def should_send_prompts():
    return (os.getenv(TRACELOOP_TRACE_CONTENT) or "true").lower() == "true" or context_api.get_value(
        "override_enable_content_tracing"
    )


def dont_throw(func):
    """
    A decorator that wraps the passed in function and logs exceptions instead of throwing them.

    @param func: The function to wrap
    @return: The wrapper function
    """
    # Obtain a logger specific to the function's module
    logger = logging.getLogger(func.__module__)

    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.debug(
                "OpenLLMetry failed to trace in %s, error: %s",
                func.__name__,
                traceback.format_exc(),
            )
            if Config.exception_logger:
                Config.exception_logger(e)

    return wrapper


@dont_throw
def shared_metrics_attributes(response):
    response_dict = model_as_dict(response)

    common_attributes = Config.get_common_metrics_attributes()

    return {
        **common_attributes,
        GenAIAttributes.GEN_AI_PROVIDER_NAME: GenAIAttributes.GenAiProviderNameValues.GROQ.value,
        GenAIAttributes.GEN_AI_RESPONSE_MODEL: response_dict.get("model"),
    }


@dont_throw
def streaming_metrics_attributes(response_model):
    """Metrics attributes for streaming responses, where no full response object exists yet.

    response_model is the model the server reported on the chunks, falling
    back to the requested model when the chunks carry none.
    """
    return {
        **Config.get_common_metrics_attributes(),
        GenAIAttributes.GEN_AI_PROVIDER_NAME: GenAIAttributes.GenAiProviderNameValues.GROQ.value,
        GenAIAttributes.GEN_AI_RESPONSE_MODEL: response_model,
    }


@dont_throw
def error_metrics_attributes(exception):
    return {
        GenAIAttributes.GEN_AI_PROVIDER_NAME: GenAIAttributes.GenAiProviderNameValues.GROQ.value,
        "error.type": exception.__class__.__name__,
    }


def model_as_dict(model):
    if _PYDANTIC_VERSION < "2.0.0":
        return model.dict()
    if hasattr(model, "model_dump"):
        return model.model_dump()
    elif hasattr(model, "parse"):  # Raw API response
        return model_as_dict(model.parse())
    else:
        return model


def should_emit_events() -> bool:
    """
    Checks if the instrumentation isn't using the legacy attributes
    and if the event logger is not None.
    """

    return not Config.use_legacy_attributes
