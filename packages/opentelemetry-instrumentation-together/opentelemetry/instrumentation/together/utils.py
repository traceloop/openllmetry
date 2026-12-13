import inspect
import logging
import os
import traceback
from enum import Enum
from urllib.parse import urlsplit

from opentelemetry import context as context_api
from opentelemetry.instrumentation.together.config import Config
from opentelemetry.semconv.attributes import server_attributes as ServerAttributes
from opentelemetry.semconv_ai import GenAISystem

TRACELOOP_TRACE_CONTENT = "TRACELOOP_TRACE_CONTENT"

# OTel's GenAiProviderNameValues has no Together entry, so use this repo's constant.
TOGETHER_PROVIDER = GenAISystem.TOGETHER_AI.value


def is_given(value):
    """False for None and for the "argument not passed" sentinels of together 2.x/3.x
    (Stainless SDKs), `NOT_GIVEN` and `omit`, which apps may pass explicitly. They
    aren't valid attribute values, so recording them only makes OTel log a warning."""
    if value is None:
        return False
    value_type = type(value)
    return not (
        value_type.__name__ in ("NotGiven", "Omit")
        and value_type.__module__.split(".")[0] == "together"
    )


def error_type(error):
    """The `error.type` value for `error`: its fully qualified class name, as the
    semconv asks for exceptions (e.g. `together._exceptions.RateLimitError`).
    Builtins keep their bare name (`TimeoutError`, not `builtins.TimeoutError`)."""
    error_class = type(error)
    if error_class.__module__ == "builtins":
        return error_class.__qualname__
    return f"{error_class.__module__}.{error_class.__qualname__}"


_DEFAULT_PORTS = {"https": 443, "http": 80}


def server_attributes(instance):
    """`server.address` / `server.port` of the API host that the wrapped resource
    calls. Every together version keeps the client on the resource as `_client`,
    whose `base_url` is a str (1.x) or an httpx.URL (2.x/3.x). Apps can point it at
    a dedicated endpoint, so it's read per call."""
    base_url = getattr(getattr(instance, "_client", None), "base_url", None)
    if not base_url:
        return {}
    url = urlsplit(str(base_url))
    if not url.hostname:
        return {}
    attributes = {ServerAttributes.SERVER_ADDRESS: url.hostname}
    port = url.port or _DEFAULT_PORTS.get(url.scheme)
    if port:
        attributes[ServerAttributes.SERVER_PORT] = port
    return attributes


def set_span_attribute(span, name, value):
    if is_given(value) and value != "":
        span.set_attribute(name, value)


def enum_value(value):
    """together 1.x returns str enums (e.g. FinishReason.EOS); 2.x/3.x returns plain strings."""
    return value.value if isinstance(value, Enum) else value


def model_as_dict(model):
    """Return SDK models (pydantic in every together version) as plain dicts."""
    if isinstance(model, dict):
        return model
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model


def is_metrics_enabled() -> bool:
    return (os.getenv("TRACELOOP_METRICS_ENABLED") or "true").lower() == "true"


def should_send_prompts():
    return (
        os.getenv(TRACELOOP_TRACE_CONTENT) or "true"
    ).lower() == "true" or context_api.get_value("override_enable_content_tracing")


def dont_throw(func):
    """
    A decorator that wraps the passed in function and logs exceptions instead of throwing them.
    Works for both synchronous and asynchronous functions.

    @param func: The function to wrap
    @return: The wrapper function
    """
    # Obtain a logger specific to the function's module
    logger = logging.getLogger(func.__module__)

    def _handle_exception(e):
        logger.debug(
            "OpenLLMetry failed to trace in %s, error: %s",
            func.__name__,
            traceback.format_exc(),
        )
        if Config.exception_logger:
            # A raising exception_logger must not escape either: the helpers
            # decorated here run around the provider call.
            try:
                Config.exception_logger(e)
            except Exception:
                logger.debug("OpenLLMetry exception_logger failed", exc_info=True)

    async def async_wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            _handle_exception(e)

    def sync_wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            _handle_exception(e)

    return async_wrapper if inspect.iscoroutinefunction(func) else sync_wrapper


def should_emit_events() -> bool:
    """
    Checks if the instrumentation isn't using the legacy attributes
    and if the event logger is not None.
    """
    return not Config.use_legacy_attributes
