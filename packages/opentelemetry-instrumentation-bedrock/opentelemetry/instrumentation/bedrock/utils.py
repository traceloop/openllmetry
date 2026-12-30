import inspect
import logging
import os
import traceback
from urllib.parse import urlsplit

from opentelemetry import context as context_api
from opentelemetry.instrumentation.bedrock.config import Config
from opentelemetry.semconv.attributes import server_attributes as ServerAttributes

TRACELOOP_TRACE_CONTENT = "TRACELOOP_TRACE_CONTENT"

_DEFAULT_PORTS = {"https": 443, "http": 80}


def server_attributes(fn):
    """`server.address` / `server.port` of the endpoint that the client of the wrapped method calls."""
    # botocore's Session.create_client(service_name=...) returns a client that is wrapped twice.
    fn = inspect.unwrap(fn, stop=lambda f: hasattr(f, "__self__"))
    meta = getattr(getattr(fn, "__self__", None), "meta", None)
    base_url = getattr(meta, "endpoint_url", None)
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


def should_send_prompts():
    return (
        os.getenv(TRACELOOP_TRACE_CONTENT) or "true"
    ).lower() == "true" or context_api.get_value("override_enable_content_tracing")


def should_emit_events() -> bool:
    """
    Checks if the instrumentation isn't using the legacy attributes
    and if the event logger is not None.
    """

    return not Config.use_legacy_attributes
