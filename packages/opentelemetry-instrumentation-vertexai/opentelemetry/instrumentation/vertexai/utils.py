import inspect
import logging
import os
import traceback

from opentelemetry import context as context_api
from opentelemetry.instrumentation.vertexai.config import Config

TRACELOOP_TRACE_CONTENT = "TRACELOOP_TRACE_CONTENT"


def should_send_prompts():
    return (
        os.getenv(TRACELOOP_TRACE_CONTENT) or "true"
    ).lower() == "true" or context_api.get_value("override_enable_content_tracing")


def dont_throw(func):
    """
    A decorator that wraps the passed in function and logs exceptions instead of throwing them.

    Works for both regular and async functions.

    @param func: The function to wrap
    @return: The wrapper function
    """
    # Obtain a logger specific to the function's module
    logger = logging.getLogger(func.__module__)

    def handle_exception(e):
        logger.debug(
            "OpenLLMetry failed to trace in %s, error: %s",
            func.__name__,
            traceback.format_exc(),
        )
        if Config.exception_logger:
            try:
                Config.exception_logger(e)
            except Exception:
                logger.debug("OpenLLMetry exception logger failed", exc_info=True)

    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            handle_exception(e)

    async def async_wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            handle_exception(e)

    return async_wrapper if inspect.iscoroutinefunction(func) else wrapper


def should_emit_events():
    return not Config.use_legacy_attributes
