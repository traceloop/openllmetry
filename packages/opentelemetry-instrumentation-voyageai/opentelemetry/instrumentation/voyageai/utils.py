import dataclasses
import json
import logging
import os
import traceback

from opentelemetry import context as context_api
from opentelemetry.instrumentation.voyageai.config import Config

TRACELOOP_TRACE_CONTENT = "TRACELOOP_TRACE_CONTENT"


def _log_swallowed_failure(logger, func_name, exc):
    """Report a swallowed instrumentation failure without leaking content.

    The traceback can quote the request back, so it only travels when content
    capture is enabled. ``Config.exception_logger`` is user code and is guarded:
    a raise from it must not escape ``dont_throw``.
    """
    if should_send_prompts():
        logger.debug(
            "OpenLLMetry failed to trace in %s, error: %s",
            func_name,
            traceback.format_exc(),
        )
    else:
        logger.debug(
            "OpenLLMetry failed to trace in %s (%s)", func_name, type(exc).__name__
        )
    if Config.exception_logger:
        try:
            Config.exception_logger(exc)
        except Exception:
            logger.debug("OpenLLMetry exception logger failed in %s", func_name)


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
            _log_swallowed_failure(logger, func.__name__, e)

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


def dump_object(obj):
    try:
        if hasattr(obj, "model_dump_json") and callable(obj.model_dump_json):
            return obj.model_dump_json()
    except Exception:
        pass
    try:
        return json.dumps(obj)
    except Exception:
        return ""


def to_dict(obj):
    try:
        if hasattr(obj, "model_dump") and callable(obj.model_dump):
            return obj.model_dump()
    except Exception:
        pass
    if isinstance(obj, dict):
        return obj
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    try:
        return dict(obj)
    except Exception:
        return obj
