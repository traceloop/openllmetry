import asyncio
import functools
import importlib
import importlib.util
import logging
import os
import traceback

from opentelemetry import context as context_api
from opentelemetry.instrumentation.google_generativeai.config import Config

TRACELOOP_TRACE_CONTENT = "TRACELOOP_TRACE_CONTENT"


def _log_swallowed_failure(logger, func_name, exc):
    """Report a swallowed instrumentation failure without leaking content.

    The traceback can quote the request or the provider's answer back, so it only
    travels when content capture is enabled. ``Config.exception_logger`` is user
    code and is guarded: a raise from it must not escape ``dont_throw``.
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
    Supports both sync and async functions.

    @param func: The function to wrap
    @return: The wrapper function
    """
    logger = logging.getLogger(func.__module__)

    if asyncio.iscoroutinefunction(func):
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except Exception as e:
                _log_swallowed_failure(logger, func.__name__, e)

        return async_wrapper

    @functools.wraps(func)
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


def part_to_dict(part):
    response = {}

    if part.text:
        response["text"] = part.text
    if part.inline_data:
        response["inline_data"] = part.inline_data
    if part.function_call:
        response["function_call"] = part.function_call
    if part.function_response:
        response["function_response"] = part.function_response
    if part.file_data:
        response["file_data"] = part.file_data
    if part.executable_code:
        response["executable_code"] = part.executable_code
    if part.code_execution_result:
        response["code_execution_result"] = part.code_execution_result

    return response


def is_package_installed(package_name: str) -> bool:
    return importlib.util.find_spec(package_name) is not None
