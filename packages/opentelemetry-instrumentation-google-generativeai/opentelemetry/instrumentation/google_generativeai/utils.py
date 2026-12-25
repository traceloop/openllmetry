import asyncio
import functools
import importlib
import importlib.util
import logging
import os
import traceback
from urllib.parse import urlsplit

from google.genai import __version__ as _GENAI_VERSION
from opentelemetry import context as context_api
from opentelemetry.instrumentation.google_generativeai.config import Config
from opentelemetry.semconv.attributes import server_attributes as ServerAttributes

TRACELOOP_TRACE_CONTENT = "TRACELOOP_TRACE_CONTENT"

_DEFAULT_PORTS = {"https": 443, "http": 80}

# google-genai also takes these names for the keys of a dict since 1.8.0. Before that it ignored them.
_CAMEL_CASE = {"http_options": "httpOptions", "base_url": "baseUrl"}
_READS_CAMEL_CASE = tuple(map(int, _GENAI_VERSION.split(".")[:2])) >= (1, 8)


def _get(options, name):
    # Apps can pass options as a dict, and early google-genai 1.x releases kept them as one.
    if isinstance(options, dict):
        return options.get(name) or (options.get(_CAMEL_CASE[name]) if _READS_CAMEL_CASE else None)
    return getattr(options, name, None)


def server_attributes(instance, config=None):
    """`server.address` / `server.port` of the API host that the wrapped resource calls."""
    client_options = getattr(getattr(instance, "_api_client", None), "_http_options", None)
    # The config of a single call can point it at another host.
    base_url = _get(_get(config, "http_options"), "base_url") or _get(client_options, "base_url")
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
                logger.debug(
                    "OpenLLMetry failed to trace in %s, error: %s",
                    func.__name__,
                    traceback.format_exc(),
                )
                if Config.exception_logger:
                    Config.exception_logger(e)

        return async_wrapper

    @functools.wraps(func)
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
