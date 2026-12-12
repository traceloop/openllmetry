import asyncio
import json
import logging
import os
import threading
import traceback
from contextlib import asynccontextmanager
from importlib.metadata import version
from packaging import version as pkg_version

from opentelemetry import context as context_api
from opentelemetry._logs import Logger
from opentelemetry.instrumentation.openai.shared.config import Config

import openai

_OPENAI_VERSION = version("openai")

TRACELOOP_TRACE_CONTENT = "TRACELOOP_TRACE_CONTENT"


def is_openai_v1():
    return pkg_version.parse(_OPENAI_VERSION) >= pkg_version.parse("1.0.0")


def is_reasoning_supported():
    # Reasoning has been introduced in OpenAI API on Dec 17, 2024
    #     as per https://platform.openai.com/docs/changelog.
    # The updated OpenAI library version is 1.58.0
    #     as per https://pypi.org/project/openai/.
    return pkg_version.parse(_OPENAI_VERSION) >= pkg_version.parse("1.58.0")


def is_azure_openai(instance):
    return is_openai_v1() and isinstance(
        instance._client, (openai.AsyncAzureOpenAI, openai.AzureOpenAI)
    )


def is_metrics_enabled() -> bool:
    return (os.getenv("TRACELOOP_METRICS_ENABLED") or "true").lower() == "true"


def json_dumps(obj) -> str:
    """Serialize ``obj`` to JSON for span attributes, keeping non-ASCII text readable.

    Escapes only unpaired surrogates (which can't be UTF-8 encoded) to
    \\uXXXX sequences, leaving the rest of the non-ASCII text untouched,
    so exporters never fail to encode the attribute.
    """
    result = json.dumps(obj, ensure_ascii=False)
    try:
        result.encode("utf-8")
    except UnicodeEncodeError:
        return result.encode("utf-8", "backslashreplace").decode("utf-8")
    return result


def _with_image_gen_metric_wrapper(func):
    def _with_metric(duration_histogram, exception_counter):
        def wrapper(wrapped, instance, args, kwargs):
            return func(
                duration_histogram,
                exception_counter,
                wrapped,
                instance,
                args,
                kwargs,
            )

        return wrapper

    return _with_metric


def _with_embeddings_telemetry_wrapper(func):
    def _with_embeddings_telemetry(
        tracer,
        token_counter,
        vector_size_counter,
        duration_histogram,
        exception_counter,
    ):
        def wrapper(wrapped, instance, args, kwargs):
            return func(
                tracer,
                token_counter,
                vector_size_counter,
                duration_histogram,
                exception_counter,
                wrapped,
                instance,
                args,
                kwargs,
            )

        return wrapper

    return _with_embeddings_telemetry


def _with_chat_telemetry_wrapper(func):
    def _with_chat_telemetry(
        tracer,
        token_counter,
        choice_counter,
        duration_histogram,
        exception_counter,
        streaming_time_to_first_token,
        streaming_time_to_generate,
    ):
        def wrapper(wrapped, instance, args, kwargs):
            return func(
                tracer,
                token_counter,
                choice_counter,
                duration_histogram,
                exception_counter,
                streaming_time_to_first_token,
                streaming_time_to_generate,
                wrapped,
                instance,
                args,
                kwargs,
            )

        return wrapper

    return _with_chat_telemetry


def _with_responses_telemetry_wrapper(func):
    def _with_responses_telemetry(tracer, token_histogram=None, duration_histogram=None, is_poll=False):
        def wrapper(wrapped, instance, args, kwargs):
            return func(
                tracer,
                token_histogram,
                duration_histogram,
                wrapped,
                instance,
                args,
                kwargs,
                is_poll=is_poll,
            )

        return wrapper

    return _with_responses_telemetry


class _WrappedCallError(Exception):
    def __init__(self, error):
        self.error = error


def _with_tracer_wrapper(func):
    def _with_tracer(tracer):
        result = {}

        def guard(wrapped):
            if asyncio.iscoroutinefunction(wrapped):
                async def guarded(*a, **kw):
                    try:
                        result["value"] = await wrapped(*a, **kw)
                        return result["value"]
                    except Exception as e:
                        raise _WrappedCallError(e) from e
            else:
                def guarded(*a, **kw):
                    try:
                        result["value"] = wrapped(*a, **kw)
                        return result["value"]
                    except Exception as e:
                        raise _WrappedCallError(e) from e
            return guarded

        def report(e):
            logging.getLogger(func.__module__).debug(
                "OpenLLMetry failed to trace in %s, error: %s", func.__name__, traceback.format_exc()
            )
            if Config.exception_logger:
                try:
                    Config.exception_logger(e)
                except Exception:
                    pass

        if asyncio.iscoroutinefunction(func):
            async def wrapper(wrapped, instance, args, kwargs):
                try:
                    return await func(tracer, guard(wrapped), instance, args, kwargs)
                except _WrappedCallError as e:
                    raise e.error from e.__cause__
                except Exception as e:
                    report(e)
                    return result.get("value")
        else:
            def wrapper(wrapped, instance, args, kwargs):
                try:
                    return func(tracer, guard(wrapped), instance, args, kwargs)
                except _WrappedCallError as e:
                    raise e.error from e.__cause__
                except Exception as e:
                    report(e)
                    return result.get("value")
        return wrapper

    return _with_tracer


@asynccontextmanager
async def start_as_current_span_async(tracer, *args, **kwargs):
    with tracer.start_as_current_span(*args, **kwargs) as span:
        yield span


def dont_throw(func):
    """
    A decorator that wraps the passed in function and logs exceptions instead of throwing them.
    Works for both synchronous and asynchronous functions.
    """
    logger = logging.getLogger(func.__module__)

    async def async_wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            _handle_exception(e, func, logger)

    def sync_wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            _handle_exception(e, func, logger)

    def _handle_exception(e, func, logger):
        logger.debug(
            "OpenLLMetry failed to trace in %s, error: %s",
            func.__name__,
            traceback.format_exc(),
        )
        if Config.exception_logger:
            Config.exception_logger(e)

    return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper


def run_async(method):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        thread = threading.Thread(target=lambda: asyncio.run(method))
        thread.start()
        thread.join()
    else:
        asyncio.run(method)


def _is_truthy(value):
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def should_send_prompts() -> bool:
    """Determine if LLM content tracing should be enabled.

    Content includes not only prompts, but also responses.
    """
    env_setting = os.getenv(TRACELOOP_TRACE_CONTENT, "true")
    override = context_api.get_value("override_enable_content_tracing")
    return _is_truthy(env_setting) or _is_truthy(override)


def should_emit_events() -> bool:
    """
    Checks if the instrumentation isn't using the legacy attributes
    and if the event logger is not None.
    """
    return not Config.use_legacy_attributes and isinstance(
        Config.event_logger, Logger
    )
