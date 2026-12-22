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
from opentelemetry.instrumentation.openai._logs_compat import Logger
from opentelemetry.instrumentation.openai.shared.config import Config

import openai

_OPENAI_VERSION = version("openai")

TRACELOOP_TRACE_CONTENT = "TRACELOOP_TRACE_CONTENT"
TRACELOOP_STREAM_INCLUDE_USAGE = "TRACELOOP_STREAM_INCLUDE_USAGE"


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


def _with_tracer_wrapper(func):
    def _with_tracer(tracer):
        def wrapper(wrapped, instance, args, kwargs):
            return func(tracer, wrapped, instance, args, kwargs)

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


def should_include_stream_usage() -> bool:
    """Whether to request token usage in streaming responses by default."""
    return _is_truthy(os.getenv(TRACELOOP_STREAM_INCLUDE_USAGE, "true"))


def ensure_stream_usage(kwargs, instance=None) -> bool:
    """Default ``stream_options={"include_usage": True}`` on streaming calls.

    The OpenAI API only sends ``usage`` in streaming chunks when the request
    sets ``stream_options={"include_usage": True}``, so without this a plain
    ``create(stream=True)`` can never yield token usage on the span (#3168).
    Never overrides an explicit caller value; opt out altogether with
    ``TRACELOOP_STREAM_INCLUDE_USAGE=false``. Azure endpoints are left
    untouched because api-versions older than 2024-06-01 reject the
    ``stream_options`` field.

    Returns True when the instrumentation is the one that asked for usage, so
    the wrappers can hide the trailing usage-only chunk from callers who never
    requested it.
    """
    if not kwargs.get("stream"):
        return False
    if not should_include_stream_usage():
        return False
    if instance is not None and is_azure_openai(instance):
        return False
    stream_options = kwargs.get("stream_options")
    if stream_options is None or _is_not_given(stream_options):
        kwargs["stream_options"] = {"include_usage": True}
        return True
    if isinstance(stream_options, dict):
        if stream_options.get("include_usage") is None:
            stream_options["include_usage"] = True
            return True
    return False


def _is_not_given(value) -> bool:
    """True for the OpenAI SDK's ``NOT_GIVEN`` sentinel.

    ``NOT_GIVEN`` means "argument omitted", so it must be treated like a
    missing ``stream_options`` rather than as a caller-supplied value.
    """
    try:
        from openai import NotGiven
    except ImportError:
        return False
    return isinstance(value, NotGiven)


def is_usage_only_chunk(chunk) -> bool:
    """True for the trailing stream chunk that carries usage and no choices.

    The OpenAI API appends this chunk when ``stream_options.include_usage`` is
    set. Callers that did not ask for it (and therefore index
    ``chunk.choices[0]``) would break on it.
    """
    if isinstance(chunk, dict):
        choices, usage = chunk.get("choices"), chunk.get("usage")
    else:
        choices, usage = getattr(chunk, "choices", None), getattr(chunk, "usage", None)
    return not choices and usage is not None


def should_emit_events() -> bool:
    """
    Checks if the instrumentation isn't using the legacy attributes
    and if the event logger is not None.
    """
    return not Config.use_legacy_attributes and isinstance(
        Config.event_logger, Logger
    )
