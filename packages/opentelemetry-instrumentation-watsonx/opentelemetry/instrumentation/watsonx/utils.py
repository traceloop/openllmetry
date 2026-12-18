import logging
import os

from opentelemetry import context as context_api
from opentelemetry.instrumentation.watsonx.config import Config

OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT = (
    "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"
)
TRACELOOP_TRACE_CONTENT = "TRACELOOP_TRACE_CONTENT"


def should_send_prompts():
    return (
        os.getenv(TRACELOOP_TRACE_CONTENT) or "true"
    ).lower() == "true" or context_api.get_value("override_enable_content_tracing")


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
            # Exception messages and chained tracebacks can contain user content.
            logger.debug(
                "OpenLLMetry failed to trace in %s, error: %s",
                func.__name__,
                type(e).__name__,
            )
            if Config.exception_logger:
                # The hook is user code: letting it raise would turn a swallowed
                # tracing failure back into an exception the caller must handle.
                try:
                    Config.exception_logger(e)
                except Exception as hook_error:
                    logger.debug(
                        "OpenLLMetry exception logger failed in %s, error: %s",
                        func.__name__,
                        type(hook_error).__name__,
                    )

    return wrapper


def is_content_enabled() -> bool:
    capture_content = os.environ.get(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "false"
    )

    return capture_content.lower() == "true"


def should_emit_events() -> bool:
    """
    Checks if the instrumentation isn't using the legacy attributes
    and if the event logger is not None.
    """

    return not Config.use_legacy_attributes
