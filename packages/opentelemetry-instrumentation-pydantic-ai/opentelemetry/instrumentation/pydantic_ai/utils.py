import logging
import os
from functools import wraps

from opentelemetry import context as context_api

logger = logging.getLogger(__name__)


def dont_throw(func):
    """Decorator to prevent telemetry exceptions from breaking application code."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.debug("OpenLLMetry pydantic-ai telemetry error in %s: %s", func.__name__, e)

    return wrapper


def should_send_prompts() -> bool:
    """Return whether prompt/completion/tool content should be captured."""
    override = context_api.get_value("override_enable_content_tracing")
    if override is not None:
        return bool(override)
    return os.getenv("TRACELOOP_TRACE_CONTENT", "true").lower() == "true"
