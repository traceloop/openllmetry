import dataclasses
import datetime
import importlib.util
import json
import logging
import os
import traceback

from opentelemetry import context as context_api
from opentelemetry._logs import Logger
from opentelemetry.instrumentation.langchain.config import Config
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from pydantic import BaseModel

TRACELOOP_TRACE_CONTENT = "TRACELOOP_TRACE_CONTENT"

EVENT_ATTRIBUTES = {GenAIAttributes.GEN_AI_PROVIDER_NAME: "langchain"}


class CallbackFilteredJSONEncoder(json.JSONEncoder):
    @classmethod
    def _strip_callbacks(cls, o, _seen=None):
        if isinstance(o, (dict, list, tuple)):
            obj_id = id(o)
            if _seen is None:
                _seen = set()
            if obj_id in _seen:
                return o
            _seen.add(obj_id)
            try:
                if isinstance(o, dict):
                    return {
                        k: cls._strip_callbacks(v, _seen)
                        for k, v in o.items()
                        if k != "callbacks"
                    }
                if isinstance(o, list):
                    return [cls._strip_callbacks(item, _seen) for item in o]
                return tuple(cls._strip_callbacks(item, _seen) for item in o)
            finally:
                _seen.remove(obj_id)
        return o

    def iterencode(self, o, _one_shot=False):
        return super().iterencode(self._strip_callbacks(o), _one_shot=_one_shot)

    def default(self, o):
        if isinstance(o, dict):
            return self._strip_callbacks(o)

        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            return self._strip_callbacks(dataclasses.asdict(o))

        if hasattr(o, "to_json"):
            return self._strip_callbacks(o.to_json())

        if isinstance(o, BaseModel) and hasattr(o, "model_dump"):
            return self._strip_callbacks(o.model_dump())

        if isinstance(o, datetime.datetime):
            return o.isoformat()

        try:
            return str(o)
        except Exception:
            logger = logging.getLogger(__name__)
            logger.debug("Failed to serialize object of type: %s", type(o).__name__)
            return ""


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
            logger.debug(
                "OpenLLMetry failed to trace in %s, error: %s",
                func.__name__,
                traceback.format_exc(),
            )
            if Config.exception_logger:
                Config.exception_logger(e)

    return wrapper


def should_emit_events() -> bool:
    """
    Checks if the instrumentation isn't using the legacy attributes
    and if the event logger is not None.
    """
    return not Config.use_legacy_attributes and isinstance(
        Config.event_logger, Logger
    )


def is_package_available(package_name):
    return importlib.util.find_spec(package_name) is not None
