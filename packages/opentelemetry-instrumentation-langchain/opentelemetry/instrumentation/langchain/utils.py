import dataclasses
import datetime
import importlib.util
import json
import logging
import os
import traceback

from opentelemetry import context as context_api
from opentelemetry.instrumentation.langchain._logs_compat import Logger
from opentelemetry.instrumentation.langchain.config import Config
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from pydantic import BaseModel

TRACELOOP_TRACE_CONTENT = "TRACELOOP_TRACE_CONTENT"

EVENT_ATTRIBUTES = {GenAIAttributes.GEN_AI_PROVIDER_NAME: "langchain"}


class CallbackFilteredJSONEncoder(json.JSONEncoder):
    @classmethod
    def _strip_callbacks(cls, o):
        if not isinstance(o, (dict, list, tuple)):
            return o

        memo = {}
        keepalive = []
        in_progress_tuples = set()
        active_dicts = {}
        root_holder = [None]

        def assign_root(val):
            root_holder[0] = val

        stack = [("visit", o, assign_root, None)]

        while stack:
            frame = stack.pop()
            kind = frame[0]

            if kind == "finalize_dict":
                _, obj_id = frame
                active_dicts.pop(obj_id, None)
                continue

            if kind == "finalize_tuple":
                _, orig_id, buf, setter = frame
                result = tuple(buf)
                in_progress_tuples.discard(orig_id)
                memo[orig_id] = result
                setter(result)
                continue

            _, obj, setter, parent_key = frame
            if not isinstance(obj, (dict, list, tuple)):
                setter(obj)
                continue

            obj_id = id(obj)

            if isinstance(obj, dict):
                if obj_id in active_dicts:
                    setter(active_dicts[obj_id])
                    continue
                is_schema_properties = parent_key in ("properties", "$defs", "definitions")
                memo_key = (obj_id, is_schema_properties)
                if memo_key in memo:
                    setter(memo[memo_key])
                    continue
                keepalive.append(obj)
                copy = {}
                memo[memo_key] = copy
                active_dicts[obj_id] = copy
                setter(copy)
                stack.append(("finalize_dict", obj_id))
                items = [(k, v) for k, v in obj.items() if is_schema_properties or k != "callbacks"]
                for k, v in reversed(items):
                    stack.append(
                        (
                            "visit",
                            v,
                            lambda val, d=copy, key=k: d.__setitem__(key, val),
                            k,
                        )
                    )
            elif isinstance(obj, list):
                items = list(obj)
                copy = [None] * len(items)
                memo[obj_id] = copy
                setter(copy)
                for idx in range(len(items) - 1, -1, -1):
                    stack.append(
                        (
                            "visit",
                            items[idx],
                            lambda val, lst=copy, i=idx: lst.__setitem__(i, val),
                            None,
                        )
                    )
            else:
                if obj_id in in_progress_tuples:
                    setter(obj)
                    continue
                in_progress_tuples.add(obj_id)
                items = list(obj)
                buf = [None] * len(items)
                stack.append(("finalize_tuple", obj_id, buf, setter))
                for idx in range(len(items) - 1, -1, -1):
                    stack.append(
                        (
                            "visit",
                            items[idx],
                            lambda val, lst=buf, i=idx: lst.__setitem__(i, val),
                            None,
                        )
                    )

        return root_holder[0]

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
