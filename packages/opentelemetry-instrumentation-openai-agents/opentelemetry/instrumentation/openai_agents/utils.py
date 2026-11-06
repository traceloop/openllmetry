import asyncio
import dataclasses
import functools
import inspect
import json
import logging
import traceback

from opentelemetry.semconv_ai.utils import (
    TRACELOOP_TRACE_CONTENT as TRACELOOP_TRACE_CONTENT,
    should_send_prompts as should_send_prompts,
)

# Handoff span attribute names
GEN_AI_HANDOFF_FROM_AGENT = "gen_ai.handoff.from_agent"
GEN_AI_HANDOFF_TO_AGENT = "gen_ai.handoff.to_agent"
GEN_AI_HANDOFF_PARENT_AGENT = "gen_ai.agent.handoff_parent"
OPENAI_AGENT_HANDOFFS = "openai.agent.handoffs"


def set_span_attribute(span, name, value):
    if value is not None:
        if value != "":
            span.set_attribute(name, value)
    return


class JSONEncoder(json.JSONEncoder):
    def default(self, o):
        if dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)

        if hasattr(o, "to_json"):
            return o.to_json()

        if hasattr(o, "model_dump"):
            return o.model_dump()

        if hasattr(o, "dict"):
            dict_method = o.dict
            if callable(dict_method) and not inspect.iscoroutinefunction(dict_method):
                result = dict_method()
                if not inspect.iscoroutine(result):
                    return result
                result.close()

        if hasattr(o, "json"):
            json_method = o.json
            if callable(json_method) and not inspect.iscoroutinefunction(json_method):
                result = json_method()
                if inspect.iscoroutine(result):
                    result.close()
                elif isinstance(result, str):
                    # .json() returns a JSON string; parse to avoid double-encoding.
                    try:
                        return json.loads(result)
                    except (ValueError, TypeError):
                        return result
                else:
                    return result

        if hasattr(o, "__class__"):
            return o.__class__.__name__

        return super().default(o)


def dont_throw(func):
    """
    A decorator that wraps the passed in function and logs exceptions instead of throwing them.
    Works for both synchronous and asynchronous functions.
    """
    logger = logging.getLogger(func.__module__)

    @functools.wraps(func)
    async def async_wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            _handle_exception(e, func, logger)

    @functools.wraps(func)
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

    return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
