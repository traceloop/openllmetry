from typing import Any, Optional, TypeVar, Callable, ParamSpec
import asyncio
import concurrent.futures
import warnings
import inspect
import types
from contextlib import contextmanager
from functools import wraps

from opentelemetry import context as context_api
from opentelemetry.semconv_ai import TraceloopSpanKindValues

from traceloop.sdk.decorators.base import (
    _attach_step,
    _detach_step,
    _safe_detach,
    entity_class,
    entity_method,
)
from traceloop.sdk.guardrail.model import Guard, InputMapper
from traceloop.sdk.guardrail.on_failure import OnFailureInput, resolve_on_failure

F = TypeVar("F", bound=Callable[..., Any])
_P = ParamSpec("_P")
_R = TypeVar("_R")

_CONVERSATION_CALLER = context_api.create_key("conversation_caller")

__all__ = [
    "conversation",
    "task",
    "workflow",
    "agent",
    "tool",
    "atask",
    "aworkflow",
    "aagent",
    "atool",
]


def conversation(conversation_id: str) -> Callable[[F], F]:
    """
    Decorator to set the conversation ID for all spans within the decorated function.

    Args:
        conversation_id: Unique identifier for the conversation

    Example:
        @conversation(conversation_id="conv-123")
        def handle_chat(user_message: str):
            response = llm.chat(user_message)
            return response

        # Can be combined with @workflow:
        @workflow(name="chat_session")
        @conversation(conversation_id="conv-456")
        def handle_chat_with_workflow(user_message: str):
            response = llm.chat(user_message)
            return response
    """
    from traceloop.sdk.tracing.tracing import set_conversation_id

    def generator_step(ctx=None):
        # A conversation has no span of its own. Inherit the caller's current
        # parent and properties on each step, keeping only generator-local values.
        local = {"conversation_id": conversation_id}

        def local_values(current, caller):
            # Compare by identity: context values can be arbitrary user objects.
            # A value already set locally stays local if the caller shares it.
            return {
                key: value
                for key, value in current.items()
                if key != _CONVERSATION_CALLER
                and (value is not caller.get(key) or (key in local and value is local[key]))
            }

        if ctx is not None:
            local = local_values(ctx, context_api.get_current())

        @contextmanager
        def step():
            nonlocal local
            caller = context_api.get_current()
            ctx = context_api.Context({**caller, **local, _CONVERSATION_CALLER: caller})
            token, added = _attach_step(ctx)
            try:
                yield
            finally:
                current = _detach_step(token, added)
                # Closing a span opened before a yield can restore an earlier
                # step's context. Compare against the caller from that step.
                local = local_values(current, current.get(_CONVERSATION_CALLER, caller))

        return step

    def consume(gen, step, *, prime=False):
        # Delegate send, throw and close under the same context as next().
        try:
            if prime:
                # The wrapper consumes this first yield, leaving close(), send()
                # and throw() ready to reach the already suspended generator.
                item = None
            else:
                with step():
                    item = next(gen)
            while True:
                try:
                    value = yield item
                except GeneratorExit:
                    raise
                except BaseException as exc:
                    with step():
                        item = gen.throw(exc)
                else:
                    with step():
                        item = gen.send(value)
        except StopIteration as stop:
            return stop.value
        finally:
            with step():
                gen.close()

    def decorator(fn: F) -> F:
        if inspect.isasyncgenfunction(fn):
            @wraps(fn)
            async def async_gen_wrapper(*args, **kwargs):
                step = generator_step()
                gen = fn(*args, **kwargs)
                try:
                    while True:
                        with step():
                            try:
                                item = await anext(gen)
                            except StopAsyncIteration:
                                return
                        yield item
                finally:
                    with step():
                        await gen.aclose()
            return async_gen_wrapper
        elif inspect.isgeneratorfunction(fn):
            @wraps(fn)
            def gen_wrapper(*args, **kwargs):
                return (yield from consume(fn(*args, **kwargs), generator_step()))
            return gen_wrapper
        elif inspect.iscoroutinefunction(fn):
            @wraps(fn)
            async def async_wrapper(*args, **kwargs):
                token = set_conversation_id(conversation_id)
                try:
                    return await fn(*args, **kwargs)
                finally:
                    _safe_detach(token)
            return async_wrapper
        else:
            @wraps(fn)
            def sync_wrapper(*args, **kwargs):
                token = set_conversation_id(conversation_id)
                try:
                    res = fn(*args, **kwargs)
                    if not isinstance(res, types.GeneratorType):
                        return res
                    # @workflow can return a generator from a plain function.
                    # Capture its context before restoring the caller's.
                    ctx = context_api.get_current()
                finally:
                    _safe_detach(token)
                # @workflow primes its generator for cleanup before the first
                # item. A fresh generator must still reject an initial send(value).
                prime = inspect.getgeneratorstate(res) == inspect.GEN_SUSPENDED
                wrapped = consume(res, generator_step(ctx), prime=prime)
                if prime:
                    next(wrapped)
                return wrapped
            return sync_wrapper

    return decorator


def task(
    name: Optional[str] = None,
    version: Optional[int] = None,
    method_name: Optional[str] = None,
    tlp_span_kind: Optional[TraceloopSpanKindValues] = TraceloopSpanKindValues.TASK,
) -> Callable[[F], F]:
    if method_name is None:
        return entity_method(name=name, version=version, tlp_span_kind=tlp_span_kind)
    else:
        return entity_class(
            name=name,
            version=version,
            method_name=method_name,
            tlp_span_kind=tlp_span_kind,
        )


def workflow(
    name: Optional[str] = None,
    version: Optional[int] = None,
    method_name: Optional[str] = None,
    tlp_span_kind: Optional[TraceloopSpanKindValues] = TraceloopSpanKindValues.WORKFLOW,
) -> Callable[[F], F]:
    if method_name is None:
        return entity_method(name=name, version=version, tlp_span_kind=tlp_span_kind)
    else:
        return entity_class(
            name=name,
            version=version,
            method_name=method_name,
            tlp_span_kind=tlp_span_kind,
        )


def agent(
    name: Optional[str] = None,
    version: Optional[int] = None,
    method_name: Optional[str] = None,
) -> Callable[[F], F]:
    return workflow(
        name=name,
        version=version,
        method_name=method_name,
        tlp_span_kind=TraceloopSpanKindValues.AGENT,
    )


def tool(
    name: Optional[str] = None,
    version: Optional[int] = None,
    method_name: Optional[str] = None,
) -> Callable[[F], F]:
    return task(
        name=name,
        version=version,
        method_name=method_name,
        tlp_span_kind=TraceloopSpanKindValues.TOOL,
    )


# Async Decorators - Deprecated
def atask(
    name: Optional[str] = None,
    version: Optional[int] = None,
    method_name: Optional[str] = None,
    tlp_span_kind: Optional[TraceloopSpanKindValues] = TraceloopSpanKindValues.TASK,
) -> Callable[[F], F]:
    warnings.warn(
        "DeprecationWarning: The @atask decorator will be removed in a future version. "
        "Please migrate to @task for both sync and async operations.",
        DeprecationWarning,
        stacklevel=2,
    )
    if method_name is None:
        return entity_method(name=name, version=version, tlp_span_kind=tlp_span_kind)
    else:
        return entity_class(
            name=name,
            version=version,
            method_name=method_name,
            tlp_span_kind=tlp_span_kind,
        )


def aworkflow(
    name: Optional[str] = None,
    version: Optional[int] = None,
    method_name: Optional[str] = None,
    tlp_span_kind: Optional[TraceloopSpanKindValues] = TraceloopSpanKindValues.WORKFLOW,
) -> Callable[[F], F]:
    warnings.warn(
        "DeprecationWarning: The @aworkflow decorator will be removed in a future version. "
        "Please migrate to @workflow for both sync and async operations.",
        DeprecationWarning,
        stacklevel=2,
    )
    if method_name is None:
        return entity_method(name=name, version=version, tlp_span_kind=tlp_span_kind)
    else:
        return entity_class(
            name=name,
            version=version,
            method_name=method_name,
            tlp_span_kind=tlp_span_kind,
        )


def aagent(
    name: Optional[str] = None,
    version: Optional[int] = None,
    method_name: Optional[str] = None,
) -> Callable[[F], F]:
    warnings.warn(
        "DeprecationWarning: The @aagent decorator will be removed in a future version. "
        "Please migrate to @agent for both sync and async operations.",
        DeprecationWarning,
        stacklevel=2,
    )
    return atask(
        name=name,
        version=version,
        method_name=method_name,
        tlp_span_kind=TraceloopSpanKindValues.AGENT,
    )


def atool(
    name: Optional[str] = None,
    version: Optional[int] = None,
    method_name: Optional[str] = None,
) -> Callable[[F], F]:
    warnings.warn(
        "DeprecationWarning: The @atool decorator will be removed in a future version. "
        "Please migrate to @tool for both sync and async operations.",
        DeprecationWarning,
        stacklevel=2,
    )
    return atask(
        name=name,
        version=version,
        method_name=method_name,
        tlp_span_kind=TraceloopSpanKindValues.TOOL,
    )


def guardrail(
    *guards: Guard,
    input_mapper: InputMapper | None = None,
    on_failure: OnFailureInput | None = None,
    name: str = "",
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """
    Decorator to protect a function with guardrails.

    Works with both sync and async functions.

    Uses the global Traceloop client (from Traceloop.init()).

    Args:
        *guards: Guard functions to run on the output (positional args).
        input_mapper: Function to convert output to guard inputs.
        on_failure: Handler called when any guard fails. Can be:
            - "raise": Raise GuardValidationError (default)
            - "log": Log warning and return result
            - "ignore": Return result silently (shadow mode)
            - Any other string: Return that string as fallback
            - Callable: Custom OnFailureHandler
            - None (defaults to "raise")
        name: Optional name for the guardrail (defaults to function name).

    Example:
        @guardrail(toxicity_guard())
        async def generate_response(prompt: str) -> str:
            return await llm.complete(prompt)

        @guardrail(pii_guard(), toxicity_guard())
        async def safe_generate(prompt: str) -> str:
            return await llm.complete(prompt)

        @guardrail(json_validator_guard(), on_failure="Invalid JSON")
        def generate_json(prompt: str) -> str:
            return llm.complete_sync(prompt)

        # Call directly - guardrail runs automatically
        result = await generate_response("Hello!")
    """
    # Resolve on_failure: None defaults to "raise", strings/callables resolved
    failure_handler = resolve_on_failure(on_failure if on_failure is not None else "raise")

    guards_list = list(guards)

    def decorator(func: Callable[_P, _R]) -> Callable[_P, _R]:
        is_async = asyncio.iscoroutinefunction(func)

        if is_async:
            @wraps(func)
            async def async_wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
                from traceloop.sdk.guardrail import Guardrails

                g = Guardrails(
                    *guards_list,
                    on_failure=failure_handler,
                    name=name or func.__name__,
                )
                return await g.run(
                    func, *args,
                    input_mapper=input_mapper,
                    **kwargs,
                )

            return async_wrapper  # type: ignore[return-value]
        else:
            @wraps(func)
            def sync_wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
                from traceloop.sdk.guardrail import Guardrails

                g = Guardrails(
                    *guards_list,
                    on_failure=failure_handler,
                    name=name or func.__name__,
                )
                # Run async guardrail in event loop for sync functions
                to_run = g.run(
                    asyncio.to_thread, func, *args,
                    input_mapper=input_mapper,
                    **kwargs,
                )

                try:
                    asyncio.get_running_loop()
                    # Inside an existing event loop (Jupyter, Django, etc.)
                    # Run in a separate thread with its own event loop
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                        return pool.submit(asyncio.run, to_run).result()
                except RuntimeError:
                    # No event loop running — safe to use asyncio.run()
                    return asyncio.run(to_run)

            return sync_wrapper  # type: ignore[return-value]

    return decorator
