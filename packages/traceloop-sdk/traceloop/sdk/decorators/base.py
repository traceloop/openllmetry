import json
from functools import wraps
import os
from typing import (
    TypeVar,
    Optional,
    Callable,
    Any,
    cast,
)
import inspect
import warnings
import types

from opentelemetry import trace
from opentelemetry.trace.status import Status, StatusCode
from opentelemetry import context as context_api
from opentelemetry.semconv_ai import (
    SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY,
    SpanAttributes,
    TraceloopSpanKindValues,
)
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_TOOL_NAME,
)

from traceloop.sdk.tracing import get_tracer, set_workflow_name, set_agent_name
from traceloop.sdk.tracing.tracing import (
    TracerWrapper,
    set_entity_path,
    get_chained_entity_path,
)
from traceloop.sdk.utils import camel_to_snake
from traceloop.sdk.utils.json_encoder import JSONEncoder

F = TypeVar("F", bound=Callable[..., Any])


def _truncate_json_if_needed(json_str: str) -> str:
    """
    Truncate JSON string if it exceeds OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT;
    truncation may yield an invalid JSON string, which is expected for logging purposes.
    """
    limit_str = os.getenv("OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT")
    if limit_str:
        try:
            limit = int(limit_str)
            if limit > 0 and len(json_str) > limit:
                return json_str[:limit]
        except ValueError:
            pass
    return json_str


# Async Decorators - Deprecated


def aentity_method(
    name: Optional[str] = None,
    version: Optional[int] = None,
    tlp_span_kind: Optional[TraceloopSpanKindValues] = TraceloopSpanKindValues.TASK,
):
    warnings.warn(
        "DeprecationWarning: The @aentity_method function will be removed in a future version. "
        "Please migrate to @entity_method for both sync and async operations.",
        DeprecationWarning,
        stacklevel=2,
    )

    return entity_method(
        name=name,
        version=version,
        tlp_span_kind=tlp_span_kind,
    )


def aentity_class(
    name: Optional[str],
    version: Optional[int],
    method_name: str,
    tlp_span_kind: Optional[TraceloopSpanKindValues] = TraceloopSpanKindValues.TASK,
):
    warnings.warn(
        "DeprecationWarning: The @aentity_class function will be removed in a future version. "
        "Please migrate to @entity_class for both sync and async operations.",
        DeprecationWarning,
        stacklevel=2,
    )

    return entity_class(
        name=name,
        version=version,
        method_name=method_name,
        tlp_span_kind=tlp_span_kind,
    )


def _safe_detach(token) -> None:
    """Detach a context token, ignoring the "created in a different Context" error.

    OTel stores context in ``contextvars``, which are copied per asyncio-task /
    thread (PEP 567). When a decorated generator or coroutine resumes on a
    different task/thread than the one that attached the token, ``detach`` raises
    a ``ValueError``. The stale token is harmless to skip, so we swallow that
    failure while still detaching in the common case.
    See https://github.com/open-telemetry/opentelemetry-python/issues/2606
    """
    if token is None:
        return
    try:
        context_api.detach(token)
    except Exception:
        pass


def _detach_tokens(ctx_tokens) -> None:
    """Detach the (name, span, path) tokens in reverse (LIFO) attach order.

    OTel context is a stack: the name token is attached first (bottom) and the
    path token last (top), so we detach path -> span -> name. Detaching out of
    order makes OTel complain the token "was created in a different Context".
    """
    name_token, ctx_token, path_token = ctx_tokens
    _safe_detach(path_token)
    _safe_detach(ctx_token)
    _safe_detach(name_token)


# Suppression the caller sets between generator steps must reach the next step.
_SUPPRESSION_KEYS = (
    context_api._SUPPRESS_INSTRUMENTATION_KEY,
    SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY,
)


def _attach_step(gen_ctx):
    """Attach a generator's own context for one step.

    Any suppression flag the caller has set since the generator was created is
    added, so a step the caller suppresses stays suppressed. Returns the detach
    token and the flags added, for ``_detach_step``.
    """
    added = {}
    step_ctx = gen_ctx
    for key in _SUPPRESSION_KEYS:
        value = context_api.get_value(key)
        original = context_api.get_value(key, gen_ctx)
        if value and not original:
            added[key] = (value, original)
            step_ctx = context_api.set_value(key, value, step_ctx)
    return context_api.attach(step_ctx), added


def _detach_step(token, added):
    """Detach a step and return the generator's context for its next step.

    That context keeps whatever the body attached during the step (a span left
    open across the ``yield``, association properties), without the caller's
    suppression flags that ``_attach_step`` added.
    """
    gen_ctx = context_api.get_current()
    for key, (value, original) in added.items():
        if context_api.get_value(key, gen_ctx) is value:
            gen_ctx = context_api.set_value(key, original, gen_ctx)
    _safe_detach(token)
    return gen_ctx


def _record_error(span, e):
    span.set_status(Status(StatusCode.ERROR, str(e)))
    span.record_exception(e)


def _handle_generator(span, gen_ctx, res):
    """Drive the wrapped sync generator one step at a time inside its own context.

    ``gen_ctx`` starts as the entity's context (its span, agent/workflow name and
    entity path). It is attached only while ``res`` runs, and detached before
    each item is handed back to the caller. Holding it attached across a
    ``yield`` leaks it: a generator closed or dropped before its first item never
    runs a ``finally``, and two generators consumed in turn detach out of order
    and bring back the first one's name. Attaching per step also keeps working
    when each ``next()`` runs in a fresh context copy (e.g. Starlette's
    ``iterate_in_threadpool``), because attach and detach happen in the same copy.

    The context current at the end of a step becomes ``gen_ctx`` for the next
    one, so whatever the body attached is still there when it resumes.
    """
    try:
        # sync_wrap advances past this bare yield before returning the generator,
        # so closing or dropping it before the first item still runs the finally
        # below and ends the span. No user code runs before the first next().
        yield
        while True:
            token, added = _attach_step(gen_ctx)
            try:
                item = next(res)
            except StopIteration as stop:
                return stop.value
            finally:
                gen_ctx = _detach_step(token, added)
            yield item
    except Exception as e:
        _record_error(span, e)
        raise
    finally:
        # Close the wrapped generator before ending the span, so its own cleanup
        # (a `finally` or `with` block) runs inside the entity's span and context.
        # It is a no-op if the generator is already exhausted or failed.
        token, added = _attach_step(gen_ctx)
        try:
            res.close()
        except Exception as e:
            _record_error(span, e)
            raise
        finally:
            _detach_step(token, added)
            span.end()


async def _ahandle_generator(span, gen_ctx, res):
    """Async version of ``_handle_generator``.

    Async generators share their task's context, so holding the entity context
    across a ``yield`` would let two generators stepped in turn in one task see
    each other's names and detach out of order.
    """
    try:
        while True:
            token, added = _attach_step(gen_ctx)
            try:
                item = await res.__anext__()
            except StopAsyncIteration:
                return
            finally:
                gen_ctx = _detach_step(token, added)
            yield item
    except Exception as e:
        _record_error(span, e)
        raise
    finally:
        # Close the wrapped generator first, so its own cleanup runs inside the
        # entity's span and context rather than whenever it is finalized.
        token, added = _attach_step(gen_ctx)
        try:
            await res.aclose()
        except Exception as e:
            _record_error(span, e)
            raise
        finally:
            _detach_step(token, added)
            span.end()


def _should_send_prompts():
    return (
        os.getenv("TRACELOOP_TRACE_CONTENT") or "true"
    ).lower() == "true" or context_api.get_value("override_enable_content_tracing")


# Unified Decorators : handles both sync and async operations


def _is_async_method(fn):
    # check if co-routine function or async generator( example : using async & yield)
    return inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn)


def _setup_span(entity_name, tlp_span_kind, version):
    """Sets up the OpenTelemetry span and context.

    Returns the span, the span context, and a ``(name_token, ctx_token,
    path_token)`` tuple ordered oldest-first. ``_cleanup_span`` detaches these in
    reverse, so the entity name/path we attach here is scoped to the decorated
    function and does not leak onto sibling or parent spans.
    """
    # Attached first (bottom of the stack), detached last. If we don't detach it
    # later, the agent/workflow name sticks on the context for the rest of the trace.
    name_token = None
    if tlp_span_kind == TraceloopSpanKindValues.WORKFLOW:
        name_token = set_workflow_name(entity_name)
    elif tlp_span_kind == TraceloopSpanKindValues.AGENT:
        name_token = set_agent_name(entity_name)

    span_name = f"{entity_name}.{tlp_span_kind.value}"

    path_token = None
    with get_tracer() as tracer:
        span = tracer.start_span(span_name)
        ctx = trace.set_span_in_context(span)
        ctx_token = context_api.attach(ctx)

        if tlp_span_kind in [
            TraceloopSpanKindValues.TASK,
            TraceloopSpanKindValues.TOOL,
        ]:
            entity_path = get_chained_entity_path(entity_name)
            path_token = set_entity_path(entity_path)

        span.set_attribute(SpanAttributes.TRACELOOP_SPAN_KIND, tlp_span_kind.value)
        span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_NAME, entity_name)
        if tlp_span_kind == TraceloopSpanKindValues.TOOL:
            span.set_attribute(GEN_AI_TOOL_NAME, entity_name)
        if version:
            span.set_attribute(SpanAttributes.TRACELOOP_ENTITY_VERSION, version)

    # Ordered oldest-first (attach order); cleanup detaches in reverse.
    ctx_tokens = (name_token, ctx_token, path_token)
    return span, ctx, ctx_tokens


def _handle_span_input(span, args, kwargs, cls=None):
    """Handles entity input logging in JSON for both sync and async functions"""
    try:
        if _should_send_prompts():
            json_input = json.dumps(
                {"args": args, "kwargs": kwargs}, **({"cls": cls} if cls else {})
            )
            truncated_json = _truncate_json_if_needed(json_input)
            span.set_attribute(
                SpanAttributes.TRACELOOP_ENTITY_INPUT,
                truncated_json,
            )
    # JSONEncoder calls the object's own to_json()/dict()/json(), which can raise
    # anything; json.dumps itself raises ValueError on circular references.
    except Exception:
        pass


def _handle_span_output(span, res, cls=None):
    """Handles entity output logging in JSON for both sync and async functions"""
    try:
        if _should_send_prompts():
            json_output = json.dumps(res, **({"cls": cls} if cls else {}))
            truncated_json = _truncate_json_if_needed(json_output)
            span.set_attribute(
                SpanAttributes.TRACELOOP_ENTITY_OUTPUT,
                truncated_json,
            )
    except Exception:
        pass


def _cleanup_span(span, ctx_tokens):
    """End the span and detach all context tokens (name, span, path) in LIFO order."""
    span.end()
    _detach_tokens(ctx_tokens)


def entity_method(
    name: Optional[str] = None,
    version: Optional[int] = None,
    tlp_span_kind: Optional[TraceloopSpanKindValues] = TraceloopSpanKindValues.TASK,
    *,
    _is_classmethod: bool = False,
) -> Callable[[F], F]:
    def record_input(span, args, kwargs):
        # The implicit class was never part of a bound class method's trace input.
        _handle_span_input(span, args[1:] if _is_classmethod else args, kwargs, cls=JSONEncoder)

    def decorate(fn: F) -> F:
        is_async = _is_async_method(fn)
        entity_name = name or fn.__qualname__
        if is_async:
            if inspect.isasyncgenfunction(fn):

                @wraps(fn)
                async def async_gen_wrap(*args: Any, **kwargs: Any) -> Any:
                    if not TracerWrapper.verify_initialized():
                        async for item in fn(*args, **kwargs):
                            yield item
                        return

                    span, ctx, ctx_tokens = _setup_span(
                        entity_name, tlp_span_kind, version
                    )
                    record_input(span, args, kwargs)
                    # Restore the caller's context now; _ahandle_generator attaches
                    # the entity context only while each step runs.
                    gen_ctx = context_api.get_current()
                    _detach_tokens(ctx_tokens)
                    # Delegating with `async for` does not propagate close, so the
                    # inner generator's finally (close the user's generator, end the
                    # span) would only run whenever it happens to be finalized.
                    # Closing it explicitly ties that cleanup to this wrapper's own
                    # close.
                    #
                    # Abandoning an async generator (`break` without `aclose`) defers
                    # that cleanup to the event loop's finalizer, so the span ends
                    # late. The name does not leak: nothing stays attached to the
                    # caller's context between steps. Callers who exit early should
                    # use `contextlib.aclosing()` for deterministic cleanup.
                    inner = _ahandle_generator(span, gen_ctx, fn(*args, **kwargs))
                    try:
                        async for item in inner:
                            yield item
                    finally:
                        await inner.aclose()

                return cast(F, async_gen_wrap)
            else:

                @wraps(fn)
                async def async_wrap(*args: Any, **kwargs: Any) -> Any:
                    if not TracerWrapper.verify_initialized():
                        return await fn(*args, **kwargs)

                    span, ctx, ctx_tokens = _setup_span(
                        entity_name, tlp_span_kind, version
                    )
                    record_input(span, args, kwargs)
                    try:
                        res = await fn(*args, **kwargs)
                        _handle_span_output(span, res, cls=JSONEncoder)
                        return res
                    except Exception as e:
                        span.set_status(Status(StatusCode.ERROR, str(e)))
                        span.record_exception(e)
                        raise
                    finally:
                        _cleanup_span(span, ctx_tokens)

                return cast(F, async_wrap)
        else:

            @wraps(fn)
            def sync_wrap(*args: Any, **kwargs: Any) -> Any:
                if not TracerWrapper.verify_initialized():
                    return fn(*args, **kwargs)

                span, ctx, ctx_tokens = _setup_span(entity_name, tlp_span_kind, version)
                record_input(span, args, kwargs)
                try:
                    res = fn(*args, **kwargs)
                except Exception as e:
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    span.record_exception(e)
                    _cleanup_span(span, ctx_tokens)
                    raise

                # The span is ended by the generator. Restore the caller's context
                # now; the generator re-attaches the entity context per step.
                if isinstance(res, types.GeneratorType):
                    gen_ctx = context_api.get_current()
                    _detach_tokens(ctx_tokens)
                    gen = _handle_generator(span, gen_ctx, res)
                    next(gen)  # run to the priming yield, see _handle_generator
                    return gen

                _handle_span_output(span, res, cls=JSONEncoder)
                _cleanup_span(span, ctx_tokens)
                return res

            return cast(F, sync_wrap)

    return decorate


def entity_class(
    name: Optional[str],
    version: Optional[int],
    method_name: str,
    tlp_span_kind: Optional[TraceloopSpanKindValues] = TraceloopSpanKindValues.TASK,
):
    def decorator(cls):
        task_name = name if name else camel_to_snake(cls.__qualname__)
        # Only rebuild built-in descriptors from the class hierarchy. Metaclass
        # methods and custom descriptors need their own binding behavior.
        descriptor = next(
            (vars(base)[method_name] for base in cls.__mro__ if method_name in vars(base)),
            None,
        )
        descriptor_type = type(descriptor)
        resolved = getattr(cls, method_name)
        # A nested descriptor can supply its own binding instead of a bound method.
        is_classmethod = (
            descriptor_type is classmethod
            and inspect.ismethod(resolved)
            and resolved.__self__ is cls
            and resolved.__func__ is descriptor.__func__
        )
        wrap = entity_method(
            name=task_name,
            version=version,
            tlp_span_kind=tlp_span_kind,
            _is_classmethod=is_classmethod,
        )
        if descriptor_type is staticmethod or is_classmethod:
            method = descriptor_type(wrap(descriptor.__func__))
        else:
            method = wrap(resolved)
        setattr(cls, method_name, method)
        return cls

    return decorator
