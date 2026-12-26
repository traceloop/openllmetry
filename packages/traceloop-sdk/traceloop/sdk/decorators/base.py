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
from wrapt import ObjectProxy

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


class _PrimedGenerator(ObjectProxy):
    """Prime the span cleanup without accepting a value before the first item."""

    def __init__(self, gen):
        super().__init__(gen)
        self._self_started = False
        next(gen)

    def __iter__(self):
        return self

    def __next__(self):
        return self.send(None)

    def send(self, value, /):
        if not self._self_started and value is not None and self.gi_frame is not None:
            raise TypeError("can't send non-None value to a just-started generator")
        self._self_started = True
        return self.__wrapped__.send(value)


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
        # Enter the finally block even if the caller closes before the first item.
        resume = res.send
        value = yield
        while True:
            token, added = _attach_step(gen_ctx)
            try:
                item = resume(value)
            except StopIteration as stop:
                return stop.value
            finally:
                gen_ctx = _detach_step(token, added)
            try:
                value = yield item
                resume = res.send
            except BaseException as exc:
                # Forward GeneratorExit too. Python rejects a yield during close(), but allows it during throw().
                resume, value = res.throw, exc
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
) -> Callable[[F], F]:
    def decorate(fn: F) -> F:
        is_async = _is_async_method(fn)
        entity_name = name or fn.__qualname__
        if is_async:
            if inspect.isasyncgenfunction(fn):

                @wraps(fn)
                async def async_gen_wrap(*args: Any, **kwargs: Any) -> Any:
                    inner = fn(*args, **kwargs)
                    span = None
                    if TracerWrapper.verify_initialized():
                        span, _, ctx_tokens = _setup_span(entity_name, tlp_span_kind, version)
                        _handle_span_input(span, args, kwargs, cls=JSONEncoder)
                        gen_ctx = context_api.get_current()
                        _detach_tokens(ctx_tokens)

                    async def step(operation):
                        nonlocal gen_ctx
                        if span is None:
                            return await operation
                        token, added = _attach_step(gen_ctx)
                        try:
                            return await operation
                        except StopAsyncIteration:
                            raise
                        except Exception as exc:
                            _record_error(span, exc)
                            raise
                        finally:
                            gen_ctx = _detach_step(token, added)

                    # An async for loop would discard asend values and athrow exceptions.
                    resume, value = inner.asend, None
                    try:
                        while True:
                            try:
                                item = await step(resume(value))
                            except StopAsyncIteration:
                                return
                            try:
                                value = yield item
                                resume = inner.asend
                            except BaseException as exc:
                                resume, value = inner.athrow, exc
                    finally:
                        try:
                            await step(inner.aclose())
                        finally:
                            if span is not None:
                                span.end()

                return cast(F, async_gen_wrap)
            else:

                @wraps(fn)
                async def async_wrap(*args: Any, **kwargs: Any) -> Any:
                    if not TracerWrapper.verify_initialized():
                        return await fn(*args, **kwargs)

                    span, ctx, ctx_tokens = _setup_span(
                        entity_name, tlp_span_kind, version
                    )
                    _handle_span_input(span, args, kwargs, cls=JSONEncoder)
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
                _handle_span_input(span, args, kwargs, cls=JSONEncoder)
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
                    return _PrimedGenerator(_handle_generator(span, gen_ctx, res))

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
        method = getattr(cls, method_name)
        setattr(
            cls,
            method_name,
            entity_method(name=task_name, version=version, tlp_span_kind=tlp_span_kind)(
                method
            ),
        )
        return cls

    return decorator
