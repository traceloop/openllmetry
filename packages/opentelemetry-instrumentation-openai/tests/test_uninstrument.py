"""Regression test: OpenAIInstrumentor.uninstrument() must actually remove wrappers.

Previously _uninstrument called unwrap("module", "Class.method"), a form that
opentelemetry.instrumentation.utils.unwrap silently ignores (it treats the
first arg as a dotted path and getattr(module, "Class.method") never
resolves). Tracing stayed active after uninstrument(), and re-instrumenting
stacked a second wrapper.
"""
import wrapt
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.instrumentation.openai import OpenAIInstrumentor


def _is_wrapped(fn):
    # wrapt.ObjectProxy is available across the supported wrapt 1.x/2.x range;
    # wrapt.BaseObjectProxy is not present in wrapt 1.x.
    return isinstance(fn, wrapt.ObjectProxy) and hasattr(fn, "__wrapped__")


def _targets():
    import openai.resources.chat.completions as chat_completions
    import openai.resources.embeddings as embeddings

    targets = [
        (chat_completions.Completions, "create"),
        (chat_completions.AsyncCompletions, "create"),
        (embeddings.Embeddings, "create"),
    ]

    # Completions.parse only exists on newer OpenAI SDKs, and _instrument
    # wraps it optionally via _try_wrap, so only expect it when present.
    if hasattr(chat_completions.Completions, "parse"):
        targets.append((chat_completions.Completions, "parse"))
    if hasattr(chat_completions.AsyncCompletions, "parse"):
        targets.append((chat_completions.AsyncCompletions, "parse"))

    # Responses is likewise optional in _instrument, so only expect it
    # when the installed SDK actually provides it.
    try:
        import openai.resources.responses as responses
    except ImportError:
        responses = None
    if responses is not None and hasattr(responses, "Responses"):
        targets.append((responses.Responses, "create"))

    return targets


def test_uninstrument_removes_wrappers():
    instrumentor = OpenAIInstrumentor()
    instrumentor.instrument(tracer_provider=TracerProvider())
    try:
        for cls, method in _targets():
            assert _is_wrapped(getattr(cls, method)), f"{cls.__name__}.{method} not wrapped"

        instrumentor.uninstrument()

        for cls, method in _targets():
            assert not _is_wrapped(getattr(cls, method)), (
                f"{cls.__name__}.{method} still wrapped after uninstrument()"
            )
    finally:
        # never leave wrappers behind for other tests
        instrumentor.uninstrument()


def test_reinstrument_does_not_stack_wrappers():
    instrumentor = OpenAIInstrumentor()
    instrumentor.instrument(tracer_provider=TracerProvider())
    try:
        instrumentor.uninstrument()
        instrumentor.instrument(tracer_provider=TracerProvider())

        import openai.resources.chat.completions as chat_completions

        fn = chat_completions.Completions.create
        assert _is_wrapped(fn)
        # a stacked wrapper would itself wrap a proxy
        assert not _is_wrapped(fn.__wrapped__), "wrappers stacked on re-instrument"
    finally:
        instrumentor.uninstrument()
