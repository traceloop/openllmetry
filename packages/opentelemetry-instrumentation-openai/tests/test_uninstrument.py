"""Regression test: OpenAIInstrumentor.uninstrument() must actually remove wrappers.

Previously _uninstrument called unwrap("module", "Class.method"), a form that
opentelemetry.instrumentation.utils.unwrap silently ignores (it treats the
first arg as a dotted path and getattr(module, "Class.method") never
resolves). Tracing stayed active after uninstrument(), and re-instrumenting
stacked a second wrapper.
"""
import pytest
import wrapt
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.instrumentation.openai import OpenAIInstrumentor
from opentelemetry.instrumentation.openai.shared.config import Config


@pytest.fixture
def restore_session_instrumentation(instrument_legacy, tracer_provider, meter_provider):
    """Restore the session-scoped instrumentation after each test here.

    instrument_legacy is session-scoped and OpenAIInstrumentor is a
    singleton wrapping the SDK classes process-wide, so the
    uninstrument() calls in these tests would otherwise leave every
    later test in this process without spans. Snapshot Config first
    (constructing a bare instrumentor in the tests resets it), then on
    teardown uninstrument and re-instrument with the session providers.
    """
    config_snapshot = {
        name: getattr(Config, name)
        for name in (
            "enrich_assistant",
            "exception_logger",
            "get_common_metrics_attributes",
            "upload_base64_image",
            "enable_trace_context_propagation",
            "use_legacy_attributes",
            "event_logger",
        )
    }
    yield instrument_legacy
    instrument_legacy.uninstrument()
    for name, value in config_snapshot.items():
        setattr(Config, name, value)
    instrument_legacy.instrument(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    )


def _is_wrapped(fn):
    # wrapt 2.x function wrappers derive from BaseObjectProxy (ObjectProxy is
    # only a compatibility subclass of it); wrapt 1.x has no BaseObjectProxy.
    base = getattr(wrapt, "BaseObjectProxy", None) or wrapt.ObjectProxy
    return isinstance(fn, base) and hasattr(fn, "__wrapped__")


def _targets():
    import openai.resources.chat.completions as chat_completions
    import openai.resources.embeddings as embeddings

    targets = [
        (chat_completions.Completions, "create"),
        (chat_completions.AsyncCompletions, "create"),
        (embeddings.Embeddings, "create"),
    ]

    # AsyncEmbeddings and Images are unwrapped unconditionally in
    # _uninstrument; only expect them when the installed SDK provides them.
    if hasattr(embeddings, "AsyncEmbeddings"):
        targets.append((embeddings.AsyncEmbeddings, "create"))
    try:
        import openai.resources.images as images
    except ImportError:
        images = None
    if images is not None and hasattr(images, "Images"):
        targets.append((images.Images, "generate"))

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


def test_uninstrument_removes_wrappers(restore_session_instrumentation):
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


def test_reinstrument_does_not_stack_wrappers(restore_session_instrumentation):
    instrumentor = OpenAIInstrumentor()
    instrumentor.instrument(tracer_provider=TracerProvider())
    try:
        instrumentor.uninstrument()
        instrumentor.instrument(tracer_provider=TracerProvider())

        for cls, method in _targets():
            fn = getattr(cls, method)
            assert _is_wrapped(fn), f"{cls.__name__}.{method} not re-wrapped"
            # a stacked wrapper would itself wrap a proxy
            assert not _is_wrapped(fn.__wrapped__), (
                f"wrappers stacked on re-instrument: {cls.__name__}.{method}"
            )
    finally:
        instrumentor.uninstrument()
