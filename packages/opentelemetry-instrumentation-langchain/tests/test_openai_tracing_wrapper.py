from types import SimpleNamespace

from opentelemetry.instrumentation.langchain import _OpenAITracingWrapper


def _valid_span():
    from opentelemetry.sdk.trace import TracerProvider

    return TracerProvider().get_tracer("test").start_span("s")


def _call(extra_headers, **extra):
    handler = SimpleNamespace(spans={"run-1": SimpleNamespace(span=_valid_span())})
    wrapper = _OpenAITracingWrapper(handler)
    seen = {}

    def wrapped(*args, **kwargs):
        seen.update(kwargs)
        return "ok"

    kwargs = {"run_manager": SimpleNamespace(run_id="run-1"), **extra}
    if extra_headers is not _MISSING:
        kwargs["extra_headers"] = extra_headers
    assert wrapper(wrapped, None, (), kwargs) == "ok"
    return seen


_MISSING = object()


def test_does_not_mutate_callers_extra_headers():
    caller_headers = {"X-Custom": "1"}
    seen = _call(caller_headers)

    assert caller_headers == {"X-Custom": "1"}
    assert seen["extra_headers"]["X-Custom"] == "1"
    assert "traceparent" in seen["extra_headers"]


def test_explicit_none_extra_headers():
    seen = _call(None)
    assert "traceparent" in seen["extra_headers"]


def test_missing_extra_headers():
    seen = _call(_MISSING)
    assert "traceparent" in seen["extra_headers"]
