import openai
from opentelemetry.instrumentation.openai.shared import propagate_trace_context
from opentelemetry.sdk.trace import TracerProvider


def _span():
    return TracerProvider().get_tracer(__name__).start_span("openai.chat")


def test_propagate_trace_context_does_not_mutate_callers_headers():
    span = _span()
    caller_headers = {"x-custom": "1"}
    kwargs = {"extra_headers": caller_headers}

    propagate_trace_context(span, kwargs)

    assert "traceparent" in kwargs["extra_headers"]
    assert kwargs["extra_headers"]["x-custom"] == "1"
    assert caller_headers == {"x-custom": "1"}


def test_propagate_trace_context_handles_none_extra_headers():
    span = _span()
    kwargs = {"extra_headers": None}

    propagate_trace_context(span, kwargs)

    assert "traceparent" in kwargs["extra_headers"]


def test_propagate_trace_context_handles_not_given_extra_headers():
    span = _span()
    kwargs = {"extra_headers": openai.NOT_GIVEN}

    propagate_trace_context(span, kwargs)

    assert "traceparent" in kwargs["extra_headers"]
