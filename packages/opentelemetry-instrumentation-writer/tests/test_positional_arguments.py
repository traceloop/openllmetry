"""Arguments passed positionally must still reach the span attributes."""

from opentelemetry.instrumentation.writer import _wrap
from opentelemetry.semconv_ai import SpanAttributes


def call_wrapped(tracer_provider, method, span_name, target, args, kwargs=None):
    tracer = tracer_provider.get_tracer(__name__)
    wrapper = _wrap(tracer, None, None, None, None, None, {"method": method, "span_name": span_name})
    return wrapper(target, None, args, kwargs or {})


def test_chat_records_model_and_prompts_passed_positionally(tracer_provider, span_exporter):
    def chat(model, messages, *, stream=False, **kwargs):
        return None

    call_wrapped(
        tracer_provider,
        "chat",
        "writerai.chat",
        chat,
        ("palmyra-x4", [{"role": "user", "content": "Tell me a joke"}]),
    )

    span = next(s for s in span_exporter.get_finished_spans() if s.name == "writerai.chat")
    assert span.attributes.get(SpanAttributes.LLM_REQUEST_MODEL) == "palmyra-x4"
    assert span.attributes.get(f"{SpanAttributes.LLM_PROMPTS}.0.content") == "Tell me a joke"


def test_chat_still_records_keyword_arguments(tracer_provider, span_exporter):
    def chat(model, messages, *, stream=False, **kwargs):
        return None

    call_wrapped(
        tracer_provider,
        "chat",
        "writerai.chat",
        chat,
        (),
        {"model": "palmyra-x4", "messages": [{"role": "user", "content": "Tell me a joke"}]},
    )

    span = next(s for s in span_exporter.get_finished_spans() if s.name == "writerai.chat")
    assert span.attributes.get(SpanAttributes.LLM_REQUEST_MODEL) == "palmyra-x4"
    assert span.attributes.get(f"{SpanAttributes.LLM_PROMPTS}.0.content") == "Tell me a joke"
