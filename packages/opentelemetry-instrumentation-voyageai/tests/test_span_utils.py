import json

from opentelemetry.instrumentation.voyageai.span_utils import (
    OPERATION_EMBEDDINGS,
    set_input_content_attributes,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


def test_embed_single_string_is_recorded_as_one_prompt(
    tracer_provider, span_exporter, monkeypatch
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    tracer = tracer_provider.get_tracer(__name__)
    text = "The capital of France is Paris."

    with tracer.start_as_current_span("voyageai.embed") as span:
        set_input_content_attributes(
            span, OPERATION_EMBEDDINGS, {"texts": text}
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    content = spans[0].attributes[
        f"{GenAIAttributes.GEN_AI_PROMPT}.0.content"
    ]
    assert json.loads(content) == [{"type": "text", "text": text}]
