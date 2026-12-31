"""A successful call leaves the span status Unset."""

from opentelemetry.instrumentation.vertexai import _handle_response, handle_streaming_response
from opentelemetry.trace.status import StatusCode
from vertexai.generative_models import GenerationResponse


def _response():
    return GenerationResponse.from_dict(
        {
            "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}}],
            "usage_metadata": {"prompt_token_count": 10, "candidates_token_count": 2},
        }
    )


def test_response_leaves_status_unset(tracer_provider, span_exporter):
    with tracer_provider.get_tracer(__name__).start_as_current_span("generate_content") as span:
        _handle_response(span, None, _response(), "gemini-2.5-flash")

    (finished,) = span_exporter.get_finished_spans()
    assert finished.status.status_code == StatusCode.UNSET


def test_streaming_response_leaves_status_unset(tracer_provider, span_exporter):
    with tracer_provider.get_tracer(__name__).start_as_current_span("generate_content") as span:
        handle_streaming_response(span, None, "gemini-2.5-flash", "ok", _response().usage_metadata)

    (finished,) = span_exporter.get_finished_spans()
    assert finished.status.status_code == StatusCode.UNSET
