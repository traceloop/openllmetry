"""Text model responses record their completion text and response model."""

from types import SimpleNamespace
from unittest.mock import Mock

from opentelemetry.instrumentation.vertexai import _awrap, _handle_response, _wrap
from opentelemetry.instrumentation.vertexai.config import Config
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as GenAIAttributes
from vertexai.generative_models import GenerationResponse
from vertexai.language_models import TextGenerationResponse


def _predict_response():
    """What `TextGenerationModel.predict` returns: text, and no usage or candidates."""
    return TextGenerationResponse(text="ok", _prediction_response=None)


def _model():
    return SimpleNamespace(_model_id="text-bison")


def test_predict_response_records_completion_text_and_model(tracer_provider, span_exporter):
    tracer = tracer_provider.get_tracer(__name__)
    wrapper = _wrap(tracer, None, {"span_name": "vertexai.predict"})

    response = wrapper(lambda *args, **kwargs: _predict_response(), _model(), (), {})

    assert response.text == "ok"
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content"] == "ok"
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "text-bison"


async def test_predict_async_response_records_completion_text_and_model(
    tracer_provider, span_exporter
):
    tracer = tracer_provider.get_tracer(__name__)
    wrapper = _awrap(tracer, None, {"span_name": "vertexai.predict_async"})

    async def predict_async(*args, **kwargs):
        return _predict_response()

    response = await wrapper(predict_async, _model(), (), {})

    assert response.text == "ok"
    (span,) = span_exporter.get_finished_spans()
    assert span.attributes[f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content"] == "ok"
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "text-bison"


def test_a_blocked_response_without_candidates_does_not_report_an_error(
    tracer_provider, span_exporter
):
    """An empty candidate list reads no text, and must not reach exception_logger."""
    exception_logger = Mock()
    Config.exception_logger = exception_logger
    tracer = tracer_provider.get_tracer(__name__)
    response = GenerationResponse.from_dict(
        {"candidates": [], "usage_metadata": {"prompt_token_count": 1}}
    )
    span = tracer.start_span("vertexai.generate_content")
    try:
        _handle_response(span, None, response, "gemini-2.5-flash")
    finally:
        Config.exception_logger = None
    span.end()

    exception_logger.assert_not_called()
    (finished,) = span_exporter.get_finished_spans()
    assert finished.attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "gemini-2.5-flash"
