"""Regression tests for error recording on failed Transformers spans."""

import pytest
import transformers
from opentelemetry.instrumentation.transformers.text_generation_pipeline_wrapper import (
    text_generation_pipeline_wrapper,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode

TO_WRAP = {"span_name": "transformers_text_generation_pipeline.call"}


class DummyPipeline:
    pass


def test_failed_call_records_error_type(
    span_exporter, tracer_provider, monkeypatch
):
    monkeypatch.setattr(
        transformers, "TextGenerationPipeline", DummyPipeline, raising=False
    )
    error = ValueError("pipeline failed")

    def fail(*args, **kwargs):
        raise error

    tracer = tracer_provider.get_tracer(__name__)
    wrapper = text_generation_pipeline_wrapper(tracer, None, TO_WRAP)

    with pytest.raises(ValueError) as raised:
        wrapper(fail, DummyPipeline(), ("hello",), {})

    assert raised.value is error
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "transformers_text_generation_pipeline.call"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "ValueError"
    assert any(event.name == "exception" for event in span.events)
