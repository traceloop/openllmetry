import threading
from unittest.mock import MagicMock

from opentelemetry.instrumentation.replicate.config import Config
from opentelemetry.instrumentation.replicate.event_emitter import emit_choice_events
from opentelemetry.instrumentation.replicate.span_utils import set_response_attributes
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


class _FileOutput:
    """Stands in for replicate.helpers.FileOutput: holds a client and prints as its URL."""

    def __init__(self, url):
        self.url = url
        self._client_lock = threading.RLock()

    def __str__(self):
        return self.url


def test_choice_events_record_file_output_urls(monkeypatch):
    monkeypatch.setattr(Config, "use_legacy_attributes", False)
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    event_logger = MagicMock()

    emit_choice_events(
        [_FileOutput("https://replicate.delivery/a.png"), _FileOutput("https://replicate.delivery/b.png")],
        event_logger,
    )

    bodies = [call.args[0].body for call in event_logger.emit.call_args_list]
    assert [body["message"]["content"] for body in bodies] == [
        "https://replicate.delivery/a.png",
        "https://replicate.delivery/b.png",
    ]


def test_completion_attributes_record_file_output_urls(monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    span = MagicMock()

    set_response_attributes(span, [_FileOutput("https://replicate.delivery/a.png")])

    span.set_attribute.assert_called_once_with(
        f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content", "https://replicate.delivery/a.png"
    )


def test_choice_event_keeps_structured_prediction_output(monkeypatch):
    from replicate.prediction import Prediction

    monkeypatch.setattr(Config, "use_legacy_attributes", False)
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    event_logger = MagicMock()
    prediction = MagicMock(spec=Prediction)
    prediction.output = ["a", {"image": _FileOutput("https://replicate.delivery/a.png")}]

    emit_choice_events(prediction, event_logger)

    (call,) = event_logger.emit.call_args_list
    assert call.args[0].body["message"]["content"] == [
        "a",
        {"image": "https://replicate.delivery/a.png"},
    ]


def test_completion_attributes_record_structured_items_as_strings(monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    span = MagicMock()

    set_response_attributes(span, [{"image": _FileOutput("https://replicate.delivery/a.png")}])

    span.set_attribute.assert_called_once_with(
        f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content",
        '{"image": "https://replicate.delivery/a.png"}',
    )


def test_completion_attributes_keep_primitive_arrays(monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    span = MagicMock()

    set_response_attributes(span, [["red", "blue"]])

    span.set_attribute.assert_called_once_with(
        f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content", ["red", "blue"]
    )
