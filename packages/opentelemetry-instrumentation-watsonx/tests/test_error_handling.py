"""Error-path tests for the watsonx instrumentation.

A failing ``generate`` / ``generate_text_stream`` call must still export a span
with ``ERROR`` status, an ``exception`` event and the ``error.type`` attribute,
and the original exception must propagate unchanged.

The watsonx SDKs are not part of the locked test dependencies (``install`` runs
``uv sync --all-groups`` and the SDKs only live in the ``instruments`` extra),
so these tests stub the module paths the instrumentor wraps instead of
installing ``ibm-watsonx-ai`` / ``ibm-watson-machine-learning``.
"""

import sys
import types

import pytest
from opentelemetry.instrumentation.watsonx import WatsonxInstrumentor
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace.status import StatusCode

ERROR_MESSAGE = "Request failed: invalid apikey"


def _raising_model_inference():
    class ModelInference:
        """Stub of the watsonx SDK model client."""

        model_id = "google/flan-ul2"
        params = {}
        stream_fails_mid_iteration = False

        def __init__(self, *args, **kwargs):
            pass

        def generate(self, *args, **kwargs):
            raise RuntimeError(ERROR_MESSAGE)

        def generate_text_stream(self, *args, **kwargs):
            if not self.stream_fails_mid_iteration:
                raise RuntimeError(ERROR_MESSAGE)
            return self._failing_chunks()

        def _failing_chunks(self):
            yield {
                "model_id": self.model_id,
                "results": [
                    {
                        "generated_text": "Hel",
                        "input_token_count": 3,
                        "generated_token_count": 1,
                        "stop_reason": None,
                    }
                ],
            }
            raise RuntimeError(ERROR_MESSAGE)

        def get_details(self, *args, **kwargs):
            raise RuntimeError(ERROR_MESSAGE)

    return ModelInference


def _stub_module(name, **attributes):
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


@pytest.fixture
def raising_model_inference(monkeypatch):
    # Another fixture (e.g. tests/metrics/conftest.py) may already have instrumented the
    # real SDK classes. BaseInstrumentor would then short-circuit on the next instrument()
    # call and leave our stubs unwrapped, so drop any existing instrumentation first.
    WatsonxInstrumentor().uninstrument()

    # One class per wrapped module path: sharing a class would double-wrap it.
    model_inference = _raising_model_inference()
    legacy_model_inference = _raising_model_inference()

    modern_foundation_models = _stub_module(
        "ibm_watsonx_ai.foundation_models", ModelInference=model_inference
    )
    legacy_inference = _stub_module(
        "ibm_watson_machine_learning.foundation_models.inference",
        ModelInference=legacy_model_inference,
    )
    legacy_foundation_models = _stub_module(
        "ibm_watson_machine_learning.foundation_models",
        inference=legacy_inference,
    )

    modules = {
        "ibm_watsonx_ai": _stub_module(
            "ibm_watsonx_ai", foundation_models=modern_foundation_models
        ),
        "ibm_watsonx_ai.foundation_models": modern_foundation_models,
        "ibm_watson_machine_learning": _stub_module(
            "ibm_watson_machine_learning",
            foundation_models=legacy_foundation_models,
        ),
        "ibm_watson_machine_learning.foundation_models": legacy_foundation_models,
        "ibm_watson_machine_learning.foundation_models.inference": legacy_inference,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    return model_inference


@pytest.fixture
def exporter(raising_model_inference, monkeypatch):
    # The SDKs are stubbed above, so skip the instrumentation dependency gate.
    monkeypatch.setattr(
        WatsonxInstrumentor, "instrumentation_dependencies", lambda self: ()
    )

    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

    instrumentor = WatsonxInstrumentor()
    instrumentor.instrument(tracer_provider=tracer_provider)
    try:
        yield span_exporter
    finally:
        instrumentor.uninstrument()


def _error_span(span_exporter, name):
    spans = [span for span in span_exporter.get_finished_spans() if span.name == name]
    assert len(spans) == 1, f"expected one finished {name} span, got {len(spans)}"
    return spans[0]


def _assert_error_span(span):
    assert span.status.status_code == StatusCode.ERROR
    assert span.attributes.get("error.type") == "RuntimeError"
    events = [event for event in span.events if event.name == "exception"]
    assert len(events) == 1
    assert ERROR_MESSAGE in events[0].attributes["exception.message"]


def test_generate_error_sets_span_status(exporter, raising_model_inference):
    with pytest.raises(RuntimeError, match=ERROR_MESSAGE):
        raising_model_inference().generate("Tell me a joke")

    _assert_error_span(_error_span(exporter, "watsonx.generate"))


def test_generate_text_stream_error_sets_span_status(exporter, raising_model_inference):
    with pytest.raises(RuntimeError, match=ERROR_MESSAGE):
        raising_model_inference().generate_text_stream("Tell me a joke")

    _assert_error_span(_error_span(exporter, "watsonx.generate_text_stream"))


def test_error_withholds_exception_content_when_capture_is_off(
    exporter, raising_model_inference, monkeypatch
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "False")

    with pytest.raises(RuntimeError):
        raising_model_inference().generate("Tell me a joke")

    span = _error_span(exporter, "watsonx.generate")
    event = [event for event in span.events if event.name == "exception"][0]
    # The provider's error text can quote the request back: withheld when off...
    assert event.attributes["exception.message"] == ""
    assert ERROR_MESSAGE not in event.attributes["exception.stacktrace"]
    # ...while the debugging essentials stay.
    assert event.attributes["exception.type"] == "RuntimeError"
    assert event.attributes["exception.escaped"] in (True, "True")
    assert 'File "' in event.attributes["exception.stacktrace"]
    assert span.attributes.get("error.type") == "RuntimeError"
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description is None


def test_generate_text_stream_failure_during_iteration_sets_span_status(
    exporter, raising_model_inference
):
    raising_model_inference.stream_fails_mid_iteration = True
    stream = raising_model_inference().generate_text_stream("Tell me a joke")

    # The wrapper forces `raw_response=True` on the SDK call but keeps yielding
    # generated text to the caller, so the first chunk is the text itself.
    assert next(iter(stream)) == "Hel"

    with pytest.raises(RuntimeError, match=ERROR_MESSAGE):
        for _ in stream:
            pass

    _assert_error_span(_error_span(exporter, "watsonx.generate_text_stream"))


class _FailingSpanProcessor(SpanProcessor):
    """SpanProcessor that blows up while ending a span."""

    def on_start(self, span, parent_context=None):
        pass

    def on_end(self, span):
        raise ValueError("span processor failed")

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=None):
        return True


def test_failing_span_processor_does_not_mask_the_provider_error(
    raising_model_inference, monkeypatch
):
    monkeypatch.setattr(
        WatsonxInstrumentor, "instrumentation_dependencies", lambda self: ()
    )

    # Create the instance before instrumenting so the `model_init` span (which ends on the
    # success path) never goes through the failing processor.
    model_inference = raising_model_inference()

    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(_FailingSpanProcessor())

    instrumentor = WatsonxInstrumentor()
    instrumentor.instrument(tracer_provider=tracer_provider)
    try:
        with pytest.raises(RuntimeError, match=ERROR_MESSAGE):
            model_inference.generate("Tell me a joke")
    finally:
        instrumentor.uninstrument()

def test_dont_throw_survives_a_failing_exception_logger(monkeypatch):
    """`Config.exception_logger` is user code: a raise from it must stay swallowed."""
    from opentelemetry.instrumentation.watsonx.config import Config
    from opentelemetry.instrumentation.watsonx.utils import dont_throw

    def raise_from_hook(exc):
        raise ValueError("exception logger failed")

    monkeypatch.setattr(Config, "exception_logger", raise_from_hook)

    @dont_throw
    def traced_but_failing():
        raise RuntimeError("instrumentation failed")

    traced_but_failing()


def test_debug_log_excludes_exception_content(monkeypatch, caplog):
    from opentelemetry.instrumentation.watsonx.config import Config
    from opentelemetry.instrumentation.watsonx.utils import dont_throw

    def failing_hook(exc):
        raise ValueError("private-hook-detail")

    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    monkeypatch.setattr(Config, "exception_logger", failing_hook)

    @dont_throw
    def trace_failure():
        raise RuntimeError("private-provider-detail")

    with caplog.at_level("DEBUG", logger=__name__):
        trace_failure()

    assert "trace_failure" in caplog.text
    assert "private-provider-detail" not in caplog.text
    assert "private-hook-detail" not in caplog.text
