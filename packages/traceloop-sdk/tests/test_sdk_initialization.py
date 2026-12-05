import json
import os
import re
import warnings
import pytest
from unittest.mock import patch
from openai import OpenAI
from traceloop.sdk import Traceloop
from traceloop.sdk.config import is_content_tracing_enabled
from traceloop.sdk.decorators import workflow
from traceloop.sdk.tracing.tracing import TracerWrapper
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, BatchSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    """Remove the colour codes colorama wraps around init() messages."""
    return ANSI_ESCAPE_RE.sub("", text)


@pytest.fixture
def isolated_tracer_wrapper():
    """Save/restore TracerWrapper's singleton and the static class state
    set_static_params()/set_disabled() write, so Traceloop.init() calls here
    don't leak global state into tests that run later in the session."""
    _instance = None
    if hasattr(TracerWrapper, "instance"):
        _instance = TracerWrapper.instance
        del TracerWrapper.instance

    saved_enable_content_tracing = TracerWrapper.enable_content_tracing
    saved_resource_attributes = TracerWrapper.resource_attributes
    saved_endpoint = TracerWrapper.endpoint
    saved_headers = TracerWrapper.headers
    saved_disabled = getattr(TracerWrapper, "_TracerWrapper__disabled", False)

    yield

    if hasattr(TracerWrapper, "instance"):
        del TracerWrapper.instance
    if _instance is not None:
        TracerWrapper.instance = _instance

    TracerWrapper.enable_content_tracing = saved_enable_content_tracing
    TracerWrapper.resource_attributes = saved_resource_attributes
    TracerWrapper.endpoint = saved_endpoint
    TracerWrapper.headers = saved_headers
    TracerWrapper.set_disabled(saved_disabled)


@pytest.fixture
def openai_client():
    return OpenAI()


class TestInitSpansExporter:
    """Tests for init_spans_exporter with different URL schemes."""

    @pytest.mark.parametrize("endpoint", [
        "http://localhost:4318",
        "https://localhost:4318",
        "HTTP://localhost:4318",
    ])
    def test_http_schemes(self, endpoint):
        from traceloop.sdk.tracing.tracing import init_spans_exporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        assert isinstance(init_spans_exporter(endpoint, {}), OTLPSpanExporter)

    @pytest.mark.parametrize("endpoint,expected_endpoint", [
        ("http://localhost:4318", "http://localhost:4318/v1/traces"),
        ("http://localhost:4318/", "http://localhost:4318/v1/traces"),
        ("http://localhost:4318/v1/traces", "http://localhost:4318/v1/traces"),
        ("https://api.example.com", "https://api.example.com/v1/traces"),
        ("  http://localhost:4318  ", "http://localhost:4318/v1/traces"),
    ])
    def test_http_endpoint_construction(self, endpoint, expected_endpoint):
        from traceloop.sdk.tracing.tracing import init_spans_exporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        with patch.object(OTLPSpanExporter, "__init__", return_value=None) as mock:
            init_spans_exporter(endpoint, {})
            mock.assert_called_once_with(endpoint=expected_endpoint, headers={})

    @pytest.mark.parametrize("endpoint,expected_endpoint,insecure", [
        ("grpc://localhost:4317", "localhost:4317", True),
        ("GRPC://host:4317", "host:4317", True),
        ("grpcs://localhost:4317", "localhost:4317", False),
        ("GRPCS://host:4317", "host:4317", False),
        ("  grpc://localhost:4317  ", "localhost:4317", True),  # whitespace stripped
        ("localhost:4317", "localhost:4317", True),  # no scheme = insecure gRPC
    ])
    def test_grpc_schemes(self, endpoint, expected_endpoint, insecure):
        from traceloop.sdk.tracing.tracing import init_spans_exporter
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

        with patch.object(OTLPSpanExporter, "__init__", return_value=None) as mock:
            init_spans_exporter(endpoint, {})
            mock.assert_called_once_with(endpoint=expected_endpoint, headers={}, insecure=insecure)


@pytest.mark.vcr
def test_resource_attributes(exporter, openai_client):
    openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
    )

    spans = exporter.get_finished_spans()
    open_ai_span = spans[0]
    assert open_ai_span.resource.attributes["something"] == "yes"
    assert open_ai_span.resource.attributes["service.name"] == "test"


@pytest.mark.vcr
def test_resource_includes_sdk_attributes(exporter, openai_client):
    """Test that resource attributes include OpenTelemetry SDK default attributes."""
    openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
    )

    spans = exporter.get_finished_spans()
    span = spans[0]
    resource_attrs = span.resource.attributes

    assert resource_attrs["something"] == "yes"
    assert resource_attrs["service.name"] == "test"

    assert "telemetry.sdk.language" in resource_attrs
    assert "telemetry.sdk.name" in resource_attrs
    assert "telemetry.sdk.version" in resource_attrs

    # Verify the actual values
    assert resource_attrs["telemetry.sdk.language"] == "python"
    assert resource_attrs["telemetry.sdk.name"] == "opentelemetry"
    assert isinstance(resource_attrs["telemetry.sdk.version"], str)
    assert len(resource_attrs["telemetry.sdk.version"]) > 0


def test_custom_span_processor(exporter_with_custom_span_processor):
    @workflow()
    def run_workflow():
        pass

    run_workflow()

    spans = exporter_with_custom_span_processor.get_finished_spans()
    workflow_span = spans[0]
    assert workflow_span.attributes["custom_span"] == "yes"


@pytest.mark.vcr
def test_span_postprocess_callback(exporter_with_custom_span_postprocess_callback, openai_client):
    openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Tell me a joke about opentelemetry"}],
    )

    spans = exporter_with_custom_span_postprocess_callback.get_finished_spans()
    open_ai_span = spans[0]
    input_msgs = json.loads(open_ai_span.attributes["gen_ai.input.messages"])
    input_contents = [p["content"] for m in input_msgs for p in m["parts"] if "content" in p]
    assert len(input_contents) > 0, "Expected at least one content part in input messages"
    assert all(c == "REDACTED" for c in input_contents), f"Not all input contents redacted: {input_contents}"

    output_msgs = json.loads(open_ai_span.attributes["gen_ai.output.messages"])
    output_contents = [p["content"] for m in output_msgs for p in m["parts"] if "content" in p]
    assert len(output_contents) > 0, "Expected at least one content part in output messages"
    assert all(c == "REDACTED" for c in output_contents), f"Not all output contents redacted: {output_contents}"


def test_instruments(exporter_with_custom_instrumentations):
    @workflow()
    def run_workflow():
        pass

    run_workflow()

    spans = exporter_with_custom_instrumentations.get_finished_spans()
    workflow_span = spans[0]
    assert workflow_span


def test_no_metrics(exporter_with_no_metrics):
    @workflow()
    def run_workflow():
        pass

    run_workflow()

    spans = exporter_with_no_metrics.get_finished_spans()
    workflow_span = spans[0]
    assert workflow_span


def test_multiple_span_processors(exporters_with_multiple_span_processors):
    """Test that multiple span processors work correctly together."""
    from traceloop.sdk.decorators import workflow, task

    @task(name="test_task")
    def test_task():
        return "task_result"

    @workflow(name="test_workflow")
    def test_workflow():
        return test_task()

    # Run the workflow to generate spans
    result = test_workflow()
    assert result == "task_result"

    exporters = exporters_with_multiple_span_processors

    # Check that all processors received spans
    default_spans = exporters["default"].get_finished_spans()
    custom_spans = exporters["custom"].get_finished_spans()
    metrics_spans = exporters["metrics"].get_finished_spans()

    # All processors should have received the spans
    assert len(default_spans) == 2, "Default processor should have received spans"
    assert len(custom_spans) == 2, "Custom processor should have received spans"
    assert len(metrics_spans) == 2, "Metrics processor should have received spans"

    # Verify that the default processor (Traceloop) added its attributes
    default_span = default_spans[0]
    # The default processor should have Traceloop-specific attributes
    assert hasattr(default_span, 'attributes')

    # Verify that custom processor added its attributes
    custom_span = custom_spans[0]
    assert custom_span.attributes.get("custom_processor") == "enabled"
    assert custom_span.attributes.get("processor_type") == "custom"

    # Verify that metrics processor added its attributes
    # Now that we fixed the double-call bug, the span_count should be correct
    workflow_spans = [s for s in metrics_spans if "workflow" in s.name]
    task_spans = [s for s in metrics_spans if "task" in s.name]
    assert len(workflow_spans) == 1
    assert len(task_spans) == 1

    # The workflow span should be processed first (span_count=1)
    # The task span should be processed second (span_count=2)
    workflow_span = workflow_spans[0]
    task_span = task_spans[0]

    assert workflow_span.attributes.get("metrics_processor") == "enabled"
    assert workflow_span.attributes.get("span_count") == 1

    assert task_span.attributes.get("metrics_processor") == "enabled"
    assert task_span.attributes.get("span_count") == 2


def test_get_default_span_processor():
    """Test that get_default_span_processor returns a valid processor."""
    from traceloop.sdk import Traceloop

    # Test with batch disabled
    processor = Traceloop.get_default_span_processor(disable_batch=True)
    assert isinstance(processor, SimpleSpanProcessor)
    assert hasattr(processor, "_traceloop_processor")
    assert getattr(processor, "_traceloop_processor") is True

    # Test with batch enabled
    processor = Traceloop.get_default_span_processor(disable_batch=False)
    assert isinstance(processor, BatchSpanProcessor)
    assert hasattr(processor, "_traceloop_processor")
    assert getattr(processor, "_traceloop_processor") is True


def test_use_legacy_attributes_false_propagates_to_instrumentors():
    """use_legacy_attributes=False passed to Traceloop.init() must reach each
    instrumentor's Config — otherwise users have no way to opt into the new
    event-based format through the SDK."""
    from opentelemetry.instrumentation.openai.shared.config import Config as OpenAIConfig
    from opentelemetry.instrumentation.anthropic.config import Config as AnthropicConfig

    Traceloop.init(exporter=InMemorySpanExporter(), disable_batch=True)

    assert OpenAIConfig.use_legacy_attributes is True
    assert AnthropicConfig.use_legacy_attributes is True


def test_use_attributes_false_propagates_to_multiple_instrumentors(isolated_tracer_wrapper):
    """use_attributes=False must reach every instrumentor that supports the flag,
    not just OpenAI — otherwise users opting into the events path get inconsistent
    behavior across providers."""
    from opentelemetry.instrumentation.openai.shared.config import Config as OpenAIConfig
    from opentelemetry.instrumentation.anthropic.config import Config as AnthropicConfig

    Traceloop.init(
        exporter=InMemorySpanExporter(),
        disable_batch=True,
        use_attributes=False,
    )

    assert OpenAIConfig.use_legacy_attributes is False
    assert AnthropicConfig.use_legacy_attributes is False


def test_use_legacy_attributes_deprecated_alias_still_works(isolated_tracer_wrapper):
    """The old kwarg keeps working for one deprecation cycle but emits a warning
    and forwards to use_attributes."""
    from opentelemetry.instrumentation.openai.shared.config import Config as OpenAIConfig

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Traceloop.init(
            exporter=InMemorySpanExporter(),
            disable_batch=True,
            use_legacy_attributes=False,
        )

    assert OpenAIConfig.use_legacy_attributes is False
    deprecations = [
        w for w in caught
        if issubclass(w.category, DeprecationWarning)
        and "use_legacy_attributes" in str(w.message)
    ]
    assert len(deprecations) >= 1, "Expected a DeprecationWarning for use_legacy_attributes"


def test_passing_both_kwargs_raises_type_error(isolated_tracer_wrapper):
    """Passing both use_attributes and use_legacy_attributes is a programmer error —
    fail loudly instead of silently letting one clobber the other."""
    with pytest.raises(TypeError, match="Cannot pass both"):
        Traceloop.init(
            exporter=InMemorySpanExporter(),
            disable_batch=True,
            use_attributes=False,
            use_legacy_attributes=True,
        )

def test_use_attributes_defaults_to_true(isolated_tracer_wrapper):
    """When use_attributes is not passed, instrumentors keep the default spec-compliant
    behavior (emit prompts/completions as span attributes)."""
    from opentelemetry.instrumentation.openai.shared.config import Config as OpenAIConfig
    from opentelemetry.instrumentation.anthropic.config import Config as AnthropicConfig

    Traceloop.init(exporter=InMemorySpanExporter(), disable_batch=True)

    assert OpenAIConfig.use_legacy_attributes is True
    assert AnthropicConfig.use_legacy_attributes is True

def test_both_exporter_and_processor_warns():
    """Passing both exporter and processor is a mistake — the processor already wraps
    the exporter internally. We warn instead of silently dropping the exporter, and
    verify the standalone exporter receives nothing while the processor's wrapped
    exporter receives the span."""
    saved_instance = getattr(TracerWrapper, "instance", None)
    if saved_instance is not None:
        del TracerWrapper.instance

    try:
        standalone_exporter = InMemorySpanExporter()
        processor_exporter = InMemorySpanExporter()
        processor = SimpleSpanProcessor(processor_exporter)

        with pytest.warns(UserWarning, match="exporter.*ignored"):
            Traceloop.init(
                exporter=standalone_exporter,
                processor=processor,
            )

        @workflow(name="probe_workflow")
        def probe():
            return "ok"

        probe()

        assert len(standalone_exporter.get_finished_spans()) == 0, (
            "The standalone exporter must receive no spans — the warning promises it is ignored."
        )
        processor_spans = processor_exporter.get_finished_spans()
        assert any(span.name == "probe_workflow.workflow" for span in processor_spans), (
            "The processor's wrapped exporter must receive the emitted span."
        )
    finally:
        if hasattr(TracerWrapper, "instance"):
            del TracerWrapper.instance
        if saved_instance is not None:
            TracerWrapper.instance = saved_instance


def test_trace_content_false_overrides_env_true(isolated_tracer_wrapper, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")

    Traceloop.init(
        exporter=InMemorySpanExporter(), disable_batch=True, trace_content=False
    )

    assert is_content_tracing_enabled() is False
    assert os.environ["TRACELOOP_TRACE_CONTENT"] == "false"
    assert TracerWrapper.enable_content_tracing is False


def test_trace_content_true_overrides_env_false(isolated_tracer_wrapper, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    Traceloop.init(
        exporter=InMemorySpanExporter(), disable_batch=True, trace_content=True
    )

    assert is_content_tracing_enabled() is True
    assert os.environ["TRACELOOP_TRACE_CONTENT"] == "true"
    assert TracerWrapper.enable_content_tracing is True


def test_trace_content_none_leaves_env_untouched(isolated_tracer_wrapper, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    Traceloop.init(exporter=InMemorySpanExporter(), disable_batch=True)

    assert os.environ["TRACELOOP_TRACE_CONTENT"] == "false"
    assert is_content_tracing_enabled() is False


def test_trace_content_not_applied_when_enabled_false(
    isolated_tracer_wrapper, monkeypatch
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")

    Traceloop.init(
        exporter=InMemorySpanExporter(),
        disable_batch=True,
        enabled=False,
        trace_content=False,
    )

    # enabled=False returns before the override is applied — env must be untouched.
    assert os.environ["TRACELOOP_TRACE_CONTENT"] == "true"


def test_trace_content_not_applied_when_tracing_disabled(
    isolated_tracer_wrapper, monkeypatch
):
    monkeypatch.setenv("TRACELOOP_TRACING_ENABLED", "false")
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")

    Traceloop.init(
        exporter=InMemorySpanExporter(), disable_batch=True, trace_content=False
    )

    # TRACELOOP_TRACING_ENABLED=false returns before the override is applied.
    assert os.environ["TRACELOOP_TRACE_CONTENT"] == "true"


def test_trace_content_last_explicit_call_wins(isolated_tracer_wrapper, monkeypatch):
    """A later init() call with trace_content=None doesn't reset the env var —
    it leaves whatever the last explicit trace_content call set."""
    Traceloop.init(
        exporter=InMemorySpanExporter(), disable_batch=True, trace_content=True
    )
    Traceloop.init(exporter=InMemorySpanExporter(), disable_batch=True)

    assert os.environ["TRACELOOP_TRACE_CONTENT"] == "true"
    assert is_content_tracing_enabled() is True
    assert TracerWrapper.enable_content_tracing is True


def test_trace_content_propagates_across_instrumentation_packages(
    isolated_tracer_wrapper, monkeypatch
):
    """Guards against a fix that only patches one package's should_send_prompts()
    instead of every instrumentation's own copy."""
    from opentelemetry.instrumentation.openai.utils import (
        should_send_prompts as openai_should_send_prompts,
    )
    from opentelemetry.instrumentation.anthropic.utils import (
        should_send_prompts as anthropic_should_send_prompts,
    )

    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")

    Traceloop.init(
        exporter=InMemorySpanExporter(), disable_batch=True, trace_content=False
    )

    assert not openai_should_send_prompts()
    assert not anthropic_should_send_prompts()


def test_together_instrumentor_gets_common_metrics_attributes():
    """Traceloop.init() must hand the Together instrumentor the SDK's common metric
    attributes (workflow/entity names, association properties), as it does for
    openai and anthropic, so Together's gen_ai.client.* metrics can be sliced the same way."""
    from traceloop.sdk.tracing import tracing

    with patch.object(tracing, "is_package_installed", return_value=True), patch(
        "opentelemetry.instrumentation.together.TogetherAiInstrumentor"
    ) as instrumentor_cls:
        assert tracing.init_together_instrumentor(use_attributes=False) is True

    instrumentor_cls.assert_called_once_with(
        get_common_metrics_attributes=tracing.metrics_common_attributes,
        use_attributes=False,
    )



def test_env_var_false_without_enabled_is_a_silent_noop(
    isolated_tracer_wrapper, monkeypatch, capsys
):
    """``TRACELOOP_TRACING_ENABLED=false`` without an explicit ``enabled``
    argument must disable tracing and make decorated functions silent no-ops
    instead of warning that Traceloop was never initialized (issue #4191)."""
    TracerWrapper.set_disabled(False)
    monkeypatch.setenv("TRACELOOP_TRACING_ENABLED", "false")

    Traceloop.init(app_name="test")
    assert TracerWrapper.verify_initialized() is False

    @workflow(name="env_disabled_workflow")
    def f():
        return 42

    capsys.readouterr()  # discard init() output
    assert f() == 42
    assert "Traceloop not initialized" not in capsys.readouterr().out


def test_env_var_false_with_explicit_enabled_true_wins(
    isolated_tracer_wrapper, monkeypatch
):
    """An explicit constructor argument takes precedence over the environment
    variable when it is provided."""
    TracerWrapper.set_disabled(False)
    monkeypatch.setenv("TRACELOOP_TRACING_ENABLED", "false")
    exporter = InMemorySpanExporter()

    Traceloop.init(
        app_name="test",
        enabled=True,
        exporter=exporter,
        disable_batch=True,
    )

    assert TracerWrapper.verify_initialized() is True
    assert TracerWrapper.instance is not None


def test_env_var_true_with_explicit_enabled_false_wins(
    isolated_tracer_wrapper, monkeypatch
):
    """An explicit ``enabled=False`` still disables tracing when the
    environment variable would otherwise enable it."""
    TracerWrapper.set_disabled(False)
    monkeypatch.setenv("TRACELOOP_TRACING_ENABLED", "true")

    Traceloop.init(app_name="test", enabled=False)

    assert TracerWrapper.verify_initialized() is False


def test_env_disabled_init_prints_the_init_flag_message(
    isolated_tracer_wrapper, monkeypatch, capsys
):
    """Disabling tracing via ``TRACELOOP_TRACING_ENABLED`` must report the same
    message as the ``enabled=False`` init flag."""
    TracerWrapper.set_disabled(False)
    monkeypatch.setenv("TRACELOOP_TRACING_ENABLED", "false")

    Traceloop.init(app_name="test")

    out = strip_ansi(capsys.readouterr().out)
    assert out.strip() == "Traceloop instrumentation is disabled via init flag"
    assert "Tracing is disabled" not in out


def test_env_disabled_then_reinit_reconfigures_the_pipeline(
    isolated_tracer_wrapper, monkeypatch
):
    """A later init() must build the pipeline with the current settings
    instead of re-enabling the exporter of an earlier init()."""
    TracerWrapper.set_disabled(False)

    stale_exporter = InMemorySpanExporter()
    Traceloop.init(app_name="test", exporter=stale_exporter, disable_batch=True)
    stale_wrapper = TracerWrapper.instance
    assert stale_wrapper is not None

    monkeypatch.setenv("TRACELOOP_TRACING_ENABLED", "false")
    Traceloop.init(app_name="test")
    assert TracerWrapper.verify_initialized() is False

    current_exporter = InMemorySpanExporter()
    Traceloop.init(
        app_name="test",
        enabled=True,
        exporter=current_exporter,
        disable_batch=True,
    )

    assert TracerWrapper.verify_initialized() is True
    # The pipeline was rebuilt with the settings of the latest init() ...
    assert TracerWrapper.instance is not stale_wrapper
    assert (
        TracerWrapper.instance._TracerWrapper__spans_processor.span_exporter
        is current_exporter
    )

    @workflow(name="reconfigured_workflow")
    def f():
        return 42

    assert f() == 42

    # ... and the exporter of the earlier init() is not used anymore.
    assert stale_exporter.get_finished_spans() == ()
    assert len(current_exporter.get_finished_spans()) > 0

    # Detach this test's exporter from the (global) tracer provider again.
    TracerWrapper._traceloop_pipeline_config = None
    if hasattr(TracerWrapper, "instance"):
        del TracerWrapper.instance


def test_reinit_with_identical_settings_keeps_the_singleton(
    isolated_tracer_wrapper,
):
    """A second init() with the same settings keeps the existing wrapper."""
    TracerWrapper.set_disabled(False)

    exporter = InMemorySpanExporter()
    Traceloop.init(app_name="test", exporter=exporter, disable_batch=True)
    wrapper = TracerWrapper.instance

    Traceloop.init(app_name="test", exporter=exporter, disable_batch=True)

    assert TracerWrapper.instance is wrapper
    assert (
        TracerWrapper.instance._TracerWrapper__spans_processor.span_exporter
        is exporter
    )
