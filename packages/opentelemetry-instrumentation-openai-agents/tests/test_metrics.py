"""Tests for OpenAI Agents GenAI metrics recording."""

from types import SimpleNamespace

from agents import GenerationSpanData, ResponseSpanData
from opentelemetry.instrumentation.openai_agents import OpenAIAgentsInstrumentor, _create_metrics
from opentelemetry.instrumentation.openai_agents._hooks import OpenTelemetryTracingProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as GenAIAttributes
from opentelemetry.semconv_ai import Meters


class _FakeSpan:
    def __init__(self, trace_id: str, span_data):
        self.trace_id = trace_id
        self.span_data = span_data
        self.error = None


def _collect_metrics(reader: InMemoryMetricReader) -> dict[str, list]:
    data = reader.get_metrics_data()
    out: dict[str, list] = {}
    if not data:
        return out
    for rm in data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                out[metric.name] = list(metric.data.data_points)
    return out


def test_processor_records_token_usage_and_duration_metrics():
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    tracer_provider = TracerProvider()

    meter = meter_provider.get_meter(__name__)
    tracer = tracer_provider.get_tracer(__name__)
    token_hist, duration_hist = _create_metrics(meter)

    processor = OpenTelemetryTracingProcessor(
        tracer,
        token_histogram=token_hist,
        duration_histogram=duration_hist,
    )

    response = SimpleNamespace(
        model="gpt-4o-mini",
        usage=SimpleNamespace(input_tokens=120, output_tokens=45),
    )
    span_data = ResponseSpanData(input=[], response=None)
    sdk_span = _FakeSpan("trace-metrics-1", span_data)
    processor.on_span_start(sdk_span)
    sdk_span.span_data = ResponseSpanData(input=[], response=response)
    processor.on_span_end(sdk_span)

    metrics = _collect_metrics(reader)
    assert Meters.LLM_OPERATION_DURATION in metrics
    assert Meters.LLM_TOKEN_USAGE in metrics

    dur_points = metrics[Meters.LLM_OPERATION_DURATION]
    assert len(dur_points) == 1
    assert dur_points[0].sum >= 0
    assert dur_points[0].attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == "openai"
    assert dur_points[0].attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == "chat"
    assert dur_points[0].attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "gpt-4o-mini"

    tok_points = {
        dp.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE]: dp for dp in metrics[Meters.LLM_TOKEN_USAGE]
    }
    assert tok_points["input"].sum == 120
    assert tok_points["output"].sum == 45
    assert tok_points["input"].attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "gpt-4o-mini"


def test_instrumentor_wires_metrics_when_disabled_respects_env(monkeypatch):
    import agents

    monkeypatch.setenv("TRACELOOP_METRICS_ENABLED", "false")
    captured = []
    monkeypatch.setattr(agents, "add_trace_processor", lambda p: captured.append(p))

    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    tracer_provider = TracerProvider()

    inst = OpenAIAgentsInstrumentor()
    if inst.is_instrumented_by_opentelemetry:
        inst.uninstrument()
    inst.instrument(tracer_provider=tracer_provider, meter_provider=meter_provider)
    try:
        assert len(captured) == 1
        assert isinstance(captured[0], OpenTelemetryTracingProcessor)
        assert captured[0].token_histogram is None
        assert captured[0].duration_histogram is None
    finally:
        inst.uninstrument()


def test_processor_records_generation_span_data_usage_and_request_model():
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    tracer_provider = TracerProvider()

    meter = meter_provider.get_meter(__name__)
    tracer = tracer_provider.get_tracer(__name__)
    token_hist, duration_hist = _create_metrics(meter)

    processor = OpenTelemetryTracingProcessor(
        tracer,
        token_histogram=token_hist,
        duration_histogram=duration_hist,
    )

    span_data = GenerationSpanData(
        model="gpt-4o-mini",
        usage={"input_tokens": 50, "output_tokens": 20},
    )
    sdk_span = _FakeSpan("trace-metrics-gen", span_data)
    processor.on_span_start(sdk_span)
    processor.on_span_end(sdk_span)

    metrics = _collect_metrics(reader)
    dur_points = metrics[Meters.LLM_OPERATION_DURATION]
    assert len(dur_points) == 1
    assert dur_points[0].attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "gpt-4o-mini"
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL not in dur_points[0].attributes

    tok_points = {
        dp.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE]: dp
        for dp in metrics[Meters.LLM_TOKEN_USAGE]
    }
    assert tok_points["input"].sum == 50
    assert tok_points["output"].sum == 20


def test_processor_records_error_type_on_failed_duration():
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    tracer_provider = TracerProvider()

    meter = meter_provider.get_meter(__name__)
    tracer = tracer_provider.get_tracer(__name__)
    token_hist, duration_hist = _create_metrics(meter)

    processor = OpenTelemetryTracingProcessor(
        tracer,
        token_histogram=token_hist,
        duration_histogram=duration_hist,
    )

    span_data = GenerationSpanData(model="gpt-4o-mini")
    sdk_span = _FakeSpan("trace-metrics-err", span_data)
    processor.on_span_start(sdk_span)
    sdk_span.error = {"message": "RateLimitError"}
    processor.on_span_end(sdk_span)

    metrics = _collect_metrics(reader)
    dur_points = metrics[Meters.LLM_OPERATION_DURATION]
    assert len(dur_points) == 1
    assert dur_points[0].attributes["error.type"] == "RateLimitError"


def test_processor_shutdown_clears_span_start_times():
    tracer_provider = TracerProvider()
    tracer = tracer_provider.get_tracer(__name__)
    processor = OpenTelemetryTracingProcessor(tracer)

    span_data = GenerationSpanData(model="gpt-4o-mini")
    sdk_span = _FakeSpan("trace-metrics-shutdown", span_data)
    processor.on_span_start(sdk_span)
    assert sdk_span in processor._span_start_times

    processor.shutdown()
    assert processor._span_start_times == {}
