"""Unit tests configuration module."""

import os

import pytest
from anthropic import Anthropic, AsyncAnthropic
from opentelemetry.instrumentation.anthropic import AnthropicInstrumentor
from opentelemetry.instrumentation.anthropic.utils import TRACELOOP_TRACE_CONTENT
try:  # opentelemetry-sdk >= 1.46
    from opentelemetry.sdk.logs import LoggerProvider
    from opentelemetry.sdk.logs.export import (
        InMemoryLogRecordExporter,
        SimpleLogRecordProcessor,
    )
except ImportError:  # opentelemetry-sdk < 1.46
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor

    try:  # opentelemetry-sdk 1.39 - 1.45
        from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
    except ImportError:  # opentelemetry-sdk < 1.39
        from opentelemetry.sdk._logs.export import (
            InMemoryLogExporter as InMemoryLogRecordExporter,
        )
from opentelemetry.sdk.metrics import Counter, Histogram, MeterProvider
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    InMemoryMetricReader,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

pytest_plugins = []


@pytest.fixture(scope="function", name="span_exporter")
def fixture_span_exporter():
    exporter = InMemorySpanExporter()
    yield exporter


@pytest.fixture(scope="function", name="tracer_provider")
def fixture_tracer_provider(span_exporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    return provider


@pytest.fixture(scope="function", name="log_exporter")
def fixture_log_exporter():
    exporter = InMemoryLogRecordExporter()
    yield exporter


@pytest.fixture(scope="function", name="logger_provider")
def fixture_logger_provider(log_exporter):
    provider = LoggerProvider()
    provider.add_log_record_processor(SimpleLogRecordProcessor(log_exporter))
    return provider


@pytest.fixture(scope="function", name="reader")
def fixture_reader():
    reader = InMemoryMetricReader(
        {Counter: AggregationTemporality.DELTA, Histogram: AggregationTemporality.DELTA}
    )
    return reader


@pytest.fixture(scope="function", name="meter_provider")
def fixture_meter_provider(reader):
    resource = Resource.create()
    meter_provider = MeterProvider(metric_readers=[reader], resource=resource)

    return meter_provider


@pytest.fixture
def anthropic_client():
    return Anthropic()


@pytest.fixture
def async_anthropic_client():
    return AsyncAnthropic()


@pytest.fixture(scope="function")
def instrument_legacy(reader, tracer_provider, meter_provider):
    async def upload_base64_image(*args):
        return "/some/url"

    instrumentor = AnthropicInstrumentor(
        enrich_token_usage=True,
        upload_base64_image=upload_base64_image,
    )
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    )

    yield instrumentor

    instrumentor.uninstrument()


@pytest.fixture(scope="function")
def instrument_with_content(
    reader, tracer_provider, logger_provider, meter_provider
):
    os.environ.update({TRACELOOP_TRACE_CONTENT: "True"})

    async def upload_base64_image(*args):
        return "/some/url"

    instrumentor = AnthropicInstrumentor(
        use_legacy_attributes=False,
        enrich_token_usage=True,
        upload_base64_image=upload_base64_image,
    )
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )

    yield instrumentor

    os.environ.pop(TRACELOOP_TRACE_CONTENT, None)
    instrumentor.uninstrument()


@pytest.fixture(scope="function")
def instrument_with_no_content(
    reader, tracer_provider, logger_provider, meter_provider
):
    os.environ.update({TRACELOOP_TRACE_CONTENT: "False"})

    async def upload_base64_image(*args):
        return "/some/url"

    instrumentor = AnthropicInstrumentor(
        use_legacy_attributes=False,
        enrich_token_usage=True,
        upload_base64_image=upload_base64_image,
    )
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )

    yield instrumentor

    os.environ.pop(TRACELOOP_TRACE_CONTENT, None)
    instrumentor.uninstrument()


@pytest.fixture(autouse=True)
def environment():
    if "ANTHROPIC_API_KEY" not in os.environ:
        os.environ["ANTHROPIC_API_KEY"] = "test_api_key"


# Request headers with credentials or details of the recording machine.
_FILTERED_REQUEST_HEADERS = [
    "x-api-key",
    "authorization",
    "cookie",
    "x-stainless-agent",
    "x-stainless-arch",
    "x-stainless-os",
    "x-stainless-runtime",
    "x-stainless-runtime-version",
]

# Response headers with account, request and trace identifiers.
_FILTERED_RESPONSE_HEADERS = {
    "anthropic-organization-id",
    "anthropic-workspace-id",
    "request-id",
    "cf-ray",
    "set-cookie",
    "traceparent",
    "traceresponse",
    "server-timing",
    "x-envoy-upstream-service-time",
}


def _scrub_response_headers(response):
    # vcrpy's filter_headers only applies to requests.
    headers = response.get("headers") or {}
    for name in list(headers):
        if name.lower() in _FILTERED_RESPONSE_HEADERS:
            del headers[name]
    return response


@pytest.fixture(scope="module")
def vcr_config():
    return {
        "filter_headers": _FILTERED_REQUEST_HEADERS,
        "before_record_response": _scrub_response_headers,
        "decode_compressed_response": True,
    }
