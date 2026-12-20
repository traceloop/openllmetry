"""Unit tests configuration module."""

import os

import cohere
import pytest
from opentelemetry.instrumentation.cohere import CohereInstrumentor
from opentelemetry.instrumentation.cohere.utils import TRACELOOP_TRACE_CONTENT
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


@pytest.fixture
def cohere_client():
    return cohere.Client(os.environ.get("COHERE_API_KEY"))


@pytest.fixture
def async_cohere_client():
    return cohere.AsyncClient(os.environ.get("COHERE_API_KEY"))


@pytest.fixture
def cohere_client_v2():
    return cohere.ClientV2(os.environ.get("COHERE_API_KEY"))


@pytest.fixture
def async_cohere_client_v2():
    return cohere.AsyncClientV2(os.environ.get("COHERE_API_KEY"))


@pytest.fixture(scope="function")
def instrument_legacy(tracer_provider):
    instrumentor = CohereInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
    )

    yield instrumentor

    instrumentor.uninstrument()


@pytest.fixture(scope="function")
def instrument_with_content(tracer_provider, logger_provider):
    os.environ.update({TRACELOOP_TRACE_CONTENT: "True"})

    instrumentor = CohereInstrumentor(use_legacy_attributes=False)
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
    )

    yield instrumentor

    os.environ.pop(TRACELOOP_TRACE_CONTENT, None)
    instrumentor.uninstrument()


@pytest.fixture(scope="function")
def instrument_with_no_content(tracer_provider, logger_provider):
    os.environ.update({TRACELOOP_TRACE_CONTENT: "False"})

    instrumentor = CohereInstrumentor(use_legacy_attributes=False)
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
    )

    yield instrumentor

    os.environ.pop(TRACELOOP_TRACE_CONTENT, None)
    instrumentor.uninstrument()


@pytest.fixture(autouse=True)
def environment():
    if "COHERE_API_KEY" not in os.environ:
        os.environ["COHERE_API_KEY"] = "test_api_key"


@pytest.fixture(scope="module")
def vcr_config():
    return {"filter_headers": ["authorization"]}
