"""Unit tests configuration module."""

import asyncio
import os
from importlib.metadata import version

import pytest
from packaging.requirements import Requirement
from opentelemetry.instrumentation.together import TogetherAiInstrumentor
from opentelemetry.instrumentation.together.utils import (
    TRACELOOP_TRACE_CONTENT,
)
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import (
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from together import AsyncTogether, Together

# The suite runs once per together major line (see the lanes in tox.ini). 1.x replays
# the v1 cassettes, recorded with the 1.x SDK. 2.x and 3.x share the rewritten SDK, so
# both replay the v3 cassettes, recorded with 3.x.
TOGETHER_MAJOR = int(version("together").split(".")[0])
SDK_LINE = "v1" if TOGETHER_MAJOR < 2 else "v3"

pytest_plugins = []


def pytest_report_header(config):
    return f"together {version('together')}"


def pytest_sessionstart(session):
    # Each run, tox-uv's sync puts the locked together back before commands_pre installs
    # the lane's SDK_PIN, so a run that skips commands_pre (e.g. `tox exec`) would test
    # the wrong SDK without any error. Fail instead.
    pin = os.environ.get("SDK_PIN")
    if not pin:
        return
    req = Requirement(pin)
    installed = version(req.name)
    if not req.specifier.contains(installed):
        raise pytest.UsageError(f"{req.name} {installed} is installed, but this lane wants {pin}")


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
    return InMemoryMetricReader()


@pytest.fixture(scope="function", name="meter_provider")
def fixture_meter_provider(reader):
    return MeterProvider(metric_readers=[reader])


class _Caller:
    """Calls `<resource>.create` on a sync or async together client."""

    def __init__(self, is_async):
        self.is_async = is_async
        client_cls = AsyncTogether if is_async else Together
        self.client = client_cls(api_key=os.environ.get("TOGETHER_API_KEY"))

    def chat(self, **kwargs):
        return self._run(self.client.chat.completions.create(**kwargs))

    def completion(self, **kwargs):
        return self._run(self.client.completions.create(**kwargs))

    def chat_with_raw_response(self, **kwargs):
        """`chat.completions.with_raw_response.create` (together 2.x+). Returns the
        response model the app gets from `parse()`."""
        resource = self.client.chat.completions.with_raw_response
        if not self.is_async:
            return resource.create(**kwargs).parse()

        async def call():
            raw = await resource.create(**kwargs)
            return await raw.parse()

        return asyncio.run(call())

    def chat_with_streaming_response(self, **kwargs):
        """`chat.completions.with_streaming_response.create` (together 2.x+). Reads
        the body inside the context manager and returns the parsed response model."""
        resource = self.client.chat.completions.with_streaming_response
        if not self.is_async:
            with resource.create(**kwargs) as raw:
                return raw.parse()

        async def call():
            async with resource.create(**kwargs) as raw:
                return await raw.parse()

        return asyncio.run(call())

    def chat_stream(self, **kwargs):
        """`chat.completions.create(stream=True)`, read to the end. Returns the chunks."""
        return self._read_stream(self.client.chat.completions.create, kwargs)

    def completion_stream(self, **kwargs):
        """`completions.create(stream=True)`, read to the end. Returns the chunks."""
        return self._read_stream(self.client.completions.create, kwargs)

    def _read_stream(self, create, kwargs):
        if not self.is_async:
            return list(create(stream=True, **kwargs))

        async def call():
            return [chunk async for chunk in await create(stream=True, **kwargs)]

        return asyncio.run(call())

    def _run(self, result):
        return asyncio.run(result) if self.is_async else result

    def request_patch_target(self):
        """The SDK's internal request method, to inject transport errors."""
        if TOGETHER_MAJOR < 2:
            method = "arequest" if self.is_async else "request"
            return f"together.abstract.api_requestor.APIRequestor.{method}"
        client = "AsyncAPIClient" if self.is_async else "SyncAPIClient"
        return f"together._base_client.{client}.request"


def include_usage():
    """Request arguments that make Together send usage on a stream's last chunk.
    together 1.x passes unknown keyword arguments through to the API; 2.x/3.x
    takes them in `extra_body`."""
    stream_options = {"include_usage": True}
    if TOGETHER_MAJOR < 2:
        return {"stream_options": stream_options}
    return {"extra_body": {"stream_options": stream_options}}


@pytest.fixture(params=["sync", "async"])
def caller(request):
    return _Caller(is_async=request.param == "async")


@pytest.fixture(scope="function")
def instrument_legacy(tracer_provider, meter_provider):
    instrumentor = TogetherAiInstrumentor()
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    )

    yield instrumentor

    instrumentor.uninstrument()


@pytest.fixture(scope="function")
def instrument_with_content(tracer_provider, logger_provider, meter_provider):
    os.environ.update({TRACELOOP_TRACE_CONTENT: "True"})

    instrumentor = TogetherAiInstrumentor(use_attributes=False)
    instrumentor.instrument(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        meter_provider=meter_provider,
    )

    yield instrumentor

    os.environ.pop(TRACELOOP_TRACE_CONTENT, None)
    instrumentor.uninstrument()


@pytest.fixture(scope="function")
def instrument_with_no_content(tracer_provider, logger_provider, meter_provider):
    os.environ.update({TRACELOOP_TRACE_CONTENT: "False"})

    instrumentor = TogetherAiInstrumentor(use_attributes=False)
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
    if "TOGETHER_API_KEY" not in os.environ:
        os.environ["TOGETHER_API_KEY"] = "test_api_key"


@pytest.fixture(scope="module")
def vcr_cassette_dir(request):
    test_dir = os.path.dirname(request.module.__file__)
    module_name = request.module.__name__.rsplit(".", 1)[-1]
    return os.path.join(test_dir, "cassettes", SDK_LINE, module_name)


# Request headers that carry the key or describe the recording machine/tooling.
_FILTERED_REQUEST_HEADERS = [
    "authorization",
    "x-together-client-user-agent",  # together 1.x: platform and uname
    "x-stainless-agent",
    "x-stainless-arch",
    "x-stainless-os",
    "x-stainless-runtime",
    "x-stainless-runtime-version",
]

# Response headers with request, trace and deployment identifiers.
_FILTERED_RESPONSE_HEADERS = {
    "set-cookie",
    "x-request-id",
    "x-together-trace-info",
    "x-cluster",
    "cf-ray",
    "traceparent",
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
    # Every SDK release line defaults to its own API host (api.together.xyz,
    # api.together.ai, api-inference.together.ai), so the host is not matched.
    # That lets one recording replay on every release in a line.
    return {
        "filter_headers": _FILTERED_REQUEST_HEADERS,
        "before_record_response": _scrub_response_headers,
        "decode_compressed_response": True,
        "match_on": ["method", "scheme", "port", "path", "query"],
    }
