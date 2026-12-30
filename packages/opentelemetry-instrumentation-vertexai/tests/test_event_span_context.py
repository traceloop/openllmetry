"""Events carry the trace context of the span of the call that emitted them."""

from collections.abc import AsyncIterator, Iterator

import pytest
from opentelemetry.instrumentation.vertexai import _awrap, _wrap
from opentelemetry.instrumentation.vertexai.config import Config
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace.status import StatusCode
from vertexai.generative_models import GenerationResponse

TO_WRAP = {"span_name": "vertexai.generate_content"}
PROMPT = "Say hello"


@pytest.fixture(autouse=True)
def event_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Config, "use_legacy_attributes", False)


def _response() -> GenerationResponse:
    return GenerationResponse.from_dict(
        {
            "candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]}}],
            "usage_metadata": {"prompt_token_count": 3, "candidates_token_count": 1},
        }
    )


def _chunks() -> Iterator[GenerationResponse]:
    yield _response()


async def _async_chunks() -> AsyncIterator[GenerationResponse]:
    yield _response()


def _assert_events_in_span_context(
    span_exporter: InMemorySpanExporter, log_exporter: InMemoryLogRecordExporter
) -> None:
    (span,) = span_exporter.get_finished_spans()
    logs = log_exporter.get_finished_logs()
    assert [log.log_record.event_name for log in logs] == ["gen_ai.user.message", "gen_ai.choice"]
    for log in logs:
        assert log.log_record.trace_id == span.context.trace_id
        assert log.log_record.span_id == span.context.span_id


@pytest.mark.parametrize("stream", [False, True])
def test_sync_events_carry_span_context(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    logger_provider: LoggerProvider,
    log_exporter: InMemoryLogRecordExporter,
    stream: bool,
) -> None:
    wrapper = _wrap(tracer_provider.get_tracer(__name__), logger_provider.get_logger(__name__), TO_WRAP)

    response = wrapper(lambda *args: _chunks() if stream else _response(), object(), (PROMPT,), {})
    if stream:
        assert [chunk.text for chunk in response] == ["hello"]

    _assert_events_in_span_context(span_exporter, log_exporter)


@pytest.mark.parametrize("stream", [False, True])
async def test_async_events_carry_span_context(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    logger_provider: LoggerProvider,
    log_exporter: InMemoryLogRecordExporter,
    stream: bool,
) -> None:
    async def generate(*args: str) -> GenerationResponse | AsyncIterator[GenerationResponse]:
        return _async_chunks() if stream else _response()

    wrapper = _awrap(tracer_provider.get_tracer(__name__), logger_provider.get_logger(__name__), TO_WRAP)

    response = await wrapper(generate, object(), (PROMPT,), {})
    if stream:
        assert [chunk.text async for chunk in response] == ["hello"]

    _assert_events_in_span_context(span_exporter, log_exporter)


def test_event_emit_failure_leaves_status_unset(
    tracer_provider: TracerProvider,
    span_exporter: InMemorySpanExporter,
    logger_provider: LoggerProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*args: object) -> None:
        raise RuntimeError("emit failed")

    monkeypatch.setattr("opentelemetry.instrumentation.vertexai.emit_response_events", broken)
    wrapper = _wrap(tracer_provider.get_tracer(__name__), logger_provider.get_logger(__name__), TO_WRAP)

    list(wrapper(lambda *args: _chunks(), object(), (PROMPT,), {}))

    (span,) = span_exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert span.events == ()
