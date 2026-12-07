import time
from unittest.mock import Mock, patch

import pytest
from opentelemetry.instrumentation.bedrock import (
    _instrumented_async_converse_stream,
    _instrumented_converse_stream,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider


class _FakeStream:
    def _parse_event(self, event):
        return event


class _FakeAsyncStream:
    async def _parse_event(self, event):
        return event


def _metric_params():
    params = Mock()
    params.start_time = time.time()
    return params


def test_stream_guardrail_intervention_before_metadata_without_trace():
    params = _metric_params()
    response = {"stream": _FakeStream()}

    with patch("opentelemetry.instrumentation.bedrock.guardrail.set_guardrail_attributes"):
        wrapped = _instrumented_converse_stream(
            lambda **kwargs: response,
            TracerProvider().get_tracer(__name__),
            params,
            None,
        )
        wrapped(modelId="model", messages=[])
        response["stream"]._parse_event({"messageStop": {"stopReason": "guardrail_intervened"}})
        response["stream"]._parse_event({"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1}}})

    params.guardrail_activation.add.assert_called_once()


@pytest.mark.asyncio
async def test_async_stream_guardrail_intervention_after_metadata_without_trace():
    params = _metric_params()
    response = {"stream": _FakeAsyncStream()}

    async def fake_converse_stream(**kwargs):
        return response

    with patch("opentelemetry.instrumentation.bedrock.guardrail.set_guardrail_attributes"):
        wrapped = _instrumented_async_converse_stream(
            fake_converse_stream,
            TracerProvider().get_tracer(__name__),
            params,
            None,
        )
        await wrapped(modelId="model", messages=[])
        await response["stream"]._parse_event({"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1}}})
        await response["stream"]._parse_event({"messageStop": {"stopReason": "guardrail_intervened"}})

    params.guardrail_activation.add.assert_called_once()
