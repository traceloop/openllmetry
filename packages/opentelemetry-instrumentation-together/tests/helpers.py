"""Assertions shared by the chat and completion tests."""

import json
from collections import Counter
from enum import Enum

from opentelemetry.sdk._logs import ReadableLogRecord
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics as GenAIMetrics
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS, SERVER_PORT
from opentelemetry.semconv_ai import GenAISystem, Meters, SpanAttributes
from opentelemetry.trace.status import StatusCode

from .conftest import TOGETHER_MAJOR

PROVIDER = GenAISystem.TOGETHER_AI.value
MODEL = "openai/gpt-oss-120b"
PROMPT = "Tell me a joke about OpenTelemetry."

# The default API host of the clients the tests create: together 1.x defaults to
# api.together.xyz, 2.x/3.x to api.together.ai.
SERVER = {
    SERVER_ADDRESS: "api.together.xyz" if TOGETHER_MAJOR < 2 else "api.together.ai",
    SERVER_PORT: 443,
}

# Legacy flat attributes this instrumentation no longer emits.
LEGACY_PREFIXES = ("gen_ai.prompt.", "gen_ai.completion.", "llm.")


def raw_value(value):
    return value.value if isinstance(value, Enum) else value


def otel_finish_reason(choice):
    """Together reports "eos" for a natural stop; OTel calls that "stop"."""
    reason = raw_value(choice.finish_reason)
    return {"eos": "stop", "tool_calls": "tool_call"}.get(reason, reason)


def get_single_span(span_exporter, operation, model=MODEL):
    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [f"{operation} {model}"]
    return spans[0]


def assert_common_span_attributes(span, operation, response, streaming=False, model=MODEL):
    attributes = span.attributes
    assert attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == PROVIDER
    assert attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == operation
    assert attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == model
    assert attributes[SERVER_ADDRESS] == SERVER[SERVER_ADDRESS]
    assert attributes[SERVER_PORT] == SERVER[SERVER_PORT]
    assert attributes[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == response.model
    assert attributes[GenAIAttributes.GEN_AI_RESPONSE_ID] == response.id
    assert attributes[SpanAttributes.GEN_AI_IS_STREAMING] is streaming
    assert attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == tuple(
        otel_finish_reason(choice) for choice in response.choices
    )
    assert attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == response.usage.prompt_tokens
    assert attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == response.usage.completion_tokens
    assert attributes[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS] == response.usage.total_tokens
    # The trace API spec has instrumentation leave the status Unset on success.
    assert span.status.status_code == StatusCode.UNSET
    assert not [key for key in attributes if key.startswith(LEGACY_PREFIXES)]
    assert GenAIAttributes.GEN_AI_SYSTEM not in attributes


def assert_no_content_attributes(span):
    assert GenAIAttributes.GEN_AI_INPUT_MESSAGES not in span.attributes
    assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes


def input_messages(span):
    return json.loads(span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])


def output_messages(span):
    return json.loads(span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])


def assert_message_in_logs(log: ReadableLogRecord, event_name: str, expected_content: dict):
    assert log.log_record.event_name == event_name
    assert log.log_record.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME) == PROVIDER

    if not expected_content:
        assert not log.log_record.body
    else:
        assert log.log_record.body
        assert dict(log.log_record.body) == expected_content


def assert_logs_in_span_context(logs, span):
    """Every event must carry the trace context of the span it belongs to."""
    assert logs
    for log in logs:
        assert log.log_record.trace_id == span.context.trace_id
        assert log.log_record.span_id == span.context.span_id


def _data_points(reader, name):
    metrics_data = reader.get_metrics_data()
    if metrics_data is None:
        return []
    return [
        point
        for resource_metrics in metrics_data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
        if metric.name == name
        for point in metric.data.data_points
    ]


def assert_metrics(reader, operation, response, model=MODEL):
    expected = {
        **SERVER,
        GenAIAttributes.GEN_AI_PROVIDER_NAME: PROVIDER,
        GenAIAttributes.GEN_AI_OPERATION_NAME: operation,
        GenAIAttributes.GEN_AI_REQUEST_MODEL: model,
        GenAIAttributes.GEN_AI_RESPONSE_MODEL: response.model,
    }

    token_points = {
        point.attributes[GenAIAttributes.GEN_AI_TOKEN_TYPE]: point
        for point in _data_points(reader, GenAIMetrics.GEN_AI_CLIENT_TOKEN_USAGE)
    }
    assert set(token_points) == {"input", "output"}
    assert token_points["input"].sum == response.usage.prompt_tokens
    assert token_points["output"].sum == response.usage.completion_tokens
    for token_type, point in token_points.items():
        assert dict(point.attributes) == {**expected, GenAIAttributes.GEN_AI_TOKEN_TYPE: token_type}

    duration_points = _data_points(reader, GenAIMetrics.GEN_AI_CLIENT_OPERATION_DURATION)
    assert len(duration_points) == 1
    assert dict(duration_points[0].attributes) == expected
    assert duration_points[0].count == 1
    assert duration_points[0].sum > 0

    # One count per choice, split by finish reason.
    choices_by_reason = {}
    for point in _data_points(reader, Meters.LLM_GENERATION_CHOICES):
        reason = point.attributes[SpanAttributes.GEN_AI_RESPONSE_FINISH_REASON]
        assert dict(point.attributes) == {**expected, SpanAttributes.GEN_AI_RESPONSE_FINISH_REASON: reason}
        choices_by_reason[reason] = point.value
    assert choices_by_reason == Counter(otel_finish_reason(choice) for choice in response.choices)


def assert_error_duration_metric(reader, operation, error_type):
    duration_points = _data_points(reader, GenAIMetrics.GEN_AI_CLIENT_OPERATION_DURATION)
    assert len(duration_points) == 1
    assert dict(duration_points[0].attributes) == {
        **SERVER,
        GenAIAttributes.GEN_AI_PROVIDER_NAME: PROVIDER,
        GenAIAttributes.GEN_AI_OPERATION_NAME: operation,
        GenAIAttributes.GEN_AI_REQUEST_MODEL: MODEL,
        ERROR_TYPE: error_type,
    }
    assert not _data_points(reader, GenAIMetrics.GEN_AI_CLIENT_TOKEN_USAGE)
    assert not _data_points(reader, Meters.LLM_GENERATION_CHOICES)


def assert_duration_metric_without_response(reader, operation):
    """Only the duration is recorded when there is no response model to read."""
    duration_points = _data_points(reader, GenAIMetrics.GEN_AI_CLIENT_OPERATION_DURATION)
    assert len(duration_points) == 1
    assert dict(duration_points[0].attributes) == {
        **SERVER,
        GenAIAttributes.GEN_AI_PROVIDER_NAME: PROVIDER,
        GenAIAttributes.GEN_AI_OPERATION_NAME: operation,
        GenAIAttributes.GEN_AI_REQUEST_MODEL: MODEL,
    }
    assert not _data_points(reader, GenAIMetrics.GEN_AI_CLIENT_TOKEN_USAGE)
    assert not _data_points(reader, Meters.LLM_GENERATION_CHOICES)
