from unittest.mock import Mock

import pytest
from aleph_alpha_client import CompletionRequest, Prompt
from opentelemetry.instrumentation.alephalpha import TRACELOOP_TRACE_CONTENT
from opentelemetry.sdk.logs import ReadableLogRecord
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


@pytest.mark.parametrize("argument_style", ["positional", "mixed", "keyword"])
def test_alephalpha_completion_request_model(
    argument_style, span_exporter, aleph_alpha_client, instrument_legacy, monkeypatch
):
    monkeypatch.setenv(TRACELOOP_TRACE_CONTENT, "true")
    request = CompletionRequest(prompt=Prompt.from_text("Hello"), maximum_tokens=20)
    model = "luminous-base"
    post_request = Mock(
        return_value={
            "model_version": "luminous-base-test-version",
            "completions": [{"completion": "Hi", "finish_reason": "stop"}],
            "num_tokens_prompt_total": 1,
            "num_tokens_generated": 1,
        }
    )
    monkeypatch.setattr(aleph_alpha_client, "_post_request", post_request)

    if argument_style == "positional":
        aleph_alpha_client.complete(request, model)
    elif argument_style == "mixed":
        aleph_alpha_client.complete(request, model=model)
    else:
        aleph_alpha_client.complete(request=request, model=model)

    post_request.assert_called_once_with("complete", request, model)
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "alephalpha.completion"
    assert span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL) == model
    assert span.attributes.get(f"{GenAIAttributes.GEN_AI_PROMPT}.0.content") == "Hello"


@pytest.mark.vcr
def test_alephalpha_completion(
    span_exporter, log_exporter, aleph_alpha_client, instrument_legacy
):
    prompt_text = "Tell me a joke about OpenTelemetry."
    params = {
        "prompt": Prompt.from_text(prompt_text),
        "maximum_tokens": 1000,
    }
    request = CompletionRequest(**params)
    response = aleph_alpha_client.complete(request, model="luminous-base")

    spans = span_exporter.get_finished_spans()
    together_span = spans[0]
    assert together_span.name == "alephalpha.completion"
    assert together_span.attributes.get("gen_ai.system") == "AlephAlpha"
    assert together_span.attributes.get("llm.request.type") == "completion"
    assert together_span.attributes.get("gen_ai.request.model") == "luminous-base"
    assert (
        together_span.attributes.get("gen_ai.prompt.0.content")
        == "Tell me a joke about OpenTelemetry."
    )
    assert (
        together_span.attributes.get("gen_ai.completion.0.content")
        == response.completions[0].completion
    )
    assert together_span.attributes.get("gen_ai.usage.input_tokens") == 9
    assert together_span.attributes.get(
        "llm.usage.total_tokens"
    ) == together_span.attributes.get(
        "gen_ai.usage.output_tokens"
    ) + together_span.attributes.get("gen_ai.usage.input_tokens")

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_alephalpha_completion_with_events_with_content(
    span_exporter, log_exporter, aleph_alpha_client, instrument_with_content
):
    prompt_text = "Tell me a joke about OpenTelemetry."
    params = {
        "prompt": Prompt.from_text(prompt_text),
        "maximum_tokens": 1000,
    }
    request = CompletionRequest(**params)
    response = aleph_alpha_client.complete(request, model="luminous-base")

    spans = span_exporter.get_finished_spans()
    together_span = spans[0]
    assert together_span.name == "alephalpha.completion"
    assert together_span.attributes.get("gen_ai.system") == "AlephAlpha"
    assert together_span.attributes.get("llm.request.type") == "completion"
    assert together_span.attributes.get("gen_ai.request.model") == "luminous-base"
    assert together_span.attributes.get("gen_ai.usage.input_tokens") == 9
    assert together_span.attributes.get(
        "llm.usage.total_tokens"
    ) == together_span.attributes.get(
        "gen_ai.usage.output_tokens"
    ) + together_span.attributes.get("gen_ai.usage.input_tokens")

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message = {
        "content": [
            {
                "controls": [],
                "data": "Tell me a joke about OpenTelemetry.",
                "type": "text",
            }
        ]
    }
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", user_message)

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "maximum_tokens",
        "message": {"content": response.completions[0].completion},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_alephalpha_completion_with_events_with_no_content(
    span_exporter, log_exporter, aleph_alpha_client, instrument_with_no_content
):
    prompt_text = "Tell me a joke about OpenTelemetry."
    params = {
        "prompt": Prompt.from_text(prompt_text),
        "maximum_tokens": 1000,
    }
    request = CompletionRequest(**params)
    aleph_alpha_client.complete(request, model="luminous-base")

    spans = span_exporter.get_finished_spans()
    together_span = spans[0]
    assert together_span.name == "alephalpha.completion"
    assert together_span.attributes.get("gen_ai.system") == "AlephAlpha"
    assert together_span.attributes.get("llm.request.type") == "completion"
    assert together_span.attributes.get("gen_ai.request.model") == "luminous-base"
    assert together_span.attributes.get("gen_ai.usage.input_tokens") == 9
    assert together_span.attributes.get(
        "llm.usage.total_tokens"
    ) == together_span.attributes.get(
        "gen_ai.usage.output_tokens"
    ) + together_span.attributes.get("gen_ai.usage.input_tokens")

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "maximum_tokens",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


def assert_message_in_logs(log: ReadableLogRecord, event_name: str, expected_content: dict):
    assert log.log_record.event_name == event_name
    assert log.log_record.attributes.get(GenAIAttributes.GEN_AI_SYSTEM) == "alephalpha"

    if not expected_content:
        assert not log.log_record.body
    else:
        assert log.log_record.body
        assert dict(log.log_record.body) == expected_content
