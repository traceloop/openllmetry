import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google import genai
from google.genai import types
from opentelemetry.instrumentation.google_generativeai import utils
from opentelemetry.instrumentation.google_generativeai.utils import server_attributes
from opentelemetry.trace import StatusCode, SpanKind
from opentelemetry.semconv_ai import (
    SpanAttributes,
    Meters
)
from opentelemetry.sdk.logs import ReadableLogRecord
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS, SERVER_PORT

from .request_config_cases import REQUEST_CONFIG_CASES


def assert_message_in_logs(log: ReadableLogRecord, event_name: str, expected_content: dict):
    assert log.log_record.event_name == event_name
    assert log.log_record.attributes.get(
        GenAIAttributes.GEN_AI_PROVIDER_NAME
    ) == GenAIAttributes.GenAiProviderNameValues.GCP_GEN_AI.value

    if not expected_content:
        assert not log.log_record.body
    else:
        assert log.log_record.body
        assert dict(log.log_record.body) == expected_content


@pytest.mark.vcr
def test_client_spans(exporter, genai_client):
    genai_client.chats.create(model="gemini-2.5-flash").send_message("What is ai?")
    spans = exporter.get_finished_spans()

    assert len(spans) > 0, "No spans were recorded"

    # The exporter is session-scoped, so take the span this test produced.
    gen_spans = [s for s in spans if s.name.startswith("generate_content ")]
    assert gen_spans, "generate_content span not found"
    span = gen_spans[-1]

    assert span.kind == SpanKind.CLIENT
    assert span.status.status_code == StatusCode.OK

    attrs = span.attributes

    assert (
        attrs[GenAIAttributes.GEN_AI_PROVIDER_NAME]
        == GenAIAttributes.GenAiProviderNameValues.GCP_GEN_AI.value
    )
    assert (
        attrs[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAIAttributes.GenAiOperationNameValues.GENERATE_CONTENT.value
    )
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "gemini-2.5-flash"
    assert attrs[GenAIAttributes.GEN_AI_RESPONSE_MODEL] == "gemini-2.5-flash"

    # Input messages are now a single JSON array
    assert "gen_ai.input.messages" in attrs
    input_messages = json.loads(attrs["gen_ai.input.messages"])
    assert len(input_messages) > 0
    assert input_messages[0]["role"] == "user"
    assert "parts" in input_messages[0]
    assert input_messages[0]["parts"][0]["type"] == "text"
    assert "content" in input_messages[0]["parts"][0]

    # Output messages are now a single JSON array (parts-based OTel schema)
    assert "gen_ai.output.messages" in attrs
    output_messages = json.loads(attrs["gen_ai.output.messages"])
    assert len(output_messages) > 0
    assert output_messages[0]["role"] == "assistant"
    assert "parts" in output_messages[0]
    assert output_messages[0]["parts"][0]["type"] == "text"
    assert "content" in output_messages[0]["parts"][0]

    assert GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS in attrs
    finish_reasons = attrs[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS]
    assert isinstance(finish_reasons, (list, tuple))
    assert len(finish_reasons) > 0

    # The cassette reports 877 candidate tokens and 1058 thinking tokens.
    assert attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 877 + 1058
    assert attrs[SpanAttributes.GEN_AI_USAGE_REASONING_TOKENS] == 1058
    assert (
        attrs[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS]
        + attrs[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == attrs[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS]
    )


@pytest.mark.vcr
def test_generate_metrics(metrics_test_context, genai_client, exporter):
    """`exporter` fixture instruments with the session MeterProvider so metrics are recorded."""
    _, reader = metrics_test_context

    # ---- Trigger a generic GenAI request ----
    genai_client.chats.create(model="gemini-2.5-flash").send_message("What is ai?")

    metrics_data = reader.get_metrics_data()
    resource_metrics = metrics_data.resource_metrics

    # ---- ResourceMetrics ----
    assert resource_metrics, "No ResourceMetrics emitted"

    rm = resource_metrics[0]
    assert rm.scope_metrics, "No ScopeMetrics found"

    # Aggregate across scopes: SDK internal metrics share the reader with app instrumentation.
    metrics = {}
    instrument_scope = None
    for sm in rm.scope_metrics:
        for m in sm.metrics:
            metrics[m.name] = m
        if any(
            name in (Meters.LLM_OPERATION_DURATION, Meters.LLM_TOKEN_USAGE)
            for name in (x.name for x in sm.metrics)
        ):
            instrument_scope = sm.scope

    assert instrument_scope and instrument_scope.name, "GenAI metrics scope not found"

    # ---- Required metrics (semantic conventions) ----
    required_metrics = {
        Meters.LLM_OPERATION_DURATION,
        Meters.LLM_TOKEN_USAGE,
    }
    assert required_metrics.issubset(metrics.keys())

    duration_metric = metrics[Meters.LLM_OPERATION_DURATION]

    assert duration_metric.unit is not None
    assert duration_metric.data.data_points

    duration_dp = next(
        dp for dp in duration_metric.data.data_points if dp.count >= 1
    )

    # Minimal semantic validation
    assert duration_dp.count >= 1
    assert duration_dp.sum >= 0

    # Required attributes (values are intentionally not hard-coded)
    assert GenAIAttributes.GEN_AI_PROVIDER_NAME in duration_dp.attributes
    assert GenAIAttributes.GEN_AI_OPERATION_NAME in duration_dp.attributes
    assert GenAIAttributes.GEN_AI_REQUEST_MODEL in duration_dp.attributes
    assert GenAIAttributes.GEN_AI_RESPONSE_MODEL in duration_dp.attributes

    token_metric = metrics[Meters.LLM_TOKEN_USAGE]

    assert token_metric.unit == "token"
    assert token_metric.data.data_points

    token_points_by_type = {
        dp.attributes.get(GenAIAttributes.GEN_AI_TOKEN_TYPE): dp
        for dp in token_metric.data.data_points
    }

    # Both input & output tokens must exist
    assert {"input", "output"}.issubset(token_points_by_type.keys())

    # The cassette reports 711 candidate tokens and 1096 thinking tokens.
    # The meter provider is shared by the session, so the output data point
    # sums every generate_content span recorded so far.
    gen_spans = [
        s for s in exporter.get_finished_spans()
        if s.name.startswith("generate_content ")
    ]
    assert gen_spans[-1].attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 711 + 1096
    assert token_points_by_type["output"].sum == sum(
        s.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] for s in gen_spans
    )

    for token_type, dp in token_points_by_type.items():
        assert dp.count >= 1
        assert dp.sum >= 0

        # Required semantic attributes
        assert GenAIAttributes.GEN_AI_PROVIDER_NAME in dp.attributes
        assert GenAIAttributes.GEN_AI_OPERATION_NAME in dp.attributes
        assert GenAIAttributes.GEN_AI_REQUEST_MODEL in dp.attributes
        assert GenAIAttributes.GEN_AI_RESPONSE_MODEL in dp.attributes


_DICT_CONFIG = {
    "temperature": 0.3,
    "top_p": 0.9,
    "top_k": 40,
    "max_output_tokens": 300,
    "seed": 7,
    "stop_sequences": ["END"],
    "system_instruction": "Answer in one short sentence.",
    "tools": [
        {
            "function_declarations": [
                {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {"city": {"type": "STRING"}},
                        "required": ["city"],
                    },
                }
            ]
        }
    ],
}


def _generate(genai_client, call, config):
    kwargs = {"model": "gemini-3.5-flash-lite", "contents": "What is AI?", "config": config}
    models, aio_models = genai_client.models, genai_client.aio.models

    async def consume_async_stream():
        async for _ in await aio_models.generate_content_stream(**kwargs):
            pass

    if call == "sync":
        models.generate_content(**kwargs)
    elif call == "sync_stream":
        for _ in models.generate_content_stream(**kwargs):
            pass
    elif call == "async":
        asyncio.run(aio_models.generate_content(**kwargs))
    else:
        asyncio.run(consume_async_stream())


@pytest.mark.vcr
@pytest.mark.parametrize("call", ["sync", "sync_stream", "async", "async_stream"])
def test_client_records_request_attributes_from_dict_config(exporter, genai_client, call):
    exporter.clear()

    _generate(genai_client, call, dict(_DICT_CONFIG))

    spans = [s for s in exporter.get_finished_spans() if s.name.startswith("generate_content ")]
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs[SERVER_ADDRESS] == "generativelanguage.googleapis.com"
    assert attrs[SERVER_PORT] == 443
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.3
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.9
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_TOP_K] == 40.0
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 300
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_SEED] == 7
    assert list(attrs[GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES]) == ["END"]
    assert json.loads(attrs[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS]) == [
        {"type": "text", "content": "Answer in one short sentence."}
    ]
    tools = json.loads(attrs[GenAIAttributes.GEN_AI_TOOL_DEFINITIONS])
    assert tools[0]["function_declarations"][0]["name"] == "get_weather"


def test_set_model_request_attributes_reads_system_instruction_from_config(monkeypatch):
    from opentelemetry.instrumentation.google_generativeai import span_utils as su

    monkeypatch.setattr(su, "should_send_prompts", lambda: True)

    span = MagicMock()
    span.is_recording.return_value = True

    class GenerateContentConfig:
        system_instruction = "Reply in one sentence."

    su.set_model_request_attributes(span, {"config": GenerateContentConfig()}, "gemini-pro")

    sys_attr_calls = [
        c[0]
        for c in span.set_attribute.call_args_list
        if c[0][0] == GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS
    ]
    assert len(sys_attr_calls) == 1
    parts = json.loads(sys_attr_calls[0][1])
    assert parts[0]["type"] == "text"
    assert parts[0]["content"] == "Reply in one sentence."


@pytest.mark.parametrize("config, check", REQUEST_CONFIG_CASES)
def test_handle_request_reads_request_params_from_config(
    monkeypatch, config, check
):
    from opentelemetry.instrumentation.google_generativeai import (
        _handle_request,
        span_utils as su,
    )

    monkeypatch.setattr(su, "should_send_prompts", lambda: True)

    span = MagicMock()
    span.is_recording.return_value = True
    _handle_request(span, (), {"contents": "hi", "config": config}, "gemini-pro", None)
    check({c[0][0]: c[0][1] for c in span.set_attribute.call_args_list})


def test_set_model_response_attributes_emits_cache_read_tokens():
    from opentelemetry.instrumentation.google_generativeai import span_utils as su

    span = MagicMock()
    span.is_recording.return_value = True

    class UsageMetadata:
        total_token_count = 150
        candidates_token_count = 50
        prompt_token_count = 100
        cached_content_token_count = 40

    class Response:
        usage_metadata = UsageMetadata()
        response_id = None

    su.set_model_response_attributes(span, Response(), "gemini-pro", token_histogram=None)

    set_attr_calls = {c[0][0]: c[0][1] for c in span.set_attribute.call_args_list}
    assert set_attr_calls[SpanAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] == 40


def test_set_model_response_attributes_no_cache_read_tokens_when_absent():
    from opentelemetry.instrumentation.google_generativeai import span_utils as su

    span = MagicMock()
    span.is_recording.return_value = True

    class UsageMetadata:
        total_token_count = 150
        candidates_token_count = 50
        prompt_token_count = 100
        # no cached_content_token_count attribute

    class Response:
        usage_metadata = UsageMetadata()
        response_id = None

    su.set_model_response_attributes(span, Response(), "gemini-pro", token_histogram=None)

    set_attr_keys = [c[0][0] for c in span.set_attribute.call_args_list]
    assert SpanAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS not in set_attr_keys


@pytest.mark.parametrize(
    "candidates, thoughts, expected_output",
    [(2, None, 2), (None, 300, 300)],
)
def test_set_model_response_attributes_missing_token_counts(
    candidates, thoughts, expected_output
):
    from google.genai import types
    from opentelemetry.instrumentation.google_generativeai import span_utils as su

    span = MagicMock()
    span.is_recording.return_value = True
    token_histogram = MagicMock()
    response = types.GenerateContentResponse(
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=candidates,
            thoughts_token_count=thoughts,
        )
    )

    su.set_model_response_attributes(
        span, response, "gemini-2.5-flash", token_histogram=token_histogram
    )

    set_attr_calls = {c[0][0]: c[0][1] for c in span.set_attribute.call_args_list}
    assert set_attr_calls[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == expected_output
    if thoughts is None:
        assert SpanAttributes.GEN_AI_USAGE_REASONING_TOKENS not in set_attr_calls
    else:
        assert set_attr_calls[SpanAttributes.GEN_AI_USAGE_REASONING_TOKENS] == thoughts
    recorded = {
        c.kwargs["attributes"][GenAIAttributes.GEN_AI_TOKEN_TYPE]: c.args[0]
        for c in token_histogram.record.call_args_list
    }
    assert recorded["output"] == expected_output


@pytest.mark.parametrize(
    "http_options, expected",
    [
        (None, {SERVER_ADDRESS: "generativelanguage.googleapis.com", SERVER_PORT: 443}),
        ({"base_url": "http://localhost:8000"}, {SERVER_ADDRESS: "localhost", SERVER_PORT: 8000}),
        ({"base_url": "http://my-endpoint.internal"}, {SERVER_ADDRESS: "my-endpoint.internal", SERVER_PORT: 80}),
    ],
)
def test_server_attributes_come_from_the_client_base_url(http_options, expected):
    client = genai.Client(api_key="test", http_options=http_options)
    assert server_attributes(client.models) == expected
    assert server_attributes(client.aio.models) == expected


@pytest.mark.parametrize(
    "config, expected",
    [
        ({"http_options": {"base_url": "http://localhost:8000"}}, {SERVER_ADDRESS: "localhost", SERVER_PORT: 8000}),
        ({"httpOptions": {"baseUrl": "http://localhost:8000"}}, {SERVER_ADDRESS: "localhost", SERVER_PORT: 8000}),
        (
            types.GenerateContentConfig(http_options=types.HttpOptions(base_url="http://localhost:8000")),
            {SERVER_ADDRESS: "localhost", SERVER_PORT: 8000},
        ),
        ({"http_options": {"timeout": 1000}}, {SERVER_ADDRESS: "generativelanguage.googleapis.com", SERVER_PORT: 443}),
        ({"temperature": 0.3}, {SERVER_ADDRESS: "generativelanguage.googleapis.com", SERVER_PORT: 443}),
    ],
)
def test_server_attributes_prefer_the_base_url_of_the_call(config, expected):
    client = genai.Client(api_key="test")
    assert server_attributes(client.models, config) == expected


@pytest.mark.parametrize(
    "config",
    [
        {"httpOptions": {"baseUrl": "http://localhost:8000"}},
        {"httpOptions": {"base_url": "http://localhost:8000"}},
        {"http_options": {"baseUrl": "http://localhost:8000"}},
    ],
)
def test_server_attributes_skip_camel_case_keys_before_google_genai_1_8(monkeypatch, config):
    """google-genai before 1.8.0 ignores these keys and calls the base URL of the client."""
    monkeypatch.setattr(utils, "_READS_CAMEL_CASE", False)
    client = genai.Client(api_key="test")
    assert server_attributes(client.models, config) == {
        SERVER_ADDRESS: "generativelanguage.googleapis.com",
        SERVER_PORT: 443,
    }


@pytest.mark.parametrize("call", ["sync", "async"])
def test_span_records_the_base_url_of_the_call(exporter, genai_client, call):
    exporter.clear()
    # Nothing listens on this port, so the call fails after the span has started.
    config = {"http_options": {"base_url": "http://127.0.0.1:9", "timeout": 1000}}

    with pytest.raises(Exception):
        _generate(genai_client, call, config)

    spans = [s for s in exporter.get_finished_spans() if s.name.startswith("generate_content ")]
    assert len(spans) == 1
    assert spans[0].attributes[SERVER_ADDRESS] == "127.0.0.1"
    assert spans[0].attributes[SERVER_PORT] == 9


def test_server_attributes_read_dict_http_options():
    """Early google-genai 1.x releases keep the client's HTTP options as a dict."""
    models = SimpleNamespace(_api_client=SimpleNamespace(_http_options={"base_url": "http://localhost:8000/"}))
    assert server_attributes(models) == {SERVER_ADDRESS: "localhost", SERVER_PORT: 8000}


@pytest.mark.parametrize("base_url", [None, "not a url", "http://localhost:port"])
def test_server_attributes_are_empty_without_a_usable_base_url(base_url):
    models = SimpleNamespace(_api_client=SimpleNamespace(_http_options=SimpleNamespace(base_url=base_url)))
    assert server_attributes(models) == {}
