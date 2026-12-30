import io
import json
import logging
from unittest.mock import MagicMock

import pytest
from opentelemetry.instrumentation.bedrock.config import Config
from opentelemetry.instrumentation.bedrock.streaming_wrapper import StreamingWrapper
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GenAiOperationNameValues,
    GenAiSystemValues,
)
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS, SERVER_PORT
from opentelemetry.semconv_ai import SpanAttributes

from tests.traces import assert_message_in_logs


def test_streaming_wrapper_does_not_log_accumulated_body(
    monkeypatch, caplog
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    tool_input = '{"city": "Paris"}'
    events = [
        {"contentBlockStart": {"start": {"toolUse": {"name": "get_weather", "toolUseId": "tooluse_1"}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": tool_input}}}},
        {"messageStop": {"stopReason": "tool_use"}},
    ]
    chunks = [{"chunk": {"bytes": json.dumps(event).encode()}} for event in events]
    stream = MagicMock()
    stream.__iter__.return_value = iter(chunks)
    bodies = []

    with caplog.at_level(logging.DEBUG, logger=StreamingWrapper.__module__):
        assert list(StreamingWrapper(stream, bodies.append)) == chunks

    assert bodies[0]["tool_blocks"][0]["input"] == tool_input
    assert tool_input not in caplog.text


def test_streaming_wrapper_skips_content_block_stop_without_error(monkeypatch):
    exceptions = []
    monkeypatch.setattr(Config, "exception_logger", exceptions.append)
    events = [
        {"contentBlockDelta": {"delta": {"text": "Hello"}, "contentBlockIndex": 0}},
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {
            "contentBlockStart": {
                "start": {"toolUse": {"name": "get_weather", "toolUseId": "tooluse_1"}},
                "contentBlockIndex": 1,
            }
        },
        {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"city": "Paris"}'}}, "contentBlockIndex": 1}},
        {"contentBlockStop": {"contentBlockIndex": 1}},
        {"messageStop": {"stopReason": "tool_use"}},
    ]
    chunks = [{"chunk": {"bytes": json.dumps(event).encode()}} for event in events]
    stream = MagicMock()
    stream.__iter__.return_value = iter(chunks)
    bodies = []

    assert list(StreamingWrapper(stream, bodies.append)) == chunks

    assert exceptions == []
    assert "contentBlockStop" not in bodies[0]
    assert bodies[0]["outputText"] == "Hello"
    assert bodies[0]["tool_blocks"][0]["input"] == '{"city": "Paris"}'
    assert bodies[0]["stop_reason"] == "tool_use"


@pytest.mark.vcr
def test_nova_completion(instrument_legacy, brt, span_exporter, log_exporter):
    system_list = [{"text": "tell me a very two sentence story."}]
    message_list = [{"role": "user", "content": [{"text": "A camping trip"}]}]
    inf_params = {"maxTokens": 500, "topP": 0.9, "topK": 20, "temperature": 0.7}
    request_body = {
        "schemaVersion": "messages-v1",
        "messages": message_list,
        "system": system_list,
        "inferenceConfig": inf_params,
    }

    modelId = "amazon.nova-lite-v1:0"
    accept = "application/json"
    contentType = "application/json"

    response = brt.invoke_model(
        body=json.dumps(request_body),
        modelId=modelId,
        accept=accept,
        contentType=contentType,
    )

    response_body = json.loads(response.get("body").read())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"

    # Assert on vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value
    assert bedrock_span.attributes[SERVER_ADDRESS] == "bedrock-runtime.us-east-1.amazonaws.com"
    assert bedrock_span.attributes[SERVER_PORT] == 443

    # Assert on request type — messages-based request → chat
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAiOperationNameValues.CHAT.value
    )

    # Assert on system instructions
    system_instructions = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS])
    assert system_instructions[0]["content"] == system_list[0].get("text")

    # Assert on prompt
    input_messages = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"] == [{"type": "text", "content": "A camping trip"}]

    # Assert on response — one OutputMessage with all content blocks as parts
    generated_text = response_body["output"]["message"]["content"]
    output_messages = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert len(output_messages) == 1
    assert output_messages[0]["finish_reason"] == "stop"
    for i in range(len(generated_text)):
        assert output_messages[0]["parts"][i]["content"] == generated_text[i]["text"]

    # Assert on finish reasons
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)

    # Assert on other request parameters
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 500
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.7
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.9
    # There is no response id for Amazon Titan models in the response body,
    # only request id in the response.
    assert bedrock_span.attributes.get("gen_ai.response.id") is None

    # Token usage — values from the recorded cassette.
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 30
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 51

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_nova_completion_with_events_with_content(
    instrument_with_content, brt, span_exporter, log_exporter
):
    system_list = [{"text": "tell me a very two sentence story."}]
    message_list = [{"role": "user", "content": [{"text": "A camping trip"}]}]
    inf_params = {"maxTokens": 500, "topP": 0.9, "topK": 20, "temperature": 0.7}
    request_body = {
        "schemaVersion": "messages-v1",
        "messages": message_list,
        "system": system_list,
        "inferenceConfig": inf_params,
    }

    modelId = "amazon.nova-lite-v1:0"
    accept = "application/json"
    contentType = "application/json"

    response = brt.invoke_model(
        body=json.dumps(request_body),
        modelId=modelId,
        accept=accept,
        contentType=contentType,
    )

    response_body = json.loads(response.get("body").read())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"

    # Assert on vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value

    # Assert on request type — messages-based request → chat
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAiOperationNameValues.CHAT.value
    )

    # Assert on response
    generated_text = response_body["output"]["message"]["content"]

    # Assert on other request parameters
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 500
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.7
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.9
    # There is no response id for Amazon Titan models in the response body,
    # only request id in the response.
    assert bedrock_span.attributes.get("gen_ai.response.id") is None

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    # Validate system message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.system.message",
        {"content": "tell me a very two sentence story."},
    )

    # Validate user message Event
    user_message_log = logs[1]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {"content": [{"text": "A camping trip"}]},
    )

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {"content": generated_text},
    }
    assert_message_in_logs(logs[2], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_nova_completion_with_events_with_no_content(
    instrument_with_no_content, brt, span_exporter, log_exporter
):
    system_list = [{"text": "tell me a very two sentence story."}]
    message_list = [{"role": "user", "content": [{"text": "A camping trip"}]}]
    inf_params = {"maxTokens": 500, "topP": 0.9, "topK": 20, "temperature": 0.7}
    request_body = {
        "schemaVersion": "messages-v1",
        "messages": message_list,
        "system": system_list,
        "inferenceConfig": inf_params,
    }

    modelId = "amazon.nova-lite-v1:0"
    accept = "application/json"
    contentType = "application/json"

    brt.invoke_model(
        body=json.dumps(request_body),
        modelId=modelId,
        accept=accept,
        contentType=contentType,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"

    # Assert on vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value

    # Assert on request type — messages-based request → chat
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAiOperationNameValues.CHAT.value
    )

    # Assert on other request parameters
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 500
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.7
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.9
    # There is no response id for Amazon Titan models in the response body,
    # only request id in the response.
    assert bedrock_span.attributes.get("gen_ai.response.id") is None

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    # Validate system message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.system.message", {})

    # Validate user message Event
    user_message_log = logs[1]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[2], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_nova_invoke_stream(instrument_legacy, brt, span_exporter, log_exporter):
    system_list = [{"text": "tell me a very two sentence story."}]
    message_list = [{"role": "user", "content": [{"text": "A camping trip"}]}]
    inf_params = {"maxTokens": 500, "topP": 0.9, "topK": 20, "temperature": 0.7}
    request_body = {
        "schemaVersion": "messages-v1",
        "messages": message_list,
        "system": system_list,
        "inferenceConfig": inf_params,
    }

    modelId = "amazon.nova-lite-v1:0"
    accept = "application/json"
    contentType = "application/json"

    response = brt.invoke_model_with_response_stream(
        body=json.dumps(request_body),
        modelId=modelId,
        accept=accept,
        contentType=contentType,
    )

    stream = response.get("body")
    generated_text = []
    if stream:
        for event in stream:
            if "chunk" in event:
                response_body = json.loads(event["chunk"].get("bytes").decode())
                assert response_body is not None
                content_block_delta = response_body.get("contentBlockDelta")
                if content_block_delta:
                    generated_text.append(content_block_delta.get("delta").get("text"))

    assert len(generated_text) > 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"

    # Assert on vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value
    assert bedrock_span.attributes[SERVER_ADDRESS] == "bedrock-runtime.us-east-1.amazonaws.com"
    assert bedrock_span.attributes[SERVER_PORT] == 443

    # Assert on request type — messages-based request → chat
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAiOperationNameValues.CHAT.value
    )

    # Assert on system instructions
    system_instructions = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS])
    assert system_instructions[0]["content"] == system_list[0].get("text")

    # Assert on prompt
    input_messages = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"] == [{"type": "text", "content": "A camping trip"}]

    # Assert on response
    completion_msg = "".join(generated_text)
    output_messages = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert output_messages[0]["parts"][0]["content"] == completion_msg
    assert output_messages[0]["finish_reason"] == "stop"
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)

    # Assert on other request parameters
    assert bedrock_span.attributes[
        GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS
    ] == inf_params.get("maxTokens")
    assert bedrock_span.attributes[
        GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE
    ] == inf_params.get("temperature")
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == inf_params.get(
        "topP"
    )
    # There is no response id for Amazon Titan models in the response body,
    # only request id in the response.
    assert bedrock_span.attributes.get("gen_ai.response.id") is None

    # Token usage — usage comes from the trailing `metadata` event in the stream.
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] > 0
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] > 0

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_nova_invoke_stream_tool_use(instrument_legacy, brt, span_exporter, log_exporter):
    request_body = {
        "schemaVersion": "messages-v1",
        "messages": [
            {"role": "user", "content": [{"text": "What's the weather in Paris? Use the tool."}]}
        ],
        "inferenceConfig": {"maxTokens": 300},
        "toolConfig": {
            "tools": [
                {
                    "toolSpec": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "inputSchema": {
                            "json": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            }
                        },
                    }
                }
            ]
        },
    }

    response = brt.invoke_model_with_response_stream(
        body=json.dumps(request_body),
        modelId="amazon.nova-lite-v1:0",
        accept="application/json",
        contentType="application/json",
    )

    generated_text = []
    tool_uses = []
    for event in response.get("body"):
        response_body = json.loads(event["chunk"].get("bytes").decode())
        start = response_body.get("contentBlockStart", {}).get("start", {})
        if "toolUse" in start:
            tool_uses.append({**start["toolUse"], "input": ""})
        delta = response_body.get("contentBlockDelta", {}).get("delta", {})
        if "text" in delta:
            generated_text.append(delta["text"])
        if "toolUse" in delta:
            tool_uses[-1]["input"] += delta["toolUse"]["input"]

    assert len(tool_uses) == 1

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    bedrock_span = spans[0]

    output_messages = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert output_messages[0]["finish_reason"] == "tool_call"
    assert output_messages[0]["parts"] == [
        {"type": "text", "content": "".join(generated_text)},
        {
            "type": "tool_call",
            "name": "get_weather",
            "id": tool_uses[0]["toolUseId"],
            "arguments": json.loads(tool_uses[0]["input"]),
        },
    ]
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("tool_call",)

    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] > 0
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] > 0


@pytest.mark.vcr
def test_nova_invoke_stream_with_events_with_content(
    instrument_with_content, brt, span_exporter, log_exporter
):
    system_list = [{"text": "tell me a very two sentence story."}]
    message_list = [{"role": "user", "content": [{"text": "A camping trip"}]}]
    inf_params = {"maxTokens": 500, "topP": 0.9, "topK": 20, "temperature": 0.7}
    request_body = {
        "schemaVersion": "messages-v1",
        "messages": message_list,
        "system": system_list,
        "inferenceConfig": inf_params,
    }

    modelId = "amazon.nova-lite-v1:0"
    accept = "application/json"
    contentType = "application/json"

    response = brt.invoke_model_with_response_stream(
        body=json.dumps(request_body),
        modelId=modelId,
        accept=accept,
        contentType=contentType,
    )

    stream = response.get("body")
    generated_text = []
    if stream:
        for event in stream:
            if "chunk" in event:
                response_body = json.loads(event["chunk"].get("bytes").decode())
                assert response_body is not None
                content_block_delta = response_body.get("contentBlockDelta")
                if content_block_delta:
                    generated_text.append(content_block_delta.get("delta").get("text"))

    assert len(generated_text) > 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"

    # Assert on vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value

    # Assert on request type — messages-based request → chat
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAiOperationNameValues.CHAT.value
    )

    # Assert on response
    completion_msg = "".join(generated_text)

    # Assert on other request parameters
    assert bedrock_span.attributes[
        GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS
    ] == inf_params.get("maxTokens")
    assert bedrock_span.attributes[
        GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE
    ] == inf_params.get("temperature")
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == inf_params.get(
        "topP"
    )
    # There is no response id for Amazon Titan models in the response body,
    # only request id in the response.
    assert bedrock_span.attributes.get("gen_ai.response.id") is None

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    # Validate system message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.system.message",
        {"content": "tell me a very two sentence story."},
    )

    # Validate user message Event
    user_message_log = logs[1]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {"content": [{"text": "A camping trip"}]},
    )

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {"content": completion_msg},
    }
    assert_message_in_logs(logs[2], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_nova_invoke_stream_with_events_with_no_content(
    instrument_with_no_content, brt, span_exporter, log_exporter
):
    system_list = [{"text": "tell me a very two sentence story."}]
    message_list = [{"role": "user", "content": [{"text": "A camping trip"}]}]
    inf_params = {"maxTokens": 500, "topP": 0.9, "topK": 20, "temperature": 0.7}
    request_body = {
        "schemaVersion": "messages-v1",
        "messages": message_list,
        "system": system_list,
        "inferenceConfig": inf_params,
    }

    modelId = "amazon.nova-lite-v1:0"
    accept = "application/json"
    contentType = "application/json"

    response = brt.invoke_model_with_response_stream(
        body=json.dumps(request_body),
        modelId=modelId,
        accept=accept,
        contentType=contentType,
    )

    stream = response.get("body")
    generated_text = []
    if stream:
        for event in stream:
            if "chunk" in event:
                response_body = json.loads(event["chunk"].get("bytes").decode())
                assert response_body is not None
                content_block_delta = response_body.get("contentBlockDelta")
                if content_block_delta:
                    generated_text.append(content_block_delta.get("delta").get("text"))

    assert len(generated_text) > 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"

    # Assert on vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value

    # Assert on request type — messages-based request → chat
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAiOperationNameValues.CHAT.value
    )

    # Assert on other request parameters
    assert bedrock_span.attributes[
        GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS
    ] == inf_params.get("maxTokens")
    assert bedrock_span.attributes[
        GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE
    ] == inf_params.get("temperature")
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == inf_params.get(
        "topP"
    )
    # There is no response id for Amazon Titan models in the response body,
    # only request id in the response.
    assert bedrock_span.attributes.get("gen_ai.response.id") is None

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    # Validate system message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.system.message", {})

    # Validate user message Event
    user_message_log = logs[1]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[2], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_nova_converse(instrument_legacy, brt, span_exporter, log_exporter):
    guardrail = {
        "guardrailIdentifier": "5zwrmdlsra2e",
        "guardrailVersion": "DRAFT",
        "trace": "enabled",
    }
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "guardContent": {
                        "text": {
                            "text": "Tokyo is the capital of Japan."
                            + "The Greater Tokyo area is the most populous metropolitan area in the world.",
                            "qualifiers": ["grounding_source"],
                        }
                    }
                },
                {
                    "guardContent": {
                        "text": {
                            "text": "What is the capital of Japan?",
                            "qualifiers": ["query"],
                        }
                    }
                },
                {"text": "What is the capital of Japan?"},
            ],
        }
    ]

    system = [{"text": "You are a helpful assistant"}]

    modelId = "amazon.nova-lite-v1:0"

    inf_params = {"maxTokens": 300, "topP": 0.1, "temperature": 0.3}

    response = brt.converse(
        modelId=modelId,
        messages=messages,
        guardrailConfig=guardrail,
        system=system,
        inferenceConfig=inf_params,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"

    # Assert on vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value
    assert bedrock_span.attributes[SERVER_ADDRESS] == "bedrock-runtime.us-east-1.amazonaws.com"
    assert bedrock_span.attributes[SERVER_PORT] == 443

    # Assert on request type
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == GenAiOperationNameValues.CHAT.value

    # Assert on system instructions
    system_instructions = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS])
    assert system_instructions[0]["content"] == system[0].get("text")

    # Assert on prompt
    input_messages = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    # User content has 3 blocks: 2 guardContent + 1 text, each becomes a part
    assert len(input_messages[0]["parts"]) == 3
    assert input_messages[0]["parts"][0]["type"] == "text"
    assert input_messages[0]["parts"][2]["content"] == "What is the capital of Japan?"

    # Assert on response (guardrail_intervened maps to content_filter) — one OutputMessage
    generated_text = response["output"]["message"]["content"]
    output_messages = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert len(output_messages) == 1
    assert output_messages[0]["finish_reason"] == "content_filter"
    for i in range(len(generated_text)):
        assert output_messages[0]["parts"][i]["content"] == generated_text[i]["text"]

    # Assert on finish reasons
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("content_filter",)

    # Assert on other request parameters
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 300
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.3
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.1

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_nova_converse_with_events_with_content(
    instrument_with_content, brt, span_exporter, log_exporter
):
    guardrail = {
        "guardrailIdentifier": "5zwrmdlsra2e",
        "guardrailVersion": "DRAFT",
        "trace": "enabled",
    }
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "guardContent": {
                        "text": {
                            "text": "Tokyo is the capital of Japan."
                            + "The Greater Tokyo area is the most populous metropolitan area in the world.",
                            "qualifiers": ["grounding_source"],
                        }
                    }
                },
                {
                    "guardContent": {
                        "text": {
                            "text": "What is the capital of Japan?",
                            "qualifiers": ["query"],
                        }
                    }
                },
                {"text": "What is the capital of Japan?"},
            ],
        }
    ]

    system = [{"text": "You are a helpful assistant"}]

    modelId = "amazon.nova-lite-v1:0"

    inf_params = {"maxTokens": 300, "topP": 0.1, "temperature": 0.3}

    response = brt.converse(
        modelId=modelId,
        messages=messages,
        guardrailConfig=guardrail,
        system=system,
        inferenceConfig=inf_params,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"

    # Assert on vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value

    # Assert on request type
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == GenAiOperationNameValues.CHAT.value

    # Assert on other request parameters
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 300
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.3
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.1

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    # Validate system message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.system.message",
        {"content": "You are a helpful assistant"},
    )

    # Validate user message Event
    user_message_log = logs[1]
    assert_message_in_logs(
        user_message_log, "gen_ai.user.message", {"content": messages[0]["content"]}
    )

    # Validate the ai response
    generated_text = response["output"]["message"]["content"]
    choice_event = {
        "index": 0,
        "finish_reason": "content_filter",
        "message": {"content": generated_text},
    }
    assert_message_in_logs(logs[2], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_nova_converse_with_events_with_no_content(
    instrument_with_no_content, brt, span_exporter, log_exporter
):
    guardrail = {
        "guardrailIdentifier": "5zwrmdlsra2e",
        "guardrailVersion": "DRAFT",
        "trace": "enabled",
    }
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "guardContent": {
                        "text": {
                            "text": "Tokyo is the capital of Japan."
                            + "The Greater Tokyo area is the most populous metropolitan area in the world.",
                            "qualifiers": ["grounding_source"],
                        }
                    }
                },
                {
                    "guardContent": {
                        "text": {
                            "text": "What is the capital of Japan?",
                            "qualifiers": ["query"],
                        }
                    }
                },
                {"text": "What is the capital of Japan?"},
            ],
        }
    ]

    system = [{"text": "You are a helpful assistant"}]

    modelId = "amazon.nova-lite-v1:0"

    inf_params = {"maxTokens": 300, "topP": 0.1, "temperature": 0.3}

    brt.converse(
        modelId=modelId,
        messages=messages,
        guardrailConfig=guardrail,
        system=system,
        inferenceConfig=inf_params,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"

    # Assert on vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value

    # Assert on request type
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == GenAiOperationNameValues.CHAT.value

    # Assert on other request parameters
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 300
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.3
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.1

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    # Validate system message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.system.message", {})

    # Validate user message Event
    user_message_log = logs[1]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "content_filter",
        "message": {},
    }
    assert_message_in_logs(logs[2], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_nova_converse_stream(instrument_legacy, brt, span_exporter, log_exporter):
    guardrail = {
        "guardrailIdentifier": "5zwrmdlsra2e",
        "guardrailVersion": "DRAFT",
        "trace": "enabled",
    }
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "guardContent": {
                        "text": {
                            "text": "Tokyo is the capital of Japan."
                            + "The Greater Tokyo area is the most populous metropolitan area in the world.",
                            "qualifiers": ["grounding_source"],
                        }
                    }
                },
                {
                    "guardContent": {
                        "text": {
                            "text": "What is the capital of Japan?",
                            "qualifiers": ["query"],
                        }
                    }
                },
                {"text": "What is the capital of Japan?"},
            ],
        }
    ]

    system = [{"text": "You are a helpful assistant"}]

    modelId = "amazon.nova-lite-v1:0"

    inf_params = {"maxTokens": 300, "topP": 0.1, "temperature": 0.3}

    response = brt.converse_stream(
        modelId=modelId,
        messages=messages,
        guardrailConfig=guardrail,
        system=system,
        inferenceConfig=inf_params,
    )

    stream = response.get("stream")

    response_role = None
    content = ""
    inputTokens = 0
    outputTokens = 0

    if stream:
        for event in stream:
            if "messageStart" in event:
                response_role = event["messageStart"]["role"]

            if "contentBlockDelta" in event:
                content += event["contentBlockDelta"]["delta"]["text"]

            if "metadata" in event:
                metadata = event["metadata"]
                if "usage" in metadata:
                    inputTokens = metadata["usage"]["inputTokens"]
                    outputTokens = metadata["usage"]["outputTokens"]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"

    # Assert on vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value
    assert bedrock_span.attributes[SERVER_ADDRESS] == "bedrock-runtime.us-east-1.amazonaws.com"
    assert bedrock_span.attributes[SERVER_PORT] == 443

    # Assert on request type
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == GenAiOperationNameValues.CHAT.value

    # Assert on system instructions
    system_instructions = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_SYSTEM_INSTRUCTIONS])
    assert system_instructions[0]["content"] == system[0].get("text")

    # Assert on prompt
    input_messages = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    # User content has 3 blocks: 2 guardContent + 1 text, each becomes a part
    assert len(input_messages[0]["parts"]) == 3
    assert input_messages[0]["parts"][0]["type"] == "text"
    assert input_messages[0]["parts"][2]["content"] == "What is the capital of Japan?"

    # Assert on response (guardrail_intervened maps to content_filter)
    output_messages = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert output_messages[0]["parts"][0]["content"] == content
    assert output_messages[0]["role"] == response_role
    assert output_messages[0]["finish_reason"] == "content_filter"

    # Assert on finish reasons
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("content_filter",)

    # Assert on other request parameters
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 300
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.3
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.1

    # Assert on usage data
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == inputTokens
    )
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == outputTokens
    )
    assert (
        bedrock_span.attributes[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS]
        == inputTokens + outputTokens
    )

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_nova_converse_stream_with_events_with_content(
    instrument_with_content, brt, span_exporter, log_exporter
):
    guardrail = {
        "guardrailIdentifier": "5zwrmdlsra2e",
        "guardrailVersion": "DRAFT",
        "trace": "enabled",
    }
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "guardContent": {
                        "text": {
                            "text": "Tokyo is the capital of Japan."
                            + "The Greater Tokyo area is the most populous metropolitan area in the world.",
                            "qualifiers": ["grounding_source"],
                        }
                    }
                },
                {
                    "guardContent": {
                        "text": {
                            "text": "What is the capital of Japan?",
                            "qualifiers": ["query"],
                        }
                    }
                },
                {"text": "What is the capital of Japan?"},
            ],
        }
    ]

    system = [{"text": "You are a helpful assistant"}]

    modelId = "amazon.nova-lite-v1:0"

    inf_params = {"maxTokens": 300, "topP": 0.1, "temperature": 0.3}

    response = brt.converse_stream(
        modelId=modelId,
        messages=messages,
        guardrailConfig=guardrail,
        system=system,
        inferenceConfig=inf_params,
    )

    stream = response.get("stream")

    content = ""
    inputTokens = 0
    outputTokens = 0

    if stream:
        for event in stream:
            if "contentBlockDelta" in event:
                content += event["contentBlockDelta"]["delta"]["text"]

            if "metadata" in event:
                metadata = event["metadata"]
                if "usage" in metadata:
                    inputTokens = metadata["usage"]["inputTokens"]
                    outputTokens = metadata["usage"]["outputTokens"]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"

    # Assert on vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value

    # Assert on request type
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == GenAiOperationNameValues.CHAT.value

    # Assert on other request parameters
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 300
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.3
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.1

    # Assert on usage data
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == inputTokens
    )
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == outputTokens
    )
    assert (
        bedrock_span.attributes[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS]
        == inputTokens + outputTokens
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    # Validate system message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.system.message",
        {"content": "You are a helpful assistant"},
    )

    # Validate user message Event
    user_message_log = logs[1]
    assert_message_in_logs(
        user_message_log, "gen_ai.user.message", {"content": messages[0]["content"]}
    )

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "content_filter",
        "message": {"content": content},
    }
    assert_message_in_logs(logs[2], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_nova_converse_stream_with_events_with_no_content(
    instrument_with_no_content, brt, span_exporter, log_exporter
):
    guardrail = {
        "guardrailIdentifier": "5zwrmdlsra2e",
        "guardrailVersion": "DRAFT",
        "trace": "enabled",
    }
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "guardContent": {
                        "text": {
                            "text": "Tokyo is the capital of Japan."
                            + "The Greater Tokyo area is the most populous metropolitan area in the world.",
                            "qualifiers": ["grounding_source"],
                        }
                    }
                },
                {
                    "guardContent": {
                        "text": {
                            "text": "What is the capital of Japan?",
                            "qualifiers": ["query"],
                        }
                    }
                },
                {"text": "What is the capital of Japan?"},
            ],
        }
    ]

    system = [{"text": "You are a helpful assistant"}]

    modelId = "amazon.nova-lite-v1:0"

    inf_params = {"maxTokens": 300, "topP": 0.1, "temperature": 0.3}

    response = brt.converse_stream(
        modelId=modelId,
        messages=messages,
        guardrailConfig=guardrail,
        system=system,
        inferenceConfig=inf_params,
    )

    stream = response.get("stream")

    content = ""
    inputTokens = 0
    outputTokens = 0

    if stream:
        for event in stream:
            if "contentBlockDelta" in event:
                content += event["contentBlockDelta"]["delta"]["text"]

            if "metadata" in event:
                metadata = event["metadata"]
                if "usage" in metadata:
                    inputTokens = metadata["usage"]["inputTokens"]
                    outputTokens = metadata["usage"]["outputTokens"]

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"

    # Assert on vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value

    # Assert on request type
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == GenAiOperationNameValues.CHAT.value

    # Assert on other request parameters
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 300
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.3
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.1

    # Assert on usage data
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == inputTokens
    )
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS]
        == outputTokens
    )
    assert (
        bedrock_span.attributes[SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS]
        == inputTokens + outputTokens
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    # Validate system message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.system.message", {})

    # Validate user message Event
    user_message_log = logs[1]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "content_filter",
        "message": {},
    }
    assert_message_in_logs(logs[2], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_nova_cross_region_invoke(instrument_legacy, brt, span_exporter, log_exporter):
    message_list = [
        {"role": "user", "content": [{"text": "Tell me a joke about OpenTelemetry"}]}
    ]
    inf_params = {"maxTokens": 500, "topP": 0.9, "topK": 20, "temperature": 0.7}
    request_body = {
        "messages": message_list,
        "inferenceConfig": inf_params,
    }

    modelId = "us.amazon.nova-lite-v1:0"
    accept = "application/json"
    contentType = "application/json"

    response = brt.invoke_model(
        body=json.dumps(request_body),
        modelId=modelId,
        accept=accept,
        contentType=contentType,
    )

    response_body = json.loads(response.get("body").read())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name and vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value

    # Assert on request type — messages-based request → chat
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAiOperationNameValues.CHAT.value
    )

    # Assert on prompt
    input_messages = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"] == [{"type": "text", "content": "Tell me a joke about OpenTelemetry"}]

    # Assert on response — one OutputMessage with all content blocks as parts
    generated_text = response_body["output"]["message"]["content"]
    output_messages = json.loads(bedrock_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert len(output_messages) == 1
    assert output_messages[0]["finish_reason"] == "stop"
    for i in range(len(generated_text)):
        assert output_messages[0]["parts"][i]["content"] == generated_text[i]["text"]

    # Assert on finish reasons
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)

    # Assert on other request parameters
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 500
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.7
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.9
    # There is no response id for Amazon Titan models in the response body,
    # only request id in the response.
    assert bedrock_span.attributes.get("gen_ai.response.id") is None

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_nova_cross_region_invoke_with_events_with_content(
    instrument_with_content, brt, span_exporter, log_exporter
):
    message_list = [
        {"role": "user", "content": [{"text": "Tell me a joke about OpenTelemetry"}]}
    ]
    inf_params = {"maxTokens": 500, "topP": 0.9, "topK": 20, "temperature": 0.7}
    request_body = {
        "messages": message_list,
        "inferenceConfig": inf_params,
    }

    modelId = "us.amazon.nova-lite-v1:0"
    accept = "application/json"
    contentType = "application/json"

    response = brt.invoke_model(
        body=json.dumps(request_body),
        modelId=modelId,
        accept=accept,
        contentType=contentType,
    )

    response_body = json.loads(response.get("body").read())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name and vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value

    # Assert on request type — messages-based request → chat
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAiOperationNameValues.CHAT.value
    )

    # Assert on other request parameters
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 500
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.7
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.9
    # There is no response id for Amazon Titan models in the response body,
    # only request id in the response.
    assert bedrock_span.attributes.get("gen_ai.response.id") is None

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log, "gen_ai.user.message", {"content": message_list[0]["content"]}
    )

    # Validate the ai response
    generated_text = response_body["output"]["message"]["content"]
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {"content": generated_text},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_nova_cross_region_invoke_with_events_with_no_content(
    instrument_with_no_content, brt, span_exporter, log_exporter
):
    message_list = [
        {"role": "user", "content": [{"text": "Tell me a joke about OpenTelemetry"}]}
    ]
    inf_params = {"maxTokens": 500, "topP": 0.9, "topK": 20, "temperature": 0.7}
    request_body = {
        "messages": message_list,
        "inferenceConfig": inf_params,
    }

    modelId = "us.amazon.nova-lite-v1:0"
    accept = "application/json"
    contentType = "application/json"

    brt.invoke_model(
        body=json.dumps(request_body),
        modelId=modelId,
        accept=accept,
        contentType=contentType,
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "chat nova-lite-v1:0"

    bedrock_span = spans[0]

    # Assert on model name and vendor
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "nova-lite-v1:0"
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_PROVIDER_NAME] == GenAiSystemValues.AWS_BEDROCK.value

    # Assert on request type — messages-based request → chat
    assert (
        bedrock_span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME]
        == GenAiOperationNameValues.CHAT.value
    )

    # Assert on other request parameters
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 500
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.7
    assert bedrock_span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.9
    # There is no response id for Amazon Titan models in the response body,
    # only request id in the response.
    assert bedrock_span.attributes.get("gen_ai.response.id") is None

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


def _nova_request_body():
    return {
        "schemaVersion": "messages-v1",
        "messages": [{"role": "user", "content": [{"text": "A camping trip"}]}],
        "system": [{"text": "tell me a very two sentence story."}],
        "inferenceConfig": {"maxTokens": 500, "topP": 0.9, "topK": 20, "temperature": 0.7},
    }


@pytest.mark.vcr
def test_nova_completion_file_like_body(instrument_legacy, brt, span_exporter, log_exporter):
    """boto3 accepts a file-like `body`; it must be traced like a bytes body."""
    request_body = _nova_request_body()

    response = brt.invoke_model(
        body=io.BytesIO(json.dumps(request_body).encode()),
        modelId="amazon.nova-lite-v1:0",
        accept="application/json",
        contentType="application/json",
    )
    response_body = json.loads(response.get("body").read())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "chat nova-lite-v1:0"
    assert span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == GenAiOperationNameValues.CHAT.value
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 500
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.7
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.9
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] == 30
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] == 51

    input_messages = json.loads(span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    assert input_messages[0]["parts"] == [{"type": "text", "content": "A camping trip"}]
    generated_text = response_body["output"]["message"]["content"]
    output_messages = json.loads(span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert output_messages[0]["parts"][0]["content"] == generated_text[0]["text"]

    assert len(log_exporter.get_finished_logs()) == 0


@pytest.mark.vcr
def test_nova_completion_file_like_body_with_events_with_content(
    instrument_with_content, brt, span_exporter, log_exporter
):
    request_body = _nova_request_body()

    response = brt.invoke_model(
        body=io.BytesIO(json.dumps(request_body).encode()),
        modelId="amazon.nova-lite-v1:0",
        accept="application/json",
        contentType="application/json",
    )
    response_body = json.loads(response.get("body").read())

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == GenAiOperationNameValues.CHAT.value
    assert spans[0].attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 500

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3
    assert_message_in_logs(
        logs[0], "gen_ai.system.message", {"content": "tell me a very two sentence story."}
    )
    assert_message_in_logs(
        logs[1], "gen_ai.user.message", {"content": [{"text": "A camping trip"}]}
    )
    assert_message_in_logs(
        logs[2],
        "gen_ai.choice",
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"content": response_body["output"]["message"]["content"]},
        },
    )


@pytest.mark.vcr
def test_nova_invoke_stream_file_like_body(instrument_legacy, brt, span_exporter, log_exporter):
    request_body = _nova_request_body()

    response = brt.invoke_model_with_response_stream(
        body=io.BytesIO(json.dumps(request_body).encode()),
        modelId="amazon.nova-lite-v1:0",
        accept="application/json",
        contentType="application/json",
    )

    generated_text = []
    for event in response.get("body"):
        if "chunk" in event:
            chunk = json.loads(event["chunk"].get("bytes").decode())
            delta = chunk.get("contentBlockDelta")
            if delta:
                generated_text.append(delta.get("delta").get("text"))
    assert len(generated_text) > 0

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "chat nova-lite-v1:0"
    assert span.attributes[GenAIAttributes.GEN_AI_OPERATION_NAME] == GenAiOperationNameValues.CHAT.value
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 500
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS] > 0
    assert span.attributes[GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS] > 0
    input_messages = json.loads(span.attributes[GenAIAttributes.GEN_AI_INPUT_MESSAGES])
    assert input_messages[0]["parts"] == [{"type": "text", "content": "A camping trip"}]
    output_messages = json.loads(span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
    assert output_messages[0]["parts"][0]["content"] == "".join(generated_text)
