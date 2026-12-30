import json
from types import SimpleNamespace

import httpx
import pytest
from mistralai import Mistral, models
from mistralai.models import (
    AssistantMessage,
    ChatCompletionChoice,
    ChatCompletionResponse,
    UsageInfo,
    UserMessage,
)
from opentelemetry.sdk.logs import ReadableLogRecord
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.instrumentation.mistralai import (
    _emit_message_events,
    _set_model_input_attributes,
    _set_model_response_attributes,
)
from opentelemetry.semconv_ai import LLMRequestTypeValues, SpanAttributes
from opentelemetry.trace.status import StatusCode


@pytest.mark.vcr
def test_mistralai_chat_legacy(
    instrument_legacy, mistralai_client, span_exporter, log_exporter
):
    response = mistralai_client.chat.complete(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.status.status_code == StatusCode.UNSET
    assert mistral_span.name == "mistralai.chat"
    assert mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_SYSTEM}") == "MistralAI"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_REQUEST_TYPE}") == "chat"
    assert not mistral_span.attributes.get(f"{SpanAttributes.LLM_IS_STREAMING}")
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_REQUEST_MODEL}")
        == "mistral-tiny"
    )
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_PROMPT}.0.content")
        == "Tell me a joke about OpenTelemetry"
    )
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content")
        == response.choices[0].message.content
    )
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert mistral_span.attributes.get(
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS
    ) == mistral_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ) + mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
    assert (
        mistral_span.attributes.get("gen_ai.response.id")
        == "e9459fcd56c742e0875167c9926c6aae"
    )

    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
@pytest.mark.default_cassette("test_mistralai_chat_legacy.yaml")
def test_mistralai_chat_legacy_with_dict_messages(
    instrument_legacy, mistralai_client, span_exporter
):
    # The client also accepts plain dict messages, as in the Mistral SDK README.
    mistralai_client.chat.complete(
        model="mistral-tiny",
        messages=[
            {"role": "system", "content": "You are a comedian"},
            {"role": "user", "content": "Tell me a joke about OpenTelemetry"},
        ],
    )

    mistral_span = span_exporter.get_finished_spans()[0]
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_PROMPT}.0.role")
        == "system"
    )
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_PROMPT}.0.content")
        == "You are a comedian"
    )
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_PROMPT}.1.role")
        == "user"
    )
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_PROMPT}.1.content")
        == "Tell me a joke about OpenTelemetry"
    )


@pytest.mark.vcr
def test_mistralai_chat_with_events_with_content(
    instrument_with_content, mistralai_client, span_exporter, log_exporter
):
    mistralai_client.chat.complete(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_SYSTEM}") == "MistralAI"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_REQUEST_TYPE}") == "chat"
    assert not mistral_span.attributes.get(f"{SpanAttributes.LLM_IS_STREAMING}")
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_REQUEST_MODEL}")
        == "mistral-tiny"
    )
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert mistral_span.attributes.get(
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS
    ) == mistral_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ) + mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
    assert (
        mistral_span.attributes.get("gen_ai.response.id")
        == "864dc78a89b648cba3962647b8df4d3e"
    )

    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message = {"content": "Tell me a joke about OpenTelemetry"}
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", user_message)

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {
            "content": (
                "Why did OpenTelemetry join a band?\n\n"
                "Because it wanted to hit those performance metrics right on the beat!\n\n"
                "(Bonus: It also has a wide range of instrumentation options, "
                "making it a versatile addition to any musical ensemble.)"
            ),
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_mistralai_chat_with_events_with_no_content(
    instrument_with_no_content, mistralai_client, span_exporter, log_exporter
):
    mistralai_client.chat.complete(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_SYSTEM}") == "MistralAI"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_REQUEST_TYPE}") == "chat"
    assert not mistral_span.attributes.get(f"{SpanAttributes.LLM_IS_STREAMING}")
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_REQUEST_MODEL}")
        == "mistral-tiny"
    )
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert mistral_span.attributes.get(
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS
    ) == mistral_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ) + mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
    assert (
        mistral_span.attributes.get("gen_ai.response.id")
        == "b8b26a4542e14918b00f2886dc7913a6"
    )

    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message = {}
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", user_message)

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_mistralai_streaming_chat_legacy(
    instrument_legacy, mistralai_client, span_exporter, log_exporter
):
    gen = mistralai_client.chat.stream(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    response = ""
    for res in gen:
        response += res.data.choices[0].delta.content

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_SYSTEM}") == "MistralAI"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_REQUEST_TYPE}") == "chat"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_IS_STREAMING}")
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_REQUEST_MODEL}")
        == "mistral-tiny"
    )
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_PROMPT}.0.content")
        == "Tell me a joke about OpenTelemetry"
    )
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content")
        == response
    )
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert mistral_span.attributes.get(
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS
    ) == mistral_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ) + mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
    assert (
        mistral_span.attributes.get("gen_ai.response.id")
        == "6dc321029f5d4aa5899c1b38c9657a61"
    )

    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_mistralai_streaming_chat_with_events_with_content(
    instrument_with_content, mistralai_client, span_exporter, log_exporter
):
    gen = mistralai_client.chat.stream(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    response = ""
    for res in gen:
        response += res.data.choices[0].delta.content

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_SYSTEM}") == "MistralAI"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_REQUEST_TYPE}") == "chat"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_IS_STREAMING}")
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_REQUEST_MODEL}")
        == "mistral-tiny"
    )
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert mistral_span.attributes.get(
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS
    ) == mistral_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ) + mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
    assert (
        mistral_span.attributes.get("gen_ai.response.id")
        == "d3a0f557943648c49fb019bc65a64334"
    )

    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message = {"content": "Tell me a joke about OpenTelemetry"}
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", user_message)

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {
            "content": (
                "Why did OpenTelemetry bring a map to the party?\n\n"
                "Because it wanted to trace all the connections!\n\n"
                "(This joke is for those who appreciate a dash of tech humor in their day.)"
            )
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_mistralai_streaming_chat_with_events_with_no_content(
    instrument_with_no_content, mistralai_client, span_exporter, log_exporter
):
    gen = mistralai_client.chat.stream(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    response = ""
    for res in gen:
        response += res.data.choices[0].delta.content

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_SYSTEM}") == "MistralAI"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_REQUEST_TYPE}") == "chat"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_IS_STREAMING}")
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_REQUEST_MODEL}")
        == "mistral-tiny"
    )
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert mistral_span.attributes.get(
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS
    ) == mistral_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ) + mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
    assert (
        mistral_span.attributes.get("gen_ai.response.id")
        == "d663cffc326049acb5df51b0a1d60fb6"
    )

    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message = {}
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", user_message)

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_mistralai_async_chat_legacy(
    instrument_legacy, mistralai_async_client, span_exporter, log_exporter
):
    response = await mistralai_async_client.chat.complete_async(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_SYSTEM}") == "MistralAI"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_REQUEST_TYPE}") == "chat"
    assert not mistral_span.attributes.get(f"{SpanAttributes.LLM_IS_STREAMING}")
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_REQUEST_MODEL}")
        == "mistral-tiny"
    )
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_PROMPT}.0.content")
        == "Tell me a joke about OpenTelemetry"
    )
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content")
        == response.choices[0].message.content
    )
    # For some reason, async ollama chat doesn't report prompt token usage back
    # assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert mistral_span.attributes.get(
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS
    ) == mistral_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ) + mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
    assert (
        mistral_span.attributes.get("gen_ai.response.id")
        == "bda521177c084183bba5eaf32ad99027"
    )

    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_mistralai_async_chat_with_events_with_content(
    instrument_with_content, mistralai_async_client, span_exporter, log_exporter
):
    await mistralai_async_client.chat.complete_async(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_SYSTEM}") == "MistralAI"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_REQUEST_TYPE}") == "chat"
    assert not mistral_span.attributes.get(f"{SpanAttributes.LLM_IS_STREAMING}")
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_REQUEST_MODEL}")
        == "mistral-tiny"
    )
    # For some reason, async ollama chat doesn't report prompt token usage back
    # assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert mistral_span.attributes.get(
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS
    ) == mistral_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ) + mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
    assert (
        mistral_span.attributes.get("gen_ai.response.id")
        == "cdd110acbcaf4cfc8a031783168d6389"
    )

    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message = {"content": "Tell me a joke about OpenTelemetry"}
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", user_message)

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {
            "content": (
                "Here's a light-hearted joke about OpenTelemetry, a popular open-source system "
                "for generating, collecting, analyzing, and acting on telemetry data:\n\n"
                "Why did OpenTelemetry join a rock band?\n\n"
                "Because it wanted to monitor the metrics, span the genres, and distributed the beat!\n\n"
                "Of course, it's all in good fun and meant to be a playful way to explain the purpose "
                "of OpenTelemetry in a humorous manner. OpenTelemetry is a powerful tool for improving "
                "the performance, reliability, and efficiency of distributed systems, and it's essential "
                "for any modern software development."
            ),
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_mistralai_async_chat_with_events_with_no_content(
    instrument_with_no_content, mistralai_async_client, span_exporter, log_exporter
):
    await mistralai_async_client.chat.complete_async(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_SYSTEM}") == "MistralAI"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_REQUEST_TYPE}") == "chat"
    assert not mistral_span.attributes.get(f"{SpanAttributes.LLM_IS_STREAMING}")
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_REQUEST_MODEL}")
        == "mistral-tiny"
    )
    # For some reason, async ollama chat doesn't report prompt token usage back
    # assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert mistral_span.attributes.get(
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS
    ) == mistral_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ) + mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
    assert (
        mistral_span.attributes.get("gen_ai.response.id")
        == "d9f0293174c549028d43ab5f90607618"
    )

    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message = {}
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", user_message)

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_mistralai_async_streaming_chat_legacy(
    instrument_legacy, mistralai_async_client, span_exporter, log_exporter
):
    gen = await mistralai_async_client.chat.stream_async(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    response = ""
    async for res in gen:
        response += res.data.choices[0].delta.content

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_SYSTEM}") == "MistralAI"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_REQUEST_TYPE}") == "chat"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_IS_STREAMING}")
    assert mistral_span.attributes.get("gen_ai.request.model") == "mistral-tiny"
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_PROMPT}.0.content")
        == "Tell me a joke about OpenTelemetry"
    )
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content")
        == response
    )
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert mistral_span.attributes.get(
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS
    ) == mistral_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ) + mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
    assert (
        mistral_span.attributes.get("gen_ai.response.id")
        == "6dc321029f5d4aa5899c1b38c9657a61"
    )

    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_mistralai_async_streaming_chat_with_events_with_content(
    instrument_with_content, mistralai_async_client, span_exporter, log_exporter
):
    gen = await mistralai_async_client.chat.stream_async(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    response = ""
    async for res in gen:
        response += res.data.choices[0].delta.content

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_SYSTEM}") == "MistralAI"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_REQUEST_TYPE}") == "chat"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_IS_STREAMING}")
    assert mistral_span.attributes.get("gen_ai.request.model") == "mistral-tiny"
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert mistral_span.attributes.get(
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS
    ) == mistral_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ) + mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
    assert (
        mistral_span.attributes.get("gen_ai.response.id")
        == "9c4b9456d7c642149a28f46bb36c3247"
    )

    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message = {"content": "Tell me a joke about OpenTelemetry"}
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", user_message)

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {
            "content": (
                "Why did OpenTelemetry join a band?\n\n"
                "Because it wanted to help create beautiful, well-instrumented symphonies!\n\n"
                "(OpenTelemetry is an open-source, vendor-neutral observability solution for "
                "collecting, processing, and exporting telemetry data. It's often used in "
                "software development to monitor and improve application performance.)"
            )
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_mistralai_async_streaming_chat_with_events_with_no_content(
    instrument_with_no_content, mistralai_async_client, span_exporter, log_exporter
):
    gen = await mistralai_async_client.chat.stream_async(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    response = ""
    async for res in gen:
        response += res.data.choices[0].delta.content

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_SYSTEM}") == "MistralAI"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_REQUEST_TYPE}") == "chat"
    assert mistral_span.attributes.get(f"{SpanAttributes.LLM_IS_STREAMING}")
    assert mistral_span.attributes.get("gen_ai.request.model") == "mistral-tiny"
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11
    assert mistral_span.attributes.get(
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS
    ) == mistral_span.attributes.get(
        GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS
    ) + mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS)
    assert (
        mistral_span.attributes.get("gen_ai.response.id")
        == "f5edd68bc31641f7a74d8d419da04b62"
    )

    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS) == ("stop",)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message = {}
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", user_message)

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {},
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_mistralai_chat_with_cache_tokens(
    instrument_legacy, mistralai_client, span_exporter, log_exporter
):
    mistralai_client.chat.complete(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    spans = span_exporter.get_finished_spans()
    mistral_span = spans[0]
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 20
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS) == 18
    assert (
        mistral_span.attributes.get(SpanAttributes.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS)
        == 10
    )


def _record_span(tracer_provider, span_exporter, fn):
    span = tracer_provider.get_tracer(__name__).start_span("test")
    fn(span)
    span.end()
    return span_exporter.get_finished_spans()[0]


def test_request_parameters_are_recorded(tracer_provider, span_exporter):
    kwargs = {
        "model": "mistral-tiny",
        "temperature": 0.3,
        "top_p": 0.8,
        "max_tokens": 64,
        "random_seed": 7,
        "stop": ["END", "STOP"],
        "presence_penalty": 0.5,
        "frequency_penalty": 0.25,
    }
    span = _record_span(
        tracer_provider,
        span_exporter,
        lambda s: _set_model_input_attributes(s, {"streaming": False}, kwargs),
    )
    attrs = span.attributes
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.3
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.8
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 64
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_SEED] == 7
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES] == ("END", "STOP")
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_PRESENCE_PENALTY] == 0.5
    assert attrs[GenAIAttributes.GEN_AI_REQUEST_FREQUENCY_PENALTY] == 0.25


def test_request_parameters_single_stop_string(tracer_provider, span_exporter):
    span = _record_span(
        tracer_provider,
        span_exporter,
        lambda s: _set_model_input_attributes(
            s, {"streaming": True}, {"model": "mistral-tiny", "stop": "END"}
        ),
    )
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES] == ("END",)


def test_request_parameters_empty_stop_string_is_not_recorded(
    tracer_provider, span_exporter
):
    span = _record_span(
        tracer_provider,
        span_exporter,
        lambda s: _set_model_input_attributes(
            s, {"streaming": True}, {"model": "mistral-tiny", "stop": ""}
        ),
    )
    assert GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES not in span.attributes


def test_unset_request_parameters_are_not_recorded(tracer_provider, span_exporter):
    span = _record_span(
        tracer_provider,
        span_exporter,
        lambda s: _set_model_input_attributes(
            s, {"streaming": False}, {"model": "mistral-tiny", "temperature": None}
        ),
    )
    for name in (
        GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE,
        GenAIAttributes.GEN_AI_REQUEST_TOP_P,
        GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS,
        GenAIAttributes.GEN_AI_REQUEST_SEED,
        GenAIAttributes.GEN_AI_REQUEST_STOP_SEQUENCES,
        GenAIAttributes.GEN_AI_REQUEST_PRESENCE_PENALTY,
        GenAIAttributes.GEN_AI_REQUEST_FREQUENCY_PENALTY,
    ):
        assert name not in span.attributes


def test_finish_reasons_for_multiple_choices(tracer_provider, span_exporter):
    response = ChatCompletionResponse(
        id="id",
        object="chat.completion",
        created=0,
        model="mistral-tiny",
        choices=[
            ChatCompletionChoice(
                index=0,
                message=AssistantMessage(content="a"),
                finish_reason="stop",
            ),
            ChatCompletionChoice(
                index=1,
                message=AssistantMessage(content="b"),
                finish_reason="length",
            ),
        ],
        usage=UsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    span = _record_span(
        tracer_provider,
        span_exporter,
        lambda s: _set_model_response_attributes(s, LLMRequestTypeValues.CHAT, response),
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop", "length")


def test_finish_reasons_are_recorded_without_usage(tracer_provider, span_exporter):
    response = ChatCompletionResponse.model_construct(
        id="id",
        object="chat.completion",
        created=0,
        model="mistral-tiny",
        choices=[
            ChatCompletionChoice(
                index=0,
                message=AssistantMessage(content="a"),
                finish_reason="stop",
            ),
        ],
        usage=None,
    )
    span = _record_span(
        tracer_provider,
        span_exporter,
        lambda s: _set_model_response_attributes(s, LLMRequestTypeValues.CHAT, response),
    )
    assert span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ("stop",)


def test_missing_finish_reason_is_skipped(tracer_provider, span_exporter):
    response = ChatCompletionResponse(
        id="id",
        object="chat.completion",
        created=0,
        model="mistral-tiny",
        choices=[
            ChatCompletionChoice(
                index=0, message=AssistantMessage(content="a"), finish_reason=None
            )
        ],
        usage=UsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    span = _record_span(
        tracer_provider,
        span_exporter,
        lambda s: _set_model_response_attributes(s, LLMRequestTypeValues.CHAT, response),
    )
    assert GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS not in span.attributes


@pytest.fixture
def tool_message_type():
    message_type = getattr(models, "ToolMessage", None)
    if message_type is None:
        pytest.skip("This Mistral SDK does not export ToolMessage")
    return message_type


@pytest.mark.parametrize("role", ["tool", None])
def test_mistralai_chat_emit_message_events_with_tool_message(
    instrument_with_content, logger_provider, log_exporter, tool_message_type, role
):
    logger = logger_provider.get_logger("mistralai_test")
    tool_message = tool_message_type(content="Sunny and 22C", tool_call_id="call_abc")
    if role is None:
        # Older Mistral SDK versions accept a null tool role.
        tool_message = tool_message.model_copy(update={"role": None})
    messages = [
        UserMessage(content="What is the weather in Paris?"),
        tool_message,
        AssistantMessage(content="The weather in Paris is sunny and 22C."),
    ]

    _emit_message_events("mistralai.chat", (messages,), {}, logger)
    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3

    assert_message_in_logs(
        logs[0], "gen_ai.user.message", {"content": "What is the weather in Paris?"}
    )
    assert_message_in_logs(logs[1], "gen_ai.tool.message", {"content": "Sunny and 22C"})
    assert_message_in_logs(
        logs[2], "gen_ai.assistant.message", {"content": "The weather in Paris is sunny and 22C."}
    )


def _tool_contents():
    yield "tool output"
    # Early 1.x SDKs only accept strings for ToolMessage.content.
    tool = getattr(models, "ToolMessage", None)
    if tool is not None and tool.model_fields["content"].annotation is not str:
        yield [models.TextChunk(text="tool "), models.TextChunk(text="output")]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("tool_content", list(_tool_contents()))
async def test_mistralai_chat_preserves_tool_first_prompt_events(
    instrument_with_content, log_exporter, tool_message_type, streaming, use_async, tool_content
):
    response = ChatCompletionResponse(
        id="response",
        object="chat.completion",
        created=0,
        model="mistral-tiny",
        choices=[
            ChatCompletionChoice(
                index=0, message=AssistantMessage(content="answer"), finish_reason="stop"
            )
        ],
        usage=UsageInfo(prompt_tokens=2, completion_tokens=1, total_tokens=3),
    )

    def respond(request):
        body = response.model_dump(mode="json")
        if not streaming:
            return httpx.Response(200, json=body)
        body["object"] = "chat.completion.chunk"
        choice = body["choices"][0]
        choice["delta"] = choice.pop("message")
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text=f"data: {json.dumps(body)}\n\ndata: [DONE]\n\n",
        )

    transport = httpx.MockTransport(respond)
    params = {
        "model": "mistral-tiny",
        "messages": [
            tool_message_type(content=tool_content, tool_call_id="call_xyz"),
            UserMessage(content="follow-up query"),
        ],
    }
    if use_async:
        async with httpx.AsyncClient(transport=transport) as client:
            chat = Mistral(api_key="test_api_key", async_client=client).chat
            if streaming:
                stream = await chat.stream_async(**params)
                assert [chunk.data.choices[0].delta.content async for chunk in stream] == ["answer"]
            else:
                await chat.complete_async(**params)
    else:
        with httpx.Client(transport=transport) as client:
            chat = Mistral(api_key="test_api_key", client=client).chat
            if streaming:
                assert [chunk.data.choices[0].delta.content for chunk in chat.stream(**params)] == ["answer"]
            else:
                chat.complete(**params)

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3
    assert_message_in_logs(logs[0], "gen_ai.tool.message", {"content": "tool output"})
    assert_message_in_logs(logs[1], "gen_ai.user.message", {"content": "follow-up query"})
    assert_message_in_logs(
        logs[2],
        "gen_ai.choice",
        {"index": 0, "finish_reason": "stop", "message": {"content": "answer"}},
    )


def test_mistralai_chat_emit_message_events_with_custom_message(
    instrument_with_content, logger_provider, log_exporter
):
    logger = logger_provider.get_logger("mistralai_test")
    messages = [
        UserMessage(content="first message"),
        SimpleNamespace(role="assistant", content="custom message"),
        SimpleNamespace(role="assistant", content=[models.TextChunk(text="chunk")]),
    ]

    _emit_message_events("mistralai.chat", (messages,), {}, logger)
    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3
    assert_message_in_logs(logs[0], "gen_ai.user.message", {"content": "first message"})
    assert_message_in_logs(logs[1], "gen_ai.assistant.message", {"content": "custom message"})
    assert json.loads(logs[2].log_record.body["content"]) == [
        messages[2].content[0].model_dump(mode="json", exclude_none=True)
    ]


@pytest.mark.parametrize("capture", [True, False])
def test_message_events_capture_custom_roles_only_with_content(request, capture, logger_provider, log_exporter):
    request.getfixturevalue("instrument_with_content" if capture else "instrument_with_no_content")
    logger = logger_provider.get_logger("mistralai_test")
    messages = [
        SimpleNamespace(role="private label", content="private prompt"),
        {"role": "another private label", "content": "private prompt"},
        UserMessage(content="follow-up query"),
    ]

    _emit_message_events("mistralai.chat", (messages,), {}, logger)
    logs = log_exporter.get_finished_logs()
    assert len(logs) == 3
    for log, message in zip(logs, messages):
        expected = {}
        if capture:
            role = message["role"] if isinstance(message, dict) else message.role
            content = message["content"] if isinstance(message, dict) else message.content
            expected["content"] = content
            if role != "user":
                expected["role"] = role
        assert_message_in_logs(log, "gen_ai.user.message", expected)


def assert_message_in_logs(log: ReadableLogRecord, event_name: str, expected_content: dict):
    assert log.log_record.event_name == event_name
    assert log.log_record.attributes.get(GenAIAttributes.GEN_AI_SYSTEM) == "mistral_ai"

    if not expected_content:
        assert not log.log_record.body
    else:
        assert log.log_record.body
        assert dict(log.log_record.body) == expected_content


@pytest.mark.vcr
@pytest.mark.default_cassette("test_mistralai_streaming_chat_legacy.yaml")
def test_mistralai_streaming_chat_as_context_manager(
    instrument_legacy, mistralai_client, span_exporter
):
    # The Mistral SDK documents `with client.chat.stream(...) as event_stream:`.
    res = mistralai_client.chat.stream(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    response = ""
    with res as event_stream:
        for event in event_stream:
            response += event.data.choices[0].delta.content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content")
        == response
    )
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.default_cassette("test_mistralai_async_streaming_chat_legacy.yaml")
async def test_mistralai_async_streaming_chat_as_context_manager(
    instrument_legacy, mistralai_async_client, span_exporter
):
    res = await mistralai_async_client.chat.stream_async(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    response = ""
    async with res as event_stream:
        async for event in event_stream:
            response += event.data.choices[0].delta.content

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    mistral_span = spans[0]
    assert mistral_span.name == "mistralai.chat"
    assert (
        mistral_span.attributes.get(f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content")
        == response
    )
    assert mistral_span.attributes.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS) == 11


@pytest.mark.vcr
@pytest.mark.default_cassette("test_mistralai_streaming_chat_legacy.yaml")
def test_mistralai_streaming_chat_context_manager_early_exit_ends_span(
    instrument_legacy, mistralai_client, span_exporter
):
    res = mistralai_client.chat.stream(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    with res as event_stream:
        for _ in event_stream:
            break

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "mistralai.chat"


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.default_cassette("test_mistralai_async_streaming_chat_legacy.yaml")
async def test_mistralai_async_streaming_chat_context_manager_early_exit_ends_span(
    instrument_legacy, mistralai_async_client, span_exporter
):
    res = await mistralai_async_client.chat.stream_async(
        model="mistral-tiny",
        messages=[
            UserMessage(content="Tell me a joke about OpenTelemetry"),
        ],
    )

    async with res as event_stream:
        async for _ in event_stream:
            break

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "mistralai.chat"
