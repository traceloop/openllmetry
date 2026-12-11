import base64

import pytest
import requests
from opentelemetry.instrumentation.openai import OpenAIInstrumentor
from opentelemetry.instrumentation.openai.shared.chat_wrappers import _handle_request
from opentelemetry.instrumentation.openai.shared.config import Config
from opentelemetry.instrumentation.openai.utils import run_async
from opentelemetry.sdk._logs import ReadableLogRecord
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import SpanAttributes

from .utils import get_input_messages, get_output_messages


@pytest.mark.vcr
def test_vision(instrument_legacy, span_exporter, log_exporter, openai_client):
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://source.unsplash.com/8xznAGy4HcY/800x400"
                        },
                    },
                ],
            }
        ],
    )

    for _ in response:
        pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    input_messages = get_input_messages(open_ai_span)
    assert input_messages[0]["role"] == "user"
    parts = input_messages[0]["parts"]
    text_parts = [p for p in parts if p.get("type") == "text"]
    uri_parts = [p for p in parts if p.get("type") == "uri"]
    assert text_parts[0]["content"] == "What is in this image?"
    assert len(uri_parts) == 1
    assert uri_parts[0]["uri"] == "https://source.unsplash.com/8xznAGy4HcY/800x400"
    output_messages = get_output_messages(open_ai_span)
    assert len(output_messages) == 1
    assert output_messages[0]["role"] == "assistant"
    assert (
        open_ai_span.attributes[SpanAttributes.GEN_AI_OPENAI_API_BASE]
        == "https://api.openai.com/v1/"
    )
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "chatcmpl-8wq4EsSXTQC0JbGzob3SBHg6pS7Tt"
    )

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_vision_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter, openai_client
):
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://source.unsplash.com/8xznAGy4HcY/800x400"
                        },
                    },
                ],
            }
        ],
    )

    for _ in response:
        pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes[SpanAttributes.GEN_AI_OPENAI_API_BASE]
        == "https://api.openai.com/v1/"
    )
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "chatcmpl-8wq4EsSXTQC0JbGzob3SBHg6pS7Tt"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://source.unsplash.com/8xznAGy4HcY/800x400"
                    },
                },
            ]
        },
    )

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "length",
        "message": {
            "content": response.choices[0].message.content,
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_vision_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter, openai_client
):
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://source.unsplash.com/8xznAGy4HcY/800x400"
                        },
                    },
                ],
            }
        ],
    )

    for _ in response:
        pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes[SpanAttributes.GEN_AI_OPENAI_API_BASE]
        == "https://api.openai.com/v1/"
    )
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "chatcmpl-8wq4EsSXTQC0JbGzob3SBHg6pS7Tt"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {"index": 0, "finish_reason": "length", "message": {}}
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_vision_base64(instrument_legacy, span_exporter, log_exporter, openai_client):
    # Fetch the image from the URL
    response = requests.get(
        "https://upload.wikimedia.org/wikipedia/commons/"
        "thumb/d/dd/"
        "Gfp-wisconsin-madison-the-nature-boardwalk.jpg/"
        "2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
    )
    image_data = response.content

    # Encode the image data to base64
    base64_image = base64.b64encode(image_data).decode("utf-8")

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            }
        ],
    )

    for _ in response:
        pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    input_messages = get_input_messages(open_ai_span)
    assert input_messages[0]["role"] == "user"
    parts = input_messages[0]["parts"]
    text_parts = [p for p in parts if p.get("type") == "text"]
    uri_parts = [p for p in parts if p.get("type") == "uri"]
    assert text_parts[0]["content"] == "What is in this image?"
    assert len(uri_parts) == 1
    # base64 images are replaced with /some/url
    assert uri_parts[0]["uri"] == "/some/url"
    output_messages = get_output_messages(open_ai_span)
    assert len(output_messages) == 1
    assert output_messages[0]["role"] == "assistant"
    assert (
        open_ai_span.attributes[SpanAttributes.GEN_AI_OPENAI_API_BASE]
        == "https://api.openai.com/v1/"
    )
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "chatcmpl-AC7YAG2uy8c4VfbqJp4QkdHc5PDZ4"
    )

    logs = log_exporter.get_finished_logs()
    assert (
        len(logs) == 0
    ), "Assert that it doesn't emit logs when use_legacy_attributes is True"


@pytest.mark.vcr
def test_vision_base64_with_events_with_content(
    instrument_with_content, span_exporter, log_exporter, openai_client
):
    # Fetch the image from the URL
    response = requests.get(
        "https://upload.wikimedia.org/wikipedia/commons/"
        "thumb/d/dd/"
        "Gfp-wisconsin-madison-the-nature-boardwalk.jpg/"
        "2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
    )
    image_data = response.content

    # Encode the image data to base64
    base64_image = base64.b64encode(image_data).decode("utf-8")

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            }
        ],
    )

    for _ in response:
        pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes[SpanAttributes.GEN_AI_OPENAI_API_BASE]
        == "https://api.openai.com/v1/"
    )
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "chatcmpl-AC7YAG2uy8c4VfbqJp4QkdHc5PDZ4"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(
        user_message_log,
        "gen_ai.user.message",
        {
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                },
            ]
        },
    )

    # Validate the ai response
    choice_event = {
        "index": 0,
        "finish_reason": "stop",
        "message": {
            "content": response.choices[0].message.content,
        },
    }
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


@pytest.mark.vcr
def test_vision_base64_with_events_with_no_content(
    instrument_with_no_content, span_exporter, log_exporter, openai_client
):
    # Fetch the image from the URL
    response = requests.get(
        "https://upload.wikimedia.org/wikipedia/commons/"
        "thumb/d/dd/"
        "Gfp-wisconsin-madison-the-nature-boardwalk.jpg/"
        "2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
    )
    image_data = response.content

    # Encode the image data to base64
    base64_image = base64.b64encode(image_data).decode("utf-8")

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            }
        ],
    )

    for _ in response:
        pass

    spans = span_exporter.get_finished_spans()
    assert [span.name for span in spans] == [
        "openai.chat",
    ]
    open_ai_span = spans[0]
    assert (
        open_ai_span.attributes[SpanAttributes.GEN_AI_OPENAI_API_BASE]
        == "https://api.openai.com/v1/"
    )
    assert (
        open_ai_span.attributes.get("gen_ai.response.id")
        == "chatcmpl-AC7YAG2uy8c4VfbqJp4QkdHc5PDZ4"
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 2

    # Validate user message Event
    user_message_log = logs[0]
    assert_message_in_logs(user_message_log, "gen_ai.user.message", {})

    # Validate the ai response
    choice_event = {"index": 0, "finish_reason": "stop", "message": {}}
    assert_message_in_logs(logs[1], "gen_ai.choice", choice_event)


BASE64_PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
BASE64_IMAGE_KWARGS = {
    "model": "gpt-4o-mini",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{BASE64_PNG}"},
                },
            ],
        }
    ],
}


@pytest.fixture
def default_uploader(monkeypatch):
    # OpenAIInstrumentor() writes its defaults into Config; restore them after the test
    for name in (
        "enrich_assistant",
        "exception_logger",
        "get_common_metrics_attributes",
        "upload_base64_image",
        "enable_trace_context_propagation",
        "use_legacy_attributes",
    ):
        monkeypatch.setattr(Config, name, getattr(Config, name))
    OpenAIInstrumentor()


def assert_inline_base64_image(span):
    input_messages = get_input_messages(span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"] == [
        {"type": "text", "content": "What is in this image?"},
        {
            "type": "blob",
            "modality": "image",
            "mime_type": "image/png",
            "content": BASE64_PNG,
        },
    ]


def test_instrumentor_default_upload_base64_image_is_none(default_uploader):
    assert Config.upload_base64_image is None


def test_vision_base64_default_uploader_keeps_inline_blob(
    default_uploader, tracer_provider, openai_client
):
    span = tracer_provider.get_tracer(__name__).start_span("openai.chat")
    run_async(_handle_request(span, BASE64_IMAGE_KWARGS, openai_client.chat.completions))
    span.end()

    assert_inline_base64_image(span)


async def test_vision_base64_default_uploader_keeps_inline_blob_async(
    default_uploader, tracer_provider, async_openai_client
):
    span = tracer_provider.get_tracer(__name__).start_span("openai.chat")
    await _handle_request(span, BASE64_IMAGE_KWARGS, async_openai_client.chat.completions)
    span.end()

    assert_inline_base64_image(span)


def sync_uploader(trace_id, span_id, image_name, base64_string):
    return "https://cdn.example.com/sync.png"


def assert_uploaded_image_uri(span, uri):
    input_messages = get_input_messages(span)
    assert input_messages[0]["role"] == "user"
    parts = input_messages[0]["parts"]
    assert parts[0] == {"type": "text", "content": "What is in this image?"}
    uri_parts = [p for p in parts if p.get("type") == "uri"]
    assert len(uri_parts) == 1
    assert uri_parts[0]["uri"] == uri
    assert not [p for p in parts if p.get("type") == "blob"]


def test_vision_base64_sync_uploader(default_uploader, tracer_provider, openai_client):
    Config.upload_base64_image = sync_uploader
    span = tracer_provider.get_tracer(__name__).start_span("openai.chat")
    run_async(_handle_request(span, BASE64_IMAGE_KWARGS, openai_client.chat.completions))
    span.end()

    assert_uploaded_image_uri(span, "https://cdn.example.com/sync.png")


async def test_vision_base64_sync_uploader_async(
    default_uploader, tracer_provider, async_openai_client
):
    Config.upload_base64_image = sync_uploader
    span = tracer_provider.get_tracer(__name__).start_span("openai.chat")
    await _handle_request(span, BASE64_IMAGE_KWARGS, async_openai_client.chat.completions)
    span.end()

    assert_uploaded_image_uri(span, "https://cdn.example.com/sync.png")


def assert_message_in_logs(log: ReadableLogRecord, event_name: str, expected_content: dict):
    assert log.log_record.event_name == event_name
    assert (
        log.log_record.attributes.get(GenAIAttributes.GEN_AI_PROVIDER_NAME)
        == GenAIAttributes.GenAiSystemValues.OPENAI.value
    )

    if not expected_content:
        assert not log.log_record.body
    else:
        assert log.log_record.body
        assert dict(log.log_record.body) == expected_content
