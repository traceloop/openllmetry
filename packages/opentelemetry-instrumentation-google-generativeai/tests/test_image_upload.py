"""Tests for image parts in the input messages, with and without an image uploader."""

import asyncio
import base64
import json
import logging
from unittest.mock import MagicMock

import pytest
from google.genai import types
from opentelemetry.instrumentation.google_generativeai import (
    GoogleGenerativeAiInstrumentor,
)
from opentelemetry.instrumentation.google_generativeai import span_utils as su
from opentelemetry.instrumentation.google_generativeai.config import Config
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
UPLOADED_URL = "https://cdn.example.com/image.png"
CONTENTS = [
    types.Content(
        role="user",
        parts=[
            types.Part(text="What is in this image?"),
            types.Part.from_bytes(data=PNG_BYTES, mime_type="image/png"),
        ],
    )
]
TEXT_PART = {"type": "text", "content": "What is in this image?"}
BLOB_PART = {
    "type": "blob",
    "modality": "image",
    "mime_type": "image/png",
    "content": base64.b64encode(PNG_BYTES).decode("utf-8"),
}
URI_PART = {"type": "uri", "modality": "image", "uri": UPLOADED_URL}


def sync_uploader(trace_id, span_id, image_name, base64_string):
    return UPLOADED_URL


async def async_uploader(trace_id, span_id, image_name, base64_string):
    return UPLOADED_URL


@pytest.fixture
def default_uploader(monkeypatch):
    # GoogleGenerativeAiInstrumentor() writes its settings into Config; restore them after the test
    for name in ("exception_logger", "use_legacy_attributes", "upload_base64_image"):
        monkeypatch.setattr(Config, name, getattr(Config, name))
    monkeypatch.setattr(su, "should_send_prompts", lambda: True)
    GoogleGenerativeAiInstrumentor()


def _make_span():
    span = MagicMock()
    span.is_recording.return_value = True
    return span


def _input_parts(span):
    for call in span.set_attribute.call_args_list:
        if call[0][0] == GenAIAttributes.GEN_AI_INPUT_MESSAGES:
            [message] = json.loads(call[0][1])
            return message["parts"]
    return None


def _set_input(span, path):
    kwargs = {"contents": CONTENTS}
    if path == "async":
        asyncio.run(su.set_input_attributes(span, (), kwargs, "gemini-2.5-flash"))
    else:
        su.set_input_attributes_sync(span, (), kwargs, "gemini-2.5-flash")


def test_instrumentor_default_upload_base64_image_is_none(default_uploader):
    assert Config.upload_base64_image is None


@pytest.mark.parametrize("path", ["async", "sync"])
def test_default_uploader_keeps_inline_blob_without_warning(default_uploader, caplog, path):
    span = _make_span()
    with caplog.at_level(logging.WARNING, logger=su.__name__):
        _set_input(span, path)

    assert _input_parts(span) == [TEXT_PART, BLOB_PART]
    assert [r for r in caplog.records if r.name == su.__name__] == []


@pytest.mark.parametrize("uploader", [sync_uploader, async_uploader])
@pytest.mark.parametrize("path", ["async", "sync"])
def test_uploader_result_becomes_uri_part(default_uploader, caplog, path, uploader):
    Config.upload_base64_image = uploader
    span = _make_span()
    with caplog.at_level(logging.WARNING, logger=su.__name__):
        _set_input(span, path)

    assert _input_parts(span) == [TEXT_PART, URI_PART]
    assert [r for r in caplog.records if r.name == su.__name__] == []


async def failing_async_uploader(trace_id, span_id, image_name, base64_string):
    raise RuntimeError("upload failed")


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_failed_async_upload_inside_running_loop_keeps_inline_blob(default_uploader):
    # A sync request made while an event loop runs uploads in a worker thread, which swallows the error
    Config.upload_base64_image = failing_async_uploader
    span = _make_span()

    async def caller():
        su.set_input_attributes_sync(span, (), {"contents": CONTENTS}, "gemini-2.5-flash")

    asyncio.run(caller())

    assert _input_parts(span) == [TEXT_PART, BLOB_PART]
