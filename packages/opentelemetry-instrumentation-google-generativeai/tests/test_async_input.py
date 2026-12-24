"""Tests for the async input-processing path (set_input_attributes, _handle_request_async)."""

import asyncio
import json
from unittest.mock import MagicMock

import pytest
from opentelemetry.instrumentation.google_generativeai import span_utils as su
from opentelemetry.instrumentation.google_generativeai.utils import dont_throw
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

from .request_config_cases import REQUEST_CONFIG_CASES


def _recorded_input_messages(span_mock):
    for call in span_mock.set_attribute.call_args_list:
        args = call[0]
        if args[0] == GenAIAttributes.GEN_AI_INPUT_MESSAGES:
            return json.loads(args[1])
    return None


# ===========================================================================
# 1. dont_throw — async support
# ===========================================================================


class TestDontThrowAsync:
    def test_async_function_is_wrapped_as_coroutine(self):
        @dont_throw
        async def my_async():
            return 42

        assert asyncio.iscoroutinefunction(my_async)

    def test_async_wrapper_returns_value(self):
        @dont_throw
        async def my_async():
            return 42

        result = asyncio.run(my_async())
        assert result == 42

    def test_async_wrapper_swallows_exception(self):
        @dont_throw
        async def boom():
            raise ValueError("oops")

        result = asyncio.run(boom())
        assert result is None

    def test_sync_function_stays_sync(self):
        @dont_throw
        def my_sync():
            return 7

        assert not asyncio.iscoroutinefunction(my_sync)
        assert my_sync() == 7


# ===========================================================================
# 2. set_input_attributes (async) — basic text content
# ===========================================================================


class TestSetInputAttributesAsync:
    def _make_span(self):
        span = MagicMock()
        span.is_recording.return_value = True
        return span

    @pytest.mark.asyncio
    async def test_string_contents(self, monkeypatch):
        monkeypatch.setattr(su, "should_send_prompts", lambda: True)
        span = self._make_span()

        await su.set_input_attributes(span, (), {"contents": "Hello"}, "gemini-pro")

        messages = _recorded_input_messages(span)
        assert messages is not None
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert messages[0]["parts"][0] == {"type": "text", "content": "Hello"}

    @pytest.mark.asyncio
    async def test_list_of_strings(self, monkeypatch):
        monkeypatch.setattr(su, "should_send_prompts", lambda: True)
        span = self._make_span()

        await su.set_input_attributes(
            span, (), {"contents": ["first", "second"]}, "gemini-pro"
        )

        messages = _recorded_input_messages(span)
        assert messages is not None
        assert len(messages) == 2
        assert messages[0]["parts"][0]["content"] == "first"
        assert messages[1]["parts"][0]["content"] == "second"

    @pytest.mark.asyncio
    async def test_prompt_kwarg(self, monkeypatch):
        monkeypatch.setattr(su, "should_send_prompts", lambda: True)
        span = self._make_span()

        await su.set_input_attributes(span, (), {"prompt": "Summarize"}, "gemini-pro")

        messages = _recorded_input_messages(span)
        assert messages is not None
        assert len(messages) == 1
        assert messages[0]["parts"][0]["content"] == "Summarize"

    @pytest.mark.asyncio
    async def test_positional_args(self, monkeypatch):
        monkeypatch.setattr(su, "should_send_prompts", lambda: True)
        span = self._make_span()

        await su.set_input_attributes(span, ("Tell me a joke",), {}, "gemini-pro")

        messages = _recorded_input_messages(span)
        assert messages is not None
        assert len(messages) == 1
        assert messages[0]["role"] == "user"

    @pytest.mark.asyncio
    async def test_skipped_when_prompts_disabled(self, monkeypatch):
        monkeypatch.setattr(su, "should_send_prompts", lambda: False)
        span = self._make_span()

        await su.set_input_attributes(span, (), {"contents": "Hello"}, "gemini-pro")

        messages = _recorded_input_messages(span)
        assert messages is None

    @pytest.mark.asyncio
    async def test_content_object_with_role(self, monkeypatch):
        """Content objects with .role and .parts should be processed."""
        monkeypatch.setattr(su, "should_send_prompts", lambda: True)
        span = self._make_span()

        part = MagicMock()
        part.text = "Hello from model"
        part.thought = None
        part.function_call = None
        part.function_response = None
        part.inline_data = None
        part.executable_code = None
        part.code_execution_result = None

        content = MagicMock()
        content.role = "model"
        content.parts = [part]

        await su.set_input_attributes(
            span, (), {"contents": [content]}, "gemini-pro"
        )

        messages = _recorded_input_messages(span)
        assert messages is not None
        assert len(messages) == 1
        assert messages[0]["role"] == "assistant"
        assert messages[0]["parts"][0]["content"] == "Hello from model"


# ===========================================================================
# 3. Async produces identical format to sync
# ===========================================================================


class TestAsyncSyncParity:
    @pytest.mark.asyncio
    async def test_string_contents_match(self, monkeypatch):
        monkeypatch.setattr(su, "should_send_prompts", lambda: True)

        span_sync = MagicMock()
        span_sync.is_recording.return_value = True
        su.set_input_attributes_sync(
            span_sync, (), {"contents": "Hello world"}, "gemini-pro"
        )

        span_async = MagicMock()
        span_async.is_recording.return_value = True
        await su.set_input_attributes(
            span_async, (), {"contents": "Hello world"}, "gemini-pro"
        )

        sync_messages = _recorded_input_messages(span_sync)
        async_messages = _recorded_input_messages(span_async)
        assert sync_messages == async_messages

    @pytest.mark.asyncio
    async def test_list_contents_match(self, monkeypatch):
        monkeypatch.setattr(su, "should_send_prompts", lambda: True)

        span_sync = MagicMock()
        span_sync.is_recording.return_value = True
        su.set_input_attributes_sync(
            span_sync, (), {"contents": ["a", "b"]}, "gemini-pro"
        )

        span_async = MagicMock()
        span_async.is_recording.return_value = True
        await su.set_input_attributes(
            span_async, (), {"contents": ["a", "b"]}, "gemini-pro"
        )

        sync_messages = _recorded_input_messages(span_sync)
        async_messages = _recorded_input_messages(span_async)
        assert sync_messages == async_messages

    @pytest.mark.asyncio
    async def test_prompt_kwarg_match(self, monkeypatch):
        monkeypatch.setattr(su, "should_send_prompts", lambda: True)

        span_sync = MagicMock()
        span_sync.is_recording.return_value = True
        su.set_input_attributes_sync(
            span_sync, (), {"prompt": "Explain quantum physics"}, "gemini-pro"
        )

        span_async = MagicMock()
        span_async.is_recording.return_value = True
        await su.set_input_attributes(
            span_async, (), {"prompt": "Explain quantum physics"}, "gemini-pro"
        )

        sync_messages = _recorded_input_messages(span_sync)
        async_messages = _recorded_input_messages(span_async)
        assert sync_messages == async_messages


# ===========================================================================
# 3b. contents given as a tuple, or as a single Content / dict
# ===========================================================================


def _single_content():
    from google.genai import types

    return types.Content(role="user", parts=[types.Part(text="Hi")])


_SINGLE_DICT = {"role": "user", "parts": [{"text": "Hi"}]}


@pytest.mark.parametrize(
    "contents, as_list",
    [
        (("first", "second"), ["first", "second"]),
        (_single_content(), [_single_content()]),
        (_SINGLE_DICT, [_SINGLE_DICT]),
    ],
    ids=["tuple", "content-object", "dict"],
)
@pytest.mark.parametrize("positional", [False, True], ids=["keyword", "positional"])
def test_message_events_emitted_like_list(monkeypatch, contents, as_list, positional):
    from opentelemetry.instrumentation.google_generativeai import event_emitter

    emitted = []
    monkeypatch.setattr(
        event_emitter, "emit_event", lambda event, _logger: emitted.append(event)
    )

    def record(value):
        emitted.clear()
        args, kwargs = ((value,), {}) if positional else ((), {"contents": value})
        event_emitter.emit_message_events(args, kwargs, MagicMock())
        return emitted[:]

    events = record(contents)
    assert events
    assert events == record(as_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("as_list", [False, True], ids=["single", "list"])
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_sdk_content_message_body(instrument_with_content, logger_provider, log_exporter, as_list, use_async):
    from opentelemetry.instrumentation.google_generativeai import _handle_request, _handle_request_async

    content = _single_content()
    kwargs = {"contents": [content] if as_list else content}
    logger = logger_provider.get_logger(__name__)
    if use_async:
        await _handle_request_async(MagicMock(), (), kwargs, "gemini-pro", logger)
    else:
        _handle_request(MagicMock(), (), kwargs, "gemini-pro", logger)

    log, = log_exporter.get_finished_logs()
    assert log.log_record.body == {"content": _SINGLE_DICT}


@pytest.mark.parametrize("positional", [False, True], ids=["keyword", "positional"])
def test_message_roles(instrument_with_content, logger_provider, log_exporter, positional):
    from google.genai import types
    from opentelemetry.instrumentation.google_generativeai.event_emitter import emit_message_events

    prompts = ("Hi", types.Content(role="model"), {"role": "model"}, types.Content())
    args, kwargs = ((prompts,), {}) if positional else ((), {"contents": prompts})
    emit_message_events(args, kwargs, logger_provider.get_logger(__name__))

    assert [log.log_record.event_name for log in log_exporter.get_finished_logs()] == [
        "gen_ai.user.message",
        "gen_ai.assistant.message",
        "gen_ai.assistant.message",
        "gen_ai.user.message",
    ]


def test_nested_sdk_parts_in_message_body(instrument_with_content, logger_provider, log_exporter):
    from google.genai import types
    from opentelemetry.instrumentation.google_generativeai.event_emitter import emit_message_events

    part = types.Part(text="Hi")
    image = {"inline_data": {"data": b"\xff", "mime_type": "image/png"}}
    content = {"parts": [part, image]}
    emit_message_events((), {"contents": content}, logger_provider.get_logger(__name__))

    log, = log_exporter.get_finished_logs()
    assert log.log_record.body == {"content": {"parts": [{"text": "Hi"}, image]}}
    assert content["parts"][0] is part


@pytest.mark.parametrize("role, category", [("custom role", "user"), ("model", "assistant")])
def test_message_role_without_capture(instrument_with_no_content, logger_provider, log_exporter, role, category):
    from opentelemetry.instrumentation.google_generativeai.event_emitter import emit_message_events

    content = {"role": role, "parts": [{"text": "Hi"}]}
    emit_message_events((), {"contents": content}, logger_provider.get_logger(__name__))

    log, = log_exporter.get_finished_logs()
    assert log.log_record.event_name == f"gen_ai.{category}.message"
    assert "role" not in log.log_record.body
    assert "content" not in log.log_record.body


def test_sdk_content_omitted_without_capture(instrument_with_no_content, logger_provider, log_exporter):
    from opentelemetry.instrumentation.google_generativeai.event_emitter import emit_message_events

    emit_message_events((_single_content(),), {}, logger_provider.get_logger(__name__))

    log, = log_exporter.get_finished_logs()
    assert "content" not in log.log_record.body


# ===========================================================================
# 4. _handle_request_async wiring
# ===========================================================================


class TestHandleRequestAsync:
    @pytest.mark.asyncio
    async def test_calls_set_input_attributes_async(self, monkeypatch):
        from opentelemetry.instrumentation.google_generativeai import (
            _handle_request_async,
        )

        monkeypatch.setattr(su, "should_send_prompts", lambda: True)

        span = MagicMock()
        span.is_recording.return_value = True

        await _handle_request_async(
            span, (), {"contents": "test"}, "gemini-pro", None
        )

        messages = _recorded_input_messages(span)
        assert messages is not None
        assert messages[0]["parts"][0]["content"] == "test"

    @pytest.mark.asyncio
    async def test_sets_model_request_attributes(self, monkeypatch):
        from opentelemetry.instrumentation.google_generativeai import (
            _handle_request_async,
        )

        monkeypatch.setattr(su, "should_send_prompts", lambda: True)

        span = MagicMock()
        span.is_recording.return_value = True

        await _handle_request_async(
            span, (), {"contents": "x", "config": {"temperature": 0.5}}, "gemini-pro", None
        )

        temp_calls = [
            c[0]
            for c in span.set_attribute.call_args_list
            if c[0][0] == GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE
        ]
        assert len(temp_calls) == 1
        assert temp_calls[0][1] == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize("config, check", REQUEST_CONFIG_CASES)
async def test_handle_request_async_reads_request_params_from_config(
    monkeypatch, config, check
):
    from opentelemetry.instrumentation.google_generativeai import (
        _handle_request_async,
    )

    monkeypatch.setattr(su, "should_send_prompts", lambda: True)

    span = MagicMock()
    span.is_recording.return_value = True
    await _handle_request_async(
        span, (), {"contents": "hi", "config": config}, "gemini-pro", None
    )
    check({c[0][0]: c[0][1] for c in span.set_attribute.call_args_list})
