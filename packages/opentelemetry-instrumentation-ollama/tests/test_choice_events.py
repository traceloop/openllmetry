import pytest
from opentelemetry.instrumentation.ollama.event_emitter import (
    emit_choice_events,
    emit_message_events,
)
from opentelemetry.semconv_ai import LLMRequestTypeValues


def test_choice_event_includes_tool_calls(instrument_with_content, log_exporter, logger_provider):
    response = {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "get_current_weather",
                        "arguments": {"location": "San Francisco"},
                    }
                }
            ],
        },
        "done_reason": "stop",
    }

    emit_choice_events(
        LLMRequestTypeValues.CHAT, response, logger_provider.get_logger("test")
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 1
    body = logs[0].log_record.body
    assert body["tool_calls"] == [
        {
            "id": "",
            "function": {
                "name": "get_current_weather",
                "arguments": {"location": "San Francisco"},
            },
            "type": "function",
        }
    ]


def test_choice_event_without_tool_calls_omits_the_field(instrument_with_content, log_exporter, logger_provider):
    response = {
        "message": {"role": "assistant", "content": "sunny"},
        "done_reason": "stop",
    }

    emit_choice_events(
        LLMRequestTypeValues.CHAT, response, logger_provider.get_logger("test")
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 1
    assert "tool_calls" not in logs[0].log_record.body


def test_message_event_with_text_content_and_images(instrument_with_content, log_exporter, logger_provider):
    kwargs = {
        "json": {
            "messages": [
                {
                    "role": "user",
                    "content": "what is this?",
                    "images": ["aaa"],
                }
            ]
        }
    }

    emit_message_events(
        LLMRequestTypeValues.CHAT, (), kwargs, logger_provider.get_logger("test")
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 1
    assert logs[0].log_record.body["content"] == "what is this?"


def test_message_event_with_images_and_no_content(instrument_with_content, log_exporter, logger_provider):
    emit_message_events(
        LLMRequestTypeValues.CHAT,
        {},
        {"json": {"messages": [{"role": "user", "images": ["base64data"]}]}},
        logger_provider.get_logger("test"),
    )

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 1
    body = logs[0].log_record.body
    assert body["content"] == {"images": ["base64data"]}
