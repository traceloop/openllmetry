"""
Tests for gen_ai.response.finish_reasons span attribute.

Covers:
- Mapped finish reasons (OpenAI & Anthropic native values)
- None / missing finish reason (attribute must be omitted)
- Finish reasons recorded even when should_send_prompts() is False
"""

import json

import pytest
from unittest.mock import Mock
from langchain_core.outputs import LLMResult, ChatGeneration
from langchain_core.messages import AIMessage
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as GenAIAttributes
from opentelemetry.instrumentation.langchain.span_utils import set_chat_response, _map_finish_reason


@pytest.fixture
def mock_span():
    span = Mock()
    span.is_recording.return_value = True
    span.attributes = {}

    def set_attribute(key, value):
        span.attributes[key] = value

    span.set_attribute = set_attribute
    return span


# ---------- _map_finish_reason unit tests ----------

class TestMapFinishReason:
    @pytest.mark.parametrize("raw,expected", [
        ("stop", "stop"),
        ("length", "length"),
        ("tool_calls", "tool_call"),
        ("function_call", "tool_call"),
        ("content_filter", "content_filter"),
        # Anthropic
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("tool_use", "tool_call"),
        ("max_tokens", "length"),
        # Unknown passthrough
        ("some_future_reason", "some_future_reason"),
    ])
    def test_known_and_unknown_reasons(self, raw, expected):
        assert _map_finish_reason(raw) == expected

    def test_none_returns_none(self):
        assert _map_finish_reason(None) is None

    def test_empty_string_returns_empty(self):
        assert _map_finish_reason("") == ""


# ---------- span-level finish_reasons tests ----------

class TestFinishReasonsSpanAttribute:
    def _make_generation(self, content="OK", finish_reason=None):
        gen_info = {"finish_reason": finish_reason} if finish_reason else {}
        return ChatGeneration(
            message=AIMessage(content=content),
            generation_info=gen_info,
        )

    def test_stop_reason_mapped(self, mock_span, monkeypatch):
        monkeypatch.setattr(
            "opentelemetry.instrumentation.langchain.span_utils.should_send_prompts",
            lambda: True,
        )
        gen = self._make_generation(finish_reason="stop")
        set_chat_response(mock_span, LLMResult(generations=[[gen]]))

        assert mock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ["stop"]

        output = json.loads(mock_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
        assert output[0]["finish_reason"] == "stop"

    def test_anthropic_end_turn_mapped_to_stop(self, mock_span, monkeypatch):
        monkeypatch.setattr(
            "opentelemetry.instrumentation.langchain.span_utils.should_send_prompts",
            lambda: True,
        )
        gen = self._make_generation(finish_reason="end_turn")
        set_chat_response(mock_span, LLMResult(generations=[[gen]]))

        assert mock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ["stop"]

    def test_tool_calls_mapped(self, mock_span, monkeypatch):
        monkeypatch.setattr(
            "opentelemetry.instrumentation.langchain.span_utils.should_send_prompts",
            lambda: True,
        )
        gen = self._make_generation(finish_reason="tool_calls")
        set_chat_response(mock_span, LLMResult(generations=[[gen]]))

        assert mock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ["tool_call"]

    def test_no_finish_reason_omits_attribute(self, mock_span, monkeypatch):
        monkeypatch.setattr(
            "opentelemetry.instrumentation.langchain.span_utils.should_send_prompts",
            lambda: True,
        )
        gen = self._make_generation(finish_reason=None)
        set_chat_response(mock_span, LLMResult(generations=[[gen]]))

        assert GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS not in mock_span.attributes

        output = json.loads(mock_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
        assert output[0]["finish_reason"] == ""

    def test_empty_generation_info_omits_attribute(self, mock_span, monkeypatch):
        monkeypatch.setattr(
            "opentelemetry.instrumentation.langchain.span_utils.should_send_prompts",
            lambda: True,
        )
        gen = ChatGeneration(
            message=AIMessage(content="hi"),
            generation_info={},
        )
        set_chat_response(mock_span, LLMResult(generations=[[gen]]))

        assert GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS not in mock_span.attributes

    def test_finish_reasons_recorded_when_prompts_disabled(self, mock_span, monkeypatch):
        """Finish reasons are metadata, not content — must be recorded even when
        should_send_prompts() returns False."""
        monkeypatch.setattr(
            "opentelemetry.instrumentation.langchain.span_utils.should_send_prompts",
            lambda: False,
        )
        gen = self._make_generation(finish_reason="stop")
        set_chat_response(mock_span, LLMResult(generations=[[gen]]))

        # finish_reasons MUST still be recorded
        assert mock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ["stop"]

        # output messages must NOT be recorded (content gated)
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in mock_span.attributes

    def test_deduplicated_finish_reasons(self, mock_span, monkeypatch):
        """Multiple generations with the same reason should not duplicate."""
        monkeypatch.setattr(
            "opentelemetry.instrumentation.langchain.span_utils.should_send_prompts",
            lambda: True,
        )
        gen1 = self._make_generation(content="a", finish_reason="stop")
        gen2 = self._make_generation(content="b", finish_reason="stop")
        set_chat_response(mock_span, LLMResult(generations=[[gen1, gen2]]))

        assert mock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ["stop"]

    def test_multiple_distinct_finish_reasons(self, mock_span, monkeypatch):
        monkeypatch.setattr(
            "opentelemetry.instrumentation.langchain.span_utils.should_send_prompts",
            lambda: True,
        )
        gen1 = self._make_generation(content="a", finish_reason="stop")
        gen2 = self._make_generation(content="b", finish_reason="tool_calls")
        set_chat_response(mock_span, LLMResult(generations=[[gen1], [gen2]]))

        reasons = mock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS]
        assert "stop" in reasons
        assert "tool_call" in reasons
        assert len(reasons) == 2


# ---------- finish reason in response_metadata (e.g. ChatAnthropic) ----------

class TestFinishReasonFromResponseMetadata:
    """ChatAnthropic and similar chat models leave generation_info empty and
    report the stop reason only in message.response_metadata."""

    @pytest.fixture(autouse=True)
    def _send_prompts(self, monkeypatch):
        monkeypatch.setattr(
            "opentelemetry.instrumentation.langchain.span_utils.should_send_prompts",
            lambda: True,
        )

    @pytest.mark.parametrize("response_metadata,expected", [
        ({"stop_reason": "tool_use"}, "tool_call"),
        ({"stop_reason": "end_turn"}, "stop"),
        ({"stop_reason": "max_tokens"}, "length"),
        ({"finish_reason": "end_turn", "stop_reason": "end_turn"}, "stop"),
    ])
    def test_reason_read_from_response_metadata(self, mock_span, response_metadata, expected):
        gen = ChatGeneration(message=AIMessage(content="OK", response_metadata=response_metadata))
        set_chat_response(mock_span, LLMResult(generations=[[gen]]))

        assert mock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == [expected]
        output = json.loads(mock_span.attributes[GenAIAttributes.GEN_AI_OUTPUT_MESSAGES])
        assert output[0]["finish_reason"] == expected

    def test_generation_info_takes_precedence(self, mock_span):
        gen = ChatGeneration(
            message=AIMessage(content="OK", response_metadata={"stop_reason": "end_turn"}),
            generation_info={"finish_reason": "length"},
        )
        set_chat_response(mock_span, LLMResult(generations=[[gen]]))

        assert mock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ["length"]

    def test_recorded_when_prompts_disabled(self, mock_span, monkeypatch):
        monkeypatch.setattr(
            "opentelemetry.instrumentation.langchain.span_utils.should_send_prompts",
            lambda: False,
        )
        gen = ChatGeneration(message=AIMessage(content="OK", response_metadata={"stop_reason": "end_turn"}))
        set_chat_response(mock_span, LLMResult(generations=[[gen]]))

        assert mock_span.attributes[GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS] == ["stop"]
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in mock_span.attributes


def _anthropic_like_chat_model():
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk, ChatResult

    class AnthropicLikeChatModel(BaseChatModel):
        """Reports the stop reason the way langchain-anthropic does."""

        @property
        def _llm_type(self) -> str:
            return "anthropic-like"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            message = AIMessage(content="It is sunny.", response_metadata={"stop_reason": "end_turn"})
            return ChatResult(generations=[ChatGeneration(message=message)])

        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            yield ChatGenerationChunk(message=AIMessageChunk(content="It is sunny."))
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="", response_metadata={"stop_reason": "end_turn"})
            )

    return AnthropicLikeChatModel()


def _chat_span_finish_reasons(span_exporter):
    chat_spans = [
        s for s in span_exporter.get_finished_spans()
        if s.attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME) == "chat"
    ]
    assert len(chat_spans) == 1
    return chat_spans[0].attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS)


def test_response_metadata_finish_reason_on_invoke(instrument_legacy, span_exporter):
    _anthropic_like_chat_model().invoke("Weather?")
    assert _chat_span_finish_reasons(span_exporter) == ("stop",)


@pytest.mark.asyncio
async def test_response_metadata_finish_reason_on_ainvoke(instrument_legacy, span_exporter):
    await _anthropic_like_chat_model().ainvoke("Weather?")
    assert _chat_span_finish_reasons(span_exporter) == ("stop",)


def test_response_metadata_finish_reason_on_stream(instrument_legacy, span_exporter):
    list(_anthropic_like_chat_model().stream("Weather?"))
    assert _chat_span_finish_reasons(span_exporter) == ("stop",)
