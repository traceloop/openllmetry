"""Unit tests for request-parameter span attributes on the Bedrock paths.

Regression coverage for: top_k and stop_sequences were silently dropped from
spans even though the caller sent them (converse: inferenceConfig.stopSequences
and additionalModelRequestFields.top_k; invoke_model: Anthropic Messages body
top_k / stop_sequences).
"""
from unittest.mock import MagicMock

import pytest

from opentelemetry.instrumentation.bedrock.config import Config
from opentelemetry.instrumentation.bedrock.span_utils import (
    _set_anthropic_messages_span_attributes,
    set_converse_model_span_attributes,
)


@pytest.fixture(autouse=True)
def _isolate_global_state(monkeypatch):
    # Other test modules enable Config.enrich_token_usage globally via
    # BedrockInstrumentor(enrich_token_usage=True) and never restore it.
    # The Invoke Model tests here pass empty responses, which the enrich
    # branch cannot process (TypeError on response_body.get("content")).
    # monkeypatch restores the previous value after each test.
    monkeypatch.setattr(Config, "enrich_token_usage", False)
    # stop_sequences are only recorded when content tracing is on, so pin
    # it on here: an inherited TRACELOOP_TRACE_CONTENT=false would
    # otherwise make the recorded-param tests fail with KeyError. Tests
    # for the content-off behavior set it back to "false" locally.
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")


def _attrs(span):
    return {c.args[0]: c.args[1] for c in span.set_attribute.call_args_list}


class TestConverseRequestParams:
    def test_top_k_and_stop_sequences_recorded(self):
        span = MagicMock()
        set_converse_model_span_attributes(
            span,
            provider="aws.bedrock",
            model="anthropic.claude-3-haiku-20240307-v1:0",
            kwargs={
                "inferenceConfig": {
                    "maxTokens": 512,
                    "temperature": 0.7,
                    "topP": 0.9,
                    "stopSequences": ["</answer>", "\n\nHuman:"],
                },
                "additionalModelRequestFields": {"top_k": 250},
            },
        )
        attrs = _attrs(span)
        assert attrs["gen_ai.request.top_k"] == 250
        assert list(attrs["gen_ai.request.stop_sequences"]) == ["</answer>", "\n\nHuman:"]
        # existing params untouched
        assert attrs["gen_ai.request.max_tokens"] == 512
        assert attrs["gen_ai.request.temperature"] == 0.7
        assert attrs["gen_ai.request.top_p"] == 0.9

    def test_absent_params_set_no_attributes(self):
        span = MagicMock()
        set_converse_model_span_attributes(
            span, provider="aws.bedrock", model="m", kwargs={"inferenceConfig": {}}
        )
        attrs = _attrs(span)
        assert "gen_ai.request.top_k" not in attrs
        assert "gen_ai.request.stop_sequences" not in attrs

    def test_stop_sequences_withheld_when_content_tracing_off(self, monkeypatch):
        monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
        span = MagicMock()
        set_converse_model_span_attributes(
            span,
            provider="aws.bedrock",
            model="anthropic.claude-3-haiku-20240307-v1:0",
            kwargs={
                "inferenceConfig": {
                    "maxTokens": 512,
                    "stopSequences": ["</answer>"],
                },
                "additionalModelRequestFields": {"top_k": 250},
            },
        )
        attrs = _attrs(span)
        assert "gen_ai.request.stop_sequences" not in attrs
        # numeric request params are metadata, not content: still recorded
        assert attrs["gen_ai.request.top_k"] == 250
        assert attrs["gen_ai.request.max_tokens"] == 512

    def test_top_k_from_json_string_additional_fields(self):
        span = MagicMock()
        set_converse_model_span_attributes(
            span,
            provider="aws.bedrock",
            model="anthropic.claude-3-haiku-20240307-v1:0",
            kwargs={
                "inferenceConfig": {},
                "additionalModelRequestFields": '{"top_k": 250}',
            },
        )
        assert _attrs(span)["gen_ai.request.top_k"] == 250

    def test_non_dict_additional_fields_handler_level(self):
        # Through the Converse handler (not just the setter): a non-dict
        # additionalModelRequestFields must not escape or set top_k, and
        # the remaining request attributes are still recorded.
        from opentelemetry.instrumentation.bedrock import _handle_converse

        span = MagicMock()
        _handle_converse(
            span,
            {
                "modelId": "anthropic.claude-3-haiku-20240307-v1:0",
                "inferenceConfig": {"maxTokens": 10},
                "additionalModelRequestFields": ["top_k"],
            },
            {},
            MagicMock(),
            None,
        )
        attrs = _attrs(span)
        assert "gen_ai.request.top_k" not in attrs
        assert attrs["gen_ai.request.max_tokens"] == 10

    @pytest.mark.parametrize(
        "fields",
        ['["top_k"]', "null", "123", ["top_k"], 123],
    )
    def test_non_dict_additional_fields_do_not_raise(self, fields):
        # A JSON array/scalar (or a non-string mapping-like value) must not
        # interrupt span capture with AttributeError on .get().
        span = MagicMock()
        set_converse_model_span_attributes(
            span,
            provider="aws.bedrock",
            model="m",
            kwargs={
                "inferenceConfig": {},
                "additionalModelRequestFields": fields,
            },
        )
        assert "gen_ai.request.top_k" not in _attrs(span)


class TestInvokeModelRequestParams:
    def test_top_k_and_stop_sequences_recorded(self):
        span = MagicMock()
        _set_anthropic_messages_span_attributes(
            span,
            request_body={
                "max_tokens": 512,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 100,
                "stop_sequences": ["</answer>"],
                "messages": [{"role": "user", "content": "hi"}],
            },
            response_body={},
            headers={},
            metric_params=MagicMock(),
        )
        attrs = _attrs(span)
        assert attrs["gen_ai.request.top_k"] == 100
        assert list(attrs["gen_ai.request.stop_sequences"]) == ["</answer>"]

    def test_absent_params_set_no_attributes(self):
        span = MagicMock()
        _set_anthropic_messages_span_attributes(
            span,
            request_body={"messages": []},
            response_body={},
            headers={},
            metric_params=MagicMock(),
        )
        attrs = _attrs(span)
        assert "gen_ai.request.top_k" not in attrs
        assert "gen_ai.request.stop_sequences" not in attrs

    def test_stop_sequences_withheld_when_content_tracing_off(self, monkeypatch):
        monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
        span = MagicMock()
        _set_anthropic_messages_span_attributes(
            span,
            request_body={
                "max_tokens": 512,
                "top_k": 100,
                "stop_sequences": ["</answer>"],
                "messages": [{"role": "user", "content": "hi"}],
            },
            response_body={},
            headers={},
            metric_params=MagicMock(),
        )
        attrs = _attrs(span)
        assert "gen_ai.request.stop_sequences" not in attrs
        assert attrs["gen_ai.request.top_k"] == 100
        assert attrs["gen_ai.request.max_tokens"] == 512
