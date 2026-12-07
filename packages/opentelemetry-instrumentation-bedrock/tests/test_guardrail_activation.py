from opentelemetry.instrumentation.bedrock.guardrail import is_guardrail_activated


def test_missing_guardrail_action_is_not_activation():
    assert not is_guardrail_activated({"results": [{"completionReason": "FINISH"}]})


def test_none_guardrail_action_is_not_activation():
    assert not is_guardrail_activated({"amazon-bedrock-guardrailAction": "NONE"})


def test_intervened_guardrail_action_is_activation():
    assert is_guardrail_activated({"amazon-bedrock-guardrailAction": "INTERVENED"})


def test_guardrail_stop_reason_is_activation():
    assert is_guardrail_activated({"stopReason": "guardrail_intervened"})


def test_guardrail_trace_with_blocked_action_is_activation():
    assert is_guardrail_activated({"trace": {"guardrail": {"outputs": [{"action": "BLOCKED"}]}}})


def test_guardrail_trace_with_only_none_actions_is_not_activation():
    assert not is_guardrail_activated({"trace": {"guardrail": {"outputs": [{"action": "NONE"}]}}})


def test_guardrail_trace_without_actions_is_not_activation():
    assert not is_guardrail_activated({"trace": {"guardrail": {"inputAssessment": {}}}})
