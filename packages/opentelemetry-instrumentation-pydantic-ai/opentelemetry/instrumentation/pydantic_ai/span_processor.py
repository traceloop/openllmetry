"""SpanProcessor that enriches native Pydantic AI spans with OpenLLMetry semantic conventions."""

from typing import Any

from opentelemetry.context import Context
from opentelemetry.instrumentation.pydantic_ai.utils import dont_throw, should_send_prompts
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as GenAIAttributes
from opentelemetry.semconv_ai import SpanAttributes, TraceloopSpanKindValues

PYDANTIC_AI_SCOPE_NAME = "pydantic-ai"

# Native Pydantic AI attribute keys (not yet in upstream OTel gen_ai semconv or semconv_ai)
_NATIVE_MODEL_NAME = "model_name"
_NATIVE_AGENT_NAME = "agent_name"
_NATIVE_FINAL_RESULT = "final_result"
_NATIVE_AGGREGATED_INPUT_TOKENS = "gen_ai.aggregated_usage.input_tokens"
_NATIVE_AGGREGATED_OUTPUT_TOKENS = "gen_ai.aggregated_usage.output_tokens"
_NATIVE_TOOL_CALL_ARGUMENTS = "gen_ai.tool.call.arguments"
_NATIVE_TOOL_CALL_RESULT = "gen_ai.tool.call.result"


def _set_if_missing(attrs: dict[str, Any], key: str, value: Any) -> None:
    if value is not None and key not in attrs:
        attrs[key] = value


def _compute_total_tokens(input_tokens: Any, output_tokens: Any) -> int | None:
    if isinstance(input_tokens, int) and not isinstance(input_tokens, bool):
        if isinstance(output_tokens, int) and not isinstance(output_tokens, bool):
            return input_tokens + output_tokens
    return None


class PydanticAISpanProcessor(SpanProcessor):
    """Enriches native ``pydantic-ai`` spans with OpenLLMetry semantic conventions.

    Pydantic AI emits spans in attribute mode by default (``version=5`` in
    ``pydantic-ai`` 2.x). This processor runs on ``on_end`` (after Pydantic AI has
    populated operation, usage, and result attributes) and fills in missing
    OpenLLMetry attributes without overwriting existing ``gen_ai.*`` values.
    """

    def __init__(self) -> None:
        self._active = True

    def deactivate(self) -> None:
        self._active = False

    def activate(self) -> None:
        self._active = True

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        return None

    @dont_throw
    def on_end(self, span: ReadableSpan) -> None:
        if not self._active:
            return

        scope = span.instrumentation_scope
        if scope is None or scope.name != PYDANTIC_AI_SCOPE_NAME:
            return

        attributes = getattr(span, "_attributes", None)
        if attributes is None:
            return

        operation = attributes.get(GenAIAttributes.GEN_AI_OPERATION_NAME)
        if operation is None:
            return

        # OTel freezes span._attributes in Span.end() before on_end runs.
        # Temporarily unfreeze around enrichment, matching traceloop-sdk's pattern.
        was_immutable = getattr(attributes, "_immutable", False)
        if was_immutable:
            attributes._immutable = False
        try:
            send_prompts = should_send_prompts()
            if operation == GenAIAttributes.GenAiOperationNameValues.INVOKE_AGENT.value:
                self._enrich_invoke_agent(attributes, send_prompts)
            elif operation == GenAIAttributes.GenAiOperationNameValues.CHAT.value:
                self._enrich_chat(attributes)
            elif operation == GenAIAttributes.GenAiOperationNameValues.EXECUTE_TOOL.value:
                self._enrich_execute_tool(attributes, send_prompts)
        finally:
            if was_immutable:
                attributes._immutable = True

    def _enrich_invoke_agent(self, attrs: dict[str, Any], send_prompts: bool) -> None:
        _set_if_missing(attrs, SpanAttributes.TRACELOOP_SPAN_KIND, TraceloopSpanKindValues.AGENT.value)

        model_name = attrs.get(_NATIVE_MODEL_NAME)
        _set_if_missing(attrs, GenAIAttributes.GEN_AI_REQUEST_MODEL, model_name)

        agent_name = attrs.get(GenAIAttributes.GEN_AI_AGENT_NAME) or attrs.get(_NATIVE_AGENT_NAME)
        _set_if_missing(attrs, SpanAttributes.TRACELOOP_ENTITY_NAME, agent_name)

        input_tokens = attrs.get(_NATIVE_AGGREGATED_INPUT_TOKENS)
        output_tokens = attrs.get(_NATIVE_AGGREGATED_OUTPUT_TOKENS)
        _set_if_missing(attrs, GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, input_tokens)
        _set_if_missing(attrs, GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, output_tokens)

        total_tokens = _compute_total_tokens(
            attrs.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS),
            attrs.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS),
        )
        _set_if_missing(attrs, SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS, total_tokens)

        if send_prompts:
            _set_if_missing(attrs, SpanAttributes.TRACELOOP_ENTITY_OUTPUT, attrs.get(_NATIVE_FINAL_RESULT))

    def _enrich_chat(self, attrs: dict[str, Any]) -> None:
        total_tokens = _compute_total_tokens(
            attrs.get(GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS),
            attrs.get(GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS),
        )
        _set_if_missing(attrs, SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS, total_tokens)

    def _enrich_execute_tool(self, attrs: dict[str, Any], send_prompts: bool) -> None:
        _set_if_missing(attrs, SpanAttributes.TRACELOOP_SPAN_KIND, TraceloopSpanKindValues.TOOL.value)
        _set_if_missing(attrs, SpanAttributes.TRACELOOP_ENTITY_NAME, attrs.get(GenAIAttributes.GEN_AI_TOOL_NAME))

        if send_prompts:
            _set_if_missing(attrs, SpanAttributes.TRACELOOP_ENTITY_INPUT, attrs.get(_NATIVE_TOOL_CALL_ARGUMENTS))
            _set_if_missing(attrs, SpanAttributes.TRACELOOP_ENTITY_OUTPUT, attrs.get(_NATIVE_TOOL_CALL_RESULT))
