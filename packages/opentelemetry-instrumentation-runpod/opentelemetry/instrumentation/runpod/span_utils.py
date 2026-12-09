from opentelemetry.instrumentation.runpod.utils import (
    dont_throw,
    should_send_prompts,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


def _set_span_attribute(span, name, value):
    if value is not None and value != "":
        span.set_attribute(name, value)


def _extract_input_payload(args, kwargs):
    request_input = kwargs.get("request_input")
    if request_input is None and args:
        request_input = args[0]
    if isinstance(request_input, dict):
        nested = request_input.get("input")
        if isinstance(nested, dict):
            return nested
        return request_input
    return {}


@dont_throw
def set_input_attributes(span, args, kwargs):
    if not span.is_recording():
        return

    payload = _extract_input_payload(args, kwargs)
    if should_send_prompts():
        _set_span_attribute(
            span, f"{GenAIAttributes.GEN_AI_PROMPT}.0.user", payload.get("prompt")
        )


@dont_throw
def set_model_input_attributes(span, instance, args, kwargs):
    if not span.is_recording():
        return

    endpoint_id = getattr(instance, "endpoint_id", None) or "unknown"
    _set_span_attribute(span, GenAIAttributes.GEN_AI_REQUEST_MODEL, endpoint_id)

    payload = _extract_input_payload(args, kwargs)
    _set_span_attribute(
        span, GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE, payload.get("temperature")
    )
    _set_span_attribute(
        span, GenAIAttributes.GEN_AI_REQUEST_TOP_P, payload.get("top_p")
    )
    _set_span_attribute(
        span, GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS, payload.get("max_tokens")
    )


@dont_throw
def set_response_attributes(span, response):
    if not span.is_recording() or not should_send_prompts():
        return

    content = response.get("output") if isinstance(response, dict) and "output" in response else response
    if isinstance(content, list):
        for index, item in enumerate(content):
            _set_span_attribute(
                span, f"{GenAIAttributes.GEN_AI_COMPLETION}.{index}.content", str(item)
            )
    elif content is not None:
        _set_span_attribute(
            span, f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content", str(content)
        )
