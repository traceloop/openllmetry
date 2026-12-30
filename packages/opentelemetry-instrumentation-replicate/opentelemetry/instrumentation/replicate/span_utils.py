from opentelemetry.instrumentation.replicate.utils import (
    dont_throw,
    output_content,
    should_send_prompts,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)

from replicate.prediction import Prediction


def _set_span_attribute(span, name, value):
    if value is not None:
        if value != "":
            span.set_attribute(name, value)
    return


def _model_name(args, kwargs):
    model = None
    if args:
        model = args[0]
    else:
        for key in ("model", "version", "deployment"):
            if kwargs.get(key) is not None:
                model = kwargs[key]
                break

    if isinstance(model, str):
        return model
    if isinstance(model, (tuple, list)):
        return "/".join(str(part) for part in model)
    if isinstance(getattr(model, "id", None), str):
        return model.id
    owner, name = getattr(model, "owner", None), getattr(model, "name", None)
    if isinstance(owner, str) and isinstance(name, str):
        return f"{owner}/{name}"
    return "unknown"


def _input(args, kwargs):
    input_attribute = kwargs.get("input")
    if input_attribute is None and len(args) > 1 and isinstance(args[1], dict):
        input_attribute = args[1]
    return input_attribute if input_attribute is not None else {}


@dont_throw
def set_input_attributes(span, args, kwargs):
    if not span.is_recording():
        return

    input_attribute = _input(args, kwargs)
    if should_send_prompts():
        _set_span_attribute(
            span, f"{GenAIAttributes.GEN_AI_PROMPT}.0.user", input_attribute.get("prompt")
        )


@dont_throw
def set_model_input_attributes(span, args, kwargs):
    if not span.is_recording():
        return

    _set_span_attribute(
        span, GenAIAttributes.GEN_AI_REQUEST_MODEL, _model_name(args, kwargs)
    )

    input_attribute = _input(args, kwargs)

    _set_span_attribute(
        span, GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE, input_attribute.get("temperature")
    )
    _set_span_attribute(
        span, GenAIAttributes.GEN_AI_REQUEST_TOP_P, input_attribute.get("top_p")
    )


@dont_throw
def set_response_attributes(span, response):
    if should_send_prompts():
        if isinstance(response, list):
            for index, item in enumerate(response):
                prefix = f"{GenAIAttributes.GEN_AI_COMPLETION}.{index}"
                _set_span_attribute(span, f"{prefix}.content", output_content(item))
        elif not isinstance(response, Prediction):
            _set_span_attribute(
                span, f"{GenAIAttributes.GEN_AI_COMPLETION}.0.content", output_content(response)
            )
