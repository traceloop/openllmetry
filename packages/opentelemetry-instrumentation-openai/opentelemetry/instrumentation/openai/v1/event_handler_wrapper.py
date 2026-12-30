from opentelemetry.instrumentation.openai.shared import _set_span_attribute
from opentelemetry.instrumentation.openai.shared.event_emitter import emit_event
from opentelemetry.instrumentation.openai.shared.event_models import ChoiceEvent
from opentelemetry.instrumentation.openai.utils import (
    dont_throw,
    json_dumps,
    should_emit_events,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.trace import Status, StatusCode
from typing_extensions import override

from openai import AssistantEventHandler


class EventHandleWrapper(AssistantEventHandler):
    _current_text_index = 0
    _prompt_tokens = 0
    _completion_tokens = 0

    def __init__(self, original_handler, span):
        super().__init__()
        self._original_handler = original_handler
        self._span = span
        self._output_messages = []

    @override
    def on_end(self):
        _set_span_attribute(
            self._span,
            GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS,
            self._prompt_tokens,
        )
        _set_span_attribute(
            self._span,
            GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS,
            self._completion_tokens,
        )
        if not should_emit_events() and self._output_messages:
            _set_span_attribute(
                self._span,
                GenAIAttributes.GEN_AI_OUTPUT_MESSAGES,
                json_dumps(self._output_messages),
            )
        try:
            self._original_handler.on_end()
        except Exception as exception:
            # Telemetry only: recording must never replace the callback's own
            # exception, not even when formatting it fails.
            self._record_end_error(exception)
            raise
        finally:
            self._span.end()

    @dont_throw
    def _record_end_error(self, exception: Exception):
        self._span.set_attribute(ERROR_TYPE, exception.__class__.__name__)
        self._span.record_exception(exception)
        self._span.set_status(Status(StatusCode.ERROR, str(exception)))

    @override
    def on_event(self, event):
        self._original_handler.on_event(event)

    @override
    def on_run_step_created(self, run_step):
        self._original_handler.on_run_step_created(run_step)

    @override
    def on_run_step_delta(self, delta, snapshot):
        self._original_handler.on_run_step_delta(delta, snapshot)

    @override
    def on_run_step_done(self, run_step):
        if run_step.usage:
            self._prompt_tokens += run_step.usage.prompt_tokens
            self._completion_tokens += run_step.usage.completion_tokens
        self._original_handler.on_run_step_done(run_step)

    @override
    def on_tool_call_created(self, tool_call):
        self._original_handler.on_tool_call_created(tool_call)

    @override
    def on_tool_call_delta(self, delta, snapshot):
        self._original_handler.on_tool_call_delta(delta, snapshot)

    @override
    def on_tool_call_done(self, tool_call):
        self._original_handler.on_tool_call_done(tool_call)

    @override
    def on_exception(self, exception: Exception):
        self._span.set_attribute(ERROR_TYPE, exception.__class__.__name__)
        self._span.record_exception(exception)
        self._span.set_status(Status(StatusCode.ERROR, str(exception)))
        self._original_handler.on_exception(exception)

    @override
    def on_timeout(self):
        self._original_handler.on_timeout()

    @override
    def on_message_created(self, message):
        self._original_handler.on_message_created(message)

    @override
    def on_message_delta(self, delta, snapshot):
        self._original_handler.on_message_delta(delta, snapshot)

    @override
    def on_message_done(self, message):
        _set_span_attribute(
            self._span,
            f"gen_ai.response.{self._current_text_index}.id",
            message.id,
        )
        emit_event(
            ChoiceEvent(
                index=self._current_text_index,
                message={
                    "content": [item.model_dump() for item in message.content],
                    "role": message.role,
                },
            )
        )
        self._original_handler.on_message_done(message)
        self._current_text_index += 1

    @override
    def on_text_created(self, text):
        self._original_handler.on_text_created(text)

    @override
    def on_text_delta(self, delta, snapshot):
        self._original_handler.on_text_delta(delta, snapshot)

    @override
    def on_text_done(self, text):
        self._original_handler.on_text_done(text)
        if not should_emit_events():
            self._output_messages.append({
                "role": "assistant",
                "parts": [{"type": "text", "content": text.value}],
            })

    @override
    def on_image_file_done(self, image_file):
        self._original_handler.on_image_file_done(image_file)
