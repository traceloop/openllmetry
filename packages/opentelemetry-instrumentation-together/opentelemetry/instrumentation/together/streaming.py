"""Streaming response instrumentation for the Together AI instrumentation.

Together AI's ``chat.completions.create(..., stream=True)`` returns an
iterator (sync) or async iterator that yields chat-completion *chunks*. The
non-streaming instrumentation path cannot be used because the final response
object (with ``usage`` and the full message) only exists after the stream is
fully consumed. This module wraps the stream so that a single span stays open
for the lifetime of the stream and is finalized (status + aggregated
attributes) exactly once, whether the consumer:

* exhausts the stream,
* calls ``close()`` early, or
* hits an exception mid-stream.
"""

from __future__ import annotations

import logging

from opentelemetry import context as context_api
from opentelemetry.trace.status import Status, StatusCode
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import SpanAttributes

from opentelemetry.instrumentation.together.utils import should_send_prompts

try:  # pragma: no cover - import guard
    from wrapt import ObjectProxy
except Exception:  # pragma: no cover
    class ObjectProxy:  # type: ignore
        """Minimal fallback proxy used only if wrapt is unavailable."""

        def __init__(self, wrapped):
            self.__wrapped__ = wrapped

        def __getattr__(self, name):
            return getattr(self.__wrapped__, name)

        def __setattr__(self, name, value):
            if name == "__wrapped__":
                object.__setattr__(self, name, value)
            else:
                setattr(self.__wrapped__, name, value)


logger = logging.getLogger(__name__)


def _set_span_attribute(span, name, value):
    if value is not None and value != "":
        span.set_attribute(name, value)


def _set_span_stream_usage(span, usage):
    """Record token usage from the final stream chunk onto the span."""
    if usage is None:
        return
    # Usage may be a pydantic model or a plain mapping depending on SDK version.
    if isinstance(usage, dict):
        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")
    else:
        input_tokens = getattr(usage, "prompt_tokens", None)
        output_tokens = getattr(usage, "completion_tokens", None)

    if input_tokens is not None:
        _set_span_attribute(span, GenAIAttributes.GEN_AI_USAGE_INPUT_TOKENS, input_tokens)
    if output_tokens is not None:
        _set_span_attribute(span, GenAIAttributes.GEN_AI_USAGE_OUTPUT_TOKENS, output_tokens)
    if input_tokens is not None or output_tokens is not None:
        total = (input_tokens or 0) + (output_tokens or 0)
        _set_span_attribute(span, SpanAttributes.LLM_USAGE_TOTAL_TOKENS, total)


def _choice_field(choice, field, default=None):
    if isinstance(choice, dict):
        return choice.get(field, default)
    return getattr(choice, field, default)


def _delta_field(choice, field, default=None):
    delta = _choice_field(choice, "delta")
    if delta is None:
        return default
    if isinstance(delta, dict):
        return delta.get(field, default)
    return getattr(delta, field, default)


def _build_from_streaming_response(span, response_dict):
    """Accumulate per-choice content from collected chunks.

    Returns the aggregated response dictionary. Content is only captured when
    prompt/content tracing is enabled.
    """
    trace_content = should_send_prompts()
    completions = {}
    response_id = None
    response_model = None

    for chunk in response_dict.get("chunks", []):
        if response_id is None:
            response_id = getattr(chunk, "id", None)
        if response_model is None:
            response_model = getattr(chunk, "model", None)

        for choice in getattr(chunk, "choices", []) or []:
            index = _choice_field(choice, "index", 0)
            entry = completions.setdefault(index, {"content": "", "role": None})
            if trace_content:
                content = _delta_field(choice, "content")
                if content:
                    entry["content"] += content
                role = _delta_field(choice, "role")
                if role:
                    entry["role"] = role

    if trace_content:
        for index, entry in completions.items():
            _set_span_attribute(
                span, f"{GenAIAttributes.GEN_AI_COMPLETION}.{index}.content", entry["content"]
            )
            _set_span_attribute(
                span, f"{GenAIAttributes.GEN_AI_COMPLETION}.{index}.role", entry["role"] or "assistant"
            )

    if response_id is not None:
        _set_span_attribute(span, GenAIAttributes.GEN_AI_RESPONSE_ID, response_id)
    if response_model is not None:
        _set_span_attribute(span, GenAIAttributes.GEN_AI_RESPONSE_MODEL, response_model)

    return response_dict


class _StreamWrapper(ObjectProxy):
    """Wraps a sync or async Together stream and finalizes the span once."""

    def __init__(self, span, stream, on_complete):
        super().__init__(stream)
        self._span = span
        self._self_on_complete = on_complete
        self._self_chunks = []
        self._self_finished = False
        self._self_last_usage = None

    # -- shared finalize logic -------------------------------------------------
    def _finalize(self, error=None):
        if self._self_finished:
            return
        self._self_finished = True

        span = self._span
        if error is not None:
            span.set_attribute(ERROR_TYPE, error.__class__.__name__)
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
        else:
            _set_span_stream_usage(span, self._self_last_usage)
            if span.is_recording():
                span.set_status(Status(StatusCode.OK))

        # Build aggregated attributes via the caller-supplied hook.
        try:
            self._self_on_complete({"chunks": self._self_chunks})
        except Exception:  # pragma: no cover - defensive
            logger.debug("Failed to build streaming response attributes", exc_info=True)

        span.end()
        # Detach context token if present.
        token = getattr(self, "_self_token", None)
        if token is not None:
            try:
                context_api.detach(token)
            except Exception:  # pragma: no cover
                pass

    def _record_chunk(self, chunk):
        self._self_chunks.append(chunk)
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            self._self_last_usage = usage

    # -- sync iterator protocol -----------------------------------------------
    def __iter__(self):
        return self

    def __next__(self):
        try:
            chunk = self.__wrapped__.__next__()
        except StopIteration:
            self._finalize()
            raise
        except Exception as e:
            self._finalize(error=e)
            raise
        self._record_chunk(chunk)
        return chunk

    # -- async iterator protocol ----------------------------------------------
    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            chunk = await self.__wrapped__.__anext__()
        except StopAsyncIteration:
            self._finalize()
            raise
        except Exception as e:
            self._finalize(error=e)
            raise
        self._record_chunk(chunk)
        return chunk

    # -- explicit close (early termination) -----------------------------------
    def close(self):
        try:
            self._finalize()
        finally:
            close = getattr(self.__wrapped__, "close", None)
            if close is not None:
                close()

    async def aclose(self):
        try:
            self._finalize()
        finally:
            aclose = getattr(self.__wrapped__, "aclose", None)
            if aclose is not None:
                await aclose()
            else:
                close = getattr(self.__wrapped__, "close", None)
                if close is not None:
                    close()


def build_stream_wrapper(span, stream, llm_request_type, on_complete):
    """Return a wrapped stream that finalizes ``span`` exactly once.

    ``on_complete`` is invoked with ``{"chunks": [...]}`` so the caller can
    build aggregated completion attributes from the collected chunks.
    """
    return _StreamWrapper(span, stream, on_complete)
