"""Unit test for the async OpenAI chat stream wrapper's span lifecycle.

The wrapper must end its span even when the wrapped stream fails; a fake async
generator is the faithful boundary, with no provider request or cassette.
"""

from unittest.mock import Mock

import pytest
from openai.types.chat import ChatCompletionChunk
from openai.types.completion import Completion
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode
from opentelemetry.instrumentation.openai.shared.chat_wrappers import (
    _abuild_from_streaming_response,
    _build_from_streaming_response as _build_chat_stream,
)
from opentelemetry.instrumentation.openai.shared.completion_wrappers import (
    _abuild_from_streaming_response as _abuild_completions_stream,
    _build_from_streaming_response as _build_completions_stream,
)


async def _failing_stream():
    yield ChatCompletionChunk(id="", choices=[], created=0, model="", object="chat.completion.chunk")
    raise RuntimeError("boom")


def _failing_sync_stream():
    yield ChatCompletionChunk(id="", choices=[], created=0, model="", object="chat.completion.chunk")
    raise RuntimeError("boom")


def _completion_chunk():
    return Completion(id="", choices=[], created=0, model="", object="text_completion")


def _failing_completions_sync():
    yield _completion_chunk()
    raise RuntimeError("boom")


async def _failing_completions_async():
    yield _completion_chunk()
    raise RuntimeError("boom")


@pytest.mark.asyncio
async def test_async_stream_ends_span_when_iteration_fails():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        async for _ in _abuild_from_streaming_response(span, _failing_stream()):
            pass

    span.end.assert_called_once()
    _assert_error_telemetry(span)


def _assert_error_telemetry(span):
    span.set_attribute.assert_called_once_with(ERROR_TYPE, "RuntimeError")
    span.record_exception.assert_called_once()
    assert span.set_status.call_args.args[0].status_code == StatusCode.ERROR


def test_sync_chat_stream_ends_span_when_iteration_fails():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        for _ in _build_chat_stream(span, _failing_sync_stream()):
            pass

    span.end.assert_called_once()
    _assert_error_telemetry(span)


def test_sync_completions_stream_ends_span_when_iteration_fails():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        for _ in _build_completions_stream(span, {}, _failing_completions_sync()):
            pass

    span.end.assert_called_once()
    _assert_error_telemetry(span)


@pytest.mark.asyncio
async def test_async_completions_stream_ends_span_when_iteration_fails():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        async for _ in _abuild_completions_stream(span, {}, _failing_completions_async()):
            pass

    span.end.assert_called_once()
    _assert_error_telemetry(span)
