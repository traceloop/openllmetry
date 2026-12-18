"""Unit test for the async Cohere v2 stream wrapper's span lifecycle.

The wrapper's job is to end its span even when the wrapped stream fails, so a fake
async generator is the faithful boundary; no provider request or cassette is involved.
"""

from unittest.mock import Mock

import pytest
from opentelemetry.instrumentation.cohere.streaming import aprocess_chat_v2_streaming_response
from opentelemetry.semconv_ai import LLMRequestTypeValues


async def _failing_stream():
    yield {
        "type": "message-start",
        "delta": {"message": {"content": [], "role": "assistant", "tool_calls": [], "tool_plan": ""}},
    }
    raise RuntimeError("boom")


@pytest.mark.asyncio
async def test_async_stream_ends_span_when_iteration_fails():
    span = Mock()
    event_logger = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        async for _ in aprocess_chat_v2_streaming_response(
            span, event_logger, LLMRequestTypeValues.CHAT, _failing_stream()
        ):
            pass

    span.end.assert_called_once()
