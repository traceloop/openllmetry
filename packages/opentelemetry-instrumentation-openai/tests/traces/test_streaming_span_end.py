"""Unit test for the async OpenAI chat stream wrapper's span lifecycle.

The wrapper must end its span even when the wrapped stream fails; a fake async
generator is the faithful boundary, with no provider request or cassette.
"""

from unittest.mock import Mock

import pytest
from openai.types.chat import ChatCompletionChunk
from opentelemetry.instrumentation.openai.shared.chat_wrappers import _abuild_from_streaming_response


async def _failing_stream():
    yield ChatCompletionChunk(id="", choices=[], created=0, model="", object="chat.completion.chunk")
    raise RuntimeError("boom")


@pytest.mark.asyncio
async def test_async_stream_ends_span_when_iteration_fails():
    span = Mock()

    with pytest.raises(RuntimeError, match="boom"):
        async for _ in _abuild_from_streaming_response(span, _failing_stream()):
            pass

    span.end.assert_called_once()
