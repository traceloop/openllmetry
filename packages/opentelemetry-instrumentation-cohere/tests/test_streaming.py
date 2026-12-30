"""Unit tests for the Cohere v2 stream accumulator.

The shared default message is internal state, so a fake event sequence is the
faithful boundary here; no provider request is involved and no cassette is needed.
"""

from opentelemetry.instrumentation.cohere.streaming import (
    DEFAULT_MESSAGE,
    _accumulate_stream_item,
)


def test_default_message_content_is_not_shared_between_streams():
    """A stream without a message-start must not mutate the module-level default."""
    current_content = {"type": "text", "thinking": None, "text": "hello"}
    final_response = {"finish_reason": None, "message": {}, "usage": {}, "id": "", "error": None}

    _accumulate_stream_item({"type": "message-start", "delta": {"message": None}}, {}, {}, final_response)
    _accumulate_stream_item({"type": "content-end"}, current_content, {}, final_response)

    assert final_response["message"]["content"] == [current_content]
    assert DEFAULT_MESSAGE["content"] == []
