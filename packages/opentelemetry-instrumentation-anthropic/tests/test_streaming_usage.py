from types import SimpleNamespace

from opentelemetry.instrumentation.anthropic.streaming import _process_response_item


def _make_message_start(
    input_tokens=25,
    output_tokens=3,
    cache_read_input_tokens=0,
    cache_creation_input_tokens=0,
):
    return SimpleNamespace(
        type="message_start",
        message=SimpleNamespace(
            id="msg_test_1",
            model="claude-3-5-sonnet-20241022",
            usage={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_input_tokens": cache_read_input_tokens,
                "cache_creation_input_tokens": cache_creation_input_tokens,
            },
        ),
    )


def _make_message_delta(usage, stop_reason="end_turn"):
    return SimpleNamespace(
        type="message_delta",
        delta=SimpleNamespace(stop_reason=stop_reason),
        usage=usage,
    )


def test_message_delta_replaces_cumulative_output_tokens():
    complete_response = {"events": [], "model": "", "usage": {}, "id": ""}

    _process_response_item(
        _make_message_start(
            input_tokens=25,
            output_tokens=3,
            cache_read_input_tokens=10,
            cache_creation_input_tokens=5,
        ),
        complete_response,
    )
    _process_response_item(_make_message_delta({"output_tokens": 171}), complete_response)

    assert complete_response["usage"]["output_tokens"] == 171
    assert complete_response["usage"]["input_tokens"] == 25
    assert complete_response["usage"]["cache_read_input_tokens"] == 10
    assert complete_response["usage"]["cache_creation_input_tokens"] == 5


def test_multiple_message_deltas_keep_latest_cumulative_output_tokens():
    complete_response = {"events": [], "model": "", "usage": {}, "id": ""}

    _process_response_item(_make_message_start(input_tokens=12, output_tokens=1), complete_response)
    _process_response_item(_make_message_delta({"output_tokens": 50}), complete_response)
    _process_response_item(_make_message_delta({"output_tokens": 171}), complete_response)

    assert complete_response["usage"]["output_tokens"] == 171
    assert complete_response["usage"]["input_tokens"] == 12


def test_message_delta_with_none_usage_preserves_existing_usage():
    complete_response = {"events": [], "model": "", "usage": {}, "id": ""}

    _process_response_item(_make_message_start(input_tokens=15, output_tokens=4), complete_response)
    _process_response_item(_make_message_delta(None), complete_response)

    assert complete_response["usage"]["output_tokens"] == 4
    assert complete_response["usage"]["input_tokens"] == 15


def test_message_delta_with_none_output_tokens_preserves_existing_value():
    complete_response = {"events": [], "model": "", "usage": {}, "id": ""}

    _process_response_item(_make_message_start(input_tokens=15, output_tokens=4), complete_response)
    _process_response_item(_make_message_delta({"output_tokens": None}), complete_response)

    assert complete_response["usage"]["output_tokens"] == 4


def test_message_delta_populates_empty_usage_dict():
    complete_response = {"events": [], "model": "", "usage": {}, "id": ""}

    _process_response_item(_make_message_delta({"input_tokens": 8, "output_tokens": 42}), complete_response)

    assert complete_response["usage"] == {"input_tokens": 8, "output_tokens": 42}
