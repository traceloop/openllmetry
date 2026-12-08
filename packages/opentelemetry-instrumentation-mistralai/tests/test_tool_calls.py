from opentelemetry.instrumentation.mistralai import _parse_tool_calls


class FakeToolCall:
    def __init__(self, payload):
        self._payload = payload

    def model_dump(self, mode="json"):
        return self._payload


def test_parse_tool_calls_from_models():
    calls = [
        FakeToolCall(
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
            }
        )
    ]

    parsed = _parse_tool_calls(calls)

    assert parsed == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
        }
    ]


def test_parse_tool_calls_from_dicts_fills_defaults():
    parsed = _parse_tool_calls([{"id": "call_2", "function": {"name": "lookup"}}])

    assert parsed == [
        {"id": "call_2", "type": "function", "function": {"name": "lookup", "arguments": ""}}
    ]


def test_parse_tool_calls_empty():
    assert _parse_tool_calls(None) is None
    assert _parse_tool_calls([]) is None


class FakeDeltaFunction:
    def __init__(self, name=None, arguments=None):
        self.name = name
        self.arguments = arguments


class FakeDeltaToolCall:
    def __init__(self, index, id=None, name=None, arguments=None):
        self.index = index
        self.id = id
        self.function = FakeDeltaFunction(name, arguments)


def test_merge_streaming_tool_calls_builds_one_call_from_deltas():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(
        None,
        [FakeDeltaToolCall(0, id="call_1", name="get_weather", arguments='{"city"')],
    )
    merged = _merge_streaming_tool_calls(merged, [FakeDeltaToolCall(0, arguments=': "Paris"}')])

    assert merged == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
    ]


def test_merge_streaming_tool_calls_keeps_parallel_calls_separate():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(
        None,
        [
            FakeDeltaToolCall(0, id="call_1", name="first", arguments="{}"),
            FakeDeltaToolCall(1, id="call_2", name="second", arguments="{}"),
        ],
    )

    assert [call["id"] for call in merged] == ["call_1", "call_2"]


def test_merge_streaming_tool_calls_ignores_sdk_null_id():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(None, [FakeDeltaToolCall(0, id="call_1", name="f", arguments="{}")])
    # mistralai 1.9.x defaults an omitted id to the string "null".
    merged = _merge_streaming_tool_calls(merged, [FakeDeltaToolCall(0, id="null", arguments='{"a"')])

    assert merged[0]["id"] == "call_1"
    assert merged[0]["function"]["arguments"] == '{}' + '{"a"'


def test_merge_streaming_tool_calls_keeps_object_arguments():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(
        None, [FakeDeltaToolCall(0, id="call_1", name="f", arguments={"city": "Paris"})]
    )

    assert merged[0]["function"]["arguments"] == {"city": "Paris"}


def test_merge_streaming_tool_calls_keeps_object_against_later_fragment():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(
        None, [FakeDeltaToolCall(0, id="call_1", name="f", arguments={"city": "Paris"})]
    )
    # An object followed by a string fragment must keep the complete object,
    # not replace it with the fragment.
    merged = _merge_streaming_tool_calls(merged, [FakeDeltaToolCall(0, arguments='"}}')])

    assert merged[0]["function"]["arguments"] == {"city": "Paris"}


def test_merge_streaming_tool_calls_merges_object_deltas():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(
        None, [FakeDeltaToolCall(0, id="call_1", name="f", arguments={"city": "Paris"})]
    )
    merged = _merge_streaming_tool_calls(
        merged, [FakeDeltaToolCall(0, arguments={"unit": "celsius"})]
    )

    assert merged[0]["function"]["arguments"] == {"city": "Paris", "unit": "celsius"}


def test_parse_tool_calls_keeps_empty_object_arguments():
    parsed = _parse_tool_calls([{"id": "call_3", "function": {"name": "lookup", "arguments": {}}}])

    assert parsed[0]["function"]["arguments"] == {}


def test_merge_streaming_tool_calls_keeps_empty_object_delta():
    from opentelemetry.instrumentation.mistralai import _merge_streaming_tool_calls

    merged = _merge_streaming_tool_calls(
        None, [FakeDeltaToolCall(0, id="call_1", name="f", arguments={})]
    )

    assert merged[0]["function"]["arguments"] == {}
