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
