"""
Unit tests for output messages and finish reasons on Responses API spans.

Tests _extract_response_attributes directly with mock response objects
to verify that each response becomes one assistant output message whose
parts keep output order, with a single finish reason derived from the
response status and whether the turn called tools.
"""

import json
import pytest
from datetime import datetime
from types import SimpleNamespace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


@pytest.fixture
def span():
    provider = TracerProvider()
    tracer = provider.get_tracer("test")
    otel_span = tracer.start_span("test-span")
    yield otel_span
    otel_span.end()


def _make_response(output, finish_reason="stop", status=None, model="gpt-4o"):
    kwargs = dict(
        output=output,
        model=model,
        id="resp-test",
        temperature=None,
        max_output_tokens=None,
        top_p=None,
        frequency_penalty=None,
        usage=None,
    )
    if status is not None:
        kwargs["status"] = status
    else:
        kwargs["finish_reason"] = finish_reason
    return SimpleNamespace(**kwargs)


def _text_message(*texts, role="assistant"):
    content = [
        SimpleNamespace(type="output_text", text=t) for t in texts
    ]
    return SimpleNamespace(type="message", content=content, role=role)


def _reasoning_and_text_message(reasoning_summary, text, role="assistant"):
    content = [
        SimpleNamespace(type="reasoning", summary=[SimpleNamespace(text=reasoning_summary)]),
        SimpleNamespace(type="output_text", text=text),
    ]
    return SimpleNamespace(type="message", content=content, role=role)


def _tool_call(name, arguments="{}", call_id="call_0"):
    return SimpleNamespace(
        type="function_call", name=name, arguments=arguments, call_id=call_id,
    )


def _extract(span, response, trace_content=True):
    from opentelemetry.instrumentation.openai_agents._hooks import (
        _extract_response_attributes,
    )
    return _extract_response_attributes(span, response, trace_content)


def _get_output_messages(span):
    raw = span.attributes.get(GenAIAttributes.GEN_AI_OUTPUT_MESSAGES)
    return json.loads(raw) if raw else []


def _get_finish_reasons(span):
    return span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_FINISH_REASONS)


class TestMultiOutputFinishReasons:
    """Verify per-message and top-level finish_reasons when a Responses-API
    reply contains reasoning + text + tool_call outputs."""

    def test_reasoning_text_and_tool_call(self, span):
        response = _make_response(
            output=[
                _reasoning_and_text_message("let me think", "Here's what I found"),
                _tool_call("get_weather", '{"city": "NYC"}', "call_abc"),
            ],
            finish_reason="stop",
        )

        _extract(span, response)

        # One response is one assistant turn: reasoning, text and the tool
        # call are parts of a single message, in output order.
        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        assert msgs[0]["role"] == "assistant"
        part_types = [p["type"] for p in msgs[0]["parts"]]
        assert part_types == ["reasoning", "text", "tool_call"]
        assert msgs[0]["parts"][2]["name"] == "get_weather"

        # The turn ended to call a tool → "tool_call" (singular, per OTel spec)
        assert msgs[0]["finish_reason"] == "tool_call"
        assert _get_finish_reasons(span) == ("tool_call",)

    def test_tool_calls_mapped_to_singular(self, span):
        """'tool_calls' (OpenAI) must map to 'tool_call' (OTel singular)."""
        response = _make_response(
            output=[_tool_call("search", '{"q": "test"}', "call_1")],
            finish_reason="stop",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs[0]["finish_reason"] == "tool_call"
        assert _get_finish_reasons(span) == ("tool_call",)

    def test_status_completed_mapped_to_stop(self, span):
        """Responses API status='completed' must map to 'stop'."""
        response = _make_response(
            output=[_text_message("Done")],
            status="completed",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs[0]["finish_reason"] == "stop"
        assert _get_finish_reasons(span) == ("stop",)

    def test_multiple_text_messages_merged_into_one(self, span):
        """Two text outputs of one response are two parts of one message."""
        response = _make_response(
            output=[
                _text_message("Part 1"),
                _text_message("Part 2"),
            ],
            finish_reason="stop",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        assert msgs[0]["parts"] == [
            {"type": "text", "content": "Part 1"},
            {"type": "text", "content": "Part 2"},
        ]
        assert msgs[0]["finish_reason"] == "stop"
        assert _get_finish_reasons(span) == ("stop",)

    def test_text_and_tool_call_finish_with_tool_call(self, span):
        """Text + tool call is one turn that stopped to call a tool, so the
        response-level 'stop' must not be reported."""
        response = _make_response(
            output=[
                _text_message("Here you go"),
                _tool_call("lookup", '{"id": 1}', "call_2"),
            ],
            finish_reason="stop",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        assert msgs[0]["finish_reason"] == "tool_call"
        assert _get_finish_reasons(span) == ("tool_call",)

    def test_trace_content_false_still_sets_finish_reasons(self, span):
        """When trace_content=False, output messages are omitted but top-level
        finish_reasons must still reflect all output item types, including tool calls."""
        response = _make_response(
            output=[
                _text_message("secret"),
                _tool_call("get_weather", '{"city": "NYC"}', "call_abc"),
            ],
            finish_reason="stop",
        )

        _extract(span, response, trace_content=False)

        # No output messages (content suppressed)
        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
        # finish_reasons must still reflect the tool call
        assert _get_finish_reasons(span) == ("tool_call",)

    def test_incomplete_response_preserves_incomplete_finish_reason(self, span):
        """Responses API status='incomplete' must preserve 'incomplete', not remap to 'length'.

        'incomplete' can be caused by a content filter, not just token limits — mapping
        to 'length' would misrepresent the reason and lose information.
        """
        response = _make_response(
            output=[_text_message("Partial...")],
            status="incomplete",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs[0]["finish_reason"] == "incomplete"
        assert _get_finish_reasons(span) == ("incomplete",)

    def test_cancelled_response_preserves_cancelled_finish_reason(self, span):
        """Responses API status='cancelled' must preserve 'cancelled', not remap to 'error'.

        Cancellation is a distinct lifecycle event from an error; conflating the two
        prevents consumers from distinguishing user-initiated cancels from failures.
        """
        response = _make_response(
            output=[_text_message("Partial")],
            status="cancelled",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs[0]["finish_reason"] == "cancelled"
        assert _get_finish_reasons(span) == ("cancelled",)

    def test_failed_status_mapped_to_error(self, span):
        """Responses API status='failed' must map to 'error'."""
        response = _make_response(
            output=[_text_message("Oops")],
            status="failed",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs[0]["finish_reason"] == "error"
        assert _get_finish_reasons(span) == ("error",)


class TestParallelToolCallsGrouped:
    """Parallel tool calls from one response belong to one assistant message
    with one tool_call part each, not one output message (choice) per call."""

    def test_multiple_tool_calls_grouped_into_single_message(self, span):
        response = _make_response(
            output=[
                _tool_call("get_weather", '{"city": "NYC"}', "call_1"),
                _tool_call("get_weather", '{"city": "Paris"}', "call_2"),
                _tool_call("get_time", '{"tz": "UTC"}', "call_3"),
            ],
            status="completed",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        assert msgs[0]["role"] == "assistant"
        assert msgs[0]["finish_reason"] == "tool_call"
        assert msgs[0]["parts"] == [
            {"type": "tool_call", "name": "get_weather", "id": "call_1", "arguments": {"city": "NYC"}},
            {"type": "tool_call", "name": "get_weather", "id": "call_2", "arguments": {"city": "Paris"}},
            {"type": "tool_call", "name": "get_time", "id": "call_3", "arguments": {"tz": "UTC"}},
        ]
        assert _get_finish_reasons(span) == ("tool_call",)

    def test_text_then_multiple_tool_calls(self, span):
        """Text followed by parallel tool calls is one message, like the openai
        Responses instrumentation, not a text message plus a tool-call message."""
        response = _make_response(
            output=[
                _text_message("Let me check both cities"),
                _tool_call("get_weather", '{"city": "NYC"}', "call_1"),
                _tool_call("get_weather", '{"city": "Paris"}', "call_2"),
            ],
            status="completed",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        assert msgs[0]["finish_reason"] == "tool_call"
        assert msgs[0]["parts"] == [
            {"type": "text", "content": "Let me check both cities"},
            {"type": "tool_call", "name": "get_weather", "id": "call_1", "arguments": {"city": "NYC"}},
            {"type": "tool_call", "name": "get_weather", "id": "call_2", "arguments": {"city": "Paris"}},
        ]
        assert _get_finish_reasons(span) == ("tool_call",)

    @pytest.mark.parametrize(
        "between",
        [
            _text_message("checking"),
            SimpleNamespace(text="checking"),
        ],
        ids=["message-item", "direct-text-item"],
    )
    def test_text_between_tool_calls_keeps_output_order(self, span, between):
        """Text between two tool calls must not split or reorder the turn."""
        response = _make_response(
            output=[
                _tool_call("get_weather", '{"city": "NYC"}', "call_1"),
                between,
                _tool_call("get_weather", '{"city": "Paris"}', "call_2"),
            ],
            status="completed",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        assert [(p["type"], p.get("id")) for p in msgs[0]["parts"]] == [
            ("tool_call", "call_1"),
            ("text", None),
            ("tool_call", "call_2"),
        ]
        assert msgs[0]["finish_reason"] == "tool_call"

    @pytest.mark.parametrize(
        "reasoning, expected_reasoning",
        [
            (
                SimpleNamespace(
                    type="reasoning",
                    summary=[],
                    content=[SimpleNamespace(type="reasoning_text", text="hmm")],
                ),
                ["hmm"],
            ),
            (
                SimpleNamespace(
                    type="reasoning",
                    summary=[SimpleNamespace(type="summary_text", text="thinking")],
                    content=None,
                ),
                ["thinking"],
            ),
            (SimpleNamespace(type="reasoning", summary=[], content=None), []),
        ],
        ids=["with-content", "summary-only", "empty"],
    )
    def test_reasoning_item_between_tool_calls_does_not_split(
        self, span, reasoning, expected_reasoning
    ):
        """A reasoning item between parallel calls becomes a reasoning part of
        the same message (or nothing, if it carries no text)."""
        response = _make_response(
            output=[
                _tool_call("get_weather", '{"city": "NYC"}', "call_1"),
                reasoning,
                _tool_call("get_weather", '{"city": "Paris"}', "call_2"),
            ],
            status="completed",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        tool_ids = [p["id"] for p in msgs[0]["parts"] if p["type"] == "tool_call"]
        assert tool_ids == ["call_1", "call_2"]
        reasoning_parts = [p["content"] for p in msgs[0]["parts"] if p["type"] == "reasoning"]
        assert reasoning_parts == expected_reasoning
        assert all(p["type"] in ("tool_call", "reasoning") for p in msgs[0]["parts"])
        assert msgs[0]["finish_reason"] == "tool_call"
        assert _get_finish_reasons(span) == ("tool_call",)

    @pytest.mark.parametrize("trace_content", [True, False])
    def test_summary_only_reasoning_with_text_finishes_with_stop(self, span, trace_content):
        """A top-level reasoning item is not a tool call and keeps its summary text."""
        response = _make_response(
            output=[
                SimpleNamespace(
                    type="reasoning",
                    summary=[SimpleNamespace(type="summary_text", text="thinking")],
                    content=None,
                ),
                _text_message("Done"),
            ],
            status="completed",
        )

        _extract(span, response, trace_content=trace_content)

        assert _get_finish_reasons(span) == ("stop",)
        if trace_content:
            msgs = _get_output_messages(span)
            assert msgs == [{
                "role": "assistant",
                "parts": [
                    {"type": "reasoning", "content": "thinking"},
                    {"type": "text", "content": "Done"},
                ],
                "finish_reason": "stop",
            }]

    def test_tool_call_with_empty_status_finishes_with_tool_call(self, span):
        """An empty status says nothing, so it must not hide the tool call."""
        response = _make_response(
            output=[_tool_call("get_weather", '{"city": "NYC"}', "call_1")],
            status="",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs[0]["finish_reason"] == "tool_call"
        assert _get_finish_reasons(span) == ("tool_call",)

    @pytest.mark.parametrize("status", ["in_progress", "queued"])
    def test_tool_call_with_unfinished_status_keeps_status(self, span, status):
        """A turn that has not finished must not be reported as one that
        finished to call a tool, and must match the no-tool-call case."""
        response = _make_response(
            output=[_tool_call("get_weather", '{"city": "NYC"}', "call_1")],
            status=status,
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs[0]["finish_reason"] == status
        assert _get_finish_reasons(span) == (status,)

    def test_tool_call_with_unmapped_truncation_reason_keeps_it(self, span):
        """A provider truncation reason outside the map (e.g. 'max_tokens')
        is not a normal finish, so it is not turned into "tool_call"."""
        response = _make_response(
            output=[_tool_call("get_weather", '{"city": "NYC"}', "call_1")],
            finish_reason="max_tokens",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs[0]["finish_reason"] == "max_tokens"
        assert _get_finish_reasons(span) == ("max_tokens",)

    @pytest.mark.parametrize(
        "status, expected",
        [("incomplete", "incomplete"), ("failed", "error"), ("cancelled", "cancelled")],
    )
    def test_abnormal_status_with_tool_calls_keeps_status_reason(self, span, status, expected):
        """A turn that did not complete keeps its status reason even if it
        produced tool calls."""
        response = _make_response(
            output=[
                _text_message("Let me check"),
                _tool_call("get_weather", '{"city": "NYC"}', "call_1"),
            ],
            status=status,
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        assert msgs[0]["finish_reason"] == expected
        assert _get_finish_reasons(span) == (expected,)


class TestFinishReasonsWithoutContent:
    """The response finish reason must be the same when trace_content=False.

    gen_ai.response.finish_reasons is Recommended metadata, not opt-in content.
    The code must still look at output items to find tool calls when message
    content is suppressed.
    """

    def test_tool_call_only_output_with_responses_api_completed_status(self, span):
        """Responses API status='completed' maps to 'stop' at the response level.
        But when the output contains only a function_call item, the top-level
        finish_reasons must show 'tool_call', not the response-level 'stop'."""
        response = _make_response(
            output=[_tool_call("get_weather", '{"city": "NYC"}', "call_abc")],
            status="completed",
        )

        _extract(span, response, trace_content=False)

        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
        assert _get_finish_reasons(span) == ("tool_call",)

    def test_tool_call_only_without_content_trace_enabled(self, span):
        """Same response with trace_content=True must also yield only 'tool_call'."""
        response = _make_response(
            output=[_tool_call("search", '{"q": "test"}', "call_1")],
            status="completed",
        )

        _extract(span, response, trace_content=True)

        msgs = _get_output_messages(span)
        assert msgs[0]["finish_reason"] == "tool_call"
        assert _get_finish_reasons(span) == ("tool_call",)

    def test_no_output_falls_back_to_response_level_finish_reason(self, span):
        """When the response has no output items, fall back to the response-level reason."""
        response = _make_response(output=[], finish_reason="stop")

        _extract(span, response, trace_content=False)

        assert _get_finish_reasons(span) == ("stop",)


class TestToolCallPartOptionalFields:
    """P2: Optional fields on tool_call parts must be omitted (not set to '' or null)
    when not present in the source data.

    OTel ToolCallRequestPart schema: id is optional (default null), arguments is optional.
    Emitting empty-string id or null arguments causes consumer correlation failures.
    """

    def test_function_call_no_call_id_omits_id_from_part(self, span):
        """Responses API function_call with no call_id must omit 'id' from the part."""
        output = SimpleNamespace(type="function_call", name="search", arguments='{"q": "test"}')
        # No call_id attribute — getattr fallback was "", which is wrong
        response = _make_response(output=[output], finish_reason="stop")

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        part = msgs[0]["parts"][0]
        assert part["type"] == "tool_call"
        assert "id" not in part or part["id"], (
            f"id must be absent or non-empty when call_id not provided, got: {part}"
        )

    def test_function_call_none_arguments_omits_arguments_key(self, span):
        """Responses API function_call with no arguments must omit 'arguments' from the part."""
        output = SimpleNamespace(type="function_call", name="noop", call_id="c1")
        # No arguments attribute
        response = _make_response(output=[output], finish_reason="stop")

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        part = msgs[0]["parts"][0]
        assert part["type"] == "tool_call"
        assert "arguments" not in part, (
            f"arguments must be omitted when None, got: {part}"
        )

    def test_function_call_with_call_id_and_arguments_still_included(self, span):
        """Sanity: when call_id and arguments are present, both must be emitted."""
        output = SimpleNamespace(
            type="function_call", name="get_weather",
            call_id="call_99", arguments='{"city": "NYC"}',
        )
        response = _make_response(output=[output], finish_reason="stop")

        _extract(span, response)

        msgs = _get_output_messages(span)
        part = msgs[0]["parts"][0]
        assert part.get("id") == "call_99"
        assert isinstance(part.get("arguments"), dict)
        assert part["arguments"]["city"] == "NYC"


class TestContentItemTypeClassification:
    """Content items inside output.content must be dispatched by their 'type' field first.

    The hasattr(.text) fallback must NOT shadow typed items like 'reasoning' or 'refusal'
    that happen to also carry a .text attribute.
    """

    def test_reasoning_item_with_text_attribute_not_misclassified_as_text(self, span):
        """A content item with type='reasoning' that also has a .text attribute
        must produce a 'reasoning' part, not a 'text' part."""
        from types import SimpleNamespace

        reasoning_item = SimpleNamespace(
            type="reasoning",
            text="This shadows the type if hasattr fires first",
            summary=[SimpleNamespace(text="actual chain-of-thought")],
        )
        output = SimpleNamespace(type="message", content=[reasoning_item], role="assistant")
        response = _make_response(output=[output], finish_reason="stop")

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        part = msgs[0]["parts"][0]
        assert part["type"] == "reasoning", (
            f"type='reasoning' item with .text was misclassified as '{part['type']}'"
        )

    def test_refusal_item_with_text_attribute_not_misclassified_as_text(self, span):
        """A content item with type='refusal' that also has a .text attribute
        must produce a 'refusal' part, not a 'text' part."""
        from types import SimpleNamespace

        refusal_item = SimpleNamespace(
            type="refusal",
            text="I cannot do that",
            refusal="I cannot do that",
        )
        output = SimpleNamespace(type="message", content=[refusal_item], role="assistant")
        response = _make_response(output=[output], finish_reason="stop")

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        part = msgs[0]["parts"][0]
        assert part["type"] == "refusal", (
            f"type='refusal' item with .text was misclassified as '{part['type']}'"
        )

    def test_output_text_item_still_produces_text_part(self, span):
        """Sanity check: type='output_text' must still produce a 'text' part."""
        from types import SimpleNamespace

        text_item = SimpleNamespace(type="output_text", text="Hello!")
        output = SimpleNamespace(type="message", content=[text_item], role="assistant")
        response = _make_response(output=[output], finish_reason="stop")

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs[0]["parts"][0]["type"] == "text"
        assert msgs[0]["parts"][0]["content"] == "Hello!"

    def test_unknown_typed_item_without_text_still_handled(self, span):
        """An item with an unknown type and no .text must fall through to the generic handler."""
        from types import SimpleNamespace

        unknown_item = SimpleNamespace(type="image_file", file_id="file_abc")
        output = SimpleNamespace(type="message", content=[unknown_item], role="assistant")
        response = _make_response(output=[output], finish_reason="stop")

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert len(msgs) == 1
        assert msgs[0]["parts"][0]["type"] == "image_file"


class TestNonFunctionToolCalls:
    """Every Responses API tool-call output item becomes a part, not just
    function_call.  Calls the client must run become tool_call parts and end
    the turn with "tool_call"; calls OpenAI runs itself (web/file search, code
    interpreter, MCP, image generation, tool search) become server_tool_call
    parts and do not."""

    @pytest.mark.parametrize(
        "item, expected_part",
        [
            (
                SimpleNamespace(
                    type="computer_call", id="cu_1", call_id="call_c",
                    action=SimpleNamespace(type="click", x=1, y=2),
                ),
                {"type": "tool_call", "name": "computer", "id": "call_c",
                 "arguments": {"type": "click", "x": 1, "y": 2}},
            ),
            (
                SimpleNamespace(
                    type="custom_tool_call", id="ct_1", call_id="call_ct",
                    name="grammar_tool", input="raw text",
                ),
                {"type": "tool_call", "name": "grammar_tool", "id": "call_ct",
                 "arguments": {"_raw": "raw text"}},
            ),
            (
                SimpleNamespace(
                    type="custom_tool_call", id="ct_2", call_id="call_ct_json",
                    name="grammar_tool", input='{"looks": "like json"}',
                ),
                {"type": "tool_call", "name": "grammar_tool", "id": "call_ct_json",
                 "arguments": {"_raw": '{"looks": "like json"}'}},
            ),
            (
                SimpleNamespace(
                    type="local_shell_call", id="ls_1", call_id="call_ls",
                    action=SimpleNamespace(type="exec", command=["ls"]),
                ),
                {"type": "tool_call", "name": "local_shell", "id": "call_ls",
                 "arguments": {"type": "exec", "command": ["ls"]}},
            ),
            (
                SimpleNamespace(
                    type="shell_call", id="sh_1", call_id="call_sh",
                    action=SimpleNamespace(commands=["pwd"]),
                ),
                {"type": "tool_call", "name": "shell", "id": "call_sh",
                 "arguments": {"commands": ["pwd"]}},
            ),
            (
                SimpleNamespace(
                    type="shell_call", id="sh_2", call_id="call_sh_local",
                    action=SimpleNamespace(commands=["pwd"]),
                    environment=SimpleNamespace(type="local"),
                ),
                {"type": "tool_call", "name": "shell", "id": "call_sh_local",
                 "arguments": {"commands": ["pwd"]}},
            ),
            (
                SimpleNamespace(
                    type="apply_patch_call", id="ap_1", call_id="call_ap",
                    operation=SimpleNamespace(
                        type="update_file", path="a.py", diff="@@ -1 +1 @@",
                    ),
                ),
                {"type": "tool_call", "name": "apply_patch", "id": "call_ap",
                 "arguments": {"type": "update_file", "path": "a.py",
                               "diff": "@@ -1 +1 @@"}},
            ),
            (
                SimpleNamespace(
                    type="mcp_approval_request", id="mcpr_1", name="delete_file",
                    arguments='{"path": "a.txt"}', server_label="srv",
                ),
                {"type": "tool_call", "name": "delete_file", "id": "mcpr_1",
                 "arguments": {"path": "a.txt"}},
            ),
            (
                SimpleNamespace(
                    type="tool_search_call", id="ts_c", call_id="call_ts",
                    execution="client", arguments={"query": "weather"},
                ),
                {"type": "tool_call", "name": "tool_search", "id": "call_ts",
                 "arguments": {"query": "weather"}},
            ),
        ],
        ids=[
            "computer_call", "custom_tool_call", "custom_tool_call_json_input",
            "local_shell_call", "shell_call", "shell_call_local_environment",
            "apply_patch_call", "mcp_approval_request", "tool_search_call_client",
        ],
    )
    def test_client_tool_call_item_becomes_tool_call_part(self, span, item, expected_part):
        response = _make_response(
            output=[_text_message("Working on it"), item],
            status="completed",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs == [{
            "role": "assistant",
            "parts": [{"type": "text", "content": "Working on it"}, expected_part],
            "finish_reason": "tool_call",
        }]
        assert _get_finish_reasons(span) == ("tool_call",)

    @pytest.mark.parametrize(
        "item, expected_part",
        [
            (
                SimpleNamespace(
                    type="web_search_call", id="ws_1",
                    action={"type": "search", "query": "weather"},
                ),
                {"type": "server_tool_call", "name": "web_search", "id": "ws_1",
                 "server_tool_call": {
                     "type": "_OTHER", "type_original": "web_search_call",
                     "action": {"type": "search", "query": "weather"},
                 }},
            ),
            (
                SimpleNamespace(type="file_search_call", id="fs_1", queries=["q"]),
                {"type": "server_tool_call", "name": "file_search", "id": "fs_1",
                 "server_tool_call": {
                     "type": "_OTHER", "type_original": "file_search_call",
                     "queries": ["q"],
                 }},
            ),
            (
                SimpleNamespace(
                    type="code_interpreter_call", id="ci_1", code="1+1",
                    container_id="cntr_1",
                ),
                {"type": "server_tool_call", "name": "code_interpreter", "id": "ci_1",
                 "server_tool_call": {
                     "type": "_OTHER", "type_original": "code_interpreter_call",
                     "code": "1+1",
                 }},
            ),
            (
                SimpleNamespace(
                    type="mcp_call", id="mcp_1", name="lookup",
                    arguments='{"k": "v"}', server_label="srv",
                ),
                {"type": "server_tool_call", "name": "lookup", "id": "mcp_1",
                 "server_tool_call": {
                     "type": "_OTHER", "type_original": "mcp_call",
                     "arguments": {"k": "v"}, "server_label": "srv",
                 }},
            ),
            (
                SimpleNamespace(type="image_generation_call", id="ig_1", result="aW1n"),
                {"type": "server_tool_call", "name": "image_generation", "id": "ig_1",
                 "server_tool_call": {
                     "type": "_OTHER", "type_original": "image_generation_call",
                 }},
            ),
            (
                SimpleNamespace(
                    type="tool_search_call", id="ts_1", execution="server",
                    arguments={"query": "weather"},
                ),
                {"type": "server_tool_call", "name": "tool_search", "id": "ts_1",
                 "server_tool_call": {
                     "type": "_OTHER", "type_original": "tool_search_call",
                     "arguments": {"query": "weather"},
                 }},
            ),
            (
                SimpleNamespace(
                    type="shell_call", id="sh_1", call_id="call_sh",
                    action=SimpleNamespace(commands=["pwd"]),
                    environment=SimpleNamespace(
                        type="container_reference", container_id="cntr_1",
                    ),
                ),
                {"type": "server_tool_call", "name": "shell", "id": "call_sh",
                 "server_tool_call": {
                     "type": "_OTHER", "type_original": "shell_call",
                     "action": {"commands": ["pwd"]},
                 }},
            ),
        ],
        ids=[
            "web_search_call", "file_search_call", "code_interpreter_call",
            "mcp_call", "image_generation_call", "tool_search_call",
            "shell_call_hosted_container",
        ],
    )
    def test_server_tool_call_item_is_part_but_turn_finishes_with_stop(
        self, span, item, expected_part
    ):
        """OpenAI ran the tool and the model answered in the same response, so
        nothing is left for the client to run: the turn finished with "stop"."""
        response = _make_response(
            output=[item, _text_message("It is 20C in Paris")],
            status="completed",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs == [{
            "role": "assistant",
            "parts": [expected_part, {"type": "text", "content": "It is 20C in Paris"}],
            "finish_reason": "stop",
        }]
        assert _get_finish_reasons(span) == ("stop",)

    def test_server_tool_call_without_content_finishes_with_stop(self, span):
        response = _make_response(
            output=[
                SimpleNamespace(type="web_search_call", id="ws_1"),
                _text_message("It is 20C in Paris"),
            ],
            status="completed",
        )

        _extract(span, response, trace_content=False)

        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
        assert _get_finish_reasons(span) == ("stop",)

    def test_server_tool_call_alone_is_still_an_output_message(self, span):
        response = _make_response(
            output=[SimpleNamespace(type="web_search_call", id="ws_1")],
            status="completed",
        )

        _extract(span, response)

        assert _get_output_messages(span) == [{
            "role": "assistant",
            "parts": [{
                "type": "server_tool_call", "name": "web_search", "id": "ws_1",
                "server_tool_call": {"type": "_OTHER", "type_original": "web_search_call"},
            }],
            "finish_reason": "stop",
        }]
        assert _get_finish_reasons(span) == ("stop",)

    def test_server_and_client_tool_calls_finish_with_tool_call(self, span):
        """A function call still needs the client to run it, even when OpenAI
        also ran a hosted tool in the same response."""
        response = _make_response(
            output=[
                SimpleNamespace(type="web_search_call", id="ws_1"),
                SimpleNamespace(
                    type="function_call", id="fc_1", call_id="call_1",
                    name="get_weather", arguments='{"city": "Paris"}',
                ),
            ],
            status="completed",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs[0]["finish_reason"] == "tool_call"
        assert [(p["type"], p["name"]) for p in msgs[0]["parts"]] == [
            ("server_tool_call", "web_search"), ("tool_call", "get_weather"),
        ]
        assert _get_finish_reasons(span) == ("tool_call",)

    def test_computer_call_without_content_still_finishes_with_tool_call(self, span):
        response = _make_response(
            output=[
                _text_message("Clicking"),
                SimpleNamespace(
                    type="computer_call", id="cu_1", call_id="call_c",
                    action=SimpleNamespace(type="click", x=1, y=2),
                ),
            ],
            status="completed",
        )

        _extract(span, response, trace_content=False)

        assert GenAIAttributes.GEN_AI_OUTPUT_MESSAGES not in span.attributes
        assert _get_finish_reasons(span) == ("tool_call",)

    def test_tool_call_output_item_is_not_a_tool_call(self, span):
        """*_call_output items are results, not calls the model made."""
        response = _make_response(
            output=[
                SimpleNamespace(type="computer_call_output", id="o_1", call_id="call_c"),
                _text_message("Done"),
            ],
            status="completed",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs[0]["finish_reason"] == "stop"
        assert _get_finish_reasons(span) == ("stop",)


class TestToolCallArgumentsAreJsonSafe:
    """Tool-call arguments built from SDK objects must serialise, or the span
    loses its output messages and finish reason."""

    def test_dict_action_with_non_json_values(self, span):
        when = datetime(2026, 1, 2, 3, 4, 5)
        response = _make_response(
            output=[
                SimpleNamespace(
                    type="computer_call", id="cu_1", call_id="call_c",
                    action={"type": "screenshot", "at": when, "raw": b"\x00"},
                ),
            ],
            status="completed",
        )

        _extract(span, response)

        assert _get_finish_reasons(span) == ("tool_call",)
        msgs = _get_output_messages(span)
        assert msgs[0]["parts"][0]["arguments"] == {
            "type": "screenshot", "at": str(when), "raw": str(b"\x00"),
        }

    def test_pydantic_action_with_non_json_values(self, span):
        from pydantic import BaseModel

        class Action(BaseModel):
            type: str
            at: datetime
            note: str | None = None

        when = datetime(2026, 1, 2, 3, 4, 5)
        response = _make_response(
            output=[
                SimpleNamespace(
                    type="computer_call", id="cu_1", call_id="call_c",
                    action=Action(type="wait", at=when),
                ),
            ],
            status="completed",
        )

        _extract(span, response)

        assert _get_finish_reasons(span) == ("tool_call",)
        msgs = _get_output_messages(span)
        assert msgs[0]["parts"][0]["arguments"] == {"type": "wait", "at": str(when)}


class TestBatchedComputerActions:
    """computer_call items for batched computer use carry their steps in
    actions, with action unset; the steps must still be the arguments."""

    def test_actions_recorded_when_action_is_none(self, span):
        from openai.types.responses import ResponseComputerToolCall

        call = ResponseComputerToolCall.model_validate({
            "id": "cu_1",
            "call_id": "call_c",
            "type": "computer_call",
            "status": "completed",
            "pending_safety_checks": [],
            "actions": [
                {"type": "click", "button": "left", "x": 1, "y": 2},
                {"type": "type", "text": "hello"},
            ],
        })
        assert call.action is None
        response = _make_response(output=[call], status="completed")

        _extract(span, response)

        assert _get_output_messages(span) == [{
            "role": "assistant",
            "parts": [{
                "type": "tool_call", "name": "computer", "id": "call_c",
                "arguments": {"actions": [
                    {"type": "click", "button": "left", "x": 1, "y": 2},
                    {"type": "type", "text": "hello"},
                ]},
            }],
            "finish_reason": "tool_call",
        }]
        assert _get_finish_reasons(span) == ("tool_call",)

    def test_single_action_still_preferred(self, span):
        response = _make_response(
            output=[
                SimpleNamespace(
                    type="computer_call", id="cu_1", call_id="call_c",
                    action=SimpleNamespace(type="wait"), actions=None,
                ),
            ],
            status="completed",
        )

        _extract(span, response)

        assert _get_output_messages(span)[0]["parts"][0]["arguments"] == {"type": "wait"}


class TestServerToolCallWithSdkTypes:
    """Server tool calls built from real openai SDK objects serialise their
    pydantic inputs into the server_tool_call part."""

    def test_web_search_call(self, span):
        from openai.types.responses import ResponseFunctionWebSearch

        call = ResponseFunctionWebSearch.model_validate({
            "id": "ws_1",
            "type": "web_search_call",
            "status": "completed",
            "action": {"type": "search", "query": "weather in Paris"},
        })
        response = _make_response(
            output=[call, _text_message("It is 20C in Paris")], status="completed",
        )

        _extract(span, response)

        part = _get_output_messages(span)[0]["parts"][0]
        assert part["type"] == "server_tool_call"
        assert part["id"] == "ws_1"
        assert part["name"] == "web_search"
        assert part["server_tool_call"]["type"] == "_OTHER"
        assert part["server_tool_call"]["type_original"] == "web_search_call"
        assert part["server_tool_call"]["action"]["query"] == "weather in Paris"
        assert _get_finish_reasons(span) == ("stop",)


class TestShellCallWithSdkTypes:
    """A shell_call runs on the client unless its environment is a container
    OpenAI hosts, in which case OpenAI already ran it."""

    @staticmethod
    def _shell_call(environment):
        from openai.types.responses import ResponseFunctionShellToolCall

        data = {
            "id": "sh_1",
            "call_id": "call_sh",
            "type": "shell_call",
            "status": "completed",
            "action": {"commands": ["ls"]},
        }
        if environment is not None:
            data["environment"] = environment
        return ResponseFunctionShellToolCall.model_validate(data)

    def test_hosted_container_is_server_tool_call(self, span):
        call = self._shell_call({"type": "container_reference", "container_id": "cntr_1"})
        response = _make_response(
            output=[call, _text_message("done")], status="completed",
        )

        _extract(span, response)

        part = _get_output_messages(span)[0]["parts"][0]
        assert part["type"] == "server_tool_call"
        assert part["name"] == "shell"
        assert part["server_tool_call"]["type_original"] == "shell_call"
        assert part["server_tool_call"]["action"]["commands"] == ["ls"]
        assert _get_finish_reasons(span) == ("stop",)

    @pytest.mark.parametrize(
        "environment", [None, {"type": "local"}], ids=["no_environment", "local"],
    )
    def test_local_is_client_tool_call(self, span, environment):
        response = _make_response(
            output=[self._shell_call(environment)], status="completed",
        )

        _extract(span, response)

        part = _get_output_messages(span)[0]["parts"][0]
        assert part["type"] == "tool_call"
        assert part["arguments"]["commands"] == ["ls"]
        assert _get_finish_reasons(span) == ("tool_call",)

    def test_hosted_container_without_content(self, span):
        call = self._shell_call({"type": "container_reference", "container_id": "cntr_1"})
        response = _make_response(
            output=[call, _text_message("done")], status="completed",
        )

        _extract(span, response, trace_content=False)

        assert _get_finish_reasons(span) == ("stop",)


class TestMalformedOutputItemsDoNotBreakTheSpan:
    """Unexpected values in output items must not drop the output messages or
    finish reason."""

    @pytest.mark.parametrize(
        "summary",
        [
            [{"text": None}],
            [SimpleNamespace(text=None)],
            [{"text": None}, {"text": "kept"}],
        ],
        ids=["dict_none_text", "object_none_text", "mixed"],
    )
    def test_reasoning_summary_with_none_text(self, span, summary):
        response = _make_response(
            output=[
                SimpleNamespace(type="reasoning", id="rs_1", summary=summary, content=None),
                _text_message("Answer"),
            ],
            status="completed",
        )

        _extract(span, response)

        msgs = _get_output_messages(span)
        expected_reasoning = [
            p["content"] for p in msgs[0]["parts"] if p["type"] == "reasoning"
        ]
        assert expected_reasoning == (["kept"] if len(summary) == 2 else [])
        assert msgs[0]["parts"][-1] == {"type": "text", "content": "Answer"}
        assert _get_finish_reasons(span) == ("stop",)

    @pytest.mark.parametrize(
        "summary",
        [
            [{"text": None}],
            [SimpleNamespace(text=None)],
            [{"text": None}, {"text": "kept"}],
        ],
        ids=["dict_none_text", "object_none_text", "mixed"],
    )
    def test_reasoning_block_in_message_with_none_text(self, span, summary):
        message = SimpleNamespace(
            type="message",
            role="assistant",
            content=[
                SimpleNamespace(type="reasoning", summary=summary),
                SimpleNamespace(type="output_text", text="Answer"),
            ],
        )
        response = _make_response(output=[message], status="completed")

        _extract(span, response)

        msgs = _get_output_messages(span)
        assert msgs[0]["parts"] == [
            {"type": "reasoning", "content": "kept" if len(summary) == 2 else ""},
            {"type": "text", "content": "Answer"},
        ]
        assert _get_finish_reasons(span) == ("stop",)

    def test_reasoning_falls_back_to_content_when_summary_has_no_text(self, span):
        response = _make_response(
            output=[
                SimpleNamespace(
                    type="reasoning", id="rs_1", summary=[{"text": None}],
                    content=[SimpleNamespace(type="reasoning_text", text="hmm")],
                ),
            ],
            status="completed",
        )

        _extract(span, response)

        assert _get_output_messages(span)[0]["parts"] == [
            {"type": "reasoning", "content": "hmm"},
        ]

    def test_circular_tool_call_input(self, span):
        action = {"type": "click"}
        action["self"] = action
        response = _make_response(
            output=[
                SimpleNamespace(
                    type="computer_call", id="cu_1", call_id="call_c", action=action,
                ),
            ],
            status="completed",
        )

        _extract(span, response)

        part = _get_output_messages(span)[0]["parts"][0]
        assert part["arguments"] == {"_raw": str(action)}
        assert _get_finish_reasons(span) == ("tool_call",)


class TestSpanEndsWhenAttributeExtractionFails:
    """on_span_end must end the OTel span and detach its context even when
    recording its attributes raises."""

    @pytest.fixture
    def processor_and_exporter(self):
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )
        from opentelemetry.instrumentation.openai_agents._hooks import (
            OpenTelemetryTracingProcessor,
        )

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        return OpenTelemetryTracingProcessor(provider.get_tracer("test")), exporter

    def test_span_exported_and_context_detached(self, processor_and_exporter, monkeypatch):
        from opentelemetry import context
        from opentelemetry.instrumentation.openai_agents import _hooks

        processor, exporter = processor_and_exporter

        class ResponseSpanData:
            model = "gpt-4o"
            input = []
            response = _make_response(output=[_text_message("hi")], status="completed")

        class AgentsSpan:
            span_data = ResponseSpanData()
            trace_id = "t1"
            error = None

        agents_span = AgentsSpan()

        def boom(*args, **kwargs):
            raise RuntimeError("unexpected response shape")

        monkeypatch.setattr(_hooks, "_extract_response_attributes", boom)

        context_before = context.get_current()
        processor.on_span_start(agents_span)
        processor.on_span_end(agents_span)

        spans = exporter.get_finished_spans()
        assert [s.name for s in spans] == ["openai.response"]
        assert agents_span not in processor._otel_spans
        assert agents_span not in processor._span_contexts
        assert context.get_current() == context_before
