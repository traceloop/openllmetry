import asyncio
import contextlib
import json
import threading
import time
import types
from collections.abc import AsyncIterator, Iterator

import pytest
from pydantic import BaseModel

from openai import AsyncOpenAI, AsyncStream, OpenAI, Stream
from openai.types.responses import ResponseStreamEvent
from opentelemetry import context as context_api
from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.instrumentation.openai.utils import is_reasoning_supported
from opentelemetry.instrumentation.openai.v1 import responses_wrappers
from opentelemetry.instrumentation.openai.v1.responses_wrappers import (
    async_responses_get_or_create_wrapper,
    get_tools_from_kwargs,
    responses_get_or_create_wrapper,
)
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from .utils import get_input_messages, get_output_messages


class Person(BaseModel):
    name: str
    age: int


@pytest.mark.vcr
def test_responses(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    _ = openai_client.responses.create(
        model="gpt-4.1-nano",
        input="What is the capital of France?",
    )
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "openai.response"
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == "gpt-4.1-nano"
    assert span.attributes["gen_ai.response.model"] == "gpt-4.1-nano-2025-04-14"


@pytest.mark.vcr
def test_responses_with_request_params(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """Test that request parameters like temperature, max_tokens, top_p are captured"""
    _ = openai_client.responses.create(
        model="gpt-4.1-nano",
        input="What is the capital of France?",
        temperature=0.7,
        max_output_tokens=100,
        top_p=0.9,
    )
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "openai.response"
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == "gpt-4.1-nano"

    # Check that request parameters are captured
    assert span.attributes["gen_ai.request.temperature"] == 0.7
    assert span.attributes["gen_ai.request.max_tokens"] == 100
    assert span.attributes["gen_ai.request.top_p"] == 0.9


@pytest.mark.vcr
def test_responses_with_service_tier(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    _ = openai_client.responses.create(
        model="gpt-5",
        input="Say hello",
        service_tier="priority",
    )
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "openai.response"
    assert span.attributes["openai.request.service_tier"] == "priority"
    assert span.attributes["openai.response.service_tier"] == "priority"


@pytest.mark.vcr
def test_responses_with_input_history(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    user_message = "Come up with an adjective in English. Respond with just one word."
    first_response = openai_client.responses.create(
        model="gpt-4.1-nano",
        input=user_message,
    )
    _ = openai_client.responses.create(
        model="gpt-4.1-nano",
        input=[
            {
                "role": "user",
                "content": user_message,
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": first_response.output[0].content[0].text,
                    }
                ],
            },
            {"role": "user", "content": "Can you explain why you chose that word?"},
        ],
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2
    span = spans[1]
    assert span.name == "openai.response"
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == "gpt-4.1-nano"
    assert span.attributes["gen_ai.response.model"] == "gpt-4.1-nano-2025-04-14"


@pytest.mark.vcr
def test_responses_tool_calls(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get the current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA",
                    }
                },
                "required": ["location"],
            },
        }
    ]
    openai_client.responses.create(
        model="gpt-4.1-nano",
        input=[
            {
                "type": "message",
                "role": "user",
                "content": "What's the weather in London?",
            }
        ],
        tools=tools,
        tool_choice="auto",
    )

    spans = span_exporter.get_finished_spans()

    assert len(spans) == 1
    span = spans[0]
    assert span.name == "openai.response"
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == "gpt-4.1-nano"
    assert span.attributes["gen_ai.response.model"] == "gpt-4.1-nano-2025-04-14"

    assert (
        span.attributes["gen_ai.response.id"]
        == "resp_685ff8928dc4819aac45e085ba66838101c537ddeff5c2a2"
    )

    # The tool call id is the function call's call_id, which the function_call_output
    # sent back to the model refers to, not the output item's id (fc_...).
    tool_calls = [
        part for part in get_output_messages(span)[0]["parts"] if part["type"] == "tool_call"
    ]
    assert [part["id"] for part in tool_calls] == [
        "call_tYDv1bhtioyX33juEGDY4D6H",
        "call_lC079UhGnLJngBlPQO0FS6sv",
    ]


@pytest.mark.vcr
@pytest.mark.skipif(
    not is_reasoning_supported(),
    reason="Reasoning is not supported in older OpenAI library versions",
)
def test_responses_reasoning(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    openai_client.responses.create(
        model="gpt-5-nano",
        input="Count r's in strawberry",
        reasoning={"effort": "low", "summary": None},
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1


@pytest.mark.vcr
@pytest.mark.skipif(
    not is_reasoning_supported(),
    reason="Reasoning is not supported in older OpenAI library versions",
)
def test_responses_reasoning_dict_issue(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """Test for issue #3350 - reasoning dict causing invalid type warning"""
    openai_client.responses.create(
        model="gpt-5-nano",
        input="Explain why the sky is blue",
        reasoning={"effort": "medium", "summary": "auto"},
    )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]

    # Verify the reasoning attributes are properly set without causing warnings
    # The main goal of this test is to ensure that when the API returns reasoning data
    # as a dict/list, it gets properly serialized as JSON without causing "Invalid type" warnings

    # Reasoning content is embedded in gen_ai.output.messages as a reasoning part
    output_messages = get_output_messages(span)
    assert len(output_messages) > 0, "Expected at least one output message"

    # Find any reasoning parts across all output messages
    reasoning_parts = [
        p for msg in output_messages
        for p in msg.get("parts", [])
        if p.get("type") == "reasoning"
    ]

    # If reasoning parts exist, verify their content is a properly serialized string
    for part in reasoning_parts:
        content = part.get("content")
        assert isinstance(content, str), (
            f"Reasoning content should be a string (not raw dict/list), got: {type(content)}"
        )
        # If it looks like JSON, verify it parses correctly
        if content and content.strip().startswith(("[", "{")):
            parsed = json.loads(content)
            assert isinstance(parsed, (dict, list)), (
                "Reasoning content that looks like JSON should parse to dict or list"
            )


@pytest.mark.vcr
def test_responses_streaming(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """Test for streaming responses.create() - reproduces customer issue"""
    input_text = "Tell me a three sentence bedtime story about a unicorn."
    stream = openai_client.responses.create(
        model="gpt-4.1-nano",
        input=input_text,
        stream=True,
    )

    # Consume the stream
    full_text = ""
    for item in stream:
        if hasattr(item, "type") and item.type == "response.output_text.delta":
            if hasattr(item, "delta") and item.delta:
                full_text += item.delta
        elif hasattr(item, "delta") and item.delta:
            if hasattr(item.delta, "text") and item.delta.text:
                full_text += item.delta.text

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1, f"Expected 1 span but got {len(spans)}"

    span = spans[0]
    assert span.name == "openai.response"
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == "gpt-4.1-nano"
    assert span.attributes["gen_ai.response.model"] == "gpt-4.1-nano-2025-04-14"
    assert full_text != "", "Should have received streaming content"
    input_messages = get_input_messages(span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == input_text
    output_messages = get_output_messages(span)
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"][0]["content"] == full_text


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_responses_streaming_async(
    instrument_legacy, span_exporter: InMemorySpanExporter, async_openai_client
):
    """Test for async streaming responses.create() - reproduces customer issue"""
    input_text = "Tell me a three sentence bedtime story about a unicorn."
    stream = await async_openai_client.responses.create(
        model="gpt-4.1-nano",
        input=input_text,
        stream=True,
    )

    full_text = ""
    async for item in stream:
        if hasattr(item, "type") and item.type == "response.output_text.delta":
            if hasattr(item, "delta") and item.delta:
                full_text += item.delta
        elif hasattr(item, "delta") and item.delta:
            if hasattr(item.delta, "text") and item.delta.text:
                full_text += item.delta.text

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1, f"Expected 1 span but got {len(spans)}"

    span = spans[0]
    assert span.name == "openai.response"
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == "gpt-4.1-nano"
    assert full_text != "", "Should have received streaming content"
    input_messages = get_input_messages(span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == input_text
    output_messages = get_output_messages(span)
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"][0]["content"] == full_text


@pytest.mark.vcr
def test_responses_streaming_with_content(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """Test streaming with content tracing - verifies prompts and completions are captured"""
    input_text = "What is 2+2?"
    stream = openai_client.responses.create(
        model="gpt-4.1-nano",
        input=input_text,
        stream=True,
    )

    # Consume the stream
    full_text = ""
    for item in stream:
        if hasattr(item, "type") and item.type == "response.output_text.delta":
            if hasattr(item, "delta") and item.delta:
                full_text += item.delta

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.name == "openai.response"
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == "gpt-4.1-nano"
    assert full_text != "", "Should have received streaming content"
    input_messages = get_input_messages(span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == input_text
    output_messages = get_output_messages(span)
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"][0]["content"] == full_text


@pytest.mark.vcr
def test_responses_streaming_with_context_manager(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """Test streaming responses using context manager (with statement)"""
    input_text = "Count to 5"
    full_text = ""

    with openai_client.responses.create(
        model="gpt-4.1-nano",
        input=input_text,
        stream=True,
    ) as stream:
        for chunk in stream:
            if chunk.type == "response.output_text.delta":
                full_text += chunk.delta

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.name == "openai.response"
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == "gpt-4.1-nano"
    assert full_text != "", "Should have received streaming content"
    input_messages = get_input_messages(span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == input_text
    output_messages = get_output_messages(span)
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"][0]["content"] == full_text


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_responses_streaming_async_with_context_manager(
    instrument_legacy,
    span_exporter: InMemorySpanExporter,
    async_openai_client: AsyncOpenAI,
):
    """Test async streaming responses using context manager (async with statement)"""
    input_text = "Count to 5"
    full_text = ""

    stream = await async_openai_client.responses.create(
        model="gpt-4.1-nano",
        input=input_text,
        stream=True,
    )

    async with stream:
        async for chunk in stream:
            if chunk.type == "response.output_text.delta":
                full_text += chunk.delta

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1

    span = spans[0]
    assert span.name == "openai.response"
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == "gpt-4.1-nano"
    assert full_text != "", "Should have received streaming content"
    input_messages = get_input_messages(span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == input_text
    output_messages = get_output_messages(span)
    assert output_messages[0]["role"] == "assistant"
    assert output_messages[0]["parts"][0]["content"] == full_text


@pytest.mark.vcr
def test_responses_parse(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """Structured-output via responses.parse() must produce an LLM span with usage
    and capture the prompt + structured response on the span."""
    input_text = "Extract: Alice is 30 years old."
    response = openai_client.responses.parse(
        model="gpt-4.1-nano",
        input=input_text,
        text_format=Person,
    )
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1, f"expected one openai.response span, got {len(spans)}"
    span = spans[0]
    assert span.name == "openai.response"
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == "gpt-4.1-nano"
    assert span.attributes["gen_ai.usage.input_tokens"] > 0
    assert span.attributes["gen_ai.usage.output_tokens"] > 0

    input_messages = get_input_messages(span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == input_text

    output_messages = get_output_messages(span)
    assert output_messages[0]["role"] == "assistant"
    output_text = output_messages[0]["parts"][0]["content"]
    parsed = Person.model_validate_json(output_text)
    assert parsed == response.output_parsed
    assert parsed.name == "Alice"
    assert parsed.age == 30


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_responses_parse_async(
    instrument_legacy,
    span_exporter: InMemorySpanExporter,
    async_openai_client: AsyncOpenAI,
):
    """Async structured-output via responses.parse() must produce an LLM span with usage
    and capture the prompt + structured response on the span."""
    input_text = "Extract: Bob is 42 years old."
    response = await async_openai_client.responses.parse(
        model="gpt-4.1-nano",
        input=input_text,
        text_format=Person,
    )
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1, f"expected one openai.response span, got {len(spans)}"
    span = spans[0]
    assert span.name == "openai.response"
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == "gpt-4.1-nano"
    assert span.attributes["gen_ai.usage.input_tokens"] > 0
    assert span.attributes["gen_ai.usage.output_tokens"] > 0

    input_messages = get_input_messages(span)
    assert input_messages[0]["role"] == "user"
    assert input_messages[0]["parts"][0]["content"] == input_text

    output_messages = get_output_messages(span)
    assert output_messages[0]["role"] == "assistant"
    output_text = output_messages[0]["parts"][0]["content"]
    parsed = Person.model_validate_json(output_text)
    assert parsed == response.output_parsed
    assert parsed.name == "Bob"
    assert parsed.age == 42


def test_get_tools_from_kwargs_with_none():
    """Test that get_tools_from_kwargs handles None tools value correctly.

    This reproduces the bug reported when openai-guardrails or other wrappers
    pass tools=None explicitly, causing TypeError: 'NoneType' object is not iterable.
    """
    # Test case 1: tools key exists but value is None
    kwargs_with_none = {"tools": None, "model": "gpt-4", "input": "test"}
    result = get_tools_from_kwargs(kwargs_with_none)
    assert result == [], "Should return empty list when tools is None"

    # Test case 2: tools key doesn't exist
    kwargs_without_tools = {"model": "gpt-4", "input": "test"}
    result = get_tools_from_kwargs(kwargs_without_tools)
    assert result == [], "Should return empty list when tools key is missing"

    # Test case 3: tools is an empty list
    kwargs_empty_list = {"tools": [], "model": "gpt-4", "input": "test"}
    result = get_tools_from_kwargs(kwargs_empty_list)
    assert result == [], "Should return empty list when tools is empty list"

    # Test case 4: tools with valid function tools
    kwargs_with_tools = {
        "tools": [{"type": "function", "name": "test_func", "description": "test"}],
        "model": "gpt-4",
        "input": "test",
    }
    result = get_tools_from_kwargs(kwargs_with_tools)
    assert len(result) == 1, "Should return list with one tool"


def test_response_stream_init_with_none_tools():
    """Test ResponseStream initialization when tools=None is in request_kwargs.

    This reproduces the customer issue where openai-guardrails wraps the client
    and may pass tools=None, causing TypeError in ResponseStream.__init__.
    """
    from unittest.mock import MagicMock
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import (
        ResponseStream,
    )

    # Can't be recorded: only the constructor runs, so no response, span or tracer is ever used.
    mock_response = MagicMock()

    # Create a mock span
    mock_span = MagicMock()

    # Create a mock tracer
    mock_tracer = MagicMock()

    # Test that ResponseStream can be initialized with tools=None
    # This should not raise TypeError: 'NoneType' object is not iterable
    request_kwargs_with_none_tools = {
        "model": "gpt-4",
        "input": "test",
        "tools": None,  # This is what causes the bug
        "stream": True,
    }

    # This should not raise an exception
    stream = ResponseStream(
        span=mock_span,
        response=mock_response,
        start_time=1234567890,
        request_kwargs=request_kwargs_with_none_tools,
        tracer=mock_tracer,
    )

    # Verify the stream was created successfully
    assert stream is not None
    assert stream._traced_data is not None
    # Tools should be an empty list, not None
    assert stream._traced_data.tools == [] or stream._traced_data.tools is None


def test_responses_trace_context_propagation_unit():
    """Unit test for trace context propagation in responses API.

    This test verifies that when TracedData is created with a trace context,
    and later a span is created from that TracedData, the span uses the correct
    trace context that was captured at creation time.

    This is critical for guardrails and other wrappers that make multiple calls
    across different execution contexts.

    Note: This is a unit test that simulates what guardrails does. For integration
    testing with the actual openai-guardrails library, see the sample app at:
    packages/sample-app/sample_app/openai_guardrails_example.py
    """
    from opentelemetry import trace, context
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import TracedData
    import time

    # Set up tracing
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    tracer = trace.get_tracer(__name__)

    # Create a parent span and capture its trace context
    with tracer.start_as_current_span("parent-span") as parent_span:
        parent_trace_id = parent_span.get_span_context().trace_id
        parent_context = context.get_current()

        # Create TracedData with the current trace context (simulating responses.create)
        traced_data = TracedData(
            start_time=time.time_ns(),
            response_id="test-response-id",
            input="What is 2+2?",
            instructions=None,
            tools=None,
            output_blocks={},
            usage=None,
            output_text="4",
            request_model="gpt-4.1-nano",
            response_model="gpt-4.1-nano-2025-04-14",
            trace_context=parent_context,
        )

    # Now we're outside the parent span context
    # Simulate creating a span with the stored trace context (like responses.retrieve does)
    ctx = traced_data.trace_context
    span = tracer.start_span(
        "openai.response",
        context=ctx,
        start_time=traced_data.start_time,
    )
    span.end()

    # Verify the span has the correct trace context
    spans = exporter.get_finished_spans()
    parent_spans = [s for s in spans if s.name == "parent-span"]
    openai_spans = [s for s in spans if s.name == "openai.response"]

    assert len(parent_spans) == 1
    assert len(openai_spans) == 1

    # The openai.response span should have the same trace_id as the parent
    assert openai_spans[0].context.trace_id == parent_trace_id, (
        f"openai.response span trace_id ({openai_spans[0].context.trace_id}) "
        f"should match parent trace_id ({parent_trace_id})"
    )

    # The openai.response span should be a child of the parent span
    assert (
        openai_spans[0].parent.span_id == parent_spans[0].context.span_id
    ), "openai.response span should be a child of parent-span"


@pytest.mark.vcr
def test_responses_streaming_with_parent_span(
    instrument_legacy,
    span_exporter: InMemorySpanExporter,
    tracer_provider,
    openai_client: OpenAI,
):
    """Integration test for trace context propagation with sync streaming responses.

    This test simulates what openai-guardrails does: wrapping OpenAI calls
    with a parent span. It verifies that:
    1. The streaming response span maintains the parent trace context
    2. All spans share the same trace_id
    3. The response span is properly nested as a child of the parent span

    This prevents regressions of the issue where streaming responses would
    create separate traces instead of maintaining trace continuity.
    """
    # Get tracer from the provider used by the test fixtures
    tracer = tracer_provider.get_tracer(__name__)

    # Create a parent span (simulating what guardrails wrapper does)
    with tracer.start_as_current_span("guardrails-wrapper") as parent_span:
        parent_trace_id = parent_span.get_span_context().trace_id
        parent_span_id = parent_span.get_span_context().span_id

        # Make a sync streaming responses.create() call
        # This should create a child span under the parent
        stream = openai_client.responses.create(
            model="gpt-4o",
            input="Count to 3",
            stream=True,
        )

        full_text = ""
        for chunk in stream:
            if chunk.type == "response.output_text.delta":
                full_text += chunk.delta

    # Verify span hierarchy
    spans = span_exporter.get_finished_spans()
    parent_spans = [s for s in spans if s.name == "guardrails-wrapper"]
    openai_spans = [s for s in spans if s.name == "openai.response"]

    assert len(parent_spans) == 1, "Should have exactly one parent span"
    assert len(openai_spans) == 1, "Should have exactly one OpenAI response span"

    openai_span = openai_spans[0]

    # Verify the openai.response span has the same trace_id as the parent
    assert openai_span.context.trace_id == parent_trace_id, (
        f"OpenAI span trace_id ({hex(openai_span.context.trace_id)}) "
        f"should match parent trace_id ({hex(parent_trace_id)}). "
        "If they differ, trace context is not being propagated correctly."
    )

    # Verify the openai.response span is a child of the parent span
    assert openai_span.parent is not None, "OpenAI span should have a parent"
    assert openai_span.parent.span_id == parent_span_id, (
        f"OpenAI span parent_id ({hex(openai_span.parent.span_id)}) "
        f"should match parent span_id ({hex(parent_span_id)}). "
        "The span should be properly nested under the parent."
    )

    # Verify streaming worked correctly
    assert full_text != "", "Should have received streaming content"
    assert openai_span.attributes["gen_ai.provider.name"] == "openai"
    assert openai_span.attributes["gen_ai.request.model"] == "gpt-4o"
    assert openai_span.attributes["gen_ai.is_streaming"] is True


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_responses_streaming_async_with_parent_span(
    instrument_legacy,
    span_exporter: InMemorySpanExporter,
    tracer_provider,
    async_openai_client: AsyncOpenAI,
):
    """Integration test for trace context propagation with async streaming responses.

    This test simulates what openai-guardrails does: wrapping OpenAI calls
    with a parent span. It verifies that:
    1. The streaming response span maintains the parent trace context
    2. All spans share the same trace_id
    3. The response span is properly nested as a child of the parent span

    This prevents regressions of the issue where streaming responses would
    create separate traces instead of maintaining trace continuity.
    """
    # Get tracer from the provider used by the test fixtures
    tracer = tracer_provider.get_tracer(__name__)

    # Create a parent span (simulating what guardrails wrapper does)
    with tracer.start_as_current_span("guardrails-wrapper") as parent_span:
        parent_trace_id = parent_span.get_span_context().trace_id
        parent_span_id = parent_span.get_span_context().span_id

        # Make an async streaming responses.create() call
        # This should create a child span under the parent
        stream = await async_openai_client.responses.create(
            model="gpt-4o",
            input="Count to 3",
            stream=True,
        )

        full_text = ""
        async for chunk in stream:
            if chunk.type == "response.output_text.delta":
                full_text += chunk.delta

    # Verify span hierarchy
    spans = span_exporter.get_finished_spans()
    parent_spans = [s for s in spans if s.name == "guardrails-wrapper"]
    openai_spans = [s for s in spans if s.name == "openai.response"]

    assert len(parent_spans) == 1, "Should have exactly one parent span"
    assert len(openai_spans) == 1, "Should have exactly one OpenAI response span"

    openai_span = openai_spans[0]

    # Verify the openai.response span has the same trace_id as the parent
    assert openai_span.context.trace_id == parent_trace_id, (
        f"OpenAI span trace_id ({hex(openai_span.context.trace_id)}) "
        f"should match parent trace_id ({hex(parent_trace_id)}). "
        "If they differ, trace context is not being propagated correctly."
    )

    # Verify the openai.response span is a child of the parent span
    assert openai_span.parent is not None, "OpenAI span should have a parent"
    assert openai_span.parent.span_id == parent_span_id, (
        f"OpenAI span parent_id ({hex(openai_span.parent.span_id)}) "
        f"should match parent span_id ({hex(parent_span_id)}). "
        "The span should be properly nested under the parent."
    )

    # Verify streaming worked correctly
    assert full_text != "", "Should have received streaming content"
    assert openai_span.attributes["gen_ai.provider.name"] == "openai"
    assert openai_span.attributes["gen_ai.request.model"] == "gpt-4o"
    assert openai_span.attributes["gen_ai.is_streaming"] is True


def test_response_stream_init_with_not_given_reasoning():
    """Test ResponseStream initialization when reasoning=NOT_GIVEN sentinel.

    This reproduces issue #3472 - OpenAI SDK uses NOT_GIVEN/Omit sentinels for
    unset optional parameters. When code chains .get() calls like
    kwargs.get("reasoning", {}).get(...), it fails because the sentinel exists
    as the key value (not the default {}) but lacks a .get() method.
    """
    from unittest.mock import MagicMock

    try:
        from openai._types import NOT_GIVEN
    except ImportError:
        pytest.skip("NOT_GIVEN sentinel not available in this OpenAI SDK version")

    from opentelemetry.instrumentation.openai.v1.responses_wrappers import (
        ResponseStream,
    )

    # Can't be recorded: only the constructor runs, so no response, span or tracer is ever used.
    mock_response = MagicMock()
    mock_span = MagicMock()
    mock_tracer = MagicMock()

    # Simulate kwargs where reasoning is set to NOT_GIVEN sentinel
    # This is what happens when client.responses.create() is called without
    # explicitly setting the reasoning parameter
    request_kwargs_with_not_given = {
        "model": "gpt-4",
        "input": "test",
        "reasoning": NOT_GIVEN,  # This causes AttributeError: 'NotGiven' has no 'get'
        "stream": True,
    }

    # This should not raise AttributeError
    stream = ResponseStream(
        span=mock_span,
        response=mock_response,
        start_time=1234567890,
        request_kwargs=request_kwargs_with_not_given,
        tracer=mock_tracer,
    )

    assert stream is not None
    assert stream._traced_data is not None
    # Reasoning summary should be None when NOT_GIVEN sentinel is passed
    assert stream._traced_data.request_reasoning_summary is None


def test_response_stream_init_with_omit_reasoning():
    """Test ResponseStream initialization when reasoning=Omit() instance.

    This is a variant of issue #3472 testing the Omit sentinel class.
    """
    from unittest.mock import MagicMock

    try:
        from openai._types import Omit
    except ImportError:
        pytest.skip("Omit sentinel not available in this OpenAI SDK version")

    from opentelemetry.instrumentation.openai.v1.responses_wrappers import (
        ResponseStream,
    )

    # Can't be recorded: only the constructor runs, so no response, span or tracer is ever used.
    mock_response = MagicMock()
    mock_span = MagicMock()
    mock_tracer = MagicMock()

    request_kwargs_with_omit = {
        "model": "gpt-4",
        "input": "test",
        "reasoning": Omit(),  # Another sentinel type that lacks .get()
        "stream": True,
    }

    # This should not raise AttributeError
    stream = ResponseStream(
        span=mock_span,
        response=mock_response,
        start_time=1234567890,
        request_kwargs=request_kwargs_with_omit,
        tracer=mock_tracer,
    )

    assert stream is not None
    assert stream._traced_data is not None
    assert stream._traced_data.request_reasoning_summary is None


_MODEL = "gpt-4.1-mini"
_PENDING = ("queued", "in_progress")


@pytest.fixture
def poll_interval(vcr):
    # Only a live call has to wait for a background response; a replayed cassette doesn't.
    # vcr is None under --disable-recording, where the calls go to the live API.
    return 3 if vcr is None or not vcr.write_protected else 0


def _poll_until_done(client, response_id, poll_interval):
    for _ in range(10):
        time.sleep(poll_interval)
        response = client.responses.retrieve(response_id)
        if response.status not in _PENDING:
            return response
    raise AssertionError(f"{response_id} still {response.status}")


async def _async_poll_until_done(client, response_id, poll_interval):
    for _ in range(10):
        await asyncio.sleep(poll_interval)
        response = await client.responses.retrieve(response_id)
        if response.status not in _PENDING:
            return response
    raise AssertionError(f"{response_id} still {response.status}")


@contextlib.contextmanager
def _uninstrumented():
    """Calls made here stand in for another process that shares the response, unseen by this one."""
    token = context_api.attach(context_api.set_value(_SUPPRESS_INSTRUMENTATION_KEY, True))
    try:
        yield
    finally:
        context_api.detach(token)


@pytest.mark.vcr
def test_parse_response_unwraps_legacy_api_response(openai_client: OpenAI):
    """Regression test for https://github.com/traceloop/openllmetry/issues/4058:
    parse_response must unwrap LegacyAPIResponse (what with_raw_response currently
    returns for the Responses API) so downstream code can access .id without crashing."""
    from openai._legacy_response import LegacyAPIResponse
    from openai.types.responses import Response
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import parse_response

    wrapper = openai_client.responses.with_raw_response.create(
        model=_MODEL, input="Say hi.", max_output_tokens=16
    )
    assert isinstance(wrapper, LegacyAPIResponse)

    result = parse_response(wrapper)

    assert isinstance(result, Response)
    assert result is wrapper.parse()
    assert result.id.startswith("resp_")


@pytest.mark.vcr
def test_parse_response_unwraps_api_response(openai_client: OpenAI):
    """parse_response must also unwrap APIResponse/AsyncAPIResponse in case
    the OpenAI SDK changes with_raw_response to return the non-legacy variants."""
    from openai._response import APIResponse
    from openai.types.responses import Response
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import parse_response

    # with_streaming_response is what returns the non-legacy APIResponse today.
    with openai_client.responses.with_streaming_response.create(
        model=_MODEL, input="Say hi.", max_output_tokens=16
    ) as wrapper:
        assert isinstance(wrapper, APIResponse)

        result = parse_response(wrapper)

        assert isinstance(result, Response)
        assert result is wrapper.parse()
        assert result.id.startswith("resp_")


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_parse_response_unwraps_async_api_response(async_openai_client: AsyncOpenAI):
    """async_parse_response must unwrap AsyncAPIResponse using await."""
    from openai._response import AsyncAPIResponse
    from openai.types.responses import Response
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import async_parse_response

    async with async_openai_client.responses.with_streaming_response.create(
        model=_MODEL, input="Say hi.", max_output_tokens=16
    ) as wrapper:
        assert isinstance(wrapper, AsyncAPIResponse)

        result = await async_parse_response(wrapper)

        assert isinstance(result, Response)
        assert result is await wrapper.parse()
        assert result.id.startswith("resp_")


@pytest.mark.vcr
def test_parse_response_passes_through_plain_response(openai_client: OpenAI):
    """parse_response should return a plain Response object unchanged."""
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import parse_response

    plain = openai_client.responses.create(model=_MODEL, input="Say hi.", max_output_tokens=16)

    result = parse_response(plain)

    assert result is plain


# with_raw_response sends the same request as create(), so raw-response tests without a recording of
# their own replay those of test_responses_streaming and test_responses_streaming_async.
_STORY_PROMPT = "Tell me a three sentence bedtime story about a unicorn."
_CAPITAL_PROMPT = "What is the capital of France?"
_FORWARDED_EVENT_TYPES = ("response.output_text.delta", "response.completed")


class CustomResponseStream(Stream[ResponseStreamEvent]):
    def __iter__(self) -> Iterator[ResponseStreamEvent]:
        return (
            event
            for event in super().__iter__()
            if event.type in _FORWARDED_EVENT_TYPES
        )


class CustomAsyncResponseStream(AsyncStream[ResponseStreamEvent]):
    async def __aiter__(self) -> AsyncIterator[ResponseStreamEvent]:
        async for event in super().__aiter__():
            if event.type in _FORWARDED_EVENT_TYPES:
                yield event


def _streamed_text(events: list[ResponseStreamEvent]) -> str:
    return "".join(
        event.delta for event in events if event.type == "response.output_text.delta"
    )


def _assert_event_types(
    events: list[ResponseStreamEvent], stream_type: type[Stream] | type[AsyncStream] | None
) -> None:
    """A custom stream class keeps its own __iter__, which drops the lifecycle events."""
    if stream_type is None:
        # Every event the server sent reached the caller, in order.
        assert [event.sequence_number for event in events] == list(range(len(events)))
        assert events[0].type == "response.created"
        assert events[-1].type == "response.completed"
    else:
        assert {event.type for event in events} == set(_FORWARDED_EVENT_TYPES)


def _assert_streamed_span(
    span_exporter: InMemorySpanExporter,
    events: list[ResponseStreamEvent],
    model: str = "gpt-4.1-nano",
    prompt: str = _STORY_PROMPT,
) -> ReadableSpan:
    """Assert the one openai.response span holds the prompt and the streamed text, and return it."""
    full_text = _streamed_text(events)
    assert full_text != "", "Should have received streaming content"
    assert events[-1].type == "response.completed"
    (span,) = [
        span for span in span_exporter.get_finished_spans() if span.name == "openai.response"
    ]
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes["gen_ai.provider.name"] == "openai"
    assert span.attributes["gen_ai.request.model"] == model
    assert span.attributes["gen_ai.response.model"] == events[-1].response.model
    assert get_input_messages(span)[0]["parts"][0]["content"] == prompt
    assert get_output_messages(span)[0]["parts"][0]["content"] == full_text
    return span


def _assert_tracing_failure_span(
    span_exporter: InMemorySpanExporter, events: list[ResponseStreamEvent]
) -> None:
    """The stream still works and the only span ended with the tracing error."""
    assert _streamed_text(events) != ""
    (span,) = span_exporter.get_finished_spans()
    assert span.name == "openai.response"
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "proxy construction failed"
    assert span.attributes["error.type"] == "RuntimeError"


def _fail_stream_proxy(**kwargs: object) -> None:
    raise RuntimeError("proxy construction failed")


def test_create_response_stream_sampler_failure_returns_untraced_stream() -> None:
    """Regression test: tracer.start_span() used to run before the try block in
    _create_response_stream, so a failure there (e.g. a broken sampler) reached the caller
    directly instead of falling back to the untraced stream the way every other setup
    failure in this function already does."""
    from opentelemetry import context

    class _FailingTracer:
        def start_span(self, *args: object, **kwargs: object) -> None:
            raise RuntimeError("sampler exploded")

    fake_response = object()

    result = responses_wrappers._create_response_stream(
        tracer=_FailingTracer(),
        response=fake_response,
        start_time=0,
        request_kwargs={"model": "gpt-4.1-nano", "input": "hi"},
        instance=None,
        context=context.get_current(),
    )

    assert result is fake_response


@pytest.mark.vcr
@pytest.mark.default_cassette("test_async_responses_with_raw_response_streaming_does_not_crash")
@pytest.mark.asyncio
@pytest.mark.parametrize("stream_type", [None, CustomAsyncResponseStream])
async def test_async_responses_with_raw_response_streaming_does_not_crash(
    instrument_legacy,
    span_exporter: InMemorySpanExporter,
    async_openai_client: AsyncOpenAI,
    stream_type: type[CustomAsyncResponseStream] | None,
) -> None:
    """Regression test for https://github.com/traceloop/openllmetry/issues/4476:
    client.responses.with_raw_response.create(stream=True, ...) (what
    agent-framework-openai>=1.6 uses to read response headers before streaming) must
    not crash and must emit a span after the returned stream is consumed. A custom
    raw.parse(to=...) stream class keeps its own iteration and stays untraced."""
    raw = await async_openai_client.responses.with_raw_response.create(
        model=_MODEL,
        input=_CAPITAL_PROMPT,
        stream=True,
    )
    # The raw-response contract (what agent-framework-openai relies on: reading a
    # response header before consuming the stream) must survive instrumentation.
    assert raw.headers["openai-version"] == "2020-10-01"

    stream = raw.parse(to=stream_type)
    assert raw.parse(to=stream_type) is stream
    if stream_type is not None:
        assert isinstance(stream, stream_type)
    events = [event async for event in stream]

    _assert_event_types(events, stream_type)
    if stream_type is None:
        _assert_streamed_span(span_exporter, events, model=_MODEL, prompt=_CAPITAL_PROMPT)
    else:
        assert span_exporter.get_finished_spans() == ()


@pytest.mark.vcr
@pytest.mark.default_cassette("test_responses_with_raw_response_streaming_does_not_crash")
@pytest.mark.parametrize("stream_type", [None, CustomResponseStream])
def test_responses_with_raw_response_streaming_does_not_crash(
    instrument_legacy,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
    stream_type: type[CustomResponseStream] | None,
) -> None:
    """Sync counterpart of test_async_responses_with_raw_response_streaming_does_not_crash."""
    raw = openai_client.responses.with_raw_response.create(
        model=_MODEL,
        input=_CAPITAL_PROMPT,
        stream=True,
    )
    # The raw-response contract (what agent-framework-openai relies on: reading a
    # response header before consuming the stream) must survive instrumentation.
    assert raw.headers["openai-version"] == "2020-10-01"

    stream = raw.parse(to=stream_type)
    assert raw.parse(to=stream_type) is stream
    if stream_type is not None:
        assert isinstance(stream, stream_type)
    events = list(stream)

    _assert_event_types(events, stream_type)
    if stream_type is None:
        _assert_streamed_span(span_exporter, events, model=_MODEL, prompt=_CAPITAL_PROMPT)
    else:
        assert span_exporter.get_finished_spans() == ()


@pytest.mark.vcr
@pytest.mark.default_cassette("test_responses_streaming")
def test_responses_with_raw_response_parsed_outside_parent_span(
    instrument_legacy,
    span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    openai_client: OpenAI,
) -> None:
    """The span joins the trace that was active when the request was made, even if
    raw.parse() runs after that parent span has ended."""
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("raw-response-parent") as parent_span:
        raw = openai_client.responses.with_raw_response.create(
            model="gpt-4.1-nano",
            input=_STORY_PROMPT,
            stream=True,
        )

    events = list(raw.parse())

    span = _assert_streamed_span(span_exporter, events)
    parent_context = parent_span.get_span_context()
    assert span.context.trace_id == parent_context.trace_id
    assert span.parent.span_id == parent_context.span_id


@pytest.mark.vcr
@pytest.mark.default_cassette("test_responses_streaming_async")
@pytest.mark.asyncio
async def test_async_responses_with_raw_response_parsed_outside_parent_span(
    instrument_legacy,
    span_exporter: InMemorySpanExporter,
    tracer_provider: TracerProvider,
    async_openai_client: AsyncOpenAI,
) -> None:
    """Async counterpart of test_responses_with_raw_response_parsed_outside_parent_span."""
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("raw-response-parent") as parent_span:
        raw = await async_openai_client.responses.with_raw_response.create(
            model="gpt-4.1-nano",
            input=_STORY_PROMPT,
            stream=True,
        )

    events = [event async for event in raw.parse()]

    span = _assert_streamed_span(span_exporter, events)
    parent_context = parent_span.get_span_context()
    assert span.context.trace_id == parent_context.trace_id
    assert span.parent.span_id == parent_context.span_id


def _assert_resumed_stream_span(span_exporter: InMemorySpanExporter, events: list[ResponseStreamEvent]) -> None:
    completed = events[-1]
    assert completed.type == "response.completed"
    span = _assert_streamed_span(span_exporter, events)
    assert span.attributes["gen_ai.response.id"] == completed.response.id
    assert span.attributes["gen_ai.usage.input_tokens"] == completed.response.usage.input_tokens
    assert span.attributes["gen_ai.usage.output_tokens"] == completed.response.usage.output_tokens


@pytest.mark.vcr
@pytest.mark.default_cassette("test_responses_streaming")
def test_responses_streaming_break_then_resume(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
) -> None:
    """Breaking out of a loop over the stream must leave it open, so the caller can resume
    it and the span still gets the response id and usage."""
    stream = openai_client.responses.create(model="gpt-4.1-nano", input=_STORY_PROMPT, stream=True)
    for first_event in stream:
        break

    assert not stream.response.is_closed
    assert span_exporter.get_finished_spans() == ()

    _assert_resumed_stream_span(span_exporter, [first_event, *stream])


@pytest.mark.vcr
@pytest.mark.default_cassette("test_responses_streaming_async")
@pytest.mark.asyncio
async def test_responses_streaming_break_then_resume_async(
    instrument_legacy, span_exporter: InMemorySpanExporter, async_openai_client: AsyncOpenAI
) -> None:
    """Async counterpart of test_responses_streaming_break_then_resume."""
    stream = await async_openai_client.responses.create(model="gpt-4.1-nano", input=_STORY_PROMPT, stream=True)
    async for first_event in stream:
        break
    # The event loop finalizes an abandoned async iterator, so give it a few turns first.
    for _ in range(3):
        await asyncio.sleep(0)

    assert not stream.response.is_closed
    assert span_exporter.get_finished_spans() == ()

    _assert_resumed_stream_span(span_exporter, [first_event, *[event async for event in stream]])


@pytest.mark.vcr
@pytest.mark.default_cassette("test_responses_streaming")
def test_responses_streaming_with_reasoning_none(
    instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
) -> None:
    """reasoning=None used to raise AttributeError from create(stream=True)."""
    stream = openai_client.responses.create(
        model="gpt-4.1-nano",
        input=_STORY_PROMPT,
        reasoning=None,
        stream=True,
    )

    _assert_streamed_span(span_exporter, list(stream))


@pytest.mark.vcr
@pytest.mark.default_cassette("test_responses_streaming_async")
@pytest.mark.asyncio
async def test_responses_streaming_with_reasoning_none_async(
    instrument_legacy, span_exporter: InMemorySpanExporter, async_openai_client: AsyncOpenAI
) -> None:
    """Async counterpart of test_responses_streaming_with_reasoning_none."""
    stream = await async_openai_client.responses.create(
        model="gpt-4.1-nano",
        input=_STORY_PROMPT,
        reasoning=None,
        stream=True,
    )

    _assert_streamed_span(span_exporter, [event async for event in stream])


@pytest.mark.vcr
@pytest.mark.default_cassette("test_responses")
def test_responses_with_reasoning_none(
    clean_responses_registry,
    instrument_legacy,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
) -> None:
    """reasoning=None used to drop the span of a non-streaming create()."""
    response = openai_client.responses.create(
        model="gpt-4.1-nano",
        input="What is the capital of France?",
        reasoning=None,
    )

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "openai.response"
    assert get_output_messages(span)[0]["parts"][0]["content"] == response.output_text


@pytest.mark.vcr
@pytest.mark.default_cassette("test_responses")
@pytest.mark.asyncio
async def test_responses_with_reasoning_none_async(
    clean_responses_registry,
    instrument_legacy,
    span_exporter: InMemorySpanExporter,
    async_openai_client: AsyncOpenAI,
) -> None:
    """Async counterpart of test_responses_with_reasoning_none."""
    response = await async_openai_client.responses.create(
        model="gpt-4.1-nano",
        input="What is the capital of France?",
        reasoning=None,
    )

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "openai.response"
    assert get_output_messages(span)[0]["parts"][0]["content"] == response.output_text


@pytest.mark.vcr
@pytest.mark.default_cassette("test_responses_streaming")
@pytest.mark.parametrize("raw_response", [False, True])
def test_stream_tracing_failure_returns_untraced_stream(
    instrument_legacy,
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
    raw_response: bool,
) -> None:
    """A tracing failure must not reach the caller, directly or through raw.parse()."""
    monkeypatch.setattr(responses_wrappers, "ResponseStream", _fail_stream_proxy)
    responses = (
        openai_client.responses.with_raw_response if raw_response else openai_client.responses
    )

    result = responses.create(model="gpt-4.1-nano", input=_STORY_PROMPT, stream=True)
    stream = result.parse() if raw_response else result

    _assert_tracing_failure_span(span_exporter, list(stream))


@pytest.mark.vcr
@pytest.mark.default_cassette("test_responses_streaming_async")
@pytest.mark.asyncio
@pytest.mark.parametrize("raw_response", [False, True])
async def test_stream_tracing_failure_returns_untraced_stream_async(
    instrument_legacy,
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: InMemorySpanExporter,
    async_openai_client: AsyncOpenAI,
    raw_response: bool,
) -> None:
    """Async counterpart of test_stream_tracing_failure_returns_untraced_stream."""
    monkeypatch.setattr(responses_wrappers, "ResponseStream", _fail_stream_proxy)
    responses = (
        async_openai_client.responses.with_raw_response
        if raw_response
        else async_openai_client.responses
    )

    result = await responses.create(model="gpt-4.1-nano", input=_STORY_PROMPT, stream=True)
    stream = result.parse() if raw_response else result

    _assert_tracing_failure_span(span_exporter, [event async for event in stream])


@pytest.mark.vcr
@pytest.mark.default_cassette("test_responses_streaming")
def test_raw_response_without_sdk_options_is_left_untraced(
    instrument_legacy,
    monkeypatch: pytest.MonkeyPatch,
    span_exporter: InMemorySpanExporter,
    openai_client: OpenAI,
) -> None:
    """The instrumentation reads the SDK's private _options; without it create() still
    returns the raw response, untraced."""
    from openai._legacy_response import LegacyAPIResponse

    original_init = LegacyAPIResponse.__init__

    def init_without_options(self: LegacyAPIResponse, **kwargs: object) -> None:
        original_init(self, **kwargs)
        del self._options

    monkeypatch.setattr(LegacyAPIResponse, "__init__", init_without_options)

    raw = openai_client.responses.with_raw_response.create(
        model="gpt-4.1-nano",
        input=_STORY_PROMPT,
        stream=True,
    )

    assert raw.headers["openai-version"] == "2020-10-01"
    assert span_exporter.get_finished_spans() == ()


@pytest.fixture
def clean_responses_registry():
    """Reset the module-level `responses` dict and completed-ID cache around a test."""
    responses_wrappers.responses.clear()
    responses_wrappers._completed_response_ids.clear()
    yield
    responses_wrappers.responses.clear()
    responses_wrappers._completed_response_ids.clear()


@pytest.mark.vcr
def test_completed_sync_response_is_removed_from_responses_dict(
    clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """Regression test for https://github.com/traceloop/openllmetry/issues/4473:
    a completed response must be removed from the global `responses` dict once its span is emitted.
    """
    response = openai_client.responses.create(model=_MODEL, input="Say hi.", max_output_tokens=16)

    assert response.status == "completed"
    assert len(span_exporter.get_finished_spans()) == 1
    assert response.id not in responses_wrappers.responses
    assert len(responses_wrappers.responses) == 0


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_completed_async_response_is_removed_from_responses_dict(
    clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter,
    async_openai_client: AsyncOpenAI,
):
    """Async counterpart of test_completed_sync_response_is_removed_from_responses_dict (#4473)."""
    response = await async_openai_client.responses.create(model=_MODEL, input="Say hi.", max_output_tokens=16)

    assert response.status == "completed"
    assert len(span_exporter.get_finished_spans()) == 1
    assert response.id not in responses_wrappers.responses
    assert len(responses_wrappers.responses) == 0


@pytest.mark.vcr
def test_completed_streaming_response_is_removed_from_responses_dict(
    clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """A completed stream must not leave an entry in `responses` (#4473)."""
    events = list(openai_client.responses.create(model=_MODEL, input="Say hi.", stream=True))

    assert events[-1].type == "response.completed"
    assert any(event.type == "response.output_text.delta" for event in events)
    assert len(span_exporter.get_finished_spans()) == 1
    assert events[-1].response.id not in responses_wrappers.responses
    assert len(responses_wrappers.responses) == 0


@pytest.mark.vcr
def test_duplicate_retrieve_after_completion_does_not_emit_second_span(
    clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """retrieve() on an already-completed, cleaned-up response must not emit a second span
    rebuilt without the original input, tools and trace context (#4473).
    """
    response = openai_client.responses.create(model=_MODEL, input="Say hi.", max_output_tokens=16)
    retrieved = openai_client.responses.retrieve(response.id)

    assert retrieved.status == "completed"
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1, "a duplicate retrieve on a completed response must not emit a second span"
    assert len(responses_wrappers.responses) == 0


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_async_duplicate_retrieve_after_completion_does_not_emit_second_span(
    clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter,
    async_openai_client: AsyncOpenAI,
):
    """Async counterpart of test_duplicate_retrieve_after_completion_does_not_emit_second_span (#4473)."""
    response = await async_openai_client.responses.create(model=_MODEL, input="Say hi.", max_output_tokens=16)
    retrieved = await async_openai_client.responses.retrieve(response.id)

    assert retrieved.status == "completed"
    assert len(span_exporter.get_finished_spans()) == 1
    assert len(responses_wrappers.responses) == 0


def test_completed_response_cache_is_bounded(clean_responses_registry, monkeypatch):
    """The completed-ID cache evicts its oldest IDs instead of growing without bound (#4473)."""
    monkeypatch.setattr(responses_wrappers, "_MAX_TRACKED_COMPLETED_RESPONSES", 3)
    responses_wrappers._completed_response_ids.clear()

    for i in range(5):
        responses_wrappers._record_traced_data(
            f"resp_{i}", responses_wrappers.TracedData(start_time=0, response_id=f"resp_{i}", input="hi"), True
        )

    assert len(responses_wrappers._completed_response_ids) == 3
    assert not responses_wrappers._was_response_already_completed("resp_0")
    assert not responses_wrappers._was_response_already_completed("resp_1")
    assert responses_wrappers._was_response_already_completed("resp_4")


@pytest.mark.vcr
def test_retrieve_after_completed_stream_does_not_emit_second_span(
    clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """retrieve() after a completed stream must not emit a duplicate span (#4473)."""
    events = list(openai_client.responses.create(model=_MODEL, input="Say hi.", stream=True))
    assert events[-1].type == "response.completed"

    retrieved = openai_client.responses.retrieve(events[-1].response.id)

    assert retrieved.status == "completed"
    assert len(span_exporter.get_finished_spans()) == 1
    assert len(responses_wrappers.responses) == 0


@pytest.mark.vcr
def test_polled_response_emits_one_span_with_original_input_then_is_removed(
    clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI,
    poll_interval,
):
    """Polling in_progress -> completed emits one span with the create() input, then drops the entry (#4473)."""
    created = openai_client.responses.create(
        model=_MODEL, input="original question: name one color.", background=True, max_output_tokens=16
    )
    assert created.status in _PENDING
    assert span_exporter.get_finished_spans() == ()
    between_create_and_retrieve = time.time_ns()

    completed = _poll_until_done(openai_client, created.id, poll_interval)

    assert completed.status == "completed"
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert "original question" in spans[0].attributes["gen_ai.input.messages"]
    assert spans[0].start_time < between_create_and_retrieve, "span must start at create(), not retrieve()"
    assert len(responses_wrappers.responses) == 0


@pytest.mark.vcr
def test_many_completed_turns_leave_responses_dict_empty(
    clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """Repeated completed turns, as in a chat workload, must not accumulate entries in `responses` (#4473)."""
    turns = 100

    for i in range(turns):
        response = openai_client.responses.create(
            model=_MODEL, input=f"turn {i}: reply with one word.", max_output_tokens=16
        )
        assert response.status == "completed"
        assert len(responses_wrappers.responses) == 0

    assert len(span_exporter.get_finished_spans()) == turns


@pytest.mark.vcr
def test_retrieve_after_interrupted_stream_keeps_original_input(
    clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI,
    poll_interval,
):
    """A background stream left before completing must not block the later completed
    retrieve() span, and keeps its entry so that span still has the original input (#4473).
    """
    with openai_client.responses.create(
        model=_MODEL, input="original question: name one color.", background=True, stream=True,
        max_output_tokens=16,
    ) as stream:
        for first in stream:
            break
    assert first.type == "response.created"
    assert first.response.status in _PENDING
    assert len(span_exporter.get_finished_spans()) == 1
    assert first.response.id in responses_wrappers.responses

    completed = _poll_until_done(openai_client, first.response.id, poll_interval)

    assert completed.status == "completed"
    spans = span_exporter.get_finished_spans()
    assert len(spans) == 2, "the completed retrieve() must emit its own span after the stream span"
    assert "original question" in spans[-1].attributes["gen_ai.input.messages"]
    assert len(responses_wrappers.responses) == 0


@pytest.mark.vcr
def test_concurrent_completed_retrieves_emit_one_span(
    clean_responses_registry, instrument_legacy, monkeypatch, span_exporter: InMemorySpanExporter,
    openai_client: OpenAI, poll_interval,
):
    """Two threads completing the same response at once must emit only one span (#4473)."""
    created = openai_client.responses.create(
        model=_MODEL, input="Say hi.", background=True, max_output_tokens=16
    )
    assert created.status in _PENDING
    # Let the response finish on the server, unpolled, so both retrieves below are the first to see it done.
    time.sleep(poll_interval * 3)

    both_emitting = threading.Barrier(2)
    original_set_data_attributes = responses_wrappers.set_data_attributes

    def set_data_attributes_waiting_for_other_thread(traced_data, span):
        try:
            both_emitting.wait(timeout=0.5)
        except threading.BrokenBarrierError:
            pass
        original_set_data_attributes(traced_data, span)

    monkeypatch.setattr(responses_wrappers, "set_data_attributes", set_data_attributes_waiting_for_other_thread)

    retrieved = []

    def retrieve():
        retrieved.append(openai_client.responses.retrieve(created.id))

    threads = [threading.Thread(target=retrieve) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert [r.status for r in retrieved] == ["completed", "completed"]
    assert len(span_exporter.get_finished_spans()) == 1
    assert len(responses_wrappers.responses) == 0


@pytest.mark.vcr
def test_delayed_in_progress_poll_does_not_restore_entry_after_completion(
    clean_responses_registry, instrument_legacy, monkeypatch, span_exporter: InMemorySpanExporter,
    openai_client: OpenAI, poll_interval,
):
    """A slow in_progress poll that read the entry before another poll completed and
    removed it must not write its stale data back afterwards (#4473)."""
    created = openai_client.responses.create(
        model=_MODEL, input="Say hi.", background=True, max_output_tokens=16
    )
    assert created.status in _PENDING

    delayed_read_entry = threading.Event()
    completion_done = threading.Event()
    original_get_tools_from_kwargs = responses_wrappers.get_tools_from_kwargs

    def get_tools_pausing_delayed_poll(kwargs):
        # Runs after the wrapper has read `responses` and before it writes back.
        if threading.current_thread().name == "delayed-poll":
            delayed_read_entry.set()
            completion_done.wait(timeout=60)
        return original_get_tools_from_kwargs(kwargs)

    monkeypatch.setattr(responses_wrappers, "get_tools_from_kwargs", get_tools_pausing_delayed_poll)

    delayed = []
    delayed_poll = threading.Thread(
        name="delayed-poll",
        target=lambda: delayed.append(openai_client.responses.retrieve(created.id)),
    )
    delayed_poll.start()
    assert delayed_read_entry.wait(timeout=60)
    completed = _poll_until_done(openai_client, created.id, poll_interval)
    completion_done.set()
    delayed_poll.join(timeout=60)

    assert [r.status for r in delayed] in (["queued"], ["in_progress"])
    assert completed.status == "completed"
    assert len(span_exporter.get_finished_spans()) == 1
    assert created.id not in responses_wrappers.responses, "stale in_progress data was restored"


def _make_terminal_response(client, status, poll_interval):
    if status == "incomplete":
        return client.responses.create(
            model=_MODEL, input="Write a long story about the sea.", max_output_tokens=16
        )
    # cancelled: another process cancels the background response this one created, then this one polls it.
    created = client.responses.create(
        model=_MODEL, input="Write a long story about the sea.", background=True, max_output_tokens=1024
    )
    assert created.status in _PENDING
    with _uninstrumented():
        client.responses.cancel(created.id)
    return _poll_until_done(client, created.id, poll_interval)


async def _async_make_terminal_response(client, status, poll_interval):
    if status == "incomplete":
        return await client.responses.create(
            model=_MODEL, input="Write a long story about the sea.", max_output_tokens=16
        )
    created = await client.responses.create(
        model=_MODEL, input="Write a long story about the sea.", background=True, max_output_tokens=1024
    )
    assert created.status in _PENDING
    with _uninstrumented():
        await client.responses.cancel(created.id)
    return await _async_poll_until_done(client, created.id, poll_interval)


@pytest.mark.vcr
@pytest.mark.parametrize("status", ["incomplete", "cancelled"])
def test_terminal_sync_response_is_removed_and_emits_span(
    status, clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter,
    openai_client: OpenAI, poll_interval,
):
    """incomplete, failed and cancelled are terminal too: the entry is freed and a span emitted (#4473)."""
    response = _make_terminal_response(openai_client, status, poll_interval)

    assert response.status == status
    assert len(span_exporter.get_finished_spans()) == 1
    assert len(responses_wrappers.responses) == 0


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["incomplete", "cancelled"])
async def test_terminal_async_response_is_removed_and_emits_span(
    status, clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter,
    async_openai_client: AsyncOpenAI, poll_interval,
):
    """Async counterpart of test_terminal_sync_response_is_removed_and_emits_span (#4473)."""
    response = await _async_make_terminal_response(async_openai_client, status, poll_interval)

    assert response.status == status
    assert len(span_exporter.get_finished_spans()) == 1
    assert len(responses_wrappers.responses) == 0


def _make_failed_response(response_id):
    """Minimal stand-in for an OpenAI `Response` that finished with status "failed".

    Can't be recorded because the API can't be made to fail a response on request.
    A SimpleNamespace rather than a MagicMock: MagicMock invents every attribute that is read
    (e.g. usage.input_tokens_details), which fails TracedData validation; the wrapper swallows
    that and returns early, so a test could pass without exercising anything. usage=None and
    output=[] likewise keep the real SDK types out of TracedData.
    """
    return types.SimpleNamespace(
        id=response_id,
        status="failed",
        model="gpt-4.1-mini-2025-04-14",
        usage=None,
        output=[],
        output_text="",
        service_tier=None,
        incomplete_details=None,
    )


def test_failed_sync_response_is_removed_and_emits_span(
    clean_responses_registry,
    span_exporter: InMemorySpanExporter, tracer_provider: TracerProvider
):
    """failed is terminal too: the entry is freed and a span emitted (#4473)."""
    tracer = tracer_provider.get_tracer(__name__)
    failed_response = _make_failed_response("resp_sync_failed")

    responses_get_or_create_wrapper(tracer)(
        lambda *a, **kw: failed_response, None, (), {"model": _MODEL, "input": "hi"}
    )

    assert len(span_exporter.get_finished_spans()) == 1
    assert len(responses_wrappers.responses) == 0


@pytest.mark.asyncio
async def test_failed_async_response_is_removed_and_emits_span(
    clean_responses_registry,
    span_exporter: InMemorySpanExporter, tracer_provider: TracerProvider
):
    """Async counterpart of test_failed_sync_response_is_removed_and_emits_span (#4473)."""
    tracer = tracer_provider.get_tracer(__name__)
    failed_response = _make_failed_response("resp_async_failed")

    async def wrapped(*args, **kwargs):
        return failed_response

    await async_responses_get_or_create_wrapper(tracer)(
        wrapped, None, (), {"model": _MODEL, "input": "hi"}
    )

    assert len(span_exporter.get_finished_spans()) == 1
    assert len(responses_wrappers.responses) == 0


@pytest.mark.vcr
def test_incomplete_streaming_response_is_removed_from_responses_dict(
    clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """A stream ending in response.incomplete must not leave an entry in `responses` (#4473)."""
    events = list(openai_client.responses.create(
        model=_MODEL, input="Write a long story about the sea.", max_output_tokens=16, stream=True
    ))

    assert events[-1].type == "response.incomplete"
    assert any(event.type == "response.output_text.delta" for event in events)
    assert len(span_exporter.get_finished_spans()) == 1
    assert len(responses_wrappers.responses) == 0


@pytest.mark.vcr
def test_retrieve_after_cancel_does_not_restore_entry_or_emit_second_span(
    clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """cancel() emits the span and frees the entry; a later retrieve() returning cancelled
    must not write the entry back or emit a second span (#4473)."""
    created = openai_client.responses.create(
        model=_MODEL, input="Write a long story about the sea.", background=True, max_output_tokens=1024
    )
    assert created.status in _PENDING
    cancelled = openai_client.responses.cancel(created.id)
    assert cancelled.status == "cancelled"

    retrieved = openai_client.responses.retrieve(created.id)

    assert retrieved.status == "cancelled"
    assert len(span_exporter.get_finished_spans()) == 1
    assert len(responses_wrappers.responses) == 0


@pytest.mark.vcr
def test_non_background_stream_left_early_is_removed_from_responses_dict(
    clean_responses_registry, instrument_legacy, span_exporter: InMemorySpanExporter, openai_client: OpenAI
):
    """Leaving a non-background stream early must not keep its in_progress entry: only
    background=True responses can be retrieved later to merge the original request (#4473)."""
    with openai_client.responses.create(model=_MODEL, input="Say hi.", stream=True) as stream:
        for first in stream:
            break

    assert first.type == "response.created"
    assert first.response.status == "in_progress"
    assert len(span_exporter.get_finished_spans()) == 1
    assert len(responses_wrappers.responses) == 0


def test_responses_input_tool_call_id_matches_tool_call_response():
    """A function_call replayed in the input keeps the call_id that its function_call_output refers to."""
    from opentelemetry.instrumentation.openai.v1.responses_wrappers import (
        TracedData,
        _set_responses_json_messages,
    )
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    traced_data = TracedData(
        start_time=time.time_ns(),
        response_id="resp_1",
        input=[
            {"type": "message", "role": "user", "content": "What's the weather in London?"},
            {
                "type": "function_call",
                "id": "fc_685ff89422ec819a977b2ea385bc9b6601c537ddeff5c2a2",
                "call_id": "call_tYDv1bhtioyX33juEGDY4D6H",
                "name": "get_weather",
                "arguments": '{"location":"London"}',
            },
            {"type": "function_call_output", "call_id": "call_tYDv1bhtioyX33juEGDY4D6H", "output": "15C"},
        ],
    )

    with provider.get_tracer(__name__).start_as_current_span("openai.response") as span:
        _set_responses_json_messages(traced_data, span)

    input_messages = get_input_messages(exporter.get_finished_spans()[0])
    tool_call = input_messages[1]["parts"][0]
    tool_call_response = input_messages[2]["parts"][0]
    assert tool_call["id"] == tool_call_response["id"] == "call_tYDv1bhtioyX33juEGDY4D6H"
