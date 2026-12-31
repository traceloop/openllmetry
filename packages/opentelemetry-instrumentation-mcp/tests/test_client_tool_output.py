"""The client tool span records every content block of a tools/call result.

The client used to keep only ``content[0]`` in ``traceloop.entity.output``, so a
tool returning several blocks lost all but the first on the client span while the
server span recorded them all. One block keeps the ``{"result": <item>}`` format;
two or more become ``{"result": [<item>, ...]}`` in order.
"""

import json

from fastmcp import Client, FastMCP
from mcp.types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    EmbeddedResource,
    TextContent,
    TextResourceContents,
)
from opentelemetry.instrumentation.mcp import McpInstrumentor
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.trace import StatusCode

BLOCKS = ["alpha-block", "omega-block"]


def _server() -> FastMCP:
    """A server with a two-block tool and a single-block tool."""
    server = FastMCP("multi-content-server")

    @server.tool()
    async def two_blocks() -> list[TextContent]:
        """Return two text blocks."""
        return [TextContent(type="text", text=text) for text in BLOCKS]

    @server.tool()
    async def one_block() -> str:
        """Return a single text block."""
        return "only-block"

    return server


def _tool_span(span_exporter, name):
    """The client-side tool span: the server's one carries the server's workflow name."""
    spans = [
        s
        for s in span_exporter.get_finished_spans()
        if s.name == f"{name}.tool"
        and SpanAttributes.TRACELOOP_WORKFLOW_NAME not in (s.attributes or {})
    ]
    assert len(spans) == 1, [s.name for s in span_exporter.get_finished_spans()]
    return spans[0]


async def test_client_tool_span_records_every_content_block(span_exporter, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")

    async with Client(_server()) as client:
        result = await client.call_tool("two_blocks", {})

    assert [block.text for block in result.content] == BLOCKS
    span = _tool_span(span_exporter, "two_blocks")
    assert span.status.status_code is StatusCode.UNSET
    output = json.loads(span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT])
    assert output == {"result": BLOCKS}


async def test_client_tool_span_single_block_keeps_result_format(span_exporter, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")

    async with Client(_server()) as client:
        await client.call_tool("one_block", {})

    span = _tool_span(span_exporter, "one_block")
    assert span.status.status_code is StatusCode.UNSET
    output = json.loads(span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT])
    assert output == {"result": "only-block"}


async def test_multi_block_output_suppressed_when_content_capture_off(
    span_exporter, monkeypatch
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    async with Client(_server()) as client:
        await client.call_tool("two_blocks", {})

    span = _tool_span(span_exporter, "two_blocks")
    assert span.status.status_code is StatusCode.UNSET
    for recorded in span_exporter.get_finished_spans():
        texts = [str(v) for v in (recorded.attributes or {}).values()]
        texts.extend(
            str(v) for event in recorded.events for v in (event.attributes or {}).values()
        )
        for block in BLOCKS:
            assert all(block not in text for text in texts)


async def test_error_result_output_records_every_content_block(
    tracer_provider, span_exporter, monkeypatch
):
    """An isError result goes through the same branch as a successful one."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    result = CallToolResult(
        content=[TextContent(type="text", text=text) for text in BLOCKS], isError=True
    )
    request = CallToolRequest(params=CallToolRequestParams(name="two_blocks", arguments={}))

    async def wrapped(*args, **kwargs):
        return result

    returned = await McpInstrumentor().patch_mcp_client(tracer_provider.get_tracer(__name__))(
        wrapped, None, (), {"request": request}
    )

    assert returned is result
    span = span_exporter.get_finished_spans()[0]
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "tool_error"
    output = json.loads(span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT])
    assert output == {"result": BLOCKS, "is_error": True}


async def test_text_and_embedded_resource_output_is_json(span_exporter, monkeypatch):
    """A nested pydantic block (EmbeddedResource) must not turn the output into a repr."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    server = FastMCP("mixed-content-server")

    @server.tool()
    async def text_and_resource() -> list[TextContent | EmbeddedResource]:
        """Return a text block followed by an embedded resource."""
        return [
            TextContent(type="text", text="hi"),
            EmbeddedResource(
                type="resource",
                resource=TextResourceContents(
                    uri="file:///notes.txt", mimeType="text/plain", text="resource-body"
                ),
            ),
        ]

    async with Client(server) as client:
        await client.call_tool("text_and_resource", {})

    span = _tool_span(span_exporter, "text_and_resource")
    output = json.loads(span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT])
    assert output["result"][0] == "hi"
    resource = output["result"][1]
    assert resource["type"] == "resource"
    assert resource["resource"]["uri"] == "file:///notes.txt"
    assert resource["resource"]["text"] == "resource-body"
