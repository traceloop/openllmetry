"""Tests for OpenTelemetry MCP and GenAI semantic conventions."""

from types import SimpleNamespace

import pytest
from fastmcp import Client, Context, FastMCP
from mcp.types import CreateMessageResult, TextContent
from opentelemetry.instrumentation.mcp import McpInstrumentor
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_OPERATION_NAME,
    GEN_AI_PROMPT_NAME,
    GEN_AI_TOOL_NAME,
)
from opentelemetry.semconv._incubating.attributes.mcp_attributes import (
    MCP_METHOD_NAME,
    MCP_PROTOCOL_VERSION,
    MCP_RESOURCE_URI,
)


def _all_recorded_text(span_exporter) -> str:
    chunks = []
    for span in span_exporter.get_finished_spans():
        sources = [span.attributes or {}]
        sources.extend(event.attributes or {} for event in span.events)
        for attributes in sources:
            for value in attributes.values():
                if isinstance(value, (list, tuple)):
                    chunks.extend(str(item) for item in value)
                else:
                    chunks.append(str(value))
        if span.status is not None and span.status.description:
            chunks.append(span.status.description)
    return "\n".join(chunks)


@pytest.mark.parametrize("trace_content", ["false", "true"])
async def test_upstream_semconv_attributes_and_content_modes(span_exporter, monkeypatch, trace_content: str) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", trace_content)

    tool_secret = "SECRET-TOOL-INPUT-11"
    tool_output_secret = "SECRET-TOOL-OUTPUT-22"
    resource_secret = "SECRET-RESOURCE-BODY-33"
    prompt_arg_secret = "SECRET-PROMPT-ARG-44"
    prompt_body_secret = "SECRET-PROMPT-BODY-55"
    sampling_secret = "SECRET-SAMPLING-PROMPT-66"

    server = FastMCP("semconv-server")

    @server.tool()
    async def summarize_note(note: str, ctx: Context) -> str:
        await ctx.sample(messages=f"{sampling_secret}:{note}")
        return tool_output_secret

    @server.resource("config://app/settings")
    def read_settings() -> str:
        return resource_secret

    @server.prompt()
    def review_pr(repo: str) -> str:
        return f"{prompt_body_secret}:{repo}"

    async def sampling_handler(messages, params, req_ctx):
        return CreateMessageResult(
            role="assistant",
            content=TextContent(type="text", text="sampled-ok"),
            model="claude-sonnet-4-5",
            stopReason="endTurn",
        )

    async with Client(server, sampling_handler=sampling_handler) as client:
        await client.list_tools()
        await client.call_tool("summarize_note", {"note": tool_secret})
        await client.read_resource("config://app/settings")
        await client.get_prompt("review_pr", {"repo": prompt_arg_secret})

    spans = span_exporter.get_finished_spans()
    assert not any(s.name.endswith(".mcp.callback") for s in spans)

    init_span = next(s for s in spans if s.name == "initialize.mcp")
    assert init_span.attributes[MCP_METHOD_NAME] == "initialize"
    assert init_span.attributes[MCP_PROTOCOL_VERSION]

    tools_list_span = next(s for s in spans if s.name == "tools/list.mcp")
    assert tools_list_span.attributes[MCP_METHOD_NAME] == "tools/list"

    tool_spans = [s for s in spans if s.name == "summarize_note.tool"]
    assert len(tool_spans) == 2  # client + FastMCP server
    for tool_span in tool_spans:
        assert tool_span.attributes[MCP_METHOD_NAME] == "tools/call"
        assert tool_span.attributes[GEN_AI_OPERATION_NAME] == "execute_tool"
        assert tool_span.attributes[GEN_AI_TOOL_NAME] == "summarize_note"

    server_mcp_span = next(s for s in spans if s.name == "mcp.server")
    assert server_mcp_span.attributes[MCP_METHOD_NAME] == "tools/call"
    assert server_mcp_span.attributes[GEN_AI_OPERATION_NAME] == "execute_tool"
    assert server_mcp_span.attributes[GEN_AI_TOOL_NAME] == "summarize_note"

    resource_span = next(s for s in spans if s.name == "resources/read.mcp")
    assert resource_span.attributes[MCP_METHOD_NAME] == "resources/read"
    assert resource_span.attributes[MCP_RESOURCE_URI] == "config://app/settings"

    prompt_span = next(s for s in spans if s.name == "prompts/get.mcp")
    assert prompt_span.attributes[MCP_METHOD_NAME] == "prompts/get"
    assert prompt_span.attributes[GEN_AI_PROMPT_NAME] == "review_pr"

    sampling_span = next(s for s in spans if s.name == "sampling/createMessage.mcp")
    assert sampling_span.attributes[MCP_METHOD_NAME] == "sampling/createMessage"
    assert GEN_AI_OPERATION_NAME not in sampling_span.attributes

    recorded = _all_recorded_text(span_exporter)
    secrets = (
        tool_secret,
        tool_output_secret,
        resource_secret,
        prompt_arg_secret,
        prompt_body_secret,
        sampling_secret,
    )
    if trace_content == "false":
        for secret in secrets:
            assert secret not in recorded
    else:
        for secret in secrets:
            assert secret in recorded


@pytest.mark.parametrize("method", ["resources/subscribe", "resources/unsubscribe"])
async def test_resource_subscription_uri_semconv(span_exporter, tracer_provider, monkeypatch, method: str) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    tracer = tracer_provider.get_tracer(__name__)
    req = SimpleNamespace(
        root=SimpleNamespace(
            method=method,
            params=SimpleNamespace(uri="file:///var/log/app.log", meta=None),
        )
    )

    async def _ok(*args, **kwargs):
        return SimpleNamespace()

    await McpInstrumentor().patch_mcp_client(tracer)(_ok, None, (req,), {})

    span = next(s for s in span_exporter.get_finished_spans() if s.name == f"{method}.mcp")
    assert span.attributes[MCP_METHOD_NAME] == method
    assert span.attributes[MCP_RESOURCE_URI] == "file:///var/log/app.log"


async def test_semconv_handles_missing_name_gracefully(span_exporter, tracer_provider, monkeypatch) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    tracer = tracer_provider.get_tracer(__name__)
    req = SimpleNamespace(
        root=SimpleNamespace(
            method="tools/call",
            params=SimpleNamespace(arguments={"k": "v"}, meta=None),
        )
    )

    async def _ok(*args, **kwargs):
        return SimpleNamespace(content=[TextContent(type="text", text="done")])

    await McpInstrumentor().patch_mcp_client(tracer)(_ok, None, (req,), {})

    span = next(s for s in span_exporter.get_finished_spans() if s.name == "tools/call.tool")
    assert span.attributes[MCP_METHOD_NAME] == "tools/call"
    assert span.attributes[GEN_AI_OPERATION_NAME] == "execute_tool"
    assert GEN_AI_TOOL_NAME not in span.attributes


@pytest.mark.parametrize("trace_content", ["false", "true"])
@pytest.mark.parametrize(
    "raw_uri,expected_uri",
    [
        (
            "https://alice:s3cr3t@api.example.com:8443/v1/item?token=tok123&sig=xyz#frag",
            "https://api.example.com:8443/v1/item",
        ),
        (
            "http://admin:pw@[::1]:8080/logs?auth=abc",
            "http://[::1]:8080/logs",
        ),
        (
            "custom://apikey@storage.internal/bucket/doc",
            "custom://storage.internal/bucket/doc",
        ),
        (
            "urn:item@v1?tok=secret",
            "urn:item@v1",
        ),
    ],
)
async def test_resource_uri_strips_credentials_and_query_in_all_modes(
    span_exporter,
    tracer_provider,
    monkeypatch,
    trace_content: str,
    raw_uri: str,
    expected_uri: str,
) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", trace_content)
    tracer = tracer_provider.get_tracer(__name__)
    req = SimpleNamespace(
        root=SimpleNamespace(
            method="resources/read",
            params=SimpleNamespace(uri=raw_uri, meta=None),
        )
    )

    async def _ok(*args, **kwargs):
        return SimpleNamespace()

    await McpInstrumentor().patch_mcp_client(tracer)(_ok, None, (req,), {})

    span = next(s for s in span_exporter.get_finished_spans() if s.name == "resources/read.mcp")
    assert span.attributes[MCP_RESOURCE_URI] == expected_uri
    for leaked in ("s3cr3t", "tok123", "auth=abc", "apikey@", "tok=secret"):
        assert leaked not in span.attributes[MCP_RESOURCE_URI]
    if trace_content == "false":
        recorded = _all_recorded_text(span_exporter)
        for leaked in ("s3cr3t", "tok123", "auth=abc", "apikey", "tok=secret"):
            assert leaked not in recorded


async def test_malformed_resource_uri_is_omitted_without_failing_call(
    span_exporter, tracer_provider, monkeypatch
) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    tracer = tracer_provider.get_tracer(__name__)
    req = SimpleNamespace(
        root=SimpleNamespace(
            method="resources/read",
            params=SimpleNamespace(uri="https://user:secret@host:badport/path", meta=None),
        )
    )

    async def _ok(*args, **kwargs):
        return SimpleNamespace()

    await McpInstrumentor().patch_mcp_client(tracer)(_ok, None, (req,), {})

    span = next(s for s in span_exporter.get_finished_spans() if s.name == "resources/read.mcp")
    assert span.attributes[MCP_METHOD_NAME] == "resources/read"
    assert MCP_RESOURCE_URI not in span.attributes
    assert "secret" not in _all_recorded_text(span_exporter)
