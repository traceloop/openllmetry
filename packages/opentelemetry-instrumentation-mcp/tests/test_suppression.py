"""The client wrapper must honor the instrumentation suppression keys (#4808)."""

import anyio
import pytest
from mcp.shared.message import SessionMessage
from mcp.types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ClientRequest,
    JSONRPCMessage,
    JSONRPCRequest,
    TextContent,
)
from opentelemetry import context
from opentelemetry.instrumentation.mcp import McpInstrumentor
from opentelemetry.instrumentation.mcp.instrumentation import InstrumentedStreamWriter
from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.semconv_ai import SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY


async def _wrapped(*args, **kwargs):
    return CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)


def _request():
    return ClientRequest(
        CallToolRequest(params=CallToolRequestParams(name="mytool", arguments={}))
    )


@pytest.mark.parametrize(
    "key",
    [_SUPPRESS_INSTRUMENTATION_KEY, SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY],
)
@pytest.mark.asyncio
async def test_suppression_skips_span_and_propagation(
    tracer_provider, span_exporter, key
):
    span_exporter.clear()
    tracer = tracer_provider.get_tracer(__name__)
    send_request = McpInstrumentor().patch_mcp_client(tracer)
    request = _request()

    with tracer.start_as_current_span("caller"):
        token = context.attach(context.set_value(key, True))
        try:
            await send_request(_wrapped, None, (request,), {})
        finally:
            context.detach(token)

    assert [s.name for s in span_exporter.get_finished_spans()] == ["caller"]
    meta = request.root.params.meta
    assert meta is None or not getattr(meta, "traceparent", None)


@pytest.mark.asyncio
async def test_without_suppression_the_call_is_traced_and_propagated(
    tracer_provider, span_exporter
):
    span_exporter.clear()
    tracer = tracer_provider.get_tracer(__name__)
    send_request = McpInstrumentor().patch_mcp_client(tracer)
    request = _request()

    with tracer.start_as_current_span("caller"):
        await send_request(_wrapped, None, (request,), {})

    assert "mytool.tool" in [s.name for s in span_exporter.get_finished_spans()]
    assert getattr(request.root.params.meta, "traceparent", None)


@pytest.mark.parametrize(
    "key",
    [_SUPPRESS_INSTRUMENTATION_KEY, SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY],
)
@pytest.mark.asyncio
async def test_suppressed_writer_forwards_serialized_request(tracer_provider, span_exporter, key):
    span_exporter.clear()
    tracer = tracer_provider.get_tracer(__name__)
    send, recv = anyio.create_memory_object_stream(1)
    writer = InstrumentedStreamWriter(send, tracer)
    request = _request()
    send_request = McpInstrumentor().patch_mcp_client(tracer)

    with tracer.start_as_current_span("caller"):
        token = context.attach(context.set_value(key, True))
        try:
            await send_request(_wrapped, None, (request,), {})
            payload = request.root.model_dump(by_alias=True, mode="json", exclude_none=True)
            rpc = JSONRPCRequest(jsonrpc="2.0", id=1, **payload)
            message = SessionMessage(JSONRPCMessage(rpc))
            async with send, recv:
                await writer.send(message)
                delivered = recv.receive_nowait()
        finally:
            context.detach(token)

    assert delivered is message
    assert "_meta" not in delivered.message.root.params
    assert [s.name for s in span_exporter.get_finished_spans()] == ["caller"]


@pytest.mark.parametrize(
    "key",
    [_SUPPRESS_INSTRUMENTATION_KEY, SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY],
)
@pytest.mark.asyncio
async def test_suppressed_session_does_not_open_span(tracer_provider, span_exporter, key):
    class Client:
        pass

    async def connect():
        return client

    span_exporter.clear()
    client = Client()
    tracer = tracer_provider.get_tracer(__name__)
    instrumentor = McpInstrumentor()
    enter = instrumentor._fastmcp_client_enter_wrapper(tracer)
    exit_session = instrumentor._fastmcp_client_exit_wrapper(tracer)
    token = context.attach(context.set_value(key, True))
    try:
        assert await enter(connect, client, (), {}) is client
        await exit_session(connect, client, (), {})
    finally:
        context.detach(token)
    assert not span_exporter.get_finished_spans()

    # An inner suppressed entry must not end the outer session on exit.
    await enter(connect, client, (), {})
    try:
        token = context.attach(context.set_value(key, True))
        try:
            await enter(connect, client, (), {})
            await exit_session(connect, client, (), {})
        finally:
            context.detach(token)
        assert not span_exporter.get_finished_spans()
    finally:
        await exit_session(connect, client, (), {})
    assert [s.name for s in span_exporter.get_finished_spans()] == ["mcp.client.session"]
