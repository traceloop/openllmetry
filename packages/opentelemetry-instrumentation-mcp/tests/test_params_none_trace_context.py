"""Regression tests for issue #4809: trace propagation when params=None."""

from mcp.types import (
    ClientRequest,
    ListToolsRequest,
    PaginatedRequestParams,
    PingRequest,
    RequestParams,
)
from opentelemetry.instrumentation.mcp import McpInstrumentor
from opentelemetry.trace import NoOpTracer


async def _fake_send(*args, **kwargs):
    return None


async def test_ping_request_without_params_gets_trace_context(tracer_provider):
    tracer = tracer_provider.get_tracer(__name__)
    send_request = McpInstrumentor().patch_mcp_client(tracer)
    request = ClientRequest(PingRequest())

    with tracer.start_as_current_span("caller"):
        await send_request(_fake_send, None, (request,), {})

    assert isinstance(request.root.params, RequestParams)
    dumped = request.model_dump(by_alias=True, exclude_none=True)
    assert dumped["method"] == "ping"
    assert dumped["params"]["_meta"]["traceparent"].startswith("00-")


async def test_list_tools_without_params_gets_paginated_params_with_trace_context(
    tracer_provider,
):
    tracer = tracer_provider.get_tracer(__name__)
    send_request = McpInstrumentor().patch_mcp_client(tracer)
    request = ClientRequest(ListToolsRequest(params=None))

    with tracer.start_as_current_span("caller"):
        await send_request(_fake_send, None, (request,), {})

    assert isinstance(request.root.params, PaginatedRequestParams)
    dumped = request.model_dump(by_alias=True, exclude_none=True)
    assert dumped["method"] == "tools/list"
    assert dumped["params"]["_meta"]["traceparent"].startswith("00-")


async def test_params_none_left_unchanged_without_trace_context():
    send_request = McpInstrumentor().patch_mcp_client(NoOpTracer())
    ping = ClientRequest(PingRequest())
    list_tools = ClientRequest(ListToolsRequest(params=None))

    await send_request(_fake_send, None, (ping,), {})
    await send_request(_fake_send, None, (list_tools,), {})

    assert ping.root.params is None
    assert list_tools.root.params is None
    assert ping.model_dump(by_alias=True, exclude_none=True) == {"method": "ping"}
    assert list_tools.model_dump(by_alias=True, exclude_none=True) == {
        "method": "tools/list"
    }
