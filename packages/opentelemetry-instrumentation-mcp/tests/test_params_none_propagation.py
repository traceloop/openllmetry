"""Trace context must reach the wire for requests sent with ``params=None`` (#4809)."""

import pytest
from mcp.types import (
    ClientRequest,
    ListToolsRequest,
    PaginatedRequestParams,
    PingRequest,
    RequestParams,
)
from opentelemetry.instrumentation.mcp import McpInstrumentor
from opentelemetry.trace import NoOpTracer


async def _wrapped(*args, **kwargs):
    return None


def _wire(request):
    return request.root.model_dump(by_alias=True, exclude_none=True)


@pytest.mark.asyncio
async def test_ping_without_params_propagates_context(tracer_provider):
    tracer = tracer_provider.get_tracer(__name__)
    send_request = McpInstrumentor().patch_mcp_client(tracer)
    request = ClientRequest(PingRequest())

    with tracer.start_as_current_span("caller"):
        await send_request(_wrapped, None, (request,), {})

    assert isinstance(request.root.params, RequestParams)
    assert _wire(request)["params"]["_meta"]["traceparent"]


@pytest.mark.asyncio
async def test_list_tools_without_params_propagates_context(tracer_provider):
    tracer = tracer_provider.get_tracer(__name__)
    send_request = McpInstrumentor().patch_mcp_client(tracer)
    request = ClientRequest(ListToolsRequest(params=None))

    with tracer.start_as_current_span("caller"):
        await send_request(_wrapped, None, (request,), {})

    assert isinstance(request.root.params, PaginatedRequestParams)
    assert _wire(request)["params"]["_meta"]["traceparent"]


@pytest.mark.asyncio
async def test_without_span_context_the_request_stays_unchanged():
    send_request = McpInstrumentor().patch_mcp_client(NoOpTracer())
    request = ClientRequest(ListToolsRequest(params=None))

    await send_request(_wrapped, None, (request,), {})

    assert request.root.params is None
    assert "params" not in _wire(request)
