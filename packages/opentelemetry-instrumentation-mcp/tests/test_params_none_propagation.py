"""Trace context must reach the wire for requests sent with ``params=None`` (#4809)."""

import pytest
from mcp.types import (
    ClientRequest,
    ListPromptsRequest,
    ListResourcesRequest,
    ListResourceTemplatesRequest,
    ListRootsRequest,
    ListToolsRequest,
    ServerRequest,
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


@pytest.mark.parametrize(
    "wrapper, model, expected",
    [
        (ClientRequest, PingRequest, RequestParams),
        (ClientRequest, ListToolsRequest, PaginatedRequestParams),
        (ClientRequest, ListPromptsRequest, PaginatedRequestParams),
        (ClientRequest, ListResourcesRequest, PaginatedRequestParams),
        (ClientRequest, ListResourceTemplatesRequest, PaginatedRequestParams),
        (ServerRequest, ListRootsRequest, RequestParams),
    ],
)
@pytest.mark.asyncio
async def test_without_params_propagates_context(tracer_provider, wrapper, model, expected):
    tracer = tracer_provider.get_tracer(__name__)
    send_request = McpInstrumentor().patch_mcp_client(tracer)
    request = wrapper(model(params=None))

    with tracer.start_as_current_span("caller"):
        await send_request(_wrapped, None, (request,), {})

    assert type(request.root.params) is expected
    assert _wire(request)["params"]["_meta"]["traceparent"]


@pytest.mark.asyncio
async def test_failed_meta_creation_keeps_params_absent(tracer_provider, monkeypatch):
    tracer = tracer_provider.get_tracer(__name__)
    send_request = McpInstrumentor().patch_mcp_client(tracer)
    request = ClientRequest(PingRequest())

    def fail():
        raise RuntimeError("cannot create metadata")

    monkeypatch.setattr(RequestParams, "Meta", fail)
    with tracer.start_as_current_span("caller"):
        await send_request(_wrapped, None, (request,), {})

    assert request.root.params is None
    assert "params" not in _wire(request)


@pytest.mark.asyncio
async def test_without_span_context_the_request_stays_unchanged():
    send_request = McpInstrumentor().patch_mcp_client(NoOpTracer())
    request = ClientRequest(ListToolsRequest(params=None))

    await send_request(_wrapped, None, (request,), {})

    assert request.root.params is None
    assert "params" not in _wire(request)
