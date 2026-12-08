"""The client wrapper must honor the instrumentation suppression keys (#4808)."""

import pytest
from mcp.types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ClientRequest,
    TextContent,
)
from opentelemetry import context
from opentelemetry.instrumentation.mcp import McpInstrumentor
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
