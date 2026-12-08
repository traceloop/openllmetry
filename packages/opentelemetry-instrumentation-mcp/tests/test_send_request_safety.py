"""A failure inside tracing must never change the outcome of the traced call (issue #4463).

``BaseSession.send_request`` returns the RPC result, so the client wrapper's return
value is load-bearing. These tests pin that invariant from both ends: the span
lifecycle (``guarded_span``) cannot break the call, and the wrapper returns the MCP
result it received -- or raises the RPC's own exception -- whatever the
instrumentation does.

Driven directly rather than through a server where possible: the wrapper under test
is what ``McpInstrumentor.patch_mcp_client`` returns, so a fake ``wrapped`` is the
only way to make the instrumentation fail on demand without a real transport.
"""

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest
from mcp.types import (
    AudioContent,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    JSONRPCMessage,
    JSONRPCResponse,
    TextContent,
    TextResourceContents,
)
from opentelemetry.instrumentation.mcp import McpInstrumentor
from opentelemetry.instrumentation.mcp import instrumentation as instrumentation_module
from opentelemetry.instrumentation.mcp.instrumentation import InstrumentedStreamWriter
from opentelemetry.instrumentation.mcp.utils import Config, guarded_span
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.trace import INVALID_SPAN, NoOpTracer, StatusCode

logger = logging.getLogger(__name__)


def _request(method="tools/call", meta=None):
    """Stands in for a ClientRequest: the wrapper only reads .root.method/.params."""
    params = SimpleNamespace(name="mytool", arguments={"a": 1}, meta=meta)
    return SimpleNamespace(root=SimpleNamespace(method=method, params=params))


def _instrumentation_records(caplog):
    """Only this package's own log records: another library's warning is not ours."""
    return [r for r in caplog.records if r.name.startswith("opentelemetry.instrumentation.mcp")]


def _returning(result):
    async def wrapped(*args, **kwargs):
        return result

    return wrapped


def _raising(exc):
    async def wrapped(*args, **kwargs):
        raise exc

    return wrapped


def _ok_result():
    return CallToolResult(content=[TextContent(type="text", text="ok")], isError=False)


def test_guarded_span_yields_a_real_span(tracer_provider, span_exporter):
    span_exporter.clear()
    with guarded_span(logger, "test", tracer_provider.get_tracer(__name__), "s") as span:
        assert span is not INVALID_SPAN
        span.set_attribute("k", "v")
    spans = span_exporter.get_finished_spans()
    assert [s.name for s in spans] == ["s"]
    assert spans[0].attributes["k"] == "v"


def test_guarded_span_yields_invalid_span_when_the_tracer_fails(broken_tracer, caplog):
    with caplog.at_level(logging.DEBUG):
        with guarded_span(logger, "test", broken_tracer, "s") as span:
            assert span is INVALID_SPAN
            span.set_attribute("k", "v")  # must not raise
    assert "tracer exploded" in caplog.text


def test_guarded_span_swallows_a_span_end_failure(end_raises):
    with guarded_span(logger, "test", end_raises, "s") as span:
        span.set_attribute("k", "v")
    # no exception escapes the with-block


def test_guarded_span_ends_the_span_when_the_body_raises(tracer_provider, span_exporter):
    span_exporter.clear()
    with pytest.raises(ValueError, match="body failed"):
        with guarded_span(logger, "test", tracer_provider.get_tracer(__name__), "s"):
            raise ValueError("body failed")
    assert len(span_exporter.get_finished_spans()) == 1


async def test_guarded_span_lets_cancellation_unwind(tracer_provider, span_exporter):
    """Only Exception is ever swallowed: a cancellation has to keep unwinding."""
    span_exporter.clear()
    with pytest.raises(asyncio.CancelledError):
        with guarded_span(logger, "test", tracer_provider.get_tracer(__name__), "s"):
            raise asyncio.CancelledError()
    assert len(span_exporter.get_finished_spans()) == 1


@pytest.mark.parametrize(
    "result",
    [
        CallToolResult(
            content=[ImageContent(type="image", data="aGk=", mimeType="image/png")], isError=True
        ),
        CallToolResult(content=[], isError=True),
        CallToolResult(
            content=[AudioContent(type="audio", data="aGk=", mimeType="audio/wav")],
            isError=True,
        ),
        CallToolResult(
            content=[
                EmbeddedResource(
                    type="resource",
                    resource=TextResourceContents(uri="file:///x.txt", text="hi"),
                )
            ],
            isError=True,
        ),
    ],
    ids=["image", "empty-content", "audio", "embedded-resource"],
)
async def test_error_result_without_text_is_returned_to_the_caller(
    result, tracer_provider, span_exporter
):
    """Only TextContent carries .text, and every one of these is a valid MCP error result."""
    instrumentor = McpInstrumentor()
    returned = await instrumentor.patch_mcp_client(tracer_provider.get_tracer(__name__))(
        _returning(result), None, (_request(),), {}
    )
    assert returned is result
    span = span_exporter.get_finished_spans()[0]
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "tool_error"


async def test_text_error_result_still_carries_the_server_message(tracer_provider, span_exporter):
    """The getattr rewrite must not cost the server's error text.

    test_error_type.py::test_tool_error_sets_error_type_on_client_span already drives this
    branch through a real FastMCP client, but asserts only on error.type; this pins the
    status description, which is the part the rewrite touches.
    """
    result = CallToolResult(content=[TextContent(type="text", text="boom")], isError=True)
    instrumentor = McpInstrumentor()
    await instrumentor.patch_mcp_client(tracer_provider.get_tracer(__name__))(
        _returning(result), None, (_request(),), {}
    )
    span = span_exporter.get_finished_spans()[0]
    assert "boom" in span.status.description


async def test_broken_tracer_still_issues_the_call_and_returns_the_result(broken_tracer):
    result = _ok_result()
    instrumentor = McpInstrumentor()
    returned = await instrumentor.patch_mcp_client(broken_tracer)(
        _returning(result), None, (_request(),), {}
    )
    assert returned is result


async def test_span_end_failure_still_returns_the_result(end_raises):
    result = _ok_result()
    instrumentor = McpInstrumentor()
    returned = await instrumentor.patch_mcp_client(end_raises)(
        _returning(result), None, (_request(),), {}
    )
    assert returned is result


async def test_rpc_failure_reaches_the_caller(tracer_provider, span_exporter):
    instrumentor = McpInstrumentor()
    with pytest.raises(RuntimeError, match="transport died"):
        await instrumentor.patch_mcp_client(tracer_provider.get_tracer(__name__))(
            _raising(RuntimeError("transport died")), None, (_request(),), {}
        )
    assert span_exporter.get_finished_spans()[0].status.status_code is StatusCode.ERROR


async def test_rpc_failure_survives_a_span_end_failure(end_raises):
    """An instrumentation failure must never replace the traced call's own failure."""
    instrumentor = McpInstrumentor()
    with pytest.raises(RuntimeError, match="transport died"):
        await instrumentor.patch_mcp_client(end_raises)(
            _raising(RuntimeError("transport died")), None, (_request(),), {}
        )


async def test_rpc_failure_survives_a_record_failure(
    tracer_provider, span_exporter, record_raises, caplog
):
    """The record guard, on the client path: recording the RPC's failure may not replace it.

    Both failures are RuntimeErrors, so the match is what tells them apart -- the
    caller must still see the transport's, never the instrumentation's.
    """
    instrumentor = McpInstrumentor()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match="transport died"):
            await instrumentor.patch_mcp_client(tracer_provider.get_tracer(__name__))(
                _raising(RuntimeError("transport died")), None, (_request(),), {}
            )
    assert "record_error exploded" in caplog.text
    assert len(span_exporter.get_finished_spans()) == 1, "the span must still be ended"


async def test_non_tool_method_result_is_returned(tracer_provider):
    result = SimpleNamespace(tools=[])
    instrumentor = McpInstrumentor()
    returned = await instrumentor.patch_mcp_client(tracer_provider.get_tracer(__name__))(
        _returning(result), None, (_request(method="tools/list"),), {}
    )
    assert returned is result


async def test_tool_call_with_meta_and_no_span_returns_the_result():
    """inject() writes no traceparent with no valid span current -- the KeyError path.

    The client span is current at injection time, so "no span" needs a tracer that
    produces none: with a no-op tracer the current span is INVALID_SPAN.
    """
    result = _ok_result()
    meta = SimpleNamespace(traceparent=None)
    request = _request(meta=meta)
    instrumentor = McpInstrumentor()
    returned = await instrumentor.patch_mcp_client(NoOpTracer())(
        _returning(result), None, (request,), {}
    )
    assert returned is result
    assert meta.traceparent is None


async def test_meta_is_still_injected_under_an_active_span(tracer_provider):
    """The crash fix must not disable trace-context propagation."""
    result = _ok_result()
    meta = SimpleNamespace(traceparent=None)
    request = _request(meta=meta)
    tracer = tracer_provider.get_tracer(__name__)
    instrumentor = McpInstrumentor()
    with tracer.start_as_current_span("caller"):
        await instrumentor.patch_mcp_client(tracer)(_returning(result), None, (request,), {})
    assert meta.traceparent is not None
    assert meta.traceparent.startswith("00-")


def _call_tool_request(meta=None):
    """A real ClientRequest, as mcp.ClientSession.call_tool sends it (no progress_callback)."""
    from mcp.types import CallToolRequest, CallToolRequestParams, ClientRequest

    return ClientRequest(
        CallToolRequest(
            params=CallToolRequestParams(name="mytool", arguments={"a": 1}, _meta=meta)
        )
    )


def _trace_id(span):
    return format(span.get_span_context().trace_id, "032x")


def _span_id(span):
    return format(span.get_span_context().span_id, "016x")


def _finished(span_exporter, name):
    (span,) = [s for s in span_exporter.get_finished_spans() if s.name == name]
    return span


def _assert_parented_by(traceparent, client_span, caller=None):
    """The server's parent must be the client span, not the caller's span.

    Comparing trace ids alone cannot tell the two apart: they share a trace.
    """
    _, trace_id, span_id, _ = traceparent.split("-")
    assert span_id == _span_id(client_span)
    assert trace_id == _trace_id(client_span)
    if caller is not None:
        assert trace_id == _trace_id(caller)
        assert span_id != _span_id(caller)


async def test_tool_call_without_meta_gets_traceparent(tracer_provider, span_exporter):
    result = _ok_result()
    request = _call_tool_request()
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        returned = await McpInstrumentor().patch_mcp_client(tracer)(
            _returning(result), None, (request,), {}
        )
    assert returned is result
    assert request.root.params.meta is not None
    dumped = request.model_dump(by_alias=True, exclude_none=True)
    traceparent = dumped["params"]["_meta"]["traceparent"]
    _assert_parented_by(traceparent, _finished(span_exporter, "mytool.tool"), caller)
    assert [s.name for s in span_exporter.get_finished_spans()] == ["mytool.tool", "caller"]


async def test_request_keyword_without_meta_gets_traceparent(tracer_provider, span_exporter):
    from mcp.types import CallToolRequest, CallToolRequestParams

    result = _ok_result()
    request = CallToolRequest(params=CallToolRequestParams(name="mytool", arguments={"a": 1}))
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        returned = await McpInstrumentor().patch_mcp_client(tracer)(
            _returning(result), None, (), {"request": request}
        )
    assert returned is result
    traceparent = request.params.meta.traceparent
    assert traceparent.startswith("00-")
    _assert_parented_by(traceparent, _finished(span_exporter, "mytool.tool"), caller)


async def test_existing_meta_keeps_progress_token_and_gets_traceparent(
    tracer_provider, span_exporter
):
    from mcp.types import RequestParams

    meta = RequestParams.Meta(progressToken="tok-1")
    request = _call_tool_request(meta=meta)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        await McpInstrumentor().patch_mcp_client(tracer)(
            _returning(_ok_result()), None, (request,), {}
        )
    assert request.root.params.meta is meta
    dumped = request.model_dump(by_alias=True, exclude_none=True)["params"]["_meta"]
    assert dumped["progressToken"] == "tok-1"
    _assert_parented_by(dumped["traceparent"], _finished(span_exporter, "mytool.tool"), caller)


async def test_tool_call_without_meta_and_no_span_adds_no_meta():
    """No valid span current (a no-op tracer): there is nothing to propagate."""
    result = _ok_result()
    request = _call_tool_request()
    returned = await McpInstrumentor().patch_mcp_client(NoOpTracer())(
        _returning(result), None, (request,), {}
    )
    assert returned is result
    assert request.root.params.meta is None
    assert "_meta" not in request.model_dump(by_alias=True, exclude_none=True)["params"]


async def test_tool_call_outside_any_caller_span_propagates_the_client_span(
    tracer_provider, span_exporter
):
    """With no caller span, the client span is the root, and the server's parent."""
    request = _call_tool_request()
    await McpInstrumentor().patch_mcp_client(tracer_provider.get_tracer(__name__))(
        _returning(_ok_result()), None, (request,), {}
    )
    client = _finished(span_exporter, "mytool.tool")
    assert client.parent is None
    _assert_parented_by(request.root.params.meta.traceparent, client)


async def test_non_tool_request_without_meta_gets_traceparent(tracer_provider, span_exporter):
    from mcp.types import ClientRequest, GetPromptRequest, GetPromptRequestParams

    result = SimpleNamespace(messages=[])
    request = ClientRequest(GetPromptRequest(params=GetPromptRequestParams(name="myprompt")))
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        returned = await McpInstrumentor().patch_mcp_client(tracer)(
            _returning(result), None, (request,), {}
        )
    assert returned is result
    _assert_parented_by(
        request.root.params.meta.traceparent, _finished(span_exporter, "prompts/get.mcp"), caller
    )
    assert [s.name for s in span_exporter.get_finished_spans()] == ["prompts/get.mcp", "caller"]


def _paramless_requests():
    """Requests mcp.ClientSession sends with params=None: send_ping() and an un-paginated list."""
    from mcp.types import (
        ClientRequest,
        ListResourceTemplatesRequest,
        ListToolsRequest,
        PaginatedRequestParams,
        PingRequest,
        RequestParams,
    )

    return [
        pytest.param(lambda: ClientRequest(PingRequest()), "ping", RequestParams, id="ping"),
        pytest.param(
            lambda: ClientRequest(ListToolsRequest(params=None)),
            "tools/list",
            PaginatedRequestParams,
            id="tools-list",
        ),
        pytest.param(
            lambda: ClientRequest(ListResourceTemplatesRequest(params=None)),
            "resources/templates/list",
            PaginatedRequestParams,
            id="resource-templates-list",
        ),
    ]


@pytest.mark.parametrize("make_request, method, params_type", _paramless_requests())
async def test_request_without_params_gets_traceparent(
    tracer_provider, span_exporter, make_request, method, params_type
):
    request = make_request()
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        await McpInstrumentor().patch_mcp_client(tracer)(
            _returning(SimpleNamespace()), None, (request,), {}
        )
    assert type(request.root.params) is params_type
    # warnings="error": the created params must be the type the request declares.
    dumped = request.model_dump(by_alias=True, exclude_none=True, warnings="error")
    assert dumped["method"] == method
    _assert_parented_by(
        dumped["params"]["_meta"]["traceparent"], _finished(span_exporter, f"{method}.mcp"), caller
    )


async def test_request_keyword_without_params_gets_traceparent(tracer_provider, span_exporter):
    """fastmcp 3 passes the bare request model, with no ClientRequest around it."""
    from mcp.types import ListToolsRequest

    request = ListToolsRequest(params=None)
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller") as caller:
        await McpInstrumentor().patch_mcp_client(tracer)(
            _returning(SimpleNamespace()), None, (), {"request": request}
        )
    _assert_parented_by(
        request.params.meta.traceparent, _finished(span_exporter, "tools/list.mcp"), caller
    )


@pytest.mark.parametrize("make_request, method, params_type", _paramless_requests())
async def test_request_without_params_and_no_span_stays_unchanged(make_request, method, params_type):
    """No valid span current (a no-op tracer): nothing to propagate, so no params are added."""
    request = make_request()
    before = request.model_dump(by_alias=True, exclude_none=True)
    await McpInstrumentor().patch_mcp_client(NoOpTracer())(
        _returning(SimpleNamespace()), None, (request,), {}
    )
    assert request.root.params is None
    assert request.model_dump(by_alias=True, exclude_none=True) == before == {"method": method}


async def test_non_tool_request_input_does_not_record_the_injected_meta(
    tracer_provider, span_exporter, monkeypatch
):
    """The traceparent is propagation data, not caller input: keep it off the input attribute."""
    from mcp.types import ClientRequest, GetPromptRequest, GetPromptRequestParams

    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    request = ClientRequest(GetPromptRequest(params=GetPromptRequestParams(name="myprompt")))
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller"):
        await McpInstrumentor().patch_mcp_client(tracer)(
            _returning(SimpleNamespace(messages=[])), None, (request,), {}
        )
    assert request.root.params.meta.traceparent is not None, "the request is still propagated"
    recorded = _finished(span_exporter, "prompts/get.mcp").attributes[
        SpanAttributes.TRACELOOP_ENTITY_INPUT
    ]
    assert "myprompt" in recorded
    assert "traceparent" not in recorded


async def test_tool_call_input_does_not_record_the_injected_meta(
    tracer_provider, span_exporter, monkeypatch
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    request = _call_tool_request()
    tracer = tracer_provider.get_tracer(__name__)
    with tracer.start_as_current_span("caller"):
        await McpInstrumentor().patch_mcp_client(tracer)(
            _returning(_ok_result()), None, (request,), {}
        )
    assert request.root.params.meta.traceparent is not None, "the request is still propagated"
    recorded = _finished(span_exporter, "mytool.tool").attributes[
        SpanAttributes.TRACELOOP_ENTITY_INPUT
    ]
    assert "mytool" in recorded
    assert "traceparent" not in recorded


def _caller_context_with_trace_state():
    """A remote caller span carrying tracestate, as an upstream service would send it."""
    from opentelemetry import trace
    from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags, TraceState

    caller = SpanContext(
        trace_id=0x4BF92F3577B34DA6A3CE929D0E0E4736,
        span_id=0x00F067AA0BA902B7,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
        trace_state=TraceState([("vendor", "value")]),
    )
    return trace.set_span_in_context(NonRecordingSpan(caller))


async def test_tool_call_propagates_trace_state_and_baggage(tracer_provider, span_exporter):
    """Every field of the configured propagator goes out, not only traceparent."""
    from opentelemetry import baggage, context

    ctx = baggage.set_baggage("tenant", "acme", _caller_context_with_trace_state())
    token = context.attach(ctx)
    try:
        request = _call_tool_request()
        await McpInstrumentor().patch_mcp_client(tracer_provider.get_tracer(__name__))(
            _returning(_ok_result()), None, (request,), {}
        )
    finally:
        context.detach(token)
    wire = request.model_dump(by_alias=True, exclude_none=True)["params"]["_meta"]
    _assert_parented_by(wire["traceparent"], _finished(span_exporter, "mytool.tool"))
    assert wire["tracestate"] == "vendor=value"
    assert wire["baggage"] == "tenant=acme"


async def test_existing_meta_keeps_progress_token_alongside_trace_state_and_baggage(
    tracer_provider,
):
    from mcp.types import RequestParams
    from opentelemetry import baggage, context

    ctx = baggage.set_baggage("tenant", "acme", _caller_context_with_trace_state())
    token = context.attach(ctx)
    try:
        request = _call_tool_request(meta=RequestParams.Meta(progressToken="tok-1"))
        await McpInstrumentor().patch_mcp_client(tracer_provider.get_tracer(__name__))(
            _returning(_ok_result()), None, (request,), {}
        )
    finally:
        context.detach(token)
    wire = request.model_dump(by_alias=True, exclude_none=True)["params"]["_meta"]
    assert wire["progressToken"] == "tok-1"
    assert wire["tracestate"] == "vendor=value"
    assert wire["baggage"] == "tenant=acme"


class _FrozenParams:
    """Params whose meta cannot be assigned: building the Meta must fail open."""

    name = "mytool"
    arguments = {"a": 1}
    meta = None

    def __setattr__(self, key, value):
        raise TypeError("params are frozen")


async def test_meta_assignment_failure_still_issues_the_call(
    tracer_provider, span_exporter, caplog
):
    result = _ok_result()
    request = SimpleNamespace(root=SimpleNamespace(method="tools/call", params=_FrozenParams()))
    tracer = tracer_provider.get_tracer(__name__)
    with caplog.at_level(logging.WARNING):
        with tracer.start_as_current_span("caller"):
            returned = await McpInstrumentor().patch_mcp_client(tracer)(
                _returning(result), None, (request,), {}
            )
    assert returned is result
    span = span_exporter.get_finished_spans()[0]
    assert span.name == "mytool.tool"
    assert span.status.status_code is not StatusCode.ERROR
    assert ERROR_TYPE not in span.attributes
    assert any(
        r.levelno >= logging.WARNING and "mcp.client.send_request" in r.getMessage()
        for r in _instrumentation_records(caplog)
    )


async def test_malformed_request_still_issues_the_call(tracer_provider):
    """Nothing readable on args[0].root: the pre-call guard must fail open."""
    result = _ok_result()
    instrumentor = McpInstrumentor()
    returned = await instrumentor.patch_mcp_client(tracer_provider.get_tracer(__name__))(
        _returning(result), None, (SimpleNamespace(),), {}
    )
    assert returned is result


async def test_instrumentation_failure_is_logged_above_debug(broken_tracer, caplog):
    """The issue's second complaint: at INFO and above, production saw nothing."""
    result = _ok_result()
    instrumentor = McpInstrumentor()
    with caplog.at_level(logging.INFO):
        returned = await instrumentor.patch_mcp_client(broken_tracer)(
            _returning(result), None, (_request(),), {}
        )
    assert returned is result
    assert "tracer exploded" in caplog.text
    assert any(r.levelno >= logging.WARNING for r in caplog.records)


class _Sink:
    """Stands in for the wrapped stream, recording what was forwarded to it."""

    def __init__(self):
        self.sent = []

    async def send(self, item):
        self.sent.append(item)


async def test_raising_exception_logger_does_not_break_the_call(broken_tracer):
    """An operator's exception_logger is instrumentation too: its failure is not the call's.

    Config.exception_logger is reset by McpInstrumentor.__init__, so it is set after.
    """
    result = _ok_result()
    instrumentor = McpInstrumentor()

    def boom(exc):
        raise ValueError("exception_logger exploded")

    Config.exception_logger = boom
    try:
        returned = await instrumentor.patch_mcp_client(broken_tracer)(
            _returning(result), None, (_request(),), {}
        )
        assert returned is result
    finally:
        Config.exception_logger = None


def _raise_decoration_failure(*args, **kwargs):
    """Replaces whatever renders the output attribute, as an unbound method or a function."""
    raise RuntimeError("decoration exploded")


async def test_error_status_survives_a_decoration_failure(
    tracer_provider, span_exporter, monkeypatch, caplog
):
    """A failure recording the response body must still leave the span's status honest.

    Status and output sit in separate guards for exactly this: under a single
    guard, a raise on the way to the output attribute would skip the status,
    leaving a span that says error.type=tool_error and carries no status at all.
    Decoration is made to fail outright -- _extract_clean_output swallows its
    own exceptions, so a result it cannot read is not enough to drive this.
    """
    monkeypatch.setattr(McpInstrumentor, "_extract_clean_output", _raise_decoration_failure)
    result = CallToolResult(content=[TextContent(type="text", text="boom")], isError=True)
    instrumentor = McpInstrumentor()
    with caplog.at_level(logging.WARNING):
        returned = await instrumentor.patch_mcp_client(tracer_provider.get_tracer(__name__))(
            _returning(result), None, (_request(),), {}
        )
    assert returned is result
    span = span_exporter.get_finished_spans()[0]
    assert span.attributes[ERROR_TYPE] == "tool_error"
    assert span.status.status_code is StatusCode.ERROR
    assert "boom" in span.status.description
    assert SpanAttributes.TRACELOOP_ENTITY_OUTPUT not in span.attributes
    assert "decoration exploded" in caplog.text


async def test_non_tool_result_survives_a_decoration_failure(
    tracer_provider, span_exporter, monkeypatch
):
    """The same guard split on the non-tool path, whose output goes through serialize()."""
    monkeypatch.setattr(instrumentation_module, "serialize", _raise_decoration_failure)
    result = SimpleNamespace(tools=[])
    instrumentor = McpInstrumentor()
    returned = await instrumentor.patch_mcp_client(tracer_provider.get_tracer(__name__))(
        _returning(result), None, (_request(method="tools/list"),), {}
    )
    assert returned is result
    span = span_exporter.get_finished_spans()[0]
    assert span.status.status_code is StatusCode.OK
    assert SpanAttributes.TRACELOOP_ENTITY_OUTPUT not in span.attributes


async def test_cancellation_unwinds_through_the_client_wrapper(tracer_provider, span_exporter):
    instrumentor = McpInstrumentor()
    with pytest.raises(asyncio.CancelledError):
        await instrumentor.patch_mcp_client(tracer_provider.get_tracer(__name__))(
            _raising(asyncio.CancelledError()), None, (_request(),), {}
        )
    assert len(span_exporter.get_finished_spans()) == 1, "the span must still be ended"


async def test_writer_tolerates_non_text_error_content(span_exporter, tracer_provider, caplog):
    """An error response carrying an image block is valid MCP. Reaching for ['text'] there
    costs the span its status and logs a warning with a full traceback for every such
    message.
    """
    sink = _Sink()
    response = JSONRPCMessage(
        JSONRPCResponse(
            jsonrpc="2.0",
            id=1,
            result={
                "isError": True,
                "content": [{"type": "image", "data": "aGk=", "mimeType": "image/png"}],
            },
        )
    )
    with caplog.at_level(logging.WARNING):
        await InstrumentedStreamWriter(sink, tracer_provider.get_tracer(__name__)).send(response)
    assert sink.sent == [response]
    spans = span_exporter.get_finished_spans()
    assert any(s.status.status_code is StatusCode.ERROR for s in spans), (
        "an isError response must leave an ERROR span whatever its content block is"
    )
    assert _instrumentation_records(caplog) == [], (
        f"instrumentation logged on a valid MCP response: {caplog.text}"
    )


def _error_response(shape):
    """An isError response whose result is a raw JSON dict (what a JSONRPCResponse
    carries), a model object, or a model object wrapped in a RootModel."""
    from pydantic import RootModel

    if shape == "dict":
        return JSONRPCMessage(
            JSONRPCResponse(
                jsonrpc="2.0",
                id=1,
                result={"isError": True, "content": [{"type": "text", "text": "boom"}]},
            )
        )
    result = CallToolResult(content=[TextContent(type="text", text="boom")], isError=True)
    if shape == "root_model":
        result = RootModel[CallToolResult](result)
    return SimpleNamespace(root=SimpleNamespace(id=1, result=result))


@pytest.mark.parametrize("shape", ["dict", "object", "root_model"])
async def test_writer_marks_an_object_error_result(
    span_exporter, tracer_provider, caplog, shape
):
    """isError and the error text are keys on a raw JSON dict and attributes on a
    model object, read through a RootModel wrapper's .root; `"isError" in result`
    raises on an object."""
    sink = _Sink()
    response = _error_response(shape)
    with caplog.at_level(logging.WARNING):
        await InstrumentedStreamWriter(sink, tracer_provider.get_tracer(__name__)).send(response)
    assert sink.sent == [response]
    span = span_exporter.get_finished_spans()[0]
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "tool_error"
    assert "boom" in span.status.description
    assert _instrumentation_records(caplog) == [], caplog.text


async def test_writer_withholds_the_error_text_without_content_capture(
    span_exporter, tracer_provider, monkeypatch
):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    sink = _Sink()
    await InstrumentedStreamWriter(sink, tracer_provider.get_tracer(__name__)).send(
        _error_response("dict")
    )
    span = span_exporter.get_finished_spans()[0]
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "tool_error"
    assert not span.status.description


async def test_writer_keeps_the_error_status_for_unreadable_content(
    span_exporter, tracer_provider
):
    """Content that cannot be indexed fails the error-text lookup; the span is
    still ERROR, because the status is set before the text is read."""
    sink = _Sink()
    response = JSONRPCMessage(
        JSONRPCResponse(
            jsonrpc="2.0",
            id=1,
            result={"isError": True, "content": {"type": "text", "text": "boom"}},
        )
    )
    await InstrumentedStreamWriter(sink, tracer_provider.get_tracer(__name__)).send(response)
    assert sink.sent == [response]
    span = span_exporter.get_finished_spans()[0]
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "tool_error"


def _task_call(result):
    """fastmcp 3's call_tool(task=True): the request goes in as the `request`
    keyword and the result comes back wrapped in a RootModel union
    (fastmcp.client.mixins.tools.ToolTaskResponseUnion). Built here so the test
    doesn't depend on the installed fastmcp major."""
    from mcp.types import CallToolRequest, CallToolRequestParams
    from pydantic import RootModel

    ToolTaskResponseUnion = RootModel[CallToolResult]
    request = CallToolRequest(params=CallToolRequestParams(name="mytool", arguments={"a": 1}))
    wrapper = ToolTaskResponseUnion(result)
    return wrapper, {"request": request, "result_type": ToolTaskResponseUnion}


async def test_wrapped_task_error_result_marks_the_span_as_error(tracer_provider, span_exporter):
    """The isError check must look through the RootModel's .root."""
    wrapper, kwargs = _task_call(
        CallToolResult(content=[TextContent(type="text", text="boom")], isError=True)
    )
    instrumentor = McpInstrumentor()
    returned = await instrumentor.patch_mcp_client(tracer_provider.get_tracer(__name__))(
        _returning(wrapper), None, (), kwargs
    )
    assert returned is wrapper
    span = span_exporter.get_finished_spans()[0]
    assert span.name == "mytool.tool"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "tool_error"
    assert "boom" in span.status.description


async def test_wrapped_task_result_records_the_tool_output(tracer_provider, span_exporter):
    wrapper, kwargs = _task_call(_ok_result())
    instrumentor = McpInstrumentor()
    returned = await instrumentor.patch_mcp_client(tracer_provider.get_tracer(__name__))(
        _returning(wrapper), None, (), kwargs
    )
    assert returned is wrapper
    span = span_exporter.get_finished_spans()[0]
    assert span.status.status_code is StatusCode.OK
    assert "ok" in span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT]


async def test_task_accepted_result_leaves_the_tool_span_unset(tracer_provider, span_exporter):
    """call_tool_as_task returns once the task is accepted (CreateTaskResult);
    the tool's outcome comes later via tasks/result. The span must not claim a
    successful tool run, and records the task so the result can be matched."""
    from mcp.types import CallToolRequest, CallToolRequestParams, CreateTaskResult, Task
    from pydantic import RootModel

    ToolTaskResponseUnion = RootModel[CallToolResult | CreateTaskResult]
    task = Task(
        taskId="task-1", status="working", createdAt="2026-01-01T00:00:00Z",
        lastUpdatedAt="2026-01-01T00:00:00Z", ttl=None,
    )
    wrapper = ToolTaskResponseUnion(CreateTaskResult(task=task))
    request = CallToolRequest(params=CallToolRequestParams(name="mytool", arguments={"a": 1}))

    returned = await McpInstrumentor().patch_mcp_client(tracer_provider.get_tracer(__name__))(
        _returning(wrapper), None, (), {"request": request, "result_type": ToolTaskResponseUnion}
    )
    assert returned is wrapper
    span = span_exporter.get_finished_spans()[0]
    assert span.name == "mytool.tool"
    assert span.status.status_code is StatusCode.UNSET
    output = json.loads(span.attributes[SpanAttributes.TRACELOOP_ENTITY_OUTPUT])
    assert output == {"task": {"id": "task-1", "status": "working"}}
