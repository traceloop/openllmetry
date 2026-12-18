"""OpenTelemetry MCP and GenAI semantic-convention attribute helpers."""

from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import (
    GEN_AI_OPERATION_NAME,
    GEN_AI_PROMPT_NAME,
    GEN_AI_TOOL_NAME,
    GenAiOperationNameValues,
)
from opentelemetry.semconv._incubating.attributes.mcp_attributes import (
    MCP_METHOD_NAME,
    MCP_PROTOCOL_VERSION,
    MCP_RESOURCE_URI,
)

from opentelemetry.instrumentation.mcp.utils import field

_RESOURCE_URI_METHODS = frozenset({"resources/read", "resources/subscribe", "resources/unsubscribe"})


def _sanitize_resource_uri(raw_uri: str) -> Optional[str]:
    """Strip userinfo and query/fragment values so resource URIs never leak credentials."""
    try:
        parsed = urlsplit(raw_uri)
    except ValueError:
        return None

    netloc = parsed.netloc
    if parsed.username is not None or parsed.password is not None or "@" in netloc:
        host = parsed.hostname
        if not host:
            return None
        if ":" in host:
            host = f"[{host}]"
        try:
            port = parsed.port
        except ValueError:
            return None
        netloc = f"{host}:{port}" if port is not None else host

    return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))


def apply_request_semconv(span: Any, method: Optional[str], params: Any) -> None:
    """Attach OpenTelemetry MCP / GenAI request attributes onto `span`."""
    if not method:
        return

    span.set_attribute(MCP_METHOD_NAME, method)

    if method == "tools/call":
        span.set_attribute(GEN_AI_OPERATION_NAME, GenAiOperationNameValues.EXECUTE_TOOL.value)
        tool_name = field(params, "name")
        if tool_name:
            span.set_attribute(GEN_AI_TOOL_NAME, str(tool_name))
        return

    if method in _RESOURCE_URI_METHODS:
        uri = field(params, "uri")
        if uri is not None:
            sanitized_uri = _sanitize_resource_uri(str(uri))
            if sanitized_uri is not None:
                span.set_attribute(MCP_RESOURCE_URI, sanitized_uri)
        return

    if method == "prompts/get":
        prompt_name = field(params, "name")
        if prompt_name:
            span.set_attribute(GEN_AI_PROMPT_NAME, str(prompt_name))
        return

    if method == "sampling/createMessage":
        span.set_attribute(GEN_AI_OPERATION_NAME, GenAiOperationNameValues.CHAT.value)


def apply_response_semconv(span: Any, method: Optional[str], result: Any) -> None:
    """Attach OpenTelemetry MCP / GenAI response attributes onto `span`."""
    if not result or not method:
        return

    if method == "initialize":
        protocol_version = field(result, "protocolVersion")
        if protocol_version:
            span.set_attribute(MCP_PROTOCOL_VERSION, str(protocol_version))
