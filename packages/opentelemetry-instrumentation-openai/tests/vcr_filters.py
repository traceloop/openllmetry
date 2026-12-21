"""Header filters shared by every vcr_config in this package's tests."""

FILTERED_REQUEST_HEADERS = [
    "authorization",
    "api-key",
    "openai-organization",
    "openai-project",
    "set-cookie",
    "cookie",
    "x-request-id",
    # The Stainless SDK reports the calling agent and the host platform.
    "x-stainless-agent",
]

# vcrpy's filter_headers only scrubs requests; these response headers carry account
# and request identifiers.
_FILTERED_RESPONSE_HEADERS = {
    "openai-organization",
    "openai-project",
    "set-cookie",
    "x-request-id",
    "cf-ray",
    "traceparent",
    "x-envoy-upstream-service-time",
}


def scrub_response_headers(response):
    headers = response.get("headers") or {}
    for name in list(headers):
        if name.lower() in _FILTERED_RESPONSE_HEADERS:
            del headers[name]
    return response
