"""Failed Cohere calls add the exception type to sync and async spans."""

import cohere
import httpx
import pytest
from cohere.errors import InternalServerError
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import StatusCode


def _server_error(request):
    return httpx.Response(500, json={"message": "test error"})


def test_sync_chat_records_error_type(instrument_legacy, span_exporter):
    with httpx.Client(transport=httpx.MockTransport(_server_error)) as http_client:
        client = cohere.Client(api_key="test_api_key", httpx_client=http_client)
        with pytest.raises(InternalServerError):
            client.chat(model="command", message="test")

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "cohere.chat"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "InternalServerError"


@pytest.mark.asyncio
async def test_async_chat_records_error_type(instrument_legacy, span_exporter):
    async with httpx.AsyncClient(transport=httpx.MockTransport(_server_error)) as http_client:
        client = cohere.AsyncClient(api_key="test_api_key", httpx_client=http_client)
        with pytest.raises(InternalServerError):
            await client.chat(model="command", message="test")

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "cohere.chat"
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes[ERROR_TYPE] == "InternalServerError"
