from types import SimpleNamespace

import boto3
import pytest
from botocore.session import Session
from botocore.stub import Stubber
from opentelemetry.instrumentation.bedrock.utils import server_attributes
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS, SERVER_PORT


@pytest.mark.parametrize(
    "endpoint_url, expected",
    [
        (None, {SERVER_ADDRESS: "bedrock-runtime.us-east-1.amazonaws.com", SERVER_PORT: 443}),
        ("http://localhost:8000", {SERVER_ADDRESS: "localhost", SERVER_PORT: 8000}),
        ("http://my-endpoint.internal", {SERVER_ADDRESS: "my-endpoint.internal", SERVER_PORT: 80}),
    ],
)
def test_server_attributes_come_from_the_client_endpoint(endpoint_url, expected):
    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        endpoint_url=endpoint_url,
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    assert server_attributes(client.converse) == expected


@pytest.mark.parametrize("endpoint_url", [None, "not a url", "http://localhost:port"])
def test_server_attributes_are_empty_without_a_usable_endpoint(endpoint_url):
    client = SimpleNamespace(meta=SimpleNamespace(endpoint_url=endpoint_url))
    assert server_attributes(SimpleNamespace(__self__=client)) == {}


def test_server_attributes_are_empty_for_a_plain_function():
    assert server_attributes(lambda: None) == {}


def test_a_client_that_is_wrapped_twice_records_its_endpoint(instrument_legacy, span_exporter):
    # Session.create_client is instrumented, and so is the ClientCreator.create_client it calls.
    client = Session().create_client(
        service_name="bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    with Stubber(client) as stubber:
        stubber.add_response(
            "converse",
            {
                "output": {"message": {"role": "assistant", "content": [{"text": "Hi"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
                "metrics": {"latencyMs": 1},
            },
        )
        client.converse(
            modelId="amazon.nova-lite-v1:0",
            messages=[{"role": "user", "content": [{"text": "Hello"}]}],
        )

    spans = span_exporter.get_finished_spans()
    assert spans
    for span in spans:
        assert span.attributes[SERVER_ADDRESS] == "bedrock-runtime.us-east-1.amazonaws.com"
        assert span.attributes[SERVER_PORT] == 443
