import inspect
from types import SimpleNamespace

import boto3
import pytest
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
    # tests/metrics instruments boto3 for the whole session, so take the client's own method.
    assert server_attributes(inspect.unwrap(client.converse)) == expected


@pytest.mark.parametrize("endpoint_url", [None, "not a url", "http://localhost:port"])
def test_server_attributes_are_empty_without_a_usable_endpoint(endpoint_url):
    client = SimpleNamespace(meta=SimpleNamespace(endpoint_url=endpoint_url))
    assert server_attributes(SimpleNamespace(__self__=client)) == {}


def test_server_attributes_are_empty_for_a_plain_function():
    assert server_attributes(lambda: None) == {}
