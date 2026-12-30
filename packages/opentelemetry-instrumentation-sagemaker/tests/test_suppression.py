from unittest.mock import patch

import boto3
import pytest
from botocore.exceptions import ClientError
from opentelemetry import context as context_api
from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.semconv_ai import SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY

SUPPRESSION_KEYS = [_SUPPRESS_INSTRUMENTATION_KEY, SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY]


def _error(operation):
    return ClientError({"Error": {"Code": "ModelError", "Message": "boom"}}, operation)


def _invoke(client, method):
    return getattr(client, method)(
        EndpointName="my-test-endpoint",
        Body=b'{"inputs": "Tell me a joke"}',
        ContentType="application/json",
    )


@pytest.mark.parametrize("method", ["invoke_endpoint", "invoke_endpoint_with_response_stream"])
@pytest.mark.parametrize("key", SUPPRESSION_KEYS)
def test_suppressed_call_creates_no_span(instrument_legacy, smrt, span_exporter, method, key):
    token = context_api.attach(context_api.set_value(key, True))
    try:
        with patch("botocore.endpoint.URLLib3Session.send", side_effect=_error(method)):
            # The provider's error still reaches the caller.
            with pytest.raises(ClientError):
                _invoke(smrt, method)
    finally:
        context_api.detach(token)

    assert span_exporter.get_finished_spans() == ()


@pytest.mark.parametrize("method", ["invoke_endpoint", "invoke_endpoint_with_response_stream"])
def test_client_created_while_suppressed_is_traced_later(instrument_legacy, span_exporter, method):
    token = context_api.attach(context_api.set_value(_SUPPRESS_INSTRUMENTATION_KEY, True))
    try:
        client = boto3.client(
            service_name="sagemaker-runtime",
            aws_access_key_id="test",
            aws_secret_access_key="test",
            region_name="us-east-1",
        )
    finally:
        context_api.detach(token)

    with patch("botocore.endpoint.URLLib3Session.send", side_effect=_error(method)):
        with pytest.raises(ClientError):
            _invoke(client, method)

    assert len(span_exporter.get_finished_spans()) == 1
