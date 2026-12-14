from unittest.mock import MagicMock, patch

import runpod
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)


def test_runpod_endpoint_run_sync(exporter):
    endpoint = runpod.Endpoint("test-endpoint-id", api_key="test-key")
    mock_response = {"output": "Hello from RunPod"}

    with patch.object(endpoint.rp_client, "post", return_value={"id": "job-1", "status": "COMPLETED", **mock_response}):
        with patch.object(endpoint.rp_client, "get", return_value={"status": "COMPLETED", **mock_response}):
            result = endpoint.run_sync(
                {
                    "input": {
                        "prompt": "Say hello",
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "max_tokens": 64,
                    }
                }
            )

    assert result is not None
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "runpod.endpoint.run_sync"
    assert span.attributes[GenAIAttributes.GEN_AI_SYSTEM] == "RunPod"
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "test-endpoint-id"
    assert span.attributes[f"{GenAIAttributes.GEN_AI_PROMPT}.0.user"] == "Say hello"
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TEMPERATURE] == 0.7
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_TOP_P] == 0.9
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MAX_TOKENS] == 64


def test_runpod_endpoint_run(exporter):
    endpoint = runpod.Endpoint("async-endpoint-id", api_key="test-key")
    mock_job = MagicMock()

    with patch.object(endpoint.rp_client, "post", return_value={"id": "job-2", "status": "IN_QUEUE"}):
        job = endpoint.run({"input": {"prompt": "Async prompt"}})
        assert job is not None

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "runpod.endpoint.run"
    assert span.attributes[GenAIAttributes.GEN_AI_REQUEST_MODEL] == "async-endpoint-id"
    assert span.attributes[f"{GenAIAttributes.GEN_AI_PROMPT}.0.user"] == "Async prompt"
    del mock_job
