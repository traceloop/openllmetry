from unittest.mock import patch

import httpx
import pytest
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.trace.status import StatusCode

OCR_REQUEST_DOCUMENT = {
    "type": "document_url",
    "document_url": "https://example.com/secret-document.pdf",
}

OCR_RESPONSE_PAYLOAD = {
    "pages": [
        {
            "index": 0,
            "markdown": "# Confidential Page 1",
            "images": [],
            "dimensions": {"dpi": 200, "height": 2200, "width": 1700},
        },
        {
            "index": 1,
            "markdown": "# Confidential Page 2",
            "images": [],
            "dimensions": {"dpi": 200, "height": 2200, "width": 1700},
        },
    ],
    "model": "mistral-ocr-2505",
    "usage_info": {
        "pages_processed": 2,
        "doc_size_bytes": 12345,
    },
}


def _mock_ocr_http_response(payload=None):
    return httpx.Response(
        status_code=200,
        json=payload if payload is not None else OCR_RESPONSE_PAYLOAD,
        request=httpx.Request("POST", "https://api.mistral.ai/v1/ocr"),
    )


def _assert_ocr_span(span):
    assert span.name == "mistralai.ocr"
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes.get(GenAIAttributes.GEN_AI_SYSTEM) == "MistralAI"
    assert span.attributes.get(SpanAttributes.LLM_REQUEST_TYPE) == "unknown"
    assert span.attributes.get(SpanAttributes.LLM_IS_STREAMING) is False
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_REQUEST_MODEL)
        == "mistral-ocr-latest"
    )
    assert (
        span.attributes.get(GenAIAttributes.GEN_AI_RESPONSE_MODEL) == "mistral-ocr-2505"
    )
    assert span.attributes.get("mistralai.ocr.pages_processed") == 2

    # Ensure neither document content nor OCR output is recorded on the span.
    attr_values = " ".join(str(v) for v in span.attributes.values())
    assert "secret-document.pdf" not in attr_values
    assert "Confidential Page" not in attr_values


def test_mistral_ocr_sync_legacy(
    instrument_legacy, mistralai_client, span_exporter, log_exporter
):
    with patch("httpx.Client.send", return_value=_mock_ocr_http_response()):
        response = mistralai_client.ocr.process(
            model="mistral-ocr-latest",
            document=OCR_REQUEST_DOCUMENT,
        )

    assert response.model == "mistral-ocr-2505"
    assert response.usage_info.pages_processed == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    _assert_ocr_span(spans[0])

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 0


@pytest.mark.asyncio
async def test_mistral_ocr_async_legacy(
    instrument_legacy, mistralai_async_client, span_exporter, log_exporter
):
    with patch("httpx.AsyncClient.send", return_value=_mock_ocr_http_response()):
        response = await mistralai_async_client.ocr.process_async(
            model="mistral-ocr-latest",
            document=OCR_REQUEST_DOCUMENT,
        )

    assert response.model == "mistral-ocr-2505"
    assert response.usage_info.pages_processed == 2

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    _assert_ocr_span(spans[0])

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 0


def test_mistral_ocr_with_events_does_not_emit_content(
    instrument_with_content, mistralai_client, span_exporter, log_exporter
):
    with patch("httpx.Client.send", return_value=_mock_ocr_http_response()):
        mistralai_client.ocr.process(
            model="mistral-ocr-latest",
            document=OCR_REQUEST_DOCUMENT,
        )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    _assert_ocr_span(spans[0])

    logs = log_exporter.get_finished_logs()
    assert len(logs) == 0


def test_mistral_ocr_error_sets_span_status(
    instrument_legacy, mistralai_client, span_exporter
):
    with patch("httpx.Client.send", side_effect=Exception("OCR service error")):
        with pytest.raises(Exception, match="OCR service error"):
            mistralai_client.ocr.process(
                model="mistral-ocr-latest",
                document=OCR_REQUEST_DOCUMENT,
            )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "mistralai.ocr"
    assert span.status.status_code == StatusCode.ERROR
    assert "OCR service error" in span.status.description
    assert span.attributes.get("error.type") == "Exception"
    events = [e for e in span.events if e.name == "exception"]
    assert len(events) == 1
    assert "OCR service error" in events[0].attributes["exception.message"]


@pytest.mark.asyncio
async def test_mistral_ocr_async_error_sets_span_status(
    instrument_legacy, mistralai_async_client, span_exporter
):
    with patch("httpx.AsyncClient.send", side_effect=Exception("Async OCR error")):
        with pytest.raises(Exception, match="Async OCR error"):
            await mistralai_async_client.ocr.process_async(
                model="mistral-ocr-latest",
                document=OCR_REQUEST_DOCUMENT,
            )

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.name == "mistralai.ocr"
    assert span.status.status_code == StatusCode.ERROR
    assert "Async OCR error" in span.status.description
    assert span.attributes.get("error.type") == "Exception"
    events = [e for e in span.events if e.name == "exception"]
    assert len(events) == 1
