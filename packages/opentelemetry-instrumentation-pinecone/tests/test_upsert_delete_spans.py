"""Upsert and delete spans carry their input attributes through the instrumented wrapper (#2688)."""

import json
from unittest.mock import patch

from pinecone import Pinecone
from urllib3.response import HTTPResponse

from opentelemetry.semconv_ai import SpanAttributes


def _respond_with(body):
    def urlopen(self, method, url, *args, **kwargs):
        return HTTPResponse(
            body=json.dumps(body).encode(),
            status=200,
            headers={"content-type": "application/json"},
            preload_content=True,
        )

    return urlopen


def _span(traces_exporter, name):
    spans = [s for s in traces_exporter.get_finished_spans() if s.name == name]
    assert len(spans) == 1
    return spans[0]


def test_upsert_span_attributes(traces_exporter):
    index = Pinecone(api_key="test-key").Index(host="https://test-index.svc.pinecone.io")
    with patch("urllib3.connectionpool.HTTPSConnectionPool.urlopen", _respond_with({"upsertedCount": 2})):
        index.upsert(vectors=[("a", [0.1, 0.2]), ("b", [0.3, 0.4])], namespace="ns1")

    attributes = _span(traces_exporter, "pinecone.upsert").attributes
    assert attributes[SpanAttributes.PINECONE_UPSERT_VECTORS_COUNT] == 2
    assert attributes[SpanAttributes.PINECONE_UPSERT_NAMESPACE] == "ns1"


def test_delete_span_attributes(traces_exporter):
    index = Pinecone(api_key="test-key").Index(host="https://test-index.svc.pinecone.io")
    with patch("urllib3.connectionpool.HTTPSConnectionPool.urlopen", _respond_with({})):
        index.delete(ids=["a", "b", "c"], namespace="ns1", filter={"genre": "drama"})

    attributes = _span(traces_exporter, "pinecone.delete").attributes
    assert attributes[SpanAttributes.PINECONE_DELETE_IDS_COUNT] == 3
    assert attributes[SpanAttributes.PINECONE_DELETE_NAMESPACE] == "ns1"
    assert attributes[SpanAttributes.PINECONE_DELETE_FILTER] == '{"genre": "drama"}'


def test_upsert_span_attributes_from_positional_arguments(traces_exporter):
    index = Pinecone(api_key="test-key").Index(host="https://test-index.svc.pinecone.io")
    with patch("urllib3.connectionpool.HTTPSConnectionPool.urlopen", _respond_with({"upsertedCount": 2})):
        index.upsert([("a", [0.1, 0.2]), ("b", [0.3, 0.4])], "ns1")

    attributes = _span(traces_exporter, "pinecone.upsert").attributes
    assert attributes[SpanAttributes.PINECONE_UPSERT_VECTORS_COUNT] == 2
    assert attributes[SpanAttributes.PINECONE_UPSERT_NAMESPACE] == "ns1"


def test_delete_span_attributes_from_positional_arguments(traces_exporter):
    index = Pinecone(api_key="test-key").Index(host="https://test-index.svc.pinecone.io")
    with patch("urllib3.connectionpool.HTTPSConnectionPool.urlopen", _respond_with({})):
        index.delete(None, True, "ns1")

    attributes = _span(traces_exporter, "pinecone.delete").attributes
    assert attributes[SpanAttributes.PINECONE_DELETE_DELETE_ALL] is True
    assert attributes[SpanAttributes.PINECONE_DELETE_NAMESPACE] == "ns1"
    assert SpanAttributes.PINECONE_DELETE_IDS_COUNT not in attributes
