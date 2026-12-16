"""Tests for ChromaDB query result events — issue #1870."""
import inspect
from enum import IntEnum

import chromadb
import numpy as np
import pytest
from opentelemetry.semconv_ai import SpanAttributes

chroma = chromadb.EphemeralClient()


@pytest.fixture
def collection(exporter):
    col = chroma.create_collection(name="test_results")
    yield col
    chroma.delete_collection(name="test_results")


def test_chromadb_query_returns_all_chunks(exporter, collection):
    """query() with n_results=2 should produce 2 result events, not 1."""
    collection.add(
        ["1", "2", "3"],
        [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
        documents=["doc one", "doc two", "doc three"],
    )
    collection.query([[1.0, 0.0]], n_results=2)

    spans = exporter.get_finished_spans()
    add_span = next(s for s in spans if s.name == "chroma.add")
    assert add_span.attributes[SpanAttributes.CHROMADB_ADD_IDS_COUNT] == 3
    assert add_span.attributes[SpanAttributes.CHROMADB_ADD_EMBEDDINGS_COUNT] == 3
    assert add_span.attributes[SpanAttributes.CHROMADB_ADD_DOCUMENTS_COUNT] == 3
    query_span = next(s for s in spans if s.name == "chroma.query")
    assert query_span.attributes[SpanAttributes.CHROMADB_QUERY_EMBEDDINGS_COUNT] == 1
    assert query_span.attributes[SpanAttributes.CHROMADB_QUERY_N_RESULTS] == 2
    result_events = [e for e in query_span.events if e.name == "db.query.result"]

    assert len(result_events) == 2, (
        f"Expected 2 result events, got {len(result_events)}"
    )


def test_chroma_intenum_n_results(exporter, collection):
    class Count(IntEnum):
        TOP = 2

    collection.add(ids=["1", "2"], embeddings=[[1.0, 0.0], [0.0, 1.0]])
    vector = [[1.0, 0.0]]
    # ChromaDB 1.x added an optional ids argument before n_results.
    ids = (None,) if "ids" in inspect.signature(collection.query).parameters else ()
    collection.query(vector, None, None, None, *ids, Count.TOP)
    collection.query(query_embeddings=vector, n_results=Count.TOP)

    queries = [s for s in exporter.get_finished_spans() if s.name == "chroma.query"]
    assert [s.attributes.get(SpanAttributes.CHROMADB_QUERY_N_RESULTS) for s in queries] == [2, 2]


def test_chromadb_multi_query_returns_all_chunks(exporter, collection):
    """2 query embeddings × n_results=2 should produce 4 events total."""
    collection.add(
        ids=["1", "2", "3", "4"],
        documents=["doc one", "doc two", "doc three", "doc four"],
        embeddings=[[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.3, 0.7]],
    )
    collection.query(
        query_embeddings=[[1.0, 0.0], [0.0, 1.0]],
        n_results=2,
    )

    spans = exporter.get_finished_spans()
    query_span = next(s for s in spans if s.name == "chroma.query")
    result_events = [e for e in query_span.events if e.name == "db.query.result"]

    assert len(result_events) == 4, (
        f"Expected 4 result events (2 queries × 2 results), got {len(result_events)}"
    )


def test_chromadb_query_result_events_contain_correct_data(exporter, collection):
    """Each result event should contain id, distance, document and metadata."""
    collection.add(
        ids=["doc-id-aaa", "doc-id-bbb"],
        documents=["doc one", "doc two"],
        metadatas=[{"source": "fileA"}, {"source": "fileB"}],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
    )
    collection.query(query_embeddings=[[1.0, 0.0]], n_results=2)

    spans = exporter.get_finished_spans()
    query_span = next(s for s in spans if s.name == "chroma.query")
    result_events = [e for e in query_span.events if e.name == "db.query.result"]

    assert len(result_events) == 2
    for event in result_events:
        assert "db.query.result.id" in event.attributes
        assert "db.query.result.distance" in event.attributes
        assert "db.query.result.document" in event.attributes
        assert "db.query.result.metadata" in event.attributes

    ids_recorded = {e.attributes["db.query.result.id"] for e in result_events}
    assert ids_recorded == {"doc-id-aaa", "doc-id-bbb"}


def test_chroma_add_without_signature(exporter, collection, monkeypatch):
    monkeypatch.setattr(chromadb.Collection.add, "__signature__", object(), raising=False)
    collection.add(["1"], embeddings=[[1.0, 0.0]])

    assert collection.count() == 1
    span, = exporter.get_finished_spans()
    assert span.attributes[SpanAttributes.CHROMADB_ADD_EMBEDDINGS_COUNT] == 1


def test_chroma_array_preserves_keyword_attributes(exporter, collection):
    collection.add(["1"], np.array([[1.0, 0.0]]), documents=["first"])
    collection.query(np.array([[1.0, 0.0]]), n_results=1)

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert spans["chroma.add"].attributes[SpanAttributes.CHROMADB_ADD_IDS_COUNT] == 1
    assert spans["chroma.add"].attributes[SpanAttributes.CHROMADB_ADD_DOCUMENTS_COUNT] == 1
    assert spans["chroma.query"].attributes[SpanAttributes.CHROMADB_QUERY_N_RESULTS] == 1
