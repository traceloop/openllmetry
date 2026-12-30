"""Tests for ChromaDB query result events — issue #1870."""
import contextlib
import inspect
from collections import UserDict
from enum import IntEnum

import chromadb
import numpy as np
import pytest
import wrapt
from opentelemetry.semconv_ai import SpanAttributes

chroma = chromadb.EphemeralClient()


@pytest.fixture
def collection(exporter):
    col = chroma.create_collection(name="test_results")
    yield col
    chroma.delete_collection(name="test_results")


class Limit(int):
    pass


class Count(IntEnum):
    TOP = 2


@pytest.mark.parametrize("limit", [Limit(2), Count.TOP], ids=["int-subclass", "int-enum"])
def test_chromadb_query_returns_all_chunks(exporter, collection, limit):
    """query() with n_results=2 should produce 2 result events, not 1."""
    collection.add(
        ["1", "2", "3"],
        [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
        documents=["doc one", "doc two", "doc three"],
    )
    vector = [1.0, 0.0]
    # ChromaDB 1.x added an optional ids argument before n_results.
    ids = (None,) if "ids" in inspect.signature(collection.query).parameters else ()
    collection.query(vector, None, None, None, *ids, limit)
    collection.query(query_embeddings=vector, n_results=limit)

    spans = exporter.get_finished_spans()
    add_span = next(s for s in spans if s.name == "chroma.add")
    assert add_span.attributes[SpanAttributes.CHROMADB_ADD_EMBEDDINGS_COUNT] == 3
    assert add_span.attributes[SpanAttributes.CHROMADB_ADD_DOCUMENTS_COUNT] == 3
    query_span, keyword_span = [s for s in spans if s.name == "chroma.query"]
    assert query_span.attributes[SpanAttributes.CHROMADB_QUERY_EMBEDDINGS_COUNT] == 1
    assert keyword_span.attributes[SpanAttributes.CHROMADB_QUERY_EMBEDDINGS_COUNT] == 1
    count = SpanAttributes.CHROMADB_QUERY_N_RESULTS
    assert query_span.attributes[count] == keyword_span.attributes[count] == 2
    result_events = [e for e in query_span.events if e.name == "db.query.result"]

    assert len(result_events) == 2, (
        f"Expected 2 result events, got {len(result_events)}"
    )


def test_chromadb_multi_query_returns_all_chunks(exporter, collection):
    """2 query embeddings × n_results=2 should produce 4 events total."""
    collection.add(
        ids=["1", "2", "3", "4"],
        documents=["doc one", "doc two", "doc three", "doc four"],
        embeddings=[[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.3, 0.7]],
    )
    collection.query(
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        n_results=2,
    )

    spans = exporter.get_finished_spans()
    query_span = next(s for s in spans if s.name == "chroma.query")
    assert query_span.attributes[SpanAttributes.CHROMADB_QUERY_EMBEDDINGS_COUNT] == 2
    assert query_span.attributes[SpanAttributes.CHROMADB_QUERY_N_RESULTS] == 2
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


def test_chroma_single_record_counts(exporter, collection):
    metadata = {"group": "test", "order": 1}
    collection.add("first", [1.0, 0.0], metadata, "first document")
    collection.add(ids="second", embeddings=np.array([0.0, 1.0]), metadatas=metadata, documents="second document")

    assert collection.count() == 2
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        assert span.attributes[SpanAttributes.CHROMADB_ADD_IDS_COUNT] == 1
        assert span.attributes[SpanAttributes.CHROMADB_ADD_EMBEDDINGS_COUNT] == 1
        assert span.attributes[SpanAttributes.CHROMADB_ADD_METADATAS_COUNT] == 1
        assert span.attributes[SpanAttributes.CHROMADB_ADD_DOCUMENTS_COUNT] == 1


@pytest.mark.parametrize("method, args, attribute, expected", [
    ("get", (wrapt.ObjectProxy("doc-id"),), SpanAttributes.CHROMADB_GET_IDS_COUNT, 1),
    ("add", ("1", [1.0, 0.0], UserDict(group="test", order=1)), SpanAttributes.CHROMADB_ADD_METADATAS_COUNT, 1),
    ("get", (*[None] * 5, [wrapt.ObjectProxy("documents")]), SpanAttributes.CHROMADB_GET_INCLUDE, "['documents']"),
], ids=["string", "metadata", "include"])
def test_chroma_wrapped_values(exporter, collection, method, args, attribute, expected):
    # ChromaDB may reject some of these, depending on its version. The span should be right either way.
    with contextlib.suppress(Exception):
        getattr(collection, method)(*args)

    span, = exporter.get_finished_spans()
    assert span.attributes[attribute] == expected


def test_chroma_positional_writes(exporter, collection):
    class Name(str):
        pass

    name = Name(collection.name)
    collection.modify(name)
    collection.modify(name=name)
    collection.upsert("doc-id", [1.0, 0.0])
    collection.update("doc-id", [0.0, 1.0])
    collection.delete("doc-id")

    positional, keyword, upsert, update, delete = exporter.get_finished_spans()
    attr = SpanAttributes.CHROMADB_MODIFY_NAME
    assert positional.attributes[attr] == keyword.attributes[attr] == name
    assert upsert.attributes[SpanAttributes.CHROMADB_UPSERT_EMBEDDINGS_COUNT] == 1
    assert update.attributes[SpanAttributes.CHROMADB_UPDATE_IDS_COUNT] == 1
    assert update.attributes[SpanAttributes.CHROMADB_UPDATE_EMBEDDINGS_COUNT] == 1
    assert delete.attributes[SpanAttributes.CHROMADB_DELETE_IDS_COUNT] == 1
