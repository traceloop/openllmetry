import json
from os import getcwd

import chromadb
import pytest
from opentelemetry.semconv_ai import Events, SpanAttributes

chroma = chromadb.PersistentClient(path=getcwd())


@pytest.fixture
def collection():
    yield chroma.create_collection(name="Students")
    chroma.delete_collection(name="Students")


def add_documents(collection, with_metadata=False):
    student_info = """
    Alexandra Thompson, a 19-year-old computer science sophomore with a 3.7 GPA,
    is a member of the programming and chess clubs who enjoys pizza, swimming, and hiking
    in her free time in hopes of working at a tech company after graduating from the University of Washington.
    """

    club_info = """
    The university chess club provides an outlet for students to come together and enjoy playing
    the classic strategy game of chess. Members of all skill levels are welcome, from beginners learning
    the rules to experienced tournament players. The club typically meets a few times per week to play casual games,
    participate in tournaments, analyze famous chess matches, and improve members' skills.
    """

    university_info = """
    The University of Washington, founded in 1861 in Seattle, is a public research university
    with over 45,000 students across three campuses in Seattle, Tacoma, and Bothell.
    As the flagship institution of the six public universities in Washington state,
    UW encompasses over 500 buildings and 20 million square feet of space,
    including one of the largest library systems in the world."""

    if with_metadata:
        collection.add(
            ["id1", "id2", "id3"],
            None,
            [
                {"source": "student info"},
                {"source": "club info"},
                {"source": "university info"},
            ],
            [student_info, club_info, university_info],
        )
    else:
        collection.add(
            documents=[student_info, club_info, university_info],
            ids=["id1", "id2", "id3"],
        )


def test_chroma_add(exporter, collection):
    add_documents(collection, with_metadata=True)

    spans = exporter.get_finished_spans()
    span = next(span for span in spans if span.name == "chroma.add")

    assert span.attributes.get(SpanAttributes.VECTOR_DB_VENDOR) == "chroma"
    assert span.attributes.get(SpanAttributes.VECTOR_DB_OPERATION) == "add"
    assert span.attributes.get(SpanAttributes.CHROMADB_ADD_IDS_COUNT) == 3
    assert span.attributes.get(SpanAttributes.CHROMADB_ADD_METADATAS_COUNT) == 3
    assert span.attributes.get(SpanAttributes.CHROMADB_ADD_DOCUMENTS_COUNT) == 3


def test_chroma_query(exporter, collection):
    add_documents(collection)
    collection.query(None, ["What is the student name?"], n_results=2)

    spans = exporter.get_finished_spans()
    span = next(span for span in spans if span.name == "chroma.query")

    assert span.attributes.get(SpanAttributes.VECTOR_DB_VENDOR) == "chroma"
    assert span.attributes.get(SpanAttributes.VECTOR_DB_OPERATION) == "query"
    assert span.attributes.get(SpanAttributes.CHROMADB_QUERY_TEXTS_COUNT) == 1
    assert span.attributes.get(SpanAttributes.CHROMADB_QUERY_N_RESULTS) == 2

    events = span.events
    assert len(events) == 2  # n_results=2 → one event per result
    for event in events:
        assert event.name == Events.DB_QUERY_RESULT.value
        ids_ = event.attributes.get(f"{event.name}.id")
        distance = event.attributes.get(f"{event.name}.distance")
        document = event.attributes.get(f"{event.name}.document")

        assert len(ids_) > 0
        assert isinstance(ids_, str)

        assert distance >= 0

        assert len(document) > 0
        assert isinstance(document, str)


def test_chroma_query_with_metadata(exporter, collection, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    add_documents(collection, with_metadata=True)
    collection.query(
        query_texts=["What is the student name?"],
        n_results=2,
        where={"source": "student info"},
    )

    spans = exporter.get_finished_spans()
    span = next(span for span in spans if span.name == "chroma.query")

    assert span.attributes.get(SpanAttributes.VECTOR_DB_VENDOR) == "chroma"
    assert span.attributes.get(SpanAttributes.VECTOR_DB_OPERATION) == "query"
    assert span.attributes.get(SpanAttributes.CHROMADB_QUERY_TEXTS_COUNT) == 1
    assert span.attributes.get(SpanAttributes.CHROMADB_QUERY_N_RESULTS) == 2
    assert (
        span.attributes.get(SpanAttributes.CHROMADB_QUERY_WHERE)
        == "{'source': 'student info'}"
    )

    events = span.events
    assert len(events) == 1
    for event in events:
        assert event.name == Events.DB_QUERY_RESULT.value
        ids_ = event.attributes.get(f"{event.name}.id")
        distance = event.attributes.get(f"{event.name}.distance")
        document = event.attributes.get(f"{event.name}.document")

        assert len(ids_) > 0
        assert isinstance(ids_, str)

        assert distance >= 0

        assert len(document) > 0
        assert isinstance(document, str)


def test_chroma_query_segment_query(exporter, collection):
    add_documents(collection, with_metadata=True)
    collection.query(
        query_texts=["What is the student name?"],
        n_results=2,
    )

    spans = exporter.get_finished_spans()
    span = next(span for span in spans if span.name == "chroma.query.segment._query")
    assert (
        len(
            span.attributes.get(
                SpanAttributes.CHROMADB_QUERY_SEGMENT_QUERY_COLLECTION_ID
            )
        )
        > 0
    )
    events = span.events
    assert len(events) > 0
    for event in events:
        assert event.name == Events.DB_QUERY_EMBEDDINGS.value
        embeddings = json.loads(event.attributes.get(f"{event.name}.vector"))
        assert len(embeddings) > 100
        for number in embeddings:
            assert -1 <= number <= 1


@pytest.mark.parametrize("capture", [True, False])
def test_chroma_get_positional_filters(exporter, collection, monkeypatch, capture):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", str(capture))
    where = {"source": "student info"}
    document = {"$contains": "student"}
    chromadb.Collection.get(collection, ["id1"], where, 1, 0, document, ["documents"])

    span, = exporter.get_finished_spans()
    assert span.attributes[SpanAttributes.CHROMADB_GET_IDS_COUNT] == 1
    assert span.attributes[SpanAttributes.CHROMADB_GET_LIMIT] == 1
    assert span.attributes[SpanAttributes.CHROMADB_GET_OFFSET] == 0
    assert span.attributes[SpanAttributes.CHROMADB_GET_INCLUDE] == "['documents']"
    assert span.attributes.get(SpanAttributes.CHROMADB_GET_WHERE) == (str(where) if capture else None)
    assert span.attributes.get(SpanAttributes.CHROMADB_GET_WHERE_DOCUMENT) == (str(document) if capture else None)


@pytest.mark.parametrize(
    "method, args, attribute",
    [
        ("peek", (1, 2), SpanAttributes.CHROMADB_PEEK_LIMIT),
        ("peek", ("private text",), SpanAttributes.CHROMADB_PEEK_LIMIT),
        ("modify", ({"source": "private text"},), SpanAttributes.CHROMADB_MODIFY_NAME),
        ("get", (None, None, 1, 0, None, ["private text"]), SpanAttributes.CHROMADB_GET_INCLUDE),
    ],
)
def test_chroma_invalid_positional_values(exporter, collection, monkeypatch, method, args, attribute):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    with pytest.raises((TypeError, ValueError)) as original:
        getattr(type(collection), method).__wrapped__(collection, *args)
    with pytest.raises(type(original.value)) as traced:
        getattr(collection, method)(*args)

    assert str(traced.value) == str(original.value)
    span, = exporter.get_finished_spans()
    assert attribute not in span.attributes


def test_chroma_get_unprintable_filter(exporter, collection, monkeypatch):
    class Filter(dict):
        def __str__(self):
            raise ValueError("cannot serialize")

    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")
    result = collection.get(None, Filter(source="student info"), limit=1)

    assert result["ids"] == []
    span, = exporter.get_finished_spans()
    assert span.attributes[SpanAttributes.CHROMADB_GET_LIMIT] == 1
    assert SpanAttributes.CHROMADB_GET_WHERE not in span.attributes
