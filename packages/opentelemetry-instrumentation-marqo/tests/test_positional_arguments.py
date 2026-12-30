"""Arguments passed positionally must still reach the span attributes."""

import pytest
from opentelemetry import trace
from opentelemetry.instrumentation.marqo.wrapper import _wrap
from opentelemetry.semconv_ai import SpanAttributes as AISpanAttributes


def call_wrapped(method, span_name, target, args, kwargs=None):
    tracer = trace.get_tracer(__name__)
    wrapper = _wrap(tracer, {"method": method, "span_name": span_name})
    return wrapper(target, None, args, kwargs or {})


def test_add_documents_counts_documents_passed_positionally(exporter):
    def add_documents(documents, tensor_fields=None):
        return {"status": "ok"}

    call_wrapped(
        "add_documents",
        "marqo.add_documents",
        add_documents,
        ([{"_id": "a"}, {"_id": "b"}],),
    )

    span = next(s for s in exporter.get_finished_spans() if s.name == "marqo.add_documents")
    assert span.attributes.get(AISpanAttributes.CHROMADB_ADD_DOCUMENTS_COUNT) == 2


def test_search_reads_query_passed_positionally(exporter):
    def search(q, limit=10):
        return {"hits": []}

    call_wrapped("search", "marqo.search", search, ("best outfit on the moon",))

    span = next(s for s in exporter.get_finished_spans() if s.name == "marqo.search")
    assert span.attributes.get("db.marqo.search.query") == "best outfit on the moon"


def test_delete_documents_counts_ids_passed_positionally(exporter):
    def delete_documents(ids):
        return {"status": "ok"}

    call_wrapped("delete_documents", "marqo.delete_documents", delete_documents, (["a", "b"],))

    span = next(s for s in exporter.get_finished_spans() if s.name == "marqo.delete_documents")
    assert span.attributes.get(AISpanAttributes.MILVUS_DELETE_IDS_COUNT) == 2


def test_keyword_calls_still_reach_the_span(exporter):
    def search(q, limit=10):
        return {"hits": []}

    call_wrapped("search", "marqo.search", search, (), {"q": "best outfit on the moon"})

    span = next(s for s in exporter.get_finished_spans() if s.name == "marqo.search")
    assert span.attributes.get("db.marqo.search.query") == "best outfit on the moon"


@pytest.mark.parametrize(
    "args, kwargs",
    [(("sensitive query",), {}), ((), {"q": "sensitive query"})],
    ids=["positional", "keyword"],
)
def test_query_is_left_out_when_content_capture_is_off(exporter, monkeypatch, args, kwargs):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    def search(q, limit=10):
        return {"hits": []}

    call_wrapped("search", "marqo.search", search, args, kwargs)

    span = next(s for s in exporter.get_finished_spans() if s.name == "marqo.search")
    assert "db.marqo.search.query" not in span.attributes


def test_counts_are_kept_when_content_capture_is_off(exporter, monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    def delete_documents(ids):
        return {"status": "ok"}

    call_wrapped("delete_documents", "marqo.delete_documents", delete_documents, (["a", "b"],))

    span = next(s for s in exporter.get_finished_spans() if s.name == "marqo.delete_documents")
    assert span.attributes.get(AISpanAttributes.MILVUS_DELETE_IDS_COUNT) == 2
