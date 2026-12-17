import datetime
import json
import uuid

import pytest
from opentelemetry.instrumentation.weaviate.wrapper import InstrumentorFactory
from opentelemetry.sdk.trace import TracerProvider


@pytest.fixture
def span():
    tracer = TracerProvider().get_tracer(__name__)
    with tracer.start_as_current_span("test") as span:
        yield span


def test_uuid_argument_keeps_later_attributes(span):
    object_id = uuid.UUID("12345678-1234-5678-1234-567812345678")

    InstrumentorFactory.from_name("DataObject").instrument(
        "create",
        span,
        ({"author": "Robert"}, "Article"),
        {"uuid": object_id, "tenant": "tenant-a"},
    )

    prefix = "weaviate.data.crud_data.create"
    assert json.loads(span.attributes[f"{prefix}.data_object"]) == {"author": "Robert"}
    assert json.loads(span.attributes[f"{prefix}.uuid"]) == str(object_id)
    assert span.attributes[f"{prefix}.tenant"] == '"tenant-a"'


def test_datetime_property_is_recorded(span):
    published = datetime.datetime(2024, 5, 1, tzinfo=datetime.timezone.utc)

    InstrumentorFactory.from_name("_DataCollection").instrument(
        "insert", span, ({"title": "Dune", "published": published},), {}
    )

    properties = json.loads(span.attributes["weaviate.collections.data.insert.properties"])
    assert properties == {"title": "Dune", "published": str(published)}


def test_array_vector_is_recorded_as_list(span):
    class Vector:
        """Stands in for a numpy array without adding numpy to the test deps."""

        def __bool__(self):
            raise ValueError("The truth value of an array is ambiguous")

        def tolist(self):
            return [0.1, 0.2]

    InstrumentorFactory.from_name("_BatchCollection").instrument(
        "add_object", span, ({"title": "Dune"},), {"uuid": "abc", "vector": Vector()}
    )

    prefix = "db.weaviate.collections.batch.add_object"
    assert span.attributes[f"{prefix}.uuid"] == '"abc"'
    assert span.attributes[f"{prefix}.vector"] == "[0.1, 0.2]"
