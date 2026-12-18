import json

from pydantic import BaseModel

from opentelemetry.instrumentation.langchain.utils import CallbackFilteredJSONEncoder


class PydanticV2Model(BaseModel):
    name: str
    age: int


def test_pydantic_v2_uses_model_dump():
    model = PydanticV2Model(name="Alice", age=30)
    assert json.loads(json.dumps(model, cls=CallbackFilteredJSONEncoder)) == {"name": "Alice", "age": 30}


def test_pydantic_v2_no_double_encoding():
    # Regression: model_dump_json() would emit a JSON-encoded string literal.
    model = PydanticV2Model(name="Alice", age=30)
    parsed = json.loads(json.dumps(model, cls=CallbackFilteredJSONEncoder))
    assert isinstance(parsed, dict), "result must decode to a dict, not a string"


def test_default_strips_callbacks_from_dict_without_mutating():
    data = {"callbacks": ["cb1"], "key": "value"}
    result = CallbackFilteredJSONEncoder().default(data)
    assert result == {"key": "value"}
    assert data == {"callbacks": ["cb1"], "key": "value"}


def test_json_dumps_strips_top_level_callbacks_without_mutating():
    data = {"callbacks": [object()], "key": "value"}
    parsed = json.loads(json.dumps(data, cls=CallbackFilteredJSONEncoder))
    assert parsed == {"key": "value"}
    assert "callbacks" in data


def test_json_dumps_strips_nested_callbacks_in_dicts_lists_and_tuples():
    data = {
        "callbacks": ["top"],
        "nested": {"callbacks": ["inner"], "keep": 1},
        "items": [{"callbacks": ["in_list"], "id": "a"}, {"id": "b"}],
        "pair": ({"callbacks": ["in_tuple"], "ok": True},),
    }
    parsed = json.loads(json.dumps(data, cls=CallbackFilteredJSONEncoder))
    assert parsed == {
        "nested": {"keep": 1},
        "items": [{"id": "a"}, {"id": "b"}],
        "pair": [{"ok": True}],
    }
    assert "callbacks" in data
    assert "callbacks" in data["nested"]
    assert "callbacks" in data["items"][0]
    assert "callbacks" in data["pair"][0]


def test_json_dumps_strips_callbacks_from_pydantic_and_to_json_objects():
    class ModelWithCallbacks(BaseModel):
        name: str
        callbacks: list[str]

    class CustomToJson:
        def to_json(self):
            return {"callbacks": ["secret"], "kind": "custom"}

    payload = {
        "model": ModelWithCallbacks(name="run", callbacks=["cb"]),
        "custom": CustomToJson(),
    }
    parsed = json.loads(json.dumps(payload, cls=CallbackFilteredJSONEncoder))
    assert parsed == {
        "model": {"name": "run"},
        "custom": {"kind": "custom"},
    }


def test_non_basemodel_with_dict_attribute_is_not_called():
    # The BaseModel gate prevents this from invoking the non-callable .dict attribute,
    # which would otherwise raise TypeError.
    class HasDictDataAttribute:
        dict = {"not": "callable"}

    result = json.dumps(HasDictDataAttribute(), cls=CallbackFilteredJSONEncoder)
    assert isinstance(json.loads(result), str)
