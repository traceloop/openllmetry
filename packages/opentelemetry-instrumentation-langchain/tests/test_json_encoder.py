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


def test_strip_callbacks_reuses_memo_for_aliased_dag():
    node = {"callbacks": ["cb"], "leaf": 1}
    for _ in range(30):
        node = {"callbacks": ["cb"], "left": node, "right": node}

    stripped = CallbackFilteredJSONEncoder._strip_callbacks(node)
    assert "callbacks" not in stripped
    assert stripped["left"] is stripped["right"]


def test_strip_callbacks_preserves_circular_reference_error():
    cyclic = {"callbacks": ["cb"]}
    cyclic["self"] = cyclic

    try:
        json.dumps(cyclic, cls=CallbackFilteredJSONEncoder)
        raise AssertionError("Expected ValueError for circular reference")
    except ValueError:
        pass


def test_strip_callbacks_handles_deep_nesting_without_recursion_error():
    depth = 1500
    root = {"callbacks": ["cb"], "value": 42}
    curr = root
    for _ in range(depth):
        nxt = {"callbacks": ["cb"]}
        curr["child"] = nxt
        curr = nxt

    stripped = CallbackFilteredJSONEncoder._strip_callbacks(root)
    node = stripped
    for _ in range(depth):
        assert "callbacks" not in node
        node = node["child"]
    assert "callbacks" not in node


def test_strip_callbacks_preserves_callbacks_in_schema_properties():
    data = {
        "name": "search_tool",
        "description": "Tool description",
        "parameters": {
            "type": "object",
            "properties": {
                "callbacks": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "User callbacks for the search",
                },
                "query": {"type": "string"},
            },
        },
        "callbacks": ["handler"],
    }
    parsed = json.loads(json.dumps(data, cls=CallbackFilteredJSONEncoder))
    assert parsed == {
        "name": "search_tool",
        "description": "Tool description",
        "parameters": {
            "type": "object",
            "properties": {
                "callbacks": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "User callbacks for the search",
                },
                "query": {"type": "string"},
            },
        },
    }
    assert "callbacks" not in parsed
    assert "callbacks" in parsed["parameters"]["properties"]


def test_strip_callbacks_handles_shared_dictionary_across_contexts():
    shared = {"callbacks": {"type": "string"}, "description": "a field"}
    # default first, properties second
    data1 = {"default": shared, "properties": shared}
    parsed1 = json.loads(json.dumps(data1, cls=CallbackFilteredJSONEncoder))
    assert parsed1["default"] == {"description": "a field"}
    assert parsed1["properties"] == {
        "callbacks": {"type": "string"},
        "description": "a field",
    }

    # properties first, default second
    data2 = {"properties": shared, "default": shared}
    parsed2 = json.loads(json.dumps(data2, cls=CallbackFilteredJSONEncoder))
    assert parsed2["default"] == {"description": "a field"}
    assert parsed2["properties"] == {
        "callbacks": {"type": "string"},
        "description": "a field",
    }


def test_strip_callbacks_preserves_callbacks_in_defs():
    data = {
        "parameters": {
            "$defs": {
                "callbacks": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                }
            },
            "definitions": {
                "callbacks": {
                    "type": "string",
                }
            },
        },
        "callbacks": ["strip_me"],
    }
    parsed = json.loads(json.dumps(data, cls=CallbackFilteredJSONEncoder))
    assert "callbacks" not in parsed
    assert "callbacks" in parsed["parameters"]["$defs"]
    assert "callbacks" in parsed["parameters"]["definitions"]


