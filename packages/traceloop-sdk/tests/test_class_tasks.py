import json

import pytest
from opentelemetry.semconv_ai import SpanAttributes
from traceloop.sdk.decorators import agent, task, tool


def test_instance_method_task(exporter):
    class TestService:
        @task(name="instance_method_task")
        def test_method(self, data: str):
            return f"Processed: {data}"

    service = TestService()
    result = service.test_method("test data")

    spans = exporter.get_finished_spans()
    assert [span.name for span in spans] == ["instance_method_task.task"]

    task_span = spans[0]
    assert json.loads(task_span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT]) == {
        "args": ["TestService", "test data"],
        "kwargs": {},
    }
    assert (
        json.loads(task_span.attributes.get(SpanAttributes.TRACELOOP_ENTITY_OUTPUT))
        == result
    )
    assert (
        task_span.attributes[SpanAttributes.TRACELOOP_ENTITY_NAME]
        == "instance_method_task"
    )


def test_class_decorator_task(exporter):
    @task(name="class_decorator_task", method_name="test_method")
    class TestService:
        def test_method(self, data: str):
            return f"Processed: {data}"

    service = TestService()
    result = service.test_method("test data")

    spans = exporter.get_finished_spans()
    assert [span.name for span in spans] == ["class_decorator_task.task"]

    task_span = spans[0]
    assert json.loads(task_span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT]) == {
        "args": ["TestService", "test data"],
        "kwargs": {},
    }
    assert (
        json.loads(task_span.attributes.get(SpanAttributes.TRACELOOP_ENTITY_OUTPUT))
        == result
    )
    assert (
        task_span.attributes[SpanAttributes.TRACELOOP_ENTITY_NAME]
        == "class_decorator_task"
    )


def test_tool_preserves_inherited_staticmethod(exporter):
    class BaseTool:
        @staticmethod
        def run(text):
            return text.strip()

    @tool(name="trim", method_name="run")
    class TrimTool(BaseTool):
        pass

    assert TrimTool().run(" hello ") == "hello"
    assert TrimTool.run(" world ") == "world"
    assert BaseTool.run(" base ") == "base"
    spans = exporter.get_finished_spans()
    assert [span.name for span in spans] == ["trim.tool", "trim.tool"]
    assert json.loads(spans[0].attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT])["args"] == [" hello "]


@pytest.mark.asyncio
async def test_agent_classmethod_binds_to_calling_subclass(exporter):
    @agent(name="assistant", method_name="run")
    class Assistant:
        @classmethod
        async def run(cls, text):
            return f"{cls.__name__}: {text}"

    class Specialist(Assistant):
        pass

    assert await Assistant.run("base") == "Assistant: base"
    assert await Specialist.run("first") == "Specialist: first"
    assert await Specialist().run("second") == "Specialist: second"
    spans = exporter.get_finished_spans()
    assert [span.name for span in spans] == ["assistant.agent"] * 3
    inputs = [json.loads(span.attributes[SpanAttributes.TRACELOOP_ENTITY_INPUT]) for span in spans]
    assert [item["args"] for item in inputs] == [["base"], ["first"], ["second"]]
