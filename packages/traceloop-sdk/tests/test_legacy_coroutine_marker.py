"""Callables marked async the pre-3.12 way (as asgiref's markcoroutinefunction
does) must still get the async wrapper, as they did with the deprecated
asyncio.iscoroutinefunction."""

import asyncio
import asyncio.coroutines

import pytest
from opentelemetry import trace

from traceloop.sdk.decorators import task
from traceloop.sdk.utils import is_coroutine_function

pytestmark = pytest.mark.skipif(
    getattr(asyncio.coroutines, "_is_coroutine", None) is None,
    reason="this Python has no legacy coroutine marker",
)


def _legacy_marked(value):
    async def _body():
        await asyncio.sleep(0)
        # The task span must still be open while the awaited body runs.
        return value, trace.get_current_span().is_recording()

    def fn():
        return _body()

    fn._is_coroutine = asyncio.coroutines._is_coroutine
    return fn


def test_is_coroutine_function_honours_legacy_marker():
    assert is_coroutine_function(_legacy_marked(1))
    assert not is_coroutine_function(lambda: None)


def test_task_awaits_legacy_marked_callable(exporter):
    wrapped = task(name="legacy_marked_task")(_legacy_marked("done"))

    value, span_open_during_body = asyncio.run(wrapped())

    assert value == "done"
    assert span_open_during_body

    spans = [
        s for s in exporter.get_finished_spans() if s.name == "legacy_marked_task.task"
    ]
    assert len(spans) == 1
