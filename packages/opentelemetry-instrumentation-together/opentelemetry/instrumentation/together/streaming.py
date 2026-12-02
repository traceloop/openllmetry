"""Instrumentation of `stream=True` responses.

`create(stream=True)` returns a stream that the app reads after `create` returns:
`Stream` / `AsyncStream` on together 2.x/3.x, a generator / async generator on
1.x. The span stays open until that stream is done. The proxies here pass every
chunk through unchanged, collect what the chunks carry into a dict shaped like a
non-streaming response, and end the span exactly once: when the stream is read to
the end, fails, is closed (directly or by its context manager) or is garbage
collected unread.
"""

import logging
import threading

from opentelemetry.instrumentation.together.utils import dont_throw, enum_value, model_as_dict
from opentelemetry.semconv_ai import LLMRequestTypeValues
from wrapt import ObjectProxy

logger = logging.getLogger(__name__)


def _get(obj, key):
    """`key` of a chunk part: SDK models (every together version) or plain dicts.
    Reading attributes avoids dumping every chunk to a dict."""
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


class _Choice:
    def __init__(self, index):
        self.index = index
        self.role = None
        self.content = []
        self.reasoning = []
        self.finish_reason = None
        # Tool call deltas, merged by their own index.
        self.tool_calls = {}

    def add_tool_call(self, delta):
        index = _get(delta, "index")
        if index is None:
            # No index: a delta with an id starts a tool call, one without
            # continues the last.
            if _get(delta, "id") or not self.tool_calls:
                index = len(self.tool_calls)
            else:
                index = list(self.tool_calls)[-1]
        tool_call = self.tool_calls.setdefault(
            index, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}}
        )
        if _get(delta, "id"):
            tool_call["id"] = _get(delta, "id")
        if _get(delta, "type"):
            tool_call["type"] = enum_value(_get(delta, "type"))
        function = _get(delta, "function")
        if function is not None:
            # Together sends the name once and the arguments in fragments.
            if _get(function, "name"):
                tool_call["function"]["name"] = _get(function, "name")
            if _get(function, "arguments"):
                tool_call["function"]["arguments"] += _get(function, "arguments")


class StreamAccumulator:
    """Collects streamed chunks into a dict with the shape `model_as_dict` gives a
    non-streaming response, so the response handling and metrics code is shared."""

    def __init__(self, llm_request_type):
        self._llm_request_type = llm_request_type
        self._id = None
        self._model = None
        self._usage = None
        self._choices = {}

    @dont_throw
    def add(self, chunk):
        if _get(chunk, "id"):
            self._id = _get(chunk, "id")
        if _get(chunk, "model"):
            self._model = _get(chunk, "model")
        if _get(chunk, "usage") is not None:
            # Together sends usage on the last chunk only.
            self._usage = _get(chunk, "usage")
        # together 2.x/3.x text completion chunks carry the finish reason on the
        # chunk instead of on the choice.
        chunk_finish_reason = _get(chunk, "finish_reason")
        for choice in _get(chunk, "choices") or []:
            self._add_choice(choice, chunk_finish_reason)

    def _add_choice(self, delta_choice, chunk_finish_reason):
        index = _get(delta_choice, "index") or 0
        choice = self._choices.get(index)
        if choice is None:
            choice = self._choices[index] = _Choice(index)

        finish_reason = _get(delta_choice, "finish_reason") or chunk_finish_reason
        if finish_reason:
            choice.finish_reason = finish_reason

        delta = _get(delta_choice, "delta")
        if self._llm_request_type == LLMRequestTypeValues.COMPLETION:
            # Completion chunks carry the text in `text` (2.x/3.x) or
            # `delta.content` (1.x).
            text = _get(delta_choice, "text") or _get(delta, "content")
            if text:
                choice.content.append(text)
            return

        # Chat chunks carry everything in `delta`.
        if delta is None:
            return
        if _get(delta, "role"):
            choice.role = enum_value(_get(delta, "role"))
        content = _get(delta, "content")
        if content:
            choice.content.append(content)
        reasoning = _get(delta, "reasoning_content") or _get(delta, "reasoning")
        if reasoning:
            choice.reasoning.append(reasoning)
        for tool_call in _get(delta, "tool_calls") or []:
            choice.add_tool_call(tool_call)

    def _choice_as_dict(self, choice):
        content = "".join(choice.content) if choice.content else None
        result = {"index": choice.index, "finish_reason": choice.finish_reason}
        if self._llm_request_type == LLMRequestTypeValues.COMPLETION:
            result["text"] = content
            return result

        message = {"role": choice.role or "assistant", "content": content}
        if choice.reasoning:
            message["reasoning_content"] = "".join(choice.reasoning)
        if choice.tool_calls:
            message["tool_calls"] = [choice.tool_calls[index] for index in sorted(choice.tool_calls)]
        result["message"] = message
        return result

    @dont_throw
    def response(self):
        """What the chunks so far carried, or None when it can't be built (the span
        then still ends, without it)."""
        response = {
            "id": self._id,
            "model": self._model,
            "choices": [self._choice_as_dict(self._choices[index]) for index in sorted(self._choices)],
        }
        usage = model_as_dict(self._usage)
        if isinstance(usage, dict):
            response["usage"] = usage
        return response


class StreamTelemetry:
    """A stream's telemetry, shared by the sync and async proxies: collects its
    chunks and ends its span once, through `end_with_response` (given what was
    collected and whether the stream was read to the end) or `end_with_error`
    (given the error and what was collected), whichever runs first."""

    def __init__(self, llm_request_type, end_with_response, end_with_error):
        self.accumulator = StreamAccumulator(llm_request_type)
        self._end_with_response = end_with_response
        self._end_with_error = end_with_error
        self._ended = False
        self._lock = threading.Lock()

    def _claim_end(self):
        with self._lock:
            if self._ended:
                return False
            self._ended = True
            return True

    @dont_throw
    def end(self, completed=False):
        """`completed`: the stream was read to the end, rather than closed or
        garbage collected first."""
        if self._claim_end():
            # `{}` when the response can't be built, so the call's duration is
            # still recorded.
            self._end_with_response(self.accumulator.response() or {}, completed)

    @dont_throw
    def end_with_error(self, error):
        if self._claim_end():
            self._end_with_error(error, self.accumulator.response())


class _StreamProxy(ObjectProxy):
    """Base of the stream proxies. Attributes not defined here (e.g. `.response`
    on 2.x/3.x) are read from the wrapped stream. Names prefixed with `_self_` are
    wrapt's convention for state kept on the proxy rather than on the wrapped
    object."""

    # wrapt's ObjectProxy defines `__enter__` / `__exit__`, which would make every
    # proxy look like a context manager. None (as in `__hash__ = None`) says it is
    # not one: `with` raises TypeError and the context manager ABCs don't match, as
    # for a together 1.x generator. The `*ContextManager` subclasses, used for the
    # 2.x/3.x streams that are context managers, define them.
    __enter__ = __exit__ = __aenter__ = __aexit__ = None

    def __init__(self, stream, telemetry):
        super().__init__(stream)
        self._self_telemetry = telemetry

    def __del__(self):
        telemetry = getattr(self, "_self_telemetry", None)
        if telemetry is not None:
            telemetry.end()


class TogetherStream(_StreamProxy):
    """Wraps a sync stream: a together 2.x/3.x `Stream` or a together 1.x generator."""

    def __iter__(self):
        return self

    def __next__(self):
        try:
            chunk = self.__wrapped__.__next__()
        except StopIteration:
            self._self_telemetry.end(completed=True)
            raise
        except BaseException as e:
            self._self_telemetry.end_with_error(e)
            raise
        self._self_telemetry.accumulator.add(chunk)
        return chunk

    @property
    def close(self):
        return _ending_span(self.__wrapped__.close, self._self_telemetry)


class TogetherStreamContextManager(TogetherStream):
    """Wraps a together 2.x/3.x `Stream`, which is also a context manager."""

    def __enter__(self):
        # Returns the proxy, so iteration stays instrumented.
        self.__wrapped__.__enter__()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return self.__wrapped__.__exit__(exc_type, exc_value, traceback)
        finally:
            self._self_telemetry.end()


class AsyncTogetherStream(_StreamProxy):
    """Wraps an async stream: a together 2.x/3.x `AsyncStream` or a together 1.x
    async generator."""

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            chunk = await self.__wrapped__.__anext__()
        except StopAsyncIteration:
            self._self_telemetry.end(completed=True)
            raise
        except BaseException as e:
            # BaseException so the span also ends on asyncio cancellation.
            self._self_telemetry.end_with_error(e)
            raise
        self._self_telemetry.accumulator.add(chunk)
        return chunk

    @property
    def close(self):
        """`AsyncStream.close()` (together 2.x/3.x)."""
        return _async_ending_span(self.__wrapped__.close, self._self_telemetry)

    @property
    def aclose(self):
        """`aclose()` of together 1.x's async generator."""
        return _async_ending_span(self.__wrapped__.aclose, self._self_telemetry)


class AsyncTogetherStreamContextManager(AsyncTogetherStream):
    """Wraps a together 2.x/3.x `AsyncStream`, which is also an async context manager."""

    async def __aenter__(self):
        await self.__wrapped__.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        try:
            return await self.__wrapped__.__aexit__(exc_type, exc_value, traceback)
        finally:
            self._self_telemetry.end()


def wrap_stream(stream, telemetry, is_async):
    """`stream` in a proxy that is a context manager only when `stream` is one
    (`with` looks the methods up on the type)."""
    if is_async:
        is_context_manager = hasattr(type(stream), "__aenter__")
        cls = AsyncTogetherStreamContextManager if is_context_manager else AsyncTogetherStream
    else:
        is_context_manager = hasattr(type(stream), "__enter__")
        cls = TogetherStreamContextManager if is_context_manager else TogetherStream
    return cls(stream, telemetry)


# The proxies' close methods are properties that look the method up on the
# wrapped stream first: a stream without it (e.g. `aclose` on a 2.x/3.x
# `AsyncStream`) raises AttributeError as the SDK object does, so `hasattr` gives
# the same answer with and without instrumentation.


def _ending_span(close, telemetry):
    def _close():
        try:
            return close()
        finally:
            telemetry.end()

    return _close


def _async_ending_span(close, telemetry):
    async def _close():
        try:
            return await close()
        finally:
            telemetry.end()

    return _close
