"""Proxies that trace a stream while keeping the interface of the OpenAI SDK object.

Names prefixed with `_self_` are wrapt's convention for state kept on the proxy
rather than on the wrapped object.
"""

import inspect

from wrapt import ObjectProxy

from openai._streaming import AsyncStream, Stream


def is_streaming_response(response):
    return isinstance(response, Stream) or isinstance(response, AsyncStream)


def end_span(span):
    """End the span unless it already ended, whichever of the proxy and the processor is first."""
    if span.is_recording():
        span.end()


class _TracedObject(ObjectProxy):
    """Ends the span if the application drops the object without finishing with it."""

    def __init__(self, wrapped, span):
        super().__init__(wrapped)
        self._self_span = span

    def __del__(self):
        span = getattr(self, "_self_span", None)
        if span is not None:
            end_span(span)


class TracedStream(_TracedObject):
    """A `Stream` whose chunks are read through the telemetry generator `processor`."""

    def __init__(self, stream, span, processor):
        super().__init__(stream, span)
        self._self_processor = processor

    # Returns the proxy, not the processor: a `for` loop may hold the only reference,
    # and the span ends when the proxy is dropped.
    def __iter__(self):
        return self

    def __next__(self):
        return next(self._self_processor)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        try:
            self.__wrapped__.close()
        finally:
            end_span(self._self_span)


class TracedAsyncStream(_TracedObject):
    """An `AsyncStream` whose chunks are read through the telemetry generator `processor`."""

    def __init__(self, stream, span, processor):
        super().__init__(stream, span)
        self._self_processor = processor

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self._self_processor.__anext__()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self):
        try:
            await self.__wrapped__.close()
        finally:
            end_span(self._self_span)


class TracedRawResponse(_TracedObject):
    """The `with_raw_response` / `with_streaming_response` result of a streaming call.

    The SDK creates the stream in `parse()`, so that is where tracing is attached.
    """

    def __init__(self, response, span, trace_stream):
        super().__init__(response, span)
        self._self_trace_stream = trace_stream
        self._self_stream = None

    def parse(self, **kwargs):
        parsed = self.__wrapped__.parse(**kwargs)
        if inspect.isawaitable(parsed):
            return self._parse_async(parsed)
        return self._traced(parsed)

    async def _parse_async(self, parsed):
        return self._traced(await parsed)

    def _traced(self, parsed):
        if self._self_stream is None and is_streaming_response(parsed):
            self._self_stream = self._self_trace_stream(parsed)
            self._self_span = None  # ended by the stream from now on
        # The SDK returns the same stream when the response is parsed again.
        if self._self_stream is not None and self._self_stream.__wrapped__ is parsed:
            return self._self_stream
        return parsed
