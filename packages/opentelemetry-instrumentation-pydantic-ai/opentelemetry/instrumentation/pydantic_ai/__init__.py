"""OpenTelemetry Pydantic AI instrumentation."""

import inspect
import logging
from contextlib import contextmanager
from typing import Collection, Optional

from opentelemetry import context as context_api, trace
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.pydantic_ai.span_processor import (
    PYDANTIC_AI_SEND_PROMPTS_ATTRIBUTE,
    PydanticAISpanProcessor,
)
from opentelemetry.instrumentation.pydantic_ai.utils import should_send_prompts
from opentelemetry.semconv_ai import PYDANTIC_AI_NATIVE_REQUEST_CONTEXT_KEY

logger = logging.getLogger(__name__)

_instruments = ("pydantic-ai-slim >= 2.85.0",)


class NativeRequestTracer:
    """Attach a sampling-independent signal while Pydantic AI opens model request spans."""

    def __init__(self, tracer):
        self._tracer = tracer

    def __getattr__(self, name):
        return getattr(self._tracer, name)

    def start_span(self, *args, **kwargs):
        span = self._tracer.start_span(*args, **kwargs)
        span.set_attribute(PYDANTIC_AI_SEND_PROMPTS_ATTRIBUTE, should_send_prompts())
        return span

    @contextmanager
    def start_as_current_span(self, name, *args, **kwargs):
        token = None
        send_prompts = should_send_prompts()
        if str(name).startswith("chat "):
            token = context_api.attach(context_api.set_value(PYDANTIC_AI_NATIVE_REQUEST_CONTEXT_KEY, True))
        try:
            with self._tracer.start_as_current_span(name, *args, **kwargs) as span:
                span.set_attribute(PYDANTIC_AI_SEND_PROMPTS_ATTRIBUTE, send_prompts)
                yield span
        finally:
            if token is not None:
                context_api.detach(token)


def _remove_span_processor(tracer_provider: object, processor: PydanticAISpanProcessor) -> None:
    """Best-effort removal of a registered SpanProcessor from an OTel SDK TracerProvider."""
    active_processor = getattr(tracer_provider, "_active_span_processor", None)
    if active_processor is None:
        return
    processors = getattr(active_processor, "_span_processors", None)
    if processors is None:
        return
    lock = getattr(active_processor, "_lock", None)
    if lock is not None:
        with lock:
            active_processor._span_processors = tuple(
                p for p in active_processor._span_processors if p is not processor
            )
    else:
        active_processor._span_processors = tuple(p for p in processors if p is not processor)


class PydanticAIInstrumentor(BaseInstrumentor):
    """Instrumentor for Pydantic AI that delegates to its native OpenTelemetry instrumentation.

    Rather than wrapping ``Agent.run`` / ``run_sync`` / ``run_stream`` / ``iter`` (which
    would create duplicate lifecycle spans), this instrumentor configures Pydantic AI's
    built-in ``Agent.instrument_all()`` with the user's configured ``TracerProvider`` and
    registers a lightweight ``PydanticAISpanProcessor`` to align emitted spans with
    OpenLLMetry semantic conventions.
    """

    def __init__(self) -> None:
        super().__init__()
        if not hasattr(self, "_processor"):
            self._processor: Optional[PydanticAISpanProcessor] = None
            self._tracer_provider: Optional[object] = None
            self._previous_instrument_default: Optional[object] = None

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs) -> None:
        try:
            from pydantic_ai import Agent
            from pydantic_ai.models.instrumented import InstrumentationSettings
        except ImportError:
            logger.debug(
                "pydantic-ai with native instrumentation (pydantic_ai.models.instrumented) is not installed; "
                "skipping Pydantic AI instrumentation."
            )
            return

        if not hasattr(Agent, "instrument_all"):
            logger.debug(
                "Installed pydantic-ai version does not expose Agent.instrument_all(); "
                "skipping Pydantic AI instrumentation."
            )
            return

        class RunAwareInstrumentationSettings(InstrumentationSettings):
            """Resolve native content capture against the active run policy."""

            @property
            def include_content(self) -> bool:
                return should_send_prompts()

            @include_content.setter
            def include_content(self, value: bool) -> None:
                self.__dict__["include_content"] = value

        tracer_provider = kwargs.get("tracer_provider") or trace.get_tracer_provider()
        meter_provider = kwargs.get("meter_provider")

        settings_kwargs: dict = {
            "tracer_provider": tracer_provider,
        }
        sig = inspect.signature(InstrumentationSettings.__init__)
        if meter_provider is not None and "meter_provider" in sig.parameters:
            settings_kwargs["meter_provider"] = meter_provider
        if "event_mode" in sig.parameters:
            settings_kwargs["event_mode"] = "attributes"

        settings = RunAwareInstrumentationSettings(**settings_kwargs)
        settings.tracer = NativeRequestTracer(settings.tracer)

        if self._previous_instrument_default is None:
            self._previous_instrument_default = getattr(Agent, "_instrument_default", False)

        Agent.instrument_all(settings)

        if hasattr(tracer_provider, "add_span_processor"):
            if self._processor is None:
                self._processor = PydanticAISpanProcessor()
                self._tracer_provider = tracer_provider
                tracer_provider.add_span_processor(self._processor)
            else:
                self._processor.activate()

    def _uninstrument(self, **kwargs) -> None:
        if self._processor is not None:
            self._processor.deactivate()
            if self._tracer_provider is not None:
                try:
                    _remove_span_processor(self._tracer_provider, self._processor)
                except Exception as e:
                    logger.debug("Could not remove PydanticAISpanProcessor: %s", e)
            self._processor = None
            self._tracer_provider = None

        try:
            from pydantic_ai import Agent

            if hasattr(Agent, "instrument_all"):
                previous = self._previous_instrument_default if self._previous_instrument_default is not None else False
                Agent.instrument_all(previous)
        except Exception as e:
            logger.debug("Could not disable Agent.instrument_all(): %s", e)
        finally:
            self._previous_instrument_default = None
