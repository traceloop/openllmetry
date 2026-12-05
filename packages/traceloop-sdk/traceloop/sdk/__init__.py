import os
import sys
import warnings
from pathlib import Path

from typing import Callable, List, Optional, Set, Union
from colorama import Fore
from opentelemetry.sdk.trace import SpanProcessor, ReadableSpan
from opentelemetry.sdk.trace.sampling import Sampler
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.sdk.metrics.export import MetricExporter
from opentelemetry.sdk._logs.export import LogExporter
from opentelemetry.sdk.resources import SERVICE_NAME
from opentelemetry.propagators.textmap import TextMapPropagator
from opentelemetry.util.re import parse_env_headers

from traceloop.sdk.images.image_uploader import ImageUploader
from traceloop.sdk.metrics.metrics import MetricsWrapper
from traceloop.sdk.logging.logging import LoggerWrapper
from traceloop.sdk.instruments import Instruments
from traceloop.sdk.config import (
    is_content_tracing_enabled,
    is_tracing_enabled,
    is_metrics_enabled,
    is_logging_enabled,
)
from traceloop.sdk.fetcher import Fetcher
from traceloop.sdk.tracing.tracing import (
    TracerWrapper,
    set_association_properties,
    set_external_prompt_tracing_context,
)
from typing import Dict
from traceloop.sdk.client.client import Client
from traceloop.sdk.associations.associations import AssociationProperty as AssociationProperty


def _pipeline_config(
    *,
    disable_batch: bool,
    processor,
    propagator,
    exporter,
    sampler,
    span_postprocess_callback,
    endpoint: str,
    headers: Dict[str, str],
):
    """Snapshot the inputs that determine the current tracer pipeline."""
    normalized_headers = (
        tuple(sorted(headers.items())) if isinstance(headers, dict) else headers
    )
    return (
        bool(disable_batch),
        id(processor) if processor is not None else None,
        id(propagator) if propagator is not None else None,
        id(exporter) if exporter is not None else None,
        id(sampler) if sampler is not None else None,
        id(span_postprocess_callback) if span_postprocess_callback is not None else None,
        endpoint,
        normalized_headers,
    )


def _detach_pipeline_processors(instance) -> None:
    """Remove this wrapper's processors from the shared OTel provider."""
    provider = getattr(instance, "_TracerWrapper__tracer_provider", None)
    multi = getattr(provider, "_active_span_processor", None)
    processors = getattr(multi, "_span_processors", ())
    targets = []
    for attr in (
        "_TracerWrapper__spans_processor",
        "_TracerWrapper__spans_processors",
    ):
        processor = getattr(instance, attr, None)
        if isinstance(processor, (list, tuple)):
            targets.extend(processor)
        elif processor is not None:
            targets.append(processor)
    target_ids = {
        id(processor)
        for processor in targets
        if getattr(processor, "_traceloop_processor", False)
    }
    if target_ids:
        multi._span_processors = tuple(
            processor
            for processor in processors
            if id(processor) not in target_ids
        )


def _prepare_tracer_pipeline(config) -> None:
    """Discard a stale singleton before reconfiguring the tracer pipeline."""
    previous = getattr(TracerWrapper, "_traceloop_pipeline_config", None)
    if previous == config and hasattr(TracerWrapper, "instance"):
        return
    instance = getattr(TracerWrapper, "instance", None)
    if instance is not None:
        try:
            instance.flush()
        except Exception:
            pass
        _detach_pipeline_processors(instance)
        delattr(TracerWrapper, "instance")
    TracerWrapper._traceloop_pipeline_config = config


class Traceloop:
    AUTO_CREATED_KEY_PATH = str(
        Path.home() / ".cache" / "traceloop" / "auto_created_key"
    )
    AUTO_CREATED_URL = str(Path.home() / ".cache" / "traceloop" / "auto_created_url")

    __tracer_wrapper: TracerWrapper
    __fetcher: Optional[Fetcher] = None
    __app_name: Optional[str] = None
    __client: Optional[Client] = None

    @staticmethod
    def init(
        app_name: str = sys.argv[0],
        api_endpoint: str = "https://api.traceloop.com",
        api_key: Optional[str] = None,
        enabled: Optional[bool] = None,
        headers: Dict[str, str] = {},
        disable_batch=False,
        telemetry_enabled: bool = True,
        exporter: Optional[SpanExporter] = None,
        metrics_exporter: MetricExporter = None,
        metrics_headers: Dict[str, str] = None,
        logging_exporter: LogExporter = None,
        logging_headers: Dict[str, str] = None,
        processor: Optional[Union[SpanProcessor, List[SpanProcessor]]] = None,
        propagator: TextMapPropagator = None,
        sampler: Optional[Sampler] = None,
        traceloop_sync_enabled: bool = False,
        should_enrich_metrics: bool = True,
        resource_attributes: dict = {},
        instruments: Optional[Set[Instruments]] = None,
        block_instruments: Optional[Set[Instruments]] = None,
        image_uploader: Optional[ImageUploader] = None,
        span_postprocess_callback: Optional[Callable[[ReadableSpan], None]] = None,
        endpoint_is_traceloop: Optional[bool] = False,
        use_attributes: Optional[bool] = None,
        use_legacy_attributes: Optional[bool] = None,
        trace_content: Optional[bool] = None,
    ) -> Optional[Client]:
        """Initialize Traceloop tracing, metrics, and instrumentation.

        Args:
            enabled: Controls whether tracing is enabled. If ``None`` (default),
                the ``TRACELOOP_TRACING_ENABLED`` environment variable is
                honored. If ``True`` or ``False`` is passed explicitly, it takes
                precedence over the environment variable.
            use_attributes: Controls how prompts/completions are emitted by the
                bundled instrumentations.
                If ``True`` (default), they are set as span attributes
                (``gen_ai.input.messages`` / ``gen_ai.output.messages``), per the current
                OpenTelemetry GenAI semantic-convention spec.
                If ``False``, they are emitted as OTel log events instead. This path
                requires the application to have configured an ``EventLoggerProvider``
                (via ``opentelemetry._events.set_event_logger_provider``); otherwise
                events have nowhere to go and no prompt/completion data will be recorded.
            use_legacy_attributes: Deprecated alias for ``use_attributes``. Will be
                removed in a future release.
            trace_content: Controls whether prompts/completions are captured by the
                bundled instrumentations. If ``None`` (default), the
                ``TRACELOOP_TRACE_CONTENT`` environment variable is honored as
                before. If ``True``/``False``, this works by setting
                ``os.environ["TRACELOOP_TRACE_CONTENT"]`` for the process, so:
                - it is process-wide, and any child process spawned afterwards
                  inherits it;
                - it persists across later ``init()`` calls — a subsequent call
                  with ``trace_content=None`` leaves it as-is, so the last
                  explicit value wins;
                - the per-association content allow-list
                  (``override_enable_content_tracing``) can still turn content
                  back on for specific spans even when ``trace_content=False``.
                The override is applied even if ``init()`` later returns early
                because the Traceloop API key is missing. It is *not* applied
                when ``enabled=False`` or when ``enabled`` is not provided and
                tracing is disabled via ``TRACELOOP_TRACING_ENABLED`` — both
                checks happen before this override runs.
        """
        if use_attributes is not None and use_legacy_attributes is not None:
            raise TypeError(
                "Cannot pass both `use_attributes` and `use_legacy_attributes`; "
                "`use_legacy_attributes` is deprecated, use `use_attributes` instead."
            )
        if use_legacy_attributes is not None:
            warnings.warn(
                "`use_legacy_attributes` is deprecated and will be removed in a "
                "future release; use `use_attributes` instead. The current OTel "
                "GenAI spec emits prompts/completions as span attributes "
                "(`gen_ai.input.messages` / `gen_ai.output.messages`), which is "
                "what `use_attributes=True` (the default) does. "
                "`use_attributes=False` opts into the events path instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            use_attributes = use_legacy_attributes
        if use_attributes is None:
            use_attributes = True

        if enabled is None:
            enabled = is_tracing_enabled()
        if not enabled:
            TracerWrapper.set_disabled(True)
            print(
                Fore.YELLOW
                + "Traceloop instrumentation is disabled via init flag"
                + Fore.RESET
            )
            return

        api_endpoint = os.getenv("TRACELOOP_BASE_URL") or api_endpoint
        api_key = os.getenv("TRACELOOP_API_KEY") or api_key
        Traceloop.__app_name = app_name

        if trace_content is not None:
            os.environ["TRACELOOP_TRACE_CONTENT"] = (
                "true" if trace_content else "false"
            )

        enable_content_tracing = is_content_tracing_enabled()

        if exporter and processor:
            warnings.warn(
                "Both 'exporter' and 'processor' were provided to Traceloop.init(). "
                "The 'exporter' will be ignored — your processor should already wrap the exporter. "
                "Wrap your exporter inside the processor, e.g.: SimpleSpanProcessor(my_exporter).",
                UserWarning,
                stacklevel=2,
            )

        if exporter or processor:
            print(Fore.GREEN + "Traceloop exporting traces to a custom exporter")

        headers = os.getenv("TRACELOOP_HEADERS") or headers

        if isinstance(headers, str):
            headers = parse_env_headers(headers)

        if (
            not exporter
            and not processor
            and api_endpoint == "https://api.traceloop.com"
            and not api_key
        ):
            print(
                Fore.RED
                + "Error: Missing Traceloop API key,"
                + " go to https://app.traceloop.com/settings/api-keys to create one"
            )
            print("Set the TRACELOOP_API_KEY environment variable to the key")
            print(Fore.RESET)
            return

        if not exporter and not processor and headers:
            print(
                Fore.GREEN
                + f"Traceloop exporting traces to {api_endpoint}, authenticating with custom headers"
            )

        if api_key and not exporter and not processor and not headers:
            print(
                Fore.GREEN
                + f"Traceloop exporting traces to {api_endpoint} authenticating with bearer token"
            )
            headers = {
                "Authorization": f"Bearer {api_key}",
            }

        print(Fore.RESET)

        # Tracer init
        resource_attributes.update({SERVICE_NAME: app_name})
        pipeline_config = _pipeline_config(
            disable_batch=disable_batch,
            processor=processor,
            propagator=propagator,
            exporter=exporter,
            sampler=sampler,
            span_postprocess_callback=span_postprocess_callback,
            endpoint=api_endpoint,
            headers=headers,
        )
        _prepare_tracer_pipeline(pipeline_config)
        TracerWrapper.set_disabled(False)
        TracerWrapper.set_static_params(
            resource_attributes, enable_content_tracing, api_endpoint, headers
        )
        Traceloop.__tracer_wrapper = TracerWrapper(
            disable_batch=disable_batch,
            processor=processor,
            propagator=propagator,
            exporter=exporter,
            sampler=sampler,
            should_enrich_metrics=should_enrich_metrics,
            image_uploader=image_uploader or ImageUploader(api_endpoint, api_key),
            instruments=instruments,
            block_instruments=block_instruments,
            span_postprocess_callback=span_postprocess_callback,
            use_attributes=use_attributes,
        )

        metrics_disabled_by_config = not is_metrics_enabled()
        has_custom_spans_pipeline = processor or exporter
        custom_trace_without_custom_metrics = has_custom_spans_pipeline and not metrics_exporter

        if metrics_disabled_by_config or custom_trace_without_custom_metrics:
            print(Fore.YELLOW + "Metrics are disabled" + Fore.RESET)
        else:
            metrics_endpoint = os.getenv("TRACELOOP_METRICS_ENDPOINT") or api_endpoint
            metrics_headers = (
                os.getenv("TRACELOOP_METRICS_HEADERS") or metrics_headers or headers
            )
            if metrics_exporter or processor:
                print(Fore.GREEN + "Traceloop exporting metrics to a custom exporter")

            MetricsWrapper.set_static_params(
                resource_attributes, metrics_endpoint, metrics_headers
            )
            Traceloop.__metrics_wrapper = MetricsWrapper(exporter=metrics_exporter)

        if is_logging_enabled() and (logging_exporter or not exporter):
            logging_endpoint = os.getenv("TRACELOOP_LOGGING_ENDPOINT") or api_endpoint
            logging_headers = (
                os.getenv("TRACELOOP_LOGGING_HEADERS") or logging_headers or headers
            )
            if logging_exporter or processor:
                print(Fore.GREEN + "Traceloop exporting logs to a custom exporter")

            LoggerWrapper.set_static_params(
                resource_attributes, logging_endpoint, logging_headers
            )
            Traceloop.__logger_wrapper = LoggerWrapper(exporter=logging_exporter)

        if (
            (api_endpoint.find("traceloop.com") != -1 or endpoint_is_traceloop)
            and api_key
            and (exporter is None)
            and (processor is None)
        ):
            if traceloop_sync_enabled:
                Traceloop.__fetcher = Fetcher(base_url=api_endpoint, api_key=api_key)
                Traceloop.__fetcher.run()
                print(
                    Fore.GREEN
                    + "Traceloop syncing configuration and prompts"
                    + Fore.RESET
                )
            Traceloop.__client = Client(
                api_key=api_key, app_name=app_name, api_endpoint=api_endpoint
            )
            return Traceloop.__client

    @staticmethod
    def set_association_properties(properties: dict) -> None:
        set_association_properties(properties)

    def set_prompt(template: str, variables: dict, version: int):
        set_external_prompt_tracing_context(template, variables, version)

    @staticmethod
    def get_default_span_processor(
        disable_batch: bool = False,
        api_endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        exporter: Optional[SpanExporter] = None
    ) -> SpanProcessor:
        """
        Creates and returns the default Traceloop span processor.

        This function allows users to get the default Traceloop span processor
        to combine it with their custom processors when using the processors parameter.

        Args:
            disable_batch: If True, uses SimpleSpanProcessor, otherwise BatchSpanProcessor
            api_endpoint: The endpoint URL for the exporter (uses current config if None)
            headers: Headers for the exporter (uses current config if None)
            exporter: Custom exporter to use (creates default if None)

        Returns:
            SpanProcessor: The default Traceloop span processor

        Example:
            # Get the default processor and combine with custom one
            default_processor = Traceloop.get_default_span_processor()
            custom_processor = MyCustomSpanProcessor()

            Traceloop.init(
                processors=[default_processor, custom_processor]
            )
        """
        from traceloop.sdk.tracing.tracing import get_default_span_processor
        if headers is None:
            if api_key is None:
                api_key = os.getenv("TRACELOOP_API_KEY")
            headers = {
                "Authorization": f"Bearer {api_key}",
            }
        if api_endpoint is None:
            api_endpoint = os.getenv("TRACELOOP_BASE_URL") or "https://api.traceloop.com"
        return get_default_span_processor(disable_batch, api_endpoint, headers, exporter)

    @staticmethod
    def get():
        """
        Returns the shared SDK client instance, using the current global configuration.

        To use the SDK as a singleton, first make sure you have called :func:`Traceloop.init()`
        at startup time. Then ``get()`` will return the same shared :class:`Traceloop.client.Client`
        instance each time. The client will be initialized if it has not been already.

        If you need to create multiple client instances with different configurations, instead of this
        singleton approach you can call the :class:`Traceloop.client.Client` constructor directly instead.
        """
        if not Traceloop.__client:
            raise Exception(
                "Client not initialized, you should call Traceloop.init() first. "
                "If you are still getting this error - you are missing the api key"
            )
        return Traceloop.__client
