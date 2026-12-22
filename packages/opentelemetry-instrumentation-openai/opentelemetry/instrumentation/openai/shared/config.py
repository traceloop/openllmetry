from typing import Awaitable, Callable, Optional, Union

from opentelemetry.instrumentation.openai._logs_compat import Logger


class Config:
    enrich_assistant = False
    exception_logger = None
    get_common_metrics_attributes: Callable[[], dict] = lambda: {}
    upload_base64_image: Optional[
        Callable[[str, str, str, str], Union[str, Awaitable[str]]]
    ] = None
    enable_trace_context_propagation: bool = True
    use_legacy_attributes = True
    event_logger: Optional[Logger] = None
