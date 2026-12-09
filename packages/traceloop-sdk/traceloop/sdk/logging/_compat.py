"""Version-tolerant imports for the OpenTelemetry logs API.

traceloop-sdk supports ``opentelemetry-sdk>=1.38.0,<2``, and the logs API moved
around within that range:

* 1.38: ``opentelemetry.sdk._logs.export.LogExporter``.
* 1.39: ``LogExporter`` renamed to ``LogRecordExporter`` (old name kept as an alias).
* 1.46: ``opentelemetry.sdk._logs`` became a deprecated alias of
  ``opentelemetry.sdk.logs``, the ``LogExporter`` alias was removed, and
  ``LoggingHandler`` was removed from the SDK in favor of the one in
  ``opentelemetry-instrumentation-logging`` (available since 0.62b0). The OTLP
  ``_log_exporter`` modules became deprecated aliases of ``log_exporter``.

Newer locations are tried first so recent versions don't emit deprecation warnings.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from opentelemetry.exporter.otlp.proto.grpc._log_exporter import (
        OTLPLogExporter as GRPCLogExporter,
    )
    from opentelemetry.exporter.otlp.proto.http._log_exporter import (
        OTLPLogExporter as HTTPLogExporter,
    )
    from opentelemetry.instrumentation.logging.handler import LoggingHandler
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import (
        BatchLogRecordProcessor,
        LogRecordExporter,
    )
else:
    try:  # opentelemetry-sdk >= 1.46
        from opentelemetry.sdk.logs import LoggerProvider
        from opentelemetry.sdk.logs.export import (
            BatchLogRecordProcessor,
            LogRecordExporter,
        )
    except ImportError:
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor

        try:  # opentelemetry-sdk 1.39 - 1.45
            from opentelemetry.sdk._logs.export import LogRecordExporter
        except ImportError:  # opentelemetry-sdk 1.38
            from opentelemetry.sdk._logs.export import LogExporter as LogRecordExporter

    try:  # opentelemetry-instrumentation-logging >= 0.62b0
        from opentelemetry.instrumentation.logging.handler import LoggingHandler
    except ImportError:  # opentelemetry-sdk < 1.46 still ships its own handler
        from opentelemetry.sdk._logs import LoggingHandler

    try:  # opentelemetry-exporter-otlp >= 1.46
        from opentelemetry.exporter.otlp.proto.grpc.log_exporter import (
            OTLPLogExporter as GRPCLogExporter,
        )
        from opentelemetry.exporter.otlp.proto.http.log_exporter import (
            OTLPLogExporter as HTTPLogExporter,
        )
    except ImportError:
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import (
            OTLPLogExporter as GRPCLogExporter,
        )
        from opentelemetry.exporter.otlp.proto.http._log_exporter import (
            OTLPLogExporter as HTTPLogExporter,
        )

__all__ = [
    "BatchLogRecordProcessor",
    "GRPCLogExporter",
    "HTTPLogExporter",
    "LogRecordExporter",
    "LoggerProvider",
    "LoggingHandler",
]
