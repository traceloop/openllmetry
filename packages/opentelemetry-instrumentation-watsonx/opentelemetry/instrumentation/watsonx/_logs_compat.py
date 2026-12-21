"""Version-tolerant imports for the OpenTelemetry logs API.

opentelemetry-api 1.46 moved the logs API from ``opentelemetry._logs`` to
``opentelemetry.logs`` and left ``opentelemetry._logs`` as a deprecated alias that
will be removed. We support opentelemetry-api>=1.38, so import the new location
first and fall back to the old one.

Pass the instrumentation version to ``get_logger`` positionally: the keyword is
``instrumenting_library_version`` before 1.46 and ``version`` from 1.46 on.
"""

try:  # opentelemetry-api >= 1.46
    from opentelemetry.logs import Logger, LogRecord, get_logger
except ImportError:  # opentelemetry-api < 1.46
    from opentelemetry._logs import Logger, LogRecord, get_logger

__all__ = ["Logger", "LogRecord", "get_logger"]
