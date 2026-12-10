"""traceloop.sdk must import and export logs across the supported opentelemetry-sdk range.

The subprocess tests import traceloop.sdk against the logs module layout of other
releases. When the installed opentelemetry-sdk predates that layout, they reshape it first:

* 1.46 added ``opentelemetry.sdk.logs`` and removed ``LogExporter`` and the SDK's
  ``LoggingHandler`` (https://github.com/traceloop/openllmetry/issues/4820). With 1.46 or
  newer installed, the test runs against the real layout without patching.
* 1.38 only has ``LogExporter``; ``LogRecordExporter`` arrived in 1.39. This layout can
  only be built from 1.39 - 1.45, which still ship both names.
"""

import importlib.util
import logging
import subprocess
import sys
import textwrap

import pytest

from traceloop.sdk.logging.logging import init_logging_provider

try:
    from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter
except ImportError:
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter


_SDK_HAS_LOGS_MODULE = importlib.util.find_spec("opentelemetry.sdk.logs") is not None

_SDK_1_46_LAYOUT = """
import importlib.util

if importlib.util.find_spec("opentelemetry.sdk.logs") is None:
    import types

    import opentelemetry.sdk._logs as old_logs
    import opentelemetry.sdk._logs.export as old_export

    new_logs = types.ModuleType("opentelemetry.sdk.logs")
    new_logs.__path__ = []
    new_logs.LoggerProvider = old_logs.LoggerProvider
    new_export = types.ModuleType("opentelemetry.sdk.logs.export")
    for name in ("BatchLogRecordProcessor", "LogRecordExporter", "InMemoryLogRecordExporter"):
        setattr(new_export, name, getattr(old_export, name))
    sys.modules["opentelemetry.sdk.logs"] = new_logs
    sys.modules["opentelemetry.sdk.logs.export"] = new_export

    del old_export.LogExporter
    del old_logs.LoggingHandler

import opentelemetry.sdk.logs.export as logs_export

EXPECTED_EXPORTER = logs_export.LogRecordExporter
IN_MEMORY_EXPORTER = logs_export.InMemoryLogRecordExporter
"""

_SIMULATE_SDK_1_38 = """
# The installed OTLP exporters need LogRecordExporter; 1.38 exporters used LogExporter.
import opentelemetry.exporter.otlp.proto.grpc._log_exporter  # noqa: F401
import opentelemetry.exporter.otlp.proto.http._log_exporter  # noqa: F401
import opentelemetry.sdk._logs.export as old_export

EXPECTED_EXPORTER = old_export.LogExporter
IN_MEMORY_EXPORTER = old_export.InMemoryLogRecordExporter
del old_export.LogRecordExporter
"""

_IMPORT_AND_EXPORT_A_LOG = """
import logging

import traceloop.sdk  # noqa: F401
from traceloop.sdk.logging import _compat
from traceloop.sdk.logging.logging import init_logging_provider

assert _compat.LogRecordExporter is EXPECTED_EXPORTER, _compat.LogRecordExporter

exporter = IN_MEMORY_EXPORTER()
provider = init_logging_provider(exporter)
logging.getLogger("compat-test").warning("hello from compat test")
provider.force_flush()
bodies = [log.log_record.body for log in exporter.get_finished_logs()]
assert len(bodies) == 1 and bodies[0].endswith("hello from compat test"), bodies
"""


def _run_with_layout(simulation: str) -> subprocess.CompletedProcess:
    script = "import sys\n" + textwrap.dedent(simulation) + textwrap.dedent(_IMPORT_AND_EXPORT_A_LOG)
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    "simulation",
    [
        pytest.param(_SDK_1_46_LAYOUT, id="opentelemetry-sdk-1.46"),
        pytest.param(
            _SIMULATE_SDK_1_38,
            id="opentelemetry-sdk-1.38",
            marks=pytest.mark.skipif(
                _SDK_HAS_LOGS_MODULE,
                reason="opentelemetry-sdk >= 1.46 no longer ships LogExporter, so the 1.38 layout can't be built",
            ),
        ),
    ],
)
def test_sdk_imports_and_exports_logs_with_logs_api_layout(simulation):
    result = _run_with_layout(simulation)

    assert result.returncode == 0, result.stderr


@pytest.fixture
def root_logger():
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    yield root
    for handler in root.handlers:
        handler.close()
    root.handlers = saved_handlers
    root.setLevel(saved_level)


def test_logging_provider_exports_stdlib_logs(root_logger):
    # init_logging_provider relies on logging.basicConfig, which does nothing while the
    # root logger has handlers, and pytest attaches its capture handlers for each phase.
    root_logger.handlers = []
    exporter = InMemoryLogRecordExporter()
    provider = init_logging_provider(exporter, {"service.name": "compat-test"})
    try:
        logging.getLogger("compat-test").warning("hello from traceloop")
        provider.force_flush()

        logs = exporter.get_finished_logs()
        assert len(logs) == 1
        # logging.basicConfig gives the handler a formatter, so the body is the formatted line.
        assert logs[0].log_record.body.endswith("hello from traceloop")
        assert logs[0].resource.attributes["service.name"] == "compat-test"
    finally:
        provider.shutdown()
