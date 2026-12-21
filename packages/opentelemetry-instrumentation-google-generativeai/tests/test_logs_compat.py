"""The instrumentation must import on both sides of the opentelemetry-api 1.46 logs move.

opentelemetry-api 1.46 moved the logs API from ``opentelemetry._logs`` to
``opentelemetry.logs`` and deprecated the old module, which upstream will remove.
Each test imports every module of the instrumentation in a fresh interpreter with
one of the two modules made unimportable.
"""

import subprocess
import sys
import textwrap

import pytest

_PACKAGE = "opentelemetry.instrumentation.google_generativeai"

# Upstream removed ``opentelemetry._logs``. On opentelemetry-api < 1.46, which has no
# ``opentelemetry.logs`` yet, serve the old module under the new name.
_LOGS_ONLY = """
import importlib.util
if importlib.util.find_spec("opentelemetry.logs") is None:
    import opentelemetry._logs
    sys.modules["opentelemetry.logs"] = opentelemetry._logs
EXPECTED = importlib.import_module("opentelemetry.logs")
sys.modules["opentelemetry._logs"] = None
"""

# opentelemetry-api < 1.46: only ``opentelemetry._logs`` exists.
_LEGACY_LOGS_ONLY = """
import opentelemetry._logs
EXPECTED = opentelemetry._logs
sys.modules["opentelemetry.logs"] = None
"""

_IMPORT_ALL = """
import importlib
import pkgutil

package = importlib.import_module(PACKAGE)
for module in pkgutil.walk_packages(package.__path__, PACKAGE + "."):
    try:
        importlib.import_module(module.name)
    except ModuleNotFoundError as error:
        # Skip modules whose optional dependency is not installed, but fail on the logs API.
        if (error.name or "").startswith(("opentelemetry._logs", "opentelemetry.logs")):
            raise

compat = importlib.import_module(PACKAGE + "._logs_compat")
for name in ("Logger", "LogRecord", "get_logger"):
    assert getattr(compat, name) is getattr(EXPECTED, name), name
"""


@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(_LOGS_ONLY, id="opentelemetry.logs-only"),
        pytest.param(_LEGACY_LOGS_ONLY, id="opentelemetry._logs-only"),
    ],
)
def test_imports_with_logs_api_layout(layout):
    script = (
        f"import sys\nPACKAGE = {_PACKAGE!r}\n"
        + textwrap.dedent(layout)
        + textwrap.dedent(_IMPORT_ALL)
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
