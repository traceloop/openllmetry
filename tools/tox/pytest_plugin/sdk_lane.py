"""Pytest plugin every tox SDK lane loads (PYTEST_PLUGINS in each package's tox.ini).

Prints the SDK version a lane runs, and stops the run if it isn't the one the lane is for.
- compat lanes: each run, tox-uv's sync puts the locked SDK back before commands_pre installs
  SDK_PIN, so a run that skips commands_pre (e.g. `tox exec`) would test the wrong SDK.
- canary lanes: when a [tool.uv] constraint conflicts with the newest SDK, uv installs an
  older one and exits 0, so the canary would pass without testing the new release.
"""

import json
import os
import subprocess
from importlib.metadata import version

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

LANE = os.environ.get("TOX_ENV_NAME", "")
# Both hold one or more space-separated requirements, e.g. "openai[datalib]" and
# "openai==1.31.1 httpx<0.28".
SDKS = [Requirement(sdk) for sdk in os.environ.get("SDK_NAME", "").split()]
PINS = [Requirement(pin) for pin in os.environ.get("SDK_PIN", "").split()]


def pytest_report_header(config):
    names = dict.fromkeys(req.name for req in [*SDKS, *PINS])
    return f"SDK lane {LANE}: " + ", ".join(f"{name} {version(name)}" for name in names)


def pytest_sessionstart(session):
    if LANE.startswith("compat-") and not PINS:
        raise pytest.UsageError(f"{LANE} has no SDK_PIN in tox.ini")
    for pin in PINS:
        installed = version(pin.name)
        if not pin.specifier.contains(installed, prereleases=True):
            raise pytest.UsageError(f"{pin.name} {installed} is installed, but {LANE} wants {pin}")
    if LANE.startswith("canary-"):
        _check_canary()


def _check_canary():
    if not SDKS:
        raise pytest.UsageError(f"{LANE} has no SDK_NAME in tox.ini")
    # Honors the lane's UV_EXCLUDE_NEWER, so "newest" means the newest release old enough to install.
    result = subprocess.run(["uv", "pip", "list", "--outdated", "--format=json"], capture_output=True, text=True)
    if result.returncode:
        raise pytest.UsageError(f"{LANE} could not look up the newest SDK release:\n{result.stderr}")
    newest = {canonicalize_name(pkg["name"]): pkg["latest_version"] for pkg in json.loads(result.stdout)}
    for sdk in SDKS:
        if latest := newest.get(canonicalize_name(sdk.name)):
            raise pytest.UsageError(
                f"{sdk.name} {version(sdk.name)} is installed, but {LANE} wants {latest}, the newest. "
                "Look for a [tool.uv] constraint or a dependency that blocks it."
            )
