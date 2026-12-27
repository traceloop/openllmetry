"""Pytest plugin every tox SDK lane loads (PYTEST_PLUGINS in each package's tox.ini).

Prints the SDK version a lane runs, and stops the run if it isn't the one the lane pins.
Each run, tox-uv's sync puts the locked SDK back before commands_pre installs SDK_PIN, so
a run that skips commands_pre (e.g. `tox exec`) would test the wrong SDK without any error.
"""

import os
from importlib.metadata import version

import pytest
from packaging.requirements import Requirement

LANE = os.environ.get("TOX_ENV_NAME", "")
SDK_NAME = os.environ.get("SDK_NAME", "")
# One or more space-separated requirements, e.g. "openai==1.31.1 httpx<0.28".
PINS = [Requirement(pin) for pin in os.environ.get("SDK_PIN", "").split()]


def pytest_report_header(config):
    names = dict.fromkeys(name for name in [SDK_NAME, *(pin.name for pin in PINS)] if name)
    return f"SDK lane {LANE}: " + ", ".join(f"{name} {version(name)}" for name in names)


def pytest_sessionstart(session):
    if LANE.startswith("compat-") and not PINS:
        raise pytest.UsageError(f"{LANE} has no SDK_PIN in tox.ini")
    for pin in PINS:
        installed = version(pin.name)
        if not pin.specifier.contains(installed, prereleases=True):
            raise pytest.UsageError(f"{pin.name} {installed} is installed, but {LANE} wants {pin}")
