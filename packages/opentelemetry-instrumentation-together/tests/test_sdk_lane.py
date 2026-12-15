import os
import subprocess
import sys
from pathlib import Path

from tests.sdk_lane import check_lane

PACKAGE_DIR = Path(__file__).resolve().parents[1]


def test_no_expected_version_passes():
    assert check_lane(None, "3.4.0") is None
    assert check_lane("", "3.4.0") is None


def test_matching_version_passes():
    assert check_lane("2.42.0", "2.42.0") is None


def test_mismatch_names_both_versions():
    msg = check_lane("3.4.0", "1.6.0")
    assert "3.4.0" in msg and "1.6.0" in msg


def test_session_fails_on_mismatch():
    env = {**os.environ, "EXPECTED_SDK_VERSION": "0.0.0"}
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_sdk_lane.py", "-q", "-k", "test_no_expected_version_passes"],
        cwd=PACKAGE_DIR,
        env=env,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 4
    assert "expected 0.0.0" in r.stdout + r.stderr
