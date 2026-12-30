"""build-release.sh must build without [tool.uv.sources] and leave the developer's checkout as it was."""

import os
import signal
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "build-release.sh"
# CRLF and no final newline, so that anything but a byte-for-byte restore shows.
PYPROJECT = (
    b'[project]\r\nname = "x"\r\n\r\n[tool.uv.sources]\r\nsemconv = { path = "../semconv", editable = true }\r\n'
    b'\r\n[tool.ruff]\r\nline-length = 120'
)


@pytest.fixture
def build(tmp_path):
    """Start build-release.sh in a package, with a `uv` that saves the pyproject.toml it sees and runs `then`."""
    package, bin_dir, temp = tmp_path / "package", tmp_path / "bin", tmp_path / "temp"
    for path in (package, bin_dir, temp):
        path.mkdir()
    (package / "pyproject.toml").write_bytes(PYPROJECT)

    def start(then):
        uv = bin_dir / "uv"
        uv.write_text(f'#!/bin/bash\ncp pyproject.toml "{tmp_path}/seen.toml"\necho "$@" > "{tmp_path}/args"\n{then}\n')
        uv.chmod(0o755)
        env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "TMPDIR": str(temp)}
        return subprocess.Popen(["bash", str(SCRIPT)], cwd=package, env=env, stdout=subprocess.PIPE, text=True,
                                start_new_session=True)

    return start


def assert_built_without_sources_and_restored(tmp_path):
    seen = (tmp_path / "seen.toml").read_text()
    assert "tool.uv.sources" not in seen and "../semconv" not in seen
    assert "[project]" in seen and "[tool.ruff]" in seen
    assert (tmp_path / "args").read_text() == "build\n"
    assert (tmp_path / "package" / "pyproject.toml").read_bytes() == PYPROJECT
    assert [path.name for path in (tmp_path / "package").iterdir()] == ["pyproject.toml"]
    assert not list((tmp_path / "temp").iterdir())


@pytest.mark.parametrize("status", [0, 3])
def test_build_restores_pyproject(build, tmp_path, status):
    assert build(f"exit {status}").wait(timeout=30) == status
    assert_built_without_sources_and_restored(tmp_path)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_interrupted_build_restores_pyproject(build, tmp_path, signum):
    process = build("echo building; exec sleep 2")
    assert process.stdout.readline() == "building\n"
    os.killpg(process.pid, signum)  # like Ctrl-C, which reaches the build too
    assert process.wait(timeout=30) != 0
    assert_built_without_sources_and_restored(tmp_path)
