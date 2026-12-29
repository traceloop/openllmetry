"""Fixtures for the release script tests: a consistent mini repo and fake distributions."""

import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEMCONV = "opentelemetry-semantic-conventions-ai"
OPENAI = "opentelemetry-instrumentation-openai"
ANTHROPIC = "opentelemetry-instrumentation-anthropic"
SDK = "traceloop-sdk"
CZ_VERSION = "4.20.6"

VERSION_PY = {
    SEMCONV: "opentelemetry/semconv_ai/version.py",
    OPENAI: "opentelemetry/instrumentation/openai/version.py",
    ANTHROPIC: "opentelemetry/instrumentation/anthropic/version.py",
    SDK: "traceloop/sdk/version.py",
}


def write_package(repo: Path, project: str, version: str) -> None:
    """Add one released package, with a semconv pin unless it is semconv itself."""
    package = repo / "packages" / project
    version_py = package / VERSION_PY[project]
    version_py.parent.mkdir(parents=True)
    version_py.write_text(f'__version__ = "{version}"\n')

    pyproject = f'[project]\nname = "{project}"\nversion = "{version}"\n'
    project_json = {"name": project, "targets": {"build-release": {}}}
    if project == SEMCONV:
        pyproject += "dependencies = []\n"
    else:
        pyproject += f'dependencies = [\n  "{SEMCONV}>={version},<1",\n]\n'
        pyproject += f'\n[tool.uv.sources]\n{SEMCONV} = {{ path = "../{SEMCONV}", editable = true }}\n'
        project_json["implicitDependencies"] = [SEMCONV]
    (package / "pyproject.toml").write_text(pyproject)
    (package / "project.json").write_text(json.dumps(project_json, indent=2))


def fake_repo(tmp_path: Path, version: str) -> Path:
    """Build a repo in which `check_tree(repo, version, CZ_VERSION)` finds nothing."""
    repo = tmp_path / "repo"
    entries = []
    for project, version_py in VERSION_PY.items():
        write_package(repo, project, version)
        entries.append(f"packages/{project}/pyproject.toml:^version")
        entries.append(f"packages/{project}/{version_py}")
        if project != SEMCONV:
            entries.append(f"packages/{project}/pyproject.toml:{SEMCONV}>=")

    listed = "".join(f'    "{entry}",\n' for entry in entries)
    (repo / ".cz.toml").write_text(f'[tool.commitizen]\nversion = "{version}"\nversion_files = [\n{listed}]\n')

    workflow = repo / ".github" / "workflows" / "release.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text(f"jobs:\n  bump:\n    with:\n      commitizen_version: {CZ_VERSION}\n")
    return repo


def _metadata(project: str, version: str, requires: list) -> str:
    lines = ["Metadata-Version: 2.3", f"Name: {project}", f"Version: {version}"]
    lines += [f"Requires-Dist: {requirement}" for requirement in requires]
    return "\n".join(lines) + "\n\nA description.\n"


def make_wheel(dir: Path, project: str, version: str, requires: list) -> Path:
    name = project.replace("-", "_")
    path = dir / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr(f"{name}-{version}.dist-info/METADATA", _metadata(project, version, requires))
    return path


def make_sdist(dir: Path, project: str, version: str, requires: list, pyproject_extra: str = "") -> Path:
    name = project.replace("-", "_")
    path = dir / f"{name}-{version}.tar.gz"
    files = {
        "PKG-INFO": _metadata(project, version, requires),
        "pyproject.toml": f'[project]\nname = "{project}"\nversion = "{version}"\n{pyproject_extra}',
    }
    with tarfile.open(path, "w:gz") as sdist:
        for filename, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(f"{name}-{version}/{filename}")
            info.size = len(data)
            sdist.addfile(info, io.BytesIO(data))
    return path
