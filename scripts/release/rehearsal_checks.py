"""Checks that stop a wrong version, pin or distribution from reaching PyPI.

Run by the release rehearsal. Every check fails closed: anything missing or unreadable is reported.
"""

import argparse
import email
import hashlib
import json
import os
import re
import sys
import tarfile
import tomllib
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name, parse_sdist_filename, parse_wheel_filename
from packaging.version import InvalidVersion, Version

SEMCONV = "opentelemetry-semantic-conventions-ai"
NOT_RELEASED = {"sample-app"}
# Released packages that don't use semconv. They are bumped and published like the others, without the
# semconv checks. Every other package must depend on it, so that a pin dropped by mistake is caught.
NO_SEMCONV: set[str] = set()
MANIFEST_NAME = "release-manifest.json"

SDK = "traceloop-sdk"
INSTRUMENTATION_PREFIX = "opentelemetry-instrumentation-"
SEMCONV_SOURCE = {"path": f"../{SEMCONV}", "editable": True}
PIN_PATTERN = f"{SEMCONV}>="
RELEASE_WORKFLOW = ".github/workflows/release.yml"
ARCHIVE_ERRORS = (OSError, EOFError, ValueError, zipfile.BadZipFile, tarfile.TarError, zlib.error)


class CheckError(Exception):
    """A file or distribution set is too broken to be checked further."""


@dataclass(frozen=True)
class Package:
    dir_name: str
    project: str
    group: str
    depends_on_semconv: bool


def _read_text(repo: Path, relative: str) -> str:
    try:
        return (repo / relative).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise CheckError(f"{relative}: cannot read: {error}") from error


def _read_table(repo: Path, relative: str, parse) -> dict:
    try:
        data = parse(_read_text(repo, relative))
    except ValueError as error:
        raise CheckError(f"{relative}: cannot parse: {error}") from error
    if not isinstance(data, dict):
        raise CheckError(f"{relative}: not a table")
    return data


def _get(data: dict, relative: str, dotted: str, kind: type):
    value = data
    for key in dotted.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    if not isinstance(value, kind):
        raise CheckError(f"{relative}: {dotted} is missing or not a {kind.__name__}")
    return value


def _parse_requirement(text: str, where: str) -> Requirement:
    try:
        return Requirement(text)
    except (InvalidRequirement, TypeError) as error:
        raise CheckError(f"{where}: invalid requirement {text!r}: {error}") from error


def _is_semconv(requirement: Requirement) -> bool:
    return canonicalize_name(requirement.name) == SEMCONV


def _needs_semconv(package: Package) -> bool:
    return package.project != SEMCONV and package.project not in NO_SEMCONV


def _semconv_dependencies(data: dict, relative: str) -> list[Requirement]:
    dependencies = _get(data, relative, "project.dependencies", list)
    return [r for r in (_parse_requirement(d, relative) for d in dependencies) if _is_semconv(r)]


def _group(project: str, relative: str) -> str:
    if project == SEMCONV:
        return "semconv"
    if project == SDK:
        return "sdk"
    if project.startswith(INSTRUMENTATION_PREFIX):
        return "instrumentation"
    raise CheckError(f"{relative}: unknown package {project!r}")


def discover_packages(repo: Path) -> list[Package]:
    """The released packages found on disk, regardless of what `.cz.toml` lists."""
    packages = []
    for path in sorted(repo.glob("packages/*/pyproject.toml")):
        dir_name = path.parent.name
        if dir_name in NOT_RELEASED:
            continue
        relative = f"packages/{dir_name}/pyproject.toml"
        data = _read_table(repo, relative, tomllib.loads)
        project = _get(data, relative, "project.name", str)
        depends = project != SEMCONV and bool(_semconv_dependencies(data, relative))
        packages.append(Package(dir_name, project, _group(project, relative), depends))
    if not any(package.project == SEMCONV for package in packages):
        raise CheckError(f"packages/: {SEMCONV} not found, is --repo right?")
    return packages


def _find_version_files(repo: Path, package: Package) -> list[str]:
    found = []
    for root, dirs, files in os.walk(repo / "packages" / package.dir_name):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in {"build", "dist", "node_modules"}]
        if "version.py" in files:
            found.append((Path(root) / "version.py").relative_to(repo).as_posix())
    return sorted(found)


def _contains_version(repo: Path, relative: str, pattern: str, version: str) -> str | None:
    try:
        lines = _read_text(repo, relative).splitlines()
        if pattern:
            lines = [line for line in lines if re.search(pattern, line)]
    except CheckError as error:
        return str(error)
    except re.error as error:
        return f".cz.toml: invalid version_files pattern for {relative}: {error}"
    # Bounded, so that 10.65.0 or 0.65.0rc1 do not count as 0.65.0.
    exact = re.compile(rf"(?<![\w.]){re.escape(version)}(?![\w.])")
    if any(exact.search(line) for line in lines):
        return None
    where = f" on a line matching {pattern!r}" if pattern else ""
    return f"{relative}: does not contain {version}{where}"


def _check_versions(repo: Path, packages: list[Package], version: str) -> list[str]:
    cz = _read_table(repo, ".cz.toml", tomllib.loads)
    cz_version = _get(cz, ".cz.toml", "tool.commitizen.version", str)
    entries = _get(cz, ".cz.toml", "tool.commitizen.version_files", list)

    problems = []
    if cz_version != version:
        problems.append(f".cz.toml: version is {cz_version}, expected {version}")

    listed = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise CheckError(f".cz.toml: version_files entry {entry!r} is not a string")
        path, _, pattern = entry.partition(":")
        listed.add((path, pattern))
    listed_paths = {path for path, _ in listed}
    to_check = set(listed)

    for package in packages:
        pyproject = f"packages/{package.dir_name}/pyproject.toml"
        required = [(pyproject, "^version")]
        if _needs_semconv(package):
            required.append((pyproject, PIN_PATTERN))
        for path, pattern in required:
            to_check.add((path, pattern))
            if (path, pattern) not in listed:
                problems.append(f".cz.toml: version_files is missing {path}:{pattern}")
        # _check_package compares the pin as a specifier set, which also accepts `<1,>=V`.
        # Without a pin to compare, the line check has to stay.
        if package.depends_on_semconv:
            to_check.discard((pyproject, PIN_PATTERN))

        version_files = _find_version_files(repo, package)
        if len(version_files) != 1:
            problems.append(f"{package.project}: expected exactly one version.py, found {version_files}")
            continue
        if version_files[0] not in listed_paths:
            problems.append(f".cz.toml: version_files is missing {version_files[0]}")
            to_check.add((version_files[0], ""))

    for path, pattern in sorted(to_check):
        problem = _contains_version(repo, path, pattern, version)
        if problem:
            problems.append(problem)
    return problems


def _check_package(repo: Path, package: Package, version: str) -> list[str]:
    base = f"packages/{package.dir_name}"
    project_json = f"{base}/project.json"
    project = _read_table(repo, project_json, json.loads)
    targets = _get(project, project_json, "targets", dict)

    problems = []
    if "build-release" not in targets:
        problems.append(f"{project_json}: no build-release target")
    if not _needs_semconv(package):
        if package.depends_on_semconv:
            problems.append(f"{base}/pyproject.toml: depends on {SEMCONV}, remove {package.project} from NO_SEMCONV")
        return problems

    implicit = project.get("implicitDependencies")
    if not isinstance(implicit, list) or SEMCONV not in implicit:
        problems.append(f"{project_json}: implicitDependencies does not include {SEMCONV}")

    relative = f"{base}/pyproject.toml"
    data = _read_table(repo, relative, tomllib.loads)
    pins = _semconv_dependencies(data, relative)
    expected = SpecifierSet(f">={version},<1")
    if len(pins) != 1:
        problems.append(f"{relative}: expected exactly one {SEMCONV} dependency, found {len(pins)}")
    for pin in pins:
        if pin.marker or pin.extras or pin.url:
            problems.append(f"{relative}: '{pin}' must have no marker, extras or URL")
        elif pin.specifier != expected:
            problems.append(f"{relative}: pin is '{pin}', expected '{SEMCONV}>={version},<1'")

    source = data.get("tool", {}).get("uv", {}).get("sources", {}).get(SEMCONV)
    if source != SEMCONV_SOURCE:
        problems.append(f"{relative}: [tool.uv.sources] {SEMCONV} is {source}, expected {SEMCONV_SOURCE}")
    return problems


def _check_workflow(repo: Path, commitizen_version: str) -> list[str]:
    expected = f"commitizen_version: {commitizen_version}"
    lines = _read_text(repo, RELEASE_WORKFLOW).splitlines()
    if any(line.strip() == expected for line in lines):
        return []
    return [f"{RELEASE_WORKFLOW}: no line '{expected}'"]


def _collect(check, *args) -> list[str]:
    """Run a check, turning an unreadable input into one of its messages."""
    try:
        return check(*args)
    except CheckError as error:
        return [str(error)]


def check_tree(repo: Path, version: str, commitizen_version: str) -> list[str]:
    """Check that the source tree is consistently at `version`."""
    try:
        Version(version)
        packages = discover_packages(repo)
    except (CheckError, InvalidVersion) as error:
        return [str(error)]

    problems = _collect(_check_versions, repo, packages, version)
    for package in packages:
        problems += _collect(_check_package, repo, package, version)
    problems += _collect(_check_workflow, repo, commitizen_version)
    return problems


def _match_dists(packages: list[Package], dist_dir: Path, version: str):
    """Pair each package with its wheel and sdist at `version`, and report everything else."""
    try:
        paths = sorted(dist_dir.iterdir())
    except OSError as error:
        raise CheckError(f"{dist_dir}: cannot list: {error}") from error

    projects = {package.project for package in packages}
    found: dict[tuple[str, str], list[Path]] = {}
    problems = []
    for path in paths:
        if path.name == MANIFEST_NAME:
            continue
        try:
            if path.name.endswith(".whl"):
                kind = "wheel"
                name, dist_version = parse_wheel_filename(path.name)[:2]
            else:
                kind = "sdist"
                name, dist_version = parse_sdist_filename(path.name)
        except ValueError:
            problems.append(f"{path.name}: unexpected file")
            continue
        if name not in projects or dist_version != Version(version) or not path.is_file():
            problems.append(f"{path.name}: unexpected file")
            continue
        found.setdefault((name, kind), []).append(path)

    pairs = []
    for package in packages:
        matches = {}
        for kind in ("wheel", "sdist"):
            candidates = found.get((package.project, kind), [])
            if len(candidates) == 1:
                matches[kind] = candidates[0]
            else:
                names = [path.name for path in candidates]
                problems.append(f"{package.project}: expected exactly one {kind} at {version}, found {names}")
        pairs.append((package, matches.get("wheel"), matches.get("sdist")))
    return pairs, problems


def _read_wheel(path: Path) -> str:
    with zipfile.ZipFile(path) as wheel:
        names = [n for n in wheel.namelist() if n.count("/") == 1 and n.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            raise CheckError(f"{path.name}: expected exactly one METADATA, found {len(names)}")
        return wheel.read(names[0]).decode("utf-8")


def _read_sdist(path: Path) -> dict[str, str]:
    with tarfile.open(path, "r:gz") as sdist:
        root = path.name.removesuffix(".tar.gz")
        texts = {}
        for name in ("PKG-INFO", "pyproject.toml"):
            try:
                member = sdist.extractfile(f"{root}/{name}")
            except KeyError:
                member = None
            if member is None:
                raise CheckError(f"{path.name}: no {root}/{name}")
            texts[name] = member.read().decode("utf-8")
        return texts


def _parse_metadata(text: str, filename: str):
    metadata = email.message_from_string(text)
    requirements = [_parse_requirement(r, filename) for r in metadata.get_all("Requires-Dist", [])]
    return metadata["Name"], metadata["Version"], requirements


def _check_wheel(package: Package, wheel: Path, version: str):
    try:
        text = _read_wheel(wheel)
    except ARCHIVE_ERRORS as error:
        raise CheckError(f"{wheel.name}: cannot read: {error}") from error
    name, wheel_version, requirements = _parse_metadata(text, wheel.name)

    problems = []
    if canonicalize_name(name or "") != package.project:
        problems.append(f"{wheel.name}: METADATA Name is {name}, expected {package.project}")
    if wheel_version != version:
        problems.append(f"{wheel.name}: METADATA Version is {wheel_version}, expected {version}")
    problems += [f"{wheel.name}: direct reference '{r}'" for r in requirements if r.url]

    pins = [r for r in requirements if _is_semconv(r)]
    if package.project == SEMCONV:
        problems += [f"{wheel.name}: requires itself: '{pin}'" for pin in pins]
    elif not _needs_semconv(package):
        problems += [f"{wheel.name}: requires '{pin}', but {package.project} is in NO_SEMCONV" for pin in pins]
    else:
        expected = f"{SEMCONV}>={version},<1"
        if len(pins) != 1:
            problems.append(f"{wheel.name}: expected exactly one {SEMCONV} requirement, found {len(pins)}")
        for pin in pins:
            if pin.marker:
                problems.append(f"{wheel.name}: '{pin}' must have no marker")
            elif pin.specifier != Requirement(expected).specifier:
                problems.append(f"{wheel.name}: requires '{pin}', expected '{expected}'")
    return problems, (canonicalize_name(name or ""), wheel_version, {str(r) for r in requirements})


def _check_sdist(sdist: Path, wheel_metadata) -> list[str]:
    try:
        texts = _read_sdist(sdist)
        pyproject = tomllib.loads(texts["pyproject.toml"])
    except ARCHIVE_ERRORS as error:
        raise CheckError(f"{sdist.name}: cannot read: {error}") from error
    name, sdist_version, requirements = _parse_metadata(texts["PKG-INFO"], sdist.name)

    problems = []
    if "sources" in pyproject.get("tool", {}).get("uv", {}):
        problems.append(f"{sdist.name}: pyproject.toml still has [tool.uv.sources]")
    if wheel_metadata is None:
        return problems
    sdist_metadata = (canonicalize_name(name or ""), sdist_version, {str(r) for r in requirements})
    for field, in_wheel, in_sdist in zip(("Name", "Version", "Requires-Dist"), wheel_metadata, sdist_metadata):
        if in_wheel != in_sdist:
            problems.append(f"{sdist.name}: PKG-INFO {field} is {in_sdist}, the wheel has {in_wheel}")
    return problems


def check_dists(repo: Path, dist_dir: Path, version: str) -> list[str]:
    """Check that `dist_dir` holds exactly the publishable distributions of `version`."""
    try:
        Version(version)
        pairs, problems = _match_dists(discover_packages(repo), dist_dir, version)
    except (CheckError, InvalidVersion) as error:
        return [str(error)]

    for package, wheel, sdist in pairs:
        wheel_metadata = None
        if wheel:
            try:
                wheel_problems, wheel_metadata = _check_wheel(package, wheel, version)
                problems += wheel_problems
            except CheckError as error:
                problems.append(str(error))
        if sdist:
            problems += _collect(_check_sdist, sdist, wheel_metadata)
    return problems


def write_manifest(repo: Path, dist_dir: Path, version: str, commit: str, out: Path) -> dict:
    """Record the hash of every distribution. Raises CheckError if the set is not exactly as expected."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise CheckError(f"source commit {commit!r} is not a 40-character hex SHA")
    pairs, problems = _match_dists(discover_packages(repo), dist_dir, version)
    if problems:
        raise CheckError("\n".join(problems))

    distributions = [
        {
            "project": package.project,
            "group": package.group,
            "version": version,
            "filename": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for package, wheel, sdist in pairs
        for path in (wheel, sdist)
    ]
    distributions.sort(key=lambda entry: entry["filename"])
    manifest = {"schema": 1, "version": version, "source_commit": commit, "distributions": distributions}
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def check_newer(version: str, previous: str) -> list[str]:
    try:
        if Version(version) > Version(previous):
            return []
    except InvalidVersion as error:
        return [str(error)]
    return [f"version {version} is not newer than the previous version {previous}"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("check-tree", "check-dists", "write-manifest"):
        sub = commands.add_parser(command)
        sub.add_argument("--repo", type=Path, required=True)
        sub.add_argument("--version", required=True)
        if command == "check-tree":
            sub.add_argument("--commitizen-version", required=True)
            sub.add_argument("--previous-version")
        else:
            sub.add_argument("--dist-dir", type=Path, required=True)
        if command == "write-manifest":
            sub.add_argument("--commit", required=True)
            sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "check-tree":
        problems = check_tree(args.repo, args.version, args.commitizen_version)
        if args.previous_version is not None:
            problems += check_newer(args.version, args.previous_version)
    elif args.command == "check-dists":
        problems = check_dists(args.repo, args.dist_dir, args.version)
    else:
        try:
            write_manifest(args.repo, args.dist_dir, args.version, args.commit, args.out)
            problems = []
        except (CheckError, InvalidVersion, OSError) as error:
            problems = [str(error)]

    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
