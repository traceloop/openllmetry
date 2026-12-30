"""Guards around the PyPI upload: the artifact before it, PyPI after it, and forbidden re-runs.

Runs in the publish jobs, which hold a PyPI OIDC token and install nothing, so this is stdlib only.
Every check fails closed: anything missing, unreadable or unexpected is a CheckError.
"""

import argparse
import hashlib
import http.client
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

MANIFEST_NAME = "release-manifest.json"
ATTESTATION_SUFFIX = ".publish.attestation"
ENTRY_PATTERNS = {
    "project": r"[A-Za-z0-9][A-Za-z0-9._-]*",
    "group": r"[a-z]+",
    "version": r"[0-9][0-9A-Za-z.+!-]*",
    "filename": r"[A-Za-z0-9][A-Za-z0-9._+!-]*",
    "sha256": r"[0-9a-f]{64}",
}

REQUEST_TIMEOUT = 30.0
# Kept free at the end of a wait, for one more round after the last sleep.
LAST_ROUND = 30.0

Fetch = Callable[[str, float], tuple[int, bytes]]


class CheckError(Exception):
    """Publishing must not start or continue."""


def urllib_fetch(url: str, timeout: float) -> tuple[int, bytes]:
    """GET `url`. HTTP error statuses are returned; network failures raise OSError."""
    request = urllib.request.Request(url, headers={"Accept": "application/json", "Cache-Control": "no-cache"})
    try:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read()
    except http.client.HTTPException as error:
        raise OSError(f"{type(error).__name__}: {error}") from error


def _matches(value, pattern: str) -> bool:
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def _distributions(manifest, group: str | None = None) -> list[dict]:
    """Validate the whole manifest and return its distributions, or only those of `group`."""
    if not isinstance(manifest, dict) or type(manifest.get("schema")) is not int or manifest["schema"] != 1:
        raise CheckError("manifest: not a schema 1 release manifest")
    for key in ("version", "source_commit"):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            raise CheckError(f"manifest: {key} is missing or not a string")
    entries = manifest.get("distributions")
    if not isinstance(entries, list) or not entries:
        raise CheckError("manifest: distributions is missing or empty")

    filenames = set()
    for entry in entries:
        for key, pattern in ENTRY_PATTERNS.items():
            if not isinstance(entry, dict) or not _matches(entry.get(key), pattern):
                raise CheckError(f"manifest: missing or invalid {key} in distribution {entry!r}")
        if entry["version"] != manifest["version"]:
            raise CheckError(f"manifest: {entry['filename']} is not version {manifest['version']}")
        if entry["filename"] in filenames or entry["filename"] == MANIFEST_NAME:
            raise CheckError(f"manifest: duplicate or reserved filename {entry['filename']}")
        filenames.add(entry["filename"])

    if group is None:
        return entries
    selected = [entry for entry in entries if entry["group"] == group]
    if not selected:
        raise CheckError(f"manifest: no distributions for group {group!r}")
    return selected


def load_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise CheckError(f"manifest: cannot load {path}: {error}") from error
    _distributions(manifest)
    return manifest


def verify_artifact(
    manifest: dict, dist_dir: Path, version: str, commit: str, group: str, upload_dir: Path
) -> list[Path]:
    """Check the downloaded artifact against the manifest, then copy `group`'s files to `upload_dir`."""
    selected = _distributions(manifest, group)
    if manifest["version"] != version:
        raise CheckError(f"manifest version {manifest['version']} is not the release version {version}")
    if manifest["source_commit"] != commit:
        raise CheckError(f"manifest commit {manifest['source_commit']} is not the release commit {commit}")

    try:
        attestations = sorted(str(path) for path in dist_dir.rglob(f"*{ATTESTATION_SUFFIX}"))
        if attestations:
            raise CheckError(f"attestation files must not be in the artifact: {', '.join(attestations)}")
        expected = {entry["filename"]: entry["sha256"] for entry in _distributions(manifest)}
        unexpected = sorted({path.name for path in dist_dir.iterdir()} - expected.keys() - {MANIFEST_NAME})
        if unexpected:
            raise CheckError(f"unexpected files in {dist_dir}: {', '.join(unexpected)}")
        for filename, sha256 in expected.items():
            path = dist_dir / filename
            if path.is_symlink() or not path.is_file():
                raise CheckError(f"missing distribution {filename}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
                raise CheckError(f"{filename}: SHA-256 differs from the manifest")

        if upload_dir.exists() and any(upload_dir.iterdir()):
            raise CheckError(f"upload directory {upload_dir} is not empty")
        upload_dir.mkdir(parents=True, exist_ok=True)
        return [Path(shutil.copy(dist_dir / entry["filename"], upload_dir)) for entry in selected]
    except OSError as error:
        raise CheckError(f"cannot verify the artifact: {error}") from error


def _version_url(project: str, version: str) -> str:
    return f"https://pypi.org/pypi/{project}/{version}/json"


def _poll(
    pending: dict,
    check: Callable[[str, float], str | None],
    sleep: Callable[[float], None],
    clock: Callable[[], float],
    timeout: float,
) -> None:
    """Call `check` on each pending key until it returns None for all of them.

    Otherwise it returns why the key is not done yet. Its second argument is the time it may take.
    The deadline covers all keys: no check starts after it.
    """
    deadline = clock() + timeout

    def give_up():
        reasons = "\n".join(f"{key}: {reason or 'not checked'}" for key, reason in pending.items())
        raise CheckError(f"gave up after {timeout:g}s:\n{reasons}")

    delay = 5.0
    while True:
        for key in list(pending):
            remaining = deadline - clock()
            if remaining <= 0:
                give_up()
            pending[key] = check(key, min(REQUEST_TIMEOUT, remaining))
            if pending[key] is None:
                del pending[key]
        if not pending:
            return
        spare = deadline - clock() - LAST_ROUND
        if spare <= 0:
            give_up()
        sleep(min(delay, spare))
        delay = min(delay * 2, 60.0)


def _missing_from_release(payload, project: str, expected: dict[str, str]) -> list[str]:
    """The expected files PyPI does not list yet. Raises on a yanked, different or unreadable release."""
    try:
        yanked = payload["info"]["yanked"]
        listed = {file["filename"]: (file["digests"]["sha256"], file["yanked"]) for file in payload["urls"]}
        if not isinstance(payload["urls"], list) or type(yanked) is not bool:
            raise TypeError("urls is not a list or info.yanked is not a boolean")
    except (KeyError, TypeError) as error:
        raise CheckError(f"{project}: unexpected PyPI JSON: {type(error).__name__}: {error}") from error
    if yanked:
        raise CheckError(f"{project}: the release is yanked on PyPI")

    missing = []
    for filename, sha256 in expected.items():
        if filename not in listed:
            missing.append(filename)
            continue
        listed_sha256, file_yanked = listed[filename]
        if listed_sha256 != sha256:
            raise CheckError(f"{filename}: SHA-256 on PyPI is {listed_sha256}, the manifest has {sha256}")
        if file_yanked is not False:
            raise CheckError(f"{filename}: yanked on PyPI")
    return missing


def check_published(
    manifest: dict,
    group: str,
    fetch: Fetch,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
    timeout: float = 900.0,
) -> None:
    """Wait until PyPI serves every file of `group` with the manifest's hashes."""
    projects: dict[str, dict[str, str]] = {}
    for entry in _distributions(manifest, group):
        projects.setdefault(entry["project"], {})[entry["filename"]] = entry["sha256"]

    def check(project: str, timeout: float) -> str | None:
        expected = projects[project]
        waiting = f"waiting for {', '.join(expected)}"
        try:
            status, body = fetch(_version_url(project, manifest["version"]), timeout)
        except OSError as error:
            return f"{waiting} (network error: {error})"
        if status != 200:
            return f"{waiting} (HTTP {status})"
        try:
            payload = json.loads(body)
        except ValueError:
            return f"{waiting} (invalid JSON)"
        missing = _missing_from_release(payload, project, expected)
        return f"not listed: {', '.join(missing)}" if missing else None

    _poll(dict.fromkeys(projects), check, sleep, clock, timeout)


def check_unpublished(
    manifest: dict,
    fetch: Fetch,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
    timeout: float = 300.0,
) -> None:
    """Fail if PyPI has any project at this version: rebuilt files could no longer be uploaded."""
    projects = dict.fromkeys(entry["project"] for entry in _distributions(manifest))
    version = manifest["version"]

    def check(project: str, timeout: float) -> str | None:
        try:
            status, _ = fetch(_version_url(project, version), timeout)
        except OSError as error:
            return f"network error: {error}"
        if status == 200:
            raise CheckError(
                f"publishing already started for {project} {version}; "
                "do not re-run verify-release, use Re-run failed jobs on the publish job"
            )
        return None if status == 404 else f"HTTP {status}"

    _poll(projects, check, sleep, clock, timeout)


def _git(repo: Path, *args: str) -> str:
    try:
        result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as error:
        raise CheckError(f"git {' '.join(args)} failed: {error.stderr.strip()}") from error
    except OSError as error:
        raise CheckError(f"cannot run git: {error}") from error
    return result.stdout.strip()


def check_unreleased(sha: str, repo: Path) -> None:
    """Fail if a release tag already contains `sha`. Bare `0.64.1`-style tags are not release tags.

    A shallow or tagless checkout cannot answer this, so it fails too.
    """
    needs = "the checkout needs full history and tags (fetch-depth: 0)"
    if _git(repo, "rev-parse", "--is-shallow-repository") != "false":
        raise CheckError(f"shallow repository: {needs}")
    if not _git(repo, "tag", "--list", "v*"):
        raise CheckError(f"no v* tags in the repository: {needs}")
    tags = _git(repo, "tag", "--contains", sha, "--list", "v*").split()
    if tags:
        raise CheckError(f"{sha} is already released in {', '.join(tags)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify-artifact")
    published = commands.add_parser("check-published")
    unpublished = commands.add_parser("check-unpublished")
    unreleased = commands.add_parser("check-unreleased")
    for sub in (verify, published, unpublished):
        sub.add_argument("--manifest", type=Path, required=True)
    for sub in (verify, published):
        sub.add_argument("--group", required=True)
    verify.add_argument("--dist-dir", type=Path, required=True)
    verify.add_argument("--version", required=True)
    verify.add_argument("--commit", required=True)
    verify.add_argument("--upload-dir", type=Path, required=True)
    published.add_argument("--timeout", type=float, default=900.0)
    unreleased.add_argument("--sha", required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "check-unreleased":
            check_unreleased(args.sha, Path("."))
        elif args.command == "verify-artifact":
            manifest = load_manifest(args.manifest)
            for path in verify_artifact(
                manifest, args.dist_dir, args.version, args.commit, args.group, args.upload_dir
            ):
                print(f"verified {path.name}")
        elif args.command == "check-published":
            manifest = load_manifest(args.manifest)
            check_published(manifest, args.group, urllib_fetch, time.sleep, time.monotonic, args.timeout)
        else:
            check_unpublished(load_manifest(args.manifest), urllib_fetch, time.sleep, time.monotonic)
    except CheckError as error:
        print(error)
        return 1
    print(f"{args.command}: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
