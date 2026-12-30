import hashlib
import http.client
import io
import json
import shutil
import subprocess
import urllib.error

import pytest

import publish_checks
from conftest import ANTHROPIC, OPENAI, SDK, SEMCONV, make_sdist, make_wheel
from publish_checks import CheckError

V = "0.65.0"
COMMIT = "a" * 40
LAST_ROUND = 30  # kept free for one more round after the last sleep
GROUPS = {SEMCONV: "semconv", OPENAI: "instrumentation", ANTHROPIC: "instrumentation", SDK: "sdk"}
RERUN = (
    f"publishing already started for {OPENAI} {V}; "
    "do not re-run verify-release, use Re-run failed jobs on the publish job"
)


@pytest.fixture
def dist_dir(tmp_path):
    path = tmp_path / "dist"
    path.mkdir()
    for project in GROUPS:
        make_wheel(path, project, V, [])
        make_sdist(path, project, V, [])
    (path / "release-manifest.json").write_text("{}")
    return path


@pytest.fixture
def manifest(dist_dir):
    entries = [
        {
            "project": project,
            "group": group,
            "version": V,
            "filename": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for project, group in GROUPS.items()
        for path in sorted(dist_dir.glob(f"{project.replace('-', '_')}-{V}*"))
    ]
    return {"schema": 1, "version": V, "source_commit": COMMIT, "distributions": entries}


def url(project):
    return f"https://pypi.org/pypi/{project}/{V}/json"


def entries_of(manifest, project):
    return [entry for entry in manifest["distributions"] if entry["project"] == project]


def release(manifest, project, *, files=None, sha256=None, yanked_file=False, yanked_release=False):
    """A 200 response from PyPI listing `files` (default: all) of the project."""
    entries = entries_of(manifest, project)
    urls = [
        {"filename": e["filename"], "digests": {"sha256": sha256 or e["sha256"]}, "yanked": yanked_file}
        for e in (entries if files is None else entries[:files])
    ]
    return 200, json.dumps({"info": {"yanked": yanked_release}, "urls": urls}).encode()


class FakeFetch:
    """Plays the scripted responses of each URL in order, repeating the last one."""

    def __init__(self, responses):
        self.responses = {key: list(value) for key, value in responses.items()}
        self.calls = []

    def __call__(self, requested, timeout):
        assert 0 < timeout <= 30
        self.calls.append(requested)
        queue = self.responses[requested]
        response = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(response, Exception):
            raise response
        return response


class SlowFetch(FakeFetch):
    """A FakeFetch whose requests each take `seconds`, unless their timeout is shorter."""

    def __init__(self, responses, clock, seconds):
        super().__init__(responses)
        self.clock = clock
        self.seconds = seconds
        self.started = []

    def __call__(self, requested, timeout):
        self.started.append(self.clock.now)
        self.clock.now += min(self.seconds, timeout)
        response = super().__call__(requested, timeout)
        if self.seconds > timeout:
            raise TimeoutError("timed out")
        return response


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        assert seconds > 0
        self.sleeps.append(seconds)
        self.now += seconds
        assert len(self.sleeps) < 1000, "the deadline is not enforced"


def published(manifest, responses, group="semconv", timeout=900.0):
    fetch, clock = FakeFetch(responses), FakeClock()
    publish_checks.check_published(manifest, group, fetch, clock.sleep, clock, timeout)
    return fetch, clock


def never_published(manifest, response, match, timeout=60.0):
    fetch, clock = FakeFetch({url(SEMCONV): [response]}), FakeClock()
    with pytest.raises(CheckError, match=match):
        publish_checks.check_published(manifest, "semconv", fetch, clock.sleep, clock, timeout)
    assert sum(clock.sleeps) == timeout - LAST_ROUND
    assert len(fetch.calls) == len(clock.sleeps) + 1, "there must be a final check after the last sleep"
    return fetch


# verify_artifact


def verify(manifest, dist_dir, tmp_path, *, version=V, commit=COMMIT, group="instrumentation"):
    return publish_checks.verify_artifact(manifest, dist_dir, version, commit, group, tmp_path / "upload")


def assert_rejected(manifest, dist_dir, tmp_path, match, **kwargs):
    with pytest.raises(CheckError, match=match):
        verify(manifest, dist_dir, tmp_path, **kwargs)
    assert not list((tmp_path / "upload").glob("*.whl"))


def test_valid_artifact_copies_only_group_files(manifest, dist_dir, tmp_path):
    copied = verify(manifest, dist_dir, tmp_path)
    expected = sorted(e["filename"] for e in manifest["distributions"] if e["group"] == "instrumentation")
    assert sorted(path.name for path in copied) == expected
    assert sorted(path.name for path in (tmp_path / "upload").iterdir()) == expected
    for path in copied:
        assert path.parent == tmp_path / "upload"
        assert path.read_bytes() == (dist_dir / path.name).read_bytes()


def test_version_mismatch_fails(manifest, dist_dir, tmp_path):
    assert_rejected(manifest, dist_dir, tmp_path, "version", version="0.66.0")


def test_commit_mismatch_fails(manifest, dist_dir, tmp_path):
    assert_rejected(manifest, dist_dir, tmp_path, "commit", commit="b" * 40)


def test_sha256_mismatch_fails(manifest, dist_dir, tmp_path):
    name = manifest["distributions"][0]["filename"]
    (dist_dir / name).write_bytes(b"tampered")
    assert_rejected(manifest, dist_dir, tmp_path, f"{name}.*SHA-256")


def test_missing_file_fails(manifest, dist_dir, tmp_path):
    name = manifest["distributions"][0]["filename"]
    (dist_dir / name).unlink()
    assert_rejected(manifest, dist_dir, tmp_path, f"missing.*{name}")


@pytest.mark.parametrize("extra", ["evil-1.0-py3-none-any.whl", ".hidden"])
def test_unexpected_file_fails(manifest, dist_dir, tmp_path, extra):
    (dist_dir / extra).write_text("x")
    assert_rejected(manifest, dist_dir, tmp_path, f"unexpected.*{extra}")


def test_attestation_file_fails(manifest, dist_dir, tmp_path):
    name = manifest["distributions"][0]["filename"] + ".publish.attestation"
    (dist_dir / name).write_text("{}")
    assert_rejected(manifest, dist_dir, tmp_path, "attestation")


def test_nonempty_upload_dir_fails(manifest, dist_dir, tmp_path):
    (tmp_path / "upload").mkdir()
    (tmp_path / "upload" / "old.txt").write_text("x")
    with pytest.raises(CheckError, match="not empty"):
        verify(manifest, dist_dir, tmp_path)


def test_empty_upload_dir_is_accepted(manifest, dist_dir, tmp_path):
    (tmp_path / "upload").mkdir()
    assert len(verify(manifest, dist_dir, tmp_path)) == 4


def test_missing_dist_dir_fails(manifest, tmp_path):
    assert_rejected(manifest, tmp_path / "nowhere", tmp_path, "cannot")


def test_unknown_group_fails(manifest, dist_dir, tmp_path):
    assert_rejected(manifest, dist_dir, tmp_path, "no distributions", group="nothing")


# the manifest


def _set_entry(key, value):
    return lambda manifest: manifest["distributions"][0].__setitem__(key, value)


@pytest.mark.parametrize(
    "break_it",
    [
        lambda m: m.__setitem__("schema", 2),
        lambda m: m.__setitem__("schema", True),
        lambda m: m.pop("version"),
        lambda m: m.pop("source_commit"),
        lambda m: m.pop("distributions"),
        lambda m: m.__setitem__("distributions", []),
        lambda m: m.__setitem__("distributions", ["x"]),
        lambda m: m["distributions"][0].pop("project"),
        lambda m: m["distributions"][0].pop("group"),
        lambda m: m["distributions"][0].pop("version"),
        lambda m: m["distributions"][0].pop("filename"),
        lambda m: m["distributions"][0].pop("sha256"),
        _set_entry("filename", "../escape.whl"),
        _set_entry("filename", "sub/file.whl"),
        _set_entry("filename", "sub\\file.whl"),
        _set_entry("filename", ".."),
        _set_entry("project", "../other"),
        _set_entry("sha256", ""),
        _set_entry("version", "0.1.0"),
        lambda m: m["distributions"].append(dict(m["distributions"][0])),
    ],
)
def test_broken_manifest_fails_every_check(manifest, dist_dir, tmp_path, break_it):
    break_it(manifest)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    fetch, clock = FakeFetch({}), FakeClock()
    with pytest.raises(CheckError, match="manifest"):
        publish_checks.load_manifest(path)
    with pytest.raises(CheckError, match="manifest"):
        verify(manifest, dist_dir, tmp_path)
    with pytest.raises(CheckError, match="manifest"):
        publish_checks.check_published(manifest, "semconv", fetch, clock.sleep, clock)
    with pytest.raises(CheckError, match="manifest"):
        publish_checks.check_unpublished(manifest, fetch, clock.sleep, clock)
    assert not fetch.calls


@pytest.mark.parametrize("text", [None, "{", "[]"])
def test_unreadable_manifest_fails(tmp_path, text):
    path = tmp_path / "manifest.json"
    if text is not None:
        path.write_text(text)
    with pytest.raises(CheckError, match="manifest"):
        publish_checks.load_manifest(path)


def test_load_manifest_returns_the_manifest(manifest, tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert publish_checks.load_manifest(path) == manifest


# check_published


def test_all_files_present_passes(manifest):
    fetch, clock = published(manifest, {url(SEMCONV): [release(manifest, SEMCONV)]})
    assert fetch.calls == [url(SEMCONV)]
    assert clock.sleeps == []


def test_missing_file_times_out_and_fails(manifest):
    missing = entries_of(manifest, SEMCONV)[1]["filename"]
    never_published(manifest, release(manifest, SEMCONV, files=1), missing)


def test_hash_mismatch_fails_without_retrying(manifest):
    fetch, clock = FakeFetch({url(SEMCONV): [release(manifest, SEMCONV, sha256="0" * 64)]}), FakeClock()
    with pytest.raises(CheckError, match="SHA-256"):
        publish_checks.check_published(manifest, "semconv", fetch, clock.sleep, clock)
    assert len(fetch.calls) == 1


@pytest.mark.parametrize("kwargs", [{"yanked_file": True}, {"yanked_release": True}], ids=["file", "release"])
def test_yanked_fails_without_retrying(manifest, kwargs):
    fetch, clock = FakeFetch({url(SEMCONV): [release(manifest, SEMCONV, **kwargs)]}), FakeClock()
    with pytest.raises(CheckError, match="yanked"):
        publish_checks.check_published(manifest, "semconv", fetch, clock.sleep, clock)
    assert len(fetch.calls) == 1


def test_file_appears_after_polls_passes(manifest):
    partial = release(manifest, SEMCONV, files=1)
    fetch, clock = published(manifest, {url(SEMCONV): [partial, partial, release(manifest, SEMCONV)]})
    assert len(fetch.calls) == 3
    assert clock.sleeps == [5, 10]


def test_404_then_200_passes(manifest):
    fetch, _ = published(manifest, {url(SEMCONV): [(404, b""), release(manifest, SEMCONV)]})
    assert len(fetch.calls) == 2


def test_passes_on_the_final_check_before_the_deadline(manifest):
    _, clock = published(manifest, {url(SEMCONV): [(404, b""), (404, b""), release(manifest, SEMCONV)]}, timeout=38.0)
    assert clock.sleeps == [5, 3]


def test_network_errors_never_pass(manifest):
    never_published(manifest, OSError("connection reset"), "connection reset")


def test_429_and_5xx_retried_then_pass(manifest):
    responses = [(429, b""), (500, b""), (503, b""), release(manifest, SEMCONV)]
    fetch, _ = published(manifest, {url(SEMCONV): responses})
    assert len(fetch.calls) == 4


@pytest.mark.parametrize("status", [401, 403])
def test_401_403_never_pass(manifest, status):
    never_published(manifest, (status, release(manifest, SEMCONV)[1]), f"HTTP {status}")


@pytest.mark.parametrize("body", [b"<html>", b"\xff\xfe\x00"])
def test_invalid_json_retried(manifest, body):
    fetch, _ = published(manifest, {url(SEMCONV): [(200, body), release(manifest, SEMCONV)]})
    assert len(fetch.calls) == 2
    never_published(manifest, (200, body), "invalid JSON")


def _pypi(info=None, urls=None):
    return {"info": {"yanked": False} if info is None else info, "urls": [] if urls is None else urls}


@pytest.mark.parametrize(
    "payload",
    [
        [],
        "text",
        {},
        {"urls": []},
        {"info": {"yanked": False}},
        _pypi(info={}),
        _pypi(info={"yanked": None}),
        _pypi(info=[]),
        _pypi(urls={}),
        _pypi(urls=["file"]),
        _pypi(urls=[{}]),
        _pypi(urls=[{"filename": "WHEEL", "digests": {}, "yanked": False}]),
        _pypi(urls=[{"filename": "WHEEL", "digests": None, "yanked": False}]),
        _pypi(urls=[{"filename": "WHEEL", "digests": {"sha256": "HASH"}}]),
    ],
)
def test_unexpected_json_shape_fails(manifest, payload):
    entry = entries_of(manifest, SEMCONV)[0]
    body = json.dumps(payload).replace("WHEEL", entry["filename"]).replace("HASH", entry["sha256"])
    fetch, clock = FakeFetch({url(SEMCONV): [(200, body.encode())]}), FakeClock()
    with pytest.raises(CheckError, match="unexpected PyPI"):
        publish_checks.check_published(manifest, "semconv", fetch, clock.sleep, clock)


def test_only_group_projects_fetched(manifest):
    responses = {url(project): [release(manifest, project)] for project in (OPENAI, ANTHROPIC)}
    fetch, _ = published(manifest, responses, group="instrumentation")
    assert sorted(fetch.calls) == sorted([url(OPENAI), url(ANTHROPIC)])


def test_timeout_applies_to_the_whole_group(manifest):
    responses = {url(OPENAI): [(404, b"")], url(ANTHROPIC): [(404, b"")]}
    fetch, clock = FakeFetch(responses), FakeClock()
    with pytest.raises(CheckError) as error:
        publish_checks.check_published(manifest, "instrumentation", fetch, clock.sleep, clock, 100.0)
    assert sum(clock.sleeps) == 100 - LAST_ROUND
    for entry in manifest["distributions"]:
        assert (entry["filename"] in str(error.value)) == (entry["group"] == "instrumentation")


def test_empty_group_does_not_pass(manifest):
    fetch, clock = FakeFetch({}), FakeClock()
    with pytest.raises(CheckError, match="no distributions"):
        publish_checks.check_published(manifest, "nothing", fetch, clock.sleep, clock)


def test_backoff_capped_at_60s(manifest):
    fetch, clock = FakeFetch({url(SEMCONV): [(404, b"")]}), FakeClock()
    with pytest.raises(CheckError):
        publish_checks.check_published(manifest, "semconv", fetch, clock.sleep, clock, 330.0)
    assert clock.sleeps == [5, 10, 20, 40, 60, 60, 60, 45]


def many_projects(manifest, count=34):
    """The manifest with `count` instrumentations, one file each."""
    entry = entries_of(manifest, OPENAI)[0]
    distributions = [{**entry, "project": f"p{n}", "filename": f"p{n}.whl"} for n in range(count)]
    return {**manifest, "distributions": distributions}


@pytest.mark.parametrize("seconds", [1, 7, 29, 30, 100])
@pytest.mark.parametrize("command, timeout", [("published", 900.0), ("unpublished", 300.0)])
def test_slow_requests_stay_within_the_deadline(manifest, command, timeout, seconds):
    manifest, clock = many_projects(manifest), FakeClock()
    start = clock.now
    fetch = SlowFetch({url(f"p{n}"): [(503, b"")] for n in range(34)}, clock, seconds)
    with pytest.raises(CheckError, match=f"gave up after {timeout:g}s") as error:
        if command == "published":
            publish_checks.check_published(manifest, "instrumentation", fetch, clock.sleep, clock)
        else:
            publish_checks.check_unpublished(manifest, fetch, clock.sleep, clock)
    assert clock.now - start <= timeout
    assert max(fetch.started) < start + timeout
    for n in range(34):
        assert f"p{n}: " in str(error.value)
    assert "None" not in str(error.value)


def test_projects_never_reached_are_reported_as_such(manifest):
    clock = FakeClock()
    fetch = SlowFetch({url(f"p{n}"): [(503, b"")] for n in range(3)}, clock, 29)
    with pytest.raises(CheckError, match="p2: not checked"):
        publish_checks.check_unpublished(many_projects(manifest, 3), fetch, clock.sleep, clock, 40.0)
    assert len(fetch.calls) == 2


def test_slow_requests_can_still_pass(manifest):
    clock = FakeClock()
    fetch = SlowFetch({url(f"p{n}"): [(404, b"")] for n in range(10)}, clock, 29)
    publish_checks.check_unpublished(many_projects(manifest, 10), fetch, clock.sleep, clock)
    assert len(fetch.calls) == 10


# check_unpublished


def unpublished(manifest, overrides):
    responses = {url(project): [(404, b"")] for project in GROUPS}
    responses.update({url(project): value for project, value in overrides.items()})
    fetch, clock = FakeFetch(responses), FakeClock()
    publish_checks.check_unpublished(manifest, fetch, clock.sleep, clock)
    return fetch, clock


def test_all_404_passes(manifest):
    fetch, clock = unpublished(manifest, {})
    assert sorted(fetch.calls) == sorted(url(project) for project in GROUPS)
    assert clock.sleeps == []


def test_any_200_fails_with_rerun_message(manifest):
    with pytest.raises(CheckError) as error:
        unpublished(manifest, {OPENAI: [(200, b"{}")]})
    assert str(error.value) == RERUN


def test_200_after_an_error_still_fails(manifest):
    with pytest.raises(CheckError, match="already started"):
        unpublished(manifest, {OPENAI: [(503, b""), (200, b"{}")]})


@pytest.mark.parametrize("response", [(500, b""), (429, b""), (403, b""), OSError("down")])
def test_server_errors_never_pass(manifest, response):
    responses = {url(project): [(404, b"")] for project in GROUPS}
    responses[url(SDK)] = [response]
    fetch, clock = FakeFetch(responses), FakeClock()
    with pytest.raises(CheckError, match=SDK):
        publish_checks.check_unpublished(manifest, fetch, clock.sleep, clock)
    assert sum(clock.sleeps) == 300 - LAST_ROUND
    assert fetch.calls.count(url(SDK)) == len(clock.sleeps) + 1


# urllib_fetch


class Response(io.BytesIO):
    status = 200


def test_urllib_fetch_sends_headers_and_timeout(monkeypatch):
    seen = {}

    def urlopen(request, timeout):
        seen.update(headers=dict(request.header_items()), timeout=timeout)
        return Response(b"body")

    monkeypatch.setattr(publish_checks.urllib.request, "urlopen", urlopen)
    assert publish_checks.urllib_fetch(url(SDK), 12.5) == (200, b"body")
    assert seen == {"headers": {"Accept": "application/json", "Cache-control": "no-cache"}, "timeout": 12.5}


def test_urllib_fetch_returns_http_error_status(monkeypatch):
    def urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b"missing"))

    monkeypatch.setattr(publish_checks.urllib.request, "urlopen", urlopen)
    assert publish_checks.urllib_fetch(url(SDK), 30) == (404, b"missing")


@pytest.mark.parametrize("error", [urllib.error.URLError("dns"), http.client.IncompleteRead(b""), TimeoutError()])
def test_urllib_fetch_raises_oserror_on_network_failure(monkeypatch, error):
    def urlopen(request, timeout):
        raise error

    monkeypatch.setattr(publish_checks.urllib.request, "urlopen", urlopen)
    with pytest.raises(OSError):
        publish_checks.urllib_fetch(url(SDK), 30)


# check_unreleased


def git(repo, *args):
    config = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
              "-c", "tag.gpgsign=false"]
    result = subprocess.run(["git", "-C", str(repo), *config, *args], check=True, capture_output=True, text=True)
    return result.stdout.strip()


@pytest.fixture
def git_repo(tmp_path):
    repo = tmp_path / "git"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "commit", "-q", "--allow-empty", "-m", "one")
    return repo


@pytest.fixture
def released_repo(git_repo):
    """A release tag on an earlier commit, then an unreleased HEAD."""
    git(git_repo, "tag", "v0.64.0")
    git(git_repo, "commit", "-q", "--allow-empty", "-m", "two")
    return git_repo


def test_untagged_sha_passes(released_repo):
    publish_checks.check_unreleased(git(released_repo, "rev-parse", "HEAD"), released_repo)


@pytest.mark.parametrize(
    "options, reason", [(["--depth", "1"], "shallow"), (["--no-tags"], "no v\\* tags")], ids=["shallow", "no-tags"]
)
def test_incomplete_checkout_does_not_pass(released_repo, tmp_path, options, reason):
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", *options, released_repo.as_uri(), str(clone))
    with pytest.raises(CheckError, match=f"{reason}.*fetch-depth: 0"):
        publish_checks.check_unreleased(git(clone, "rev-parse", "HEAD"), clone)


def test_sha_contained_in_v_tag_fails(git_repo):
    sha = git(git_repo, "rev-parse", "HEAD")
    git(git_repo, "commit", "-q", "--allow-empty", "-m", "two")
    git(git_repo, "tag", "-a", "-m", "release", "v0.65.0")
    git(git_repo, "tag", "v0.65.1")
    with pytest.raises(CheckError, match="v0.65.0, v0.65.1"):
        publish_checks.check_unreleased(sha, git_repo)


def test_bare_version_tag_ignored(released_repo):
    git(released_repo, "tag", "0.64.1")
    publish_checks.check_unreleased(git(released_repo, "rev-parse", "HEAD"), released_repo)


@pytest.mark.parametrize("sha", ["f" * 40, "", "--help"])
def test_git_failure_does_not_pass(released_repo, sha):
    with pytest.raises(CheckError, match="git tag --contains"):
        publish_checks.check_unreleased(sha, released_repo)


def test_missing_git_does_not_pass(git_repo, monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert shutil.which("git") is None
    with pytest.raises(CheckError, match="git"):
        publish_checks.check_unreleased("HEAD", git_repo)


# CLI


@pytest.fixture
def manifest_file(manifest, tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_cli_verify_artifact(manifest_file, dist_dir, tmp_path, capsys):
    args = ["verify-artifact", "--manifest", str(manifest_file), "--dist-dir", str(dist_dir), "--version", V,
            "--group", "sdk", "--upload-dir", str(tmp_path / "upload"), "--commit"]
    assert publish_checks.main([*args, "b" * 40]) == 1
    assert "commit" in capsys.readouterr().out
    assert publish_checks.main([*args, COMMIT]) == 0
    assert len(list((tmp_path / "upload").iterdir())) == 2


def test_cli_check_published(manifest, manifest_file, monkeypatch, capsys):
    monkeypatch.setattr(publish_checks, "urllib_fetch", FakeFetch({url(SEMCONV): [release(manifest, SEMCONV)]}))
    args = ["check-published", "--manifest", str(manifest_file), "--group"]
    assert publish_checks.main([*args, "semconv"]) == 0
    assert publish_checks.main([*args, "nothing", "--timeout", "0"]) == 1
    assert "no distributions" in capsys.readouterr().out


def test_cli_check_unpublished(manifest_file, monkeypatch, capsys):
    monkeypatch.setattr(publish_checks, "urllib_fetch", lambda requested, timeout: (200, b"{}"))
    assert publish_checks.main(["check-unpublished", "--manifest", str(manifest_file)]) == 1
    assert "publishing already started" in capsys.readouterr().out


def test_cli_check_unreleased(released_repo, monkeypatch, capsys):
    monkeypatch.chdir(released_repo)
    assert publish_checks.main(["check-unreleased", "--sha", "HEAD"]) == 0
    git(released_repo, "tag", "v1.0.0")
    assert publish_checks.main(["check-unreleased", "--sha", "HEAD"]) == 1
    assert "v1.0.0" in capsys.readouterr().out
