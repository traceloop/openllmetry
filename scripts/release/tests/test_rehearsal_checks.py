import hashlib
import json

import pytest

import rehearsal_checks
from conftest import ANTHROPIC, CZ_VERSION, OPENAI, SDK, SEMCONV, fake_repo, make_sdist, make_wheel

V = "0.65.0"
PIN = f"{SEMCONV}>={V},<1"
SOURCE = f'{SEMCONV} = {{ path = "../{SEMCONV}", editable = true }}'
PROJECTS = [SEMCONV, OPENAI, ANTHROPIC, SDK]


@pytest.fixture
def repo(tmp_path):
    return fake_repo(tmp_path, V)


def edit(path, old, new):
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def pyproject(repo, project=OPENAI):
    return repo / "packages" / project / "pyproject.toml"


def project_json(repo, project=OPENAI):
    return repo / "packages" / project / "project.json"


def check_tree(repo):
    return rehearsal_checks.check_tree(repo, V, CZ_VERSION)


def assert_reports(messages, *needles):
    assert any(all(needle in message for needle in needles) for message in messages), messages


# check_tree


def test_consistent_tree_passes(repo):
    assert check_tree(repo) == []


def test_version_file_without_new_version_fails(repo):
    version_py = repo / "packages" / OPENAI / "opentelemetry/instrumentation/openai/version.py"
    edit(version_py, V, "0.64.2")
    assert_reports(check_tree(repo), OPENAI, "version.py")


def test_package_version_checked_without_version_files_entry(repo):
    edit(pyproject(repo, SEMCONV), f'version = "{V}"', 'version = "0.5.2"')
    edit(repo / ".cz.toml", f'    "packages/{SEMCONV}/pyproject.toml:^version",\n', "")
    assert_reports(check_tree(repo), SEMCONV, "does not contain")


def test_longer_version_does_not_count_as_the_version(repo):
    edit(pyproject(repo), f'version = "{V}"', f'version = "1{V}"')
    assert_reports(check_tree(repo), OPENAI, "does not contain")


def test_cz_version_mismatch_fails(repo):
    edit(repo / ".cz.toml", f'version = "{V}"', 'version = "0.64.2"')
    assert_reports(check_tree(repo), ".cz.toml")


def test_stale_pin_fails(repo):
    edit(pyproject(repo), PIN, f"{SEMCONV}>=0.64.1,<1")
    assert_reports(check_tree(repo), OPENAI, ">=0.64.1")


def test_pin_order_insensitive(repo):
    edit(pyproject(repo), PIN, f"{SEMCONV}<1,>={V}")
    assert check_tree(repo) == []


def test_missing_pyproject_version_entry_fails(repo):
    edit(repo / ".cz.toml", f'    "packages/{OPENAI}/pyproject.toml:^version",\n', "")
    assert_reports(check_tree(repo), OPENAI, "version_files", "^version")


def test_missing_version_py_entry_fails(repo):
    edit(repo / ".cz.toml", f'    "packages/{OPENAI}/opentelemetry/instrumentation/openai/version.py",\n', "")
    assert_reports(check_tree(repo), OPENAI, "version_files", "version.py")


def test_second_version_py_fails(repo):
    (repo / "packages" / OPENAI / "version.py").write_text(f'__version__ = "{V}"\n')
    assert_reports(check_tree(repo), OPENAI, "version.py")


def test_missing_semconv_pin_entry_fails(repo):
    edit(repo / ".cz.toml", f'    "packages/{OPENAI}/pyproject.toml:{SEMCONV}>=",\n', "")
    assert_reports(check_tree(repo), OPENAI, "version_files", f"{SEMCONV}>=")


def test_duplicate_semconv_dependency_fails(repo):
    edit(pyproject(repo), f'"{PIN}",', f'"{PIN}",\n  "{PIN}",')
    assert_reports(check_tree(repo), OPENAI, "exactly one")


@pytest.mark.parametrize(
    "requirement",
    [
        f"{PIN}; python_version < '3.12'",
        f"{SEMCONV}[extra]>={V},<1",
        f"{SEMCONV} @ file:///tmp/semconv",
    ],
)
def test_semconv_dependency_with_marker_fails(repo, requirement):
    edit(pyproject(repo), PIN, requirement)
    assert_reports(check_tree(repo), OPENAI, "marker, extras or URL")


def test_version_not_newer_than_previous_fails():
    assert rehearsal_checks.check_newer(V, V)
    assert rehearsal_checks.check_newer(V, "0.66.0")
    assert rehearsal_checks.check_newer(V, "0.64.2") == []
    assert rehearsal_checks.check_newer(V, "not-a-version")


def test_missing_build_release_target_fails(repo):
    edit(project_json(repo, SEMCONV), "build-release", "build")
    assert_reports(check_tree(repo), SEMCONV, "build-release")


def test_missing_uv_source_fails(repo):
    edit(pyproject(repo), SOURCE, "")
    assert_reports(check_tree(repo), OPENAI, "tool.uv.sources")


def test_non_editable_uv_source_fails(repo):
    edit(pyproject(repo), "editable = true", "editable = false")
    assert_reports(check_tree(repo), OPENAI, "tool.uv.sources")


def test_missing_implicit_dependency_fails(repo):
    path = project_json(repo)
    data = json.loads(path.read_text())
    del data["implicitDependencies"]
    path.write_text(json.dumps(data))
    assert_reports(check_tree(repo), OPENAI, "implicitDependencies")


def test_commitizen_version_mismatch_fails(repo):
    edit(repo / ".github/workflows/release.yml", CZ_VERSION, "latest")
    assert_reports(check_tree(repo), "release.yml", CZ_VERSION)


def test_sample_app_ignored(repo):
    sample = repo / "packages" / "sample-app"
    sample.mkdir()
    (sample / "pyproject.toml").write_text(f'[project]\nname = "sample-app"\ndependencies = ["{SEMCONV}"]\n')
    assert check_tree(repo) == []


def test_unknown_package_name_fails(repo):
    other = repo / "packages" / "mystery"
    other.mkdir()
    (other / "pyproject.toml").write_text('[project]\nname = "mystery"\ndependencies = []\n')
    assert_reports(check_tree(repo), "mystery")


@pytest.mark.parametrize(
    "target, content",
    [
        ("pyproject.toml", "[project\n"),
        ("pyproject.toml", "[tool]\n"),
        ("pyproject.toml", f'[project]\nname = "{OPENAI}"\n'),
        ("pyproject.toml", f'[project]\nname = "{OPENAI}"\ndependencies = ["???"]\n'),
        ("project.json", "{"),
        ("project.json", "[]"),
    ],
)
def test_malformed_package_file_fails(repo, target, content):
    (repo / "packages" / OPENAI / target).write_text(content)
    assert_reports(check_tree(repo), OPENAI)


@pytest.mark.parametrize("target", [".cz.toml", ".github/workflows/release.yml", f"packages/{OPENAI}/project.json"])
def test_missing_file_fails(repo, target):
    (repo / target).unlink()
    assert_reports(check_tree(repo), target)


def test_cz_without_version_files_fails(repo):
    (repo / ".cz.toml").write_text(f'[tool.commitizen]\nversion = "{V}"\n')
    assert_reports(check_tree(repo), ".cz.toml", "version_files")


def test_repo_without_packages_fails(tmp_path):
    assert_reports(check_tree(tmp_path), SEMCONV)


def test_removed_semconv_pin_fails(repo):
    edit(pyproject(repo), f'  "{PIN}",\n', "")
    messages = check_tree(repo)
    assert_reports(messages, OPENAI, "exactly one", "found 0")
    assert_reports(messages, OPENAI, "does not contain", f"{SEMCONV}>=")


def test_semconv_pin_moved_to_optional_dependencies_fails(repo):
    edit(pyproject(repo), f'  "{PIN}",\n', "")
    edit(pyproject(repo), "[tool.uv.sources]", f'[project.optional-dependencies]\nx = ["{PIN}"]\n\n[tool.uv.sources]')
    assert_reports(check_tree(repo), OPENAI, "exactly one", "found 0")


def test_new_instrumentation_without_wiring_names_every_missing_piece(repo):
    project = "opentelemetry-instrumentation-new"
    package = repo / "packages" / project
    (package / "opentelemetry/instrumentation/new").mkdir(parents=True)
    (package / "opentelemetry/instrumentation/new/version.py").write_text(f'__version__ = "{V}"\n')
    (package / "pyproject.toml").write_text(f'[project]\nname = "{project}"\nversion = "{V}"\ndependencies = []\n')
    (package / "project.json").write_text(json.dumps({"name": project, "targets": {}}))

    messages = check_tree(repo)
    for needle in [
        "pyproject.toml:^version",
        "opentelemetry/instrumentation/new/version.py",
        f"pyproject.toml:{SEMCONV}>=",
        "found 0",
        "tool.uv.sources",
        "implicitDependencies",
        "build-release",
    ]:
        assert_reports(messages, project, needle)


@pytest.fixture
def exempt_openai(monkeypatch):
    monkeypatch.setattr(rehearsal_checks, "NO_SEMCONV", {OPENAI})


def drop_semconv(repo):
    """Leave openai as a package that never used semconv."""
    edit(pyproject(repo), f'  "{PIN}",\n', "")
    edit(pyproject(repo), SOURCE, "")
    edit(repo / ".cz.toml", f'    "packages/{OPENAI}/pyproject.toml:{SEMCONV}>=",\n', "")
    path = project_json(repo)
    data = json.loads(path.read_text())
    del data["implicitDependencies"]
    path.write_text(json.dumps(data))


def test_no_package_is_exempt_from_semconv_yet():
    assert rehearsal_checks.NO_SEMCONV == set()


def test_exempt_package_without_semconv_passes(repo, exempt_openai):
    drop_semconv(repo)
    assert check_tree(repo) == []


def test_exemption_covers_only_the_listed_package(repo, exempt_openai):
    drop_semconv(repo)
    edit(pyproject(repo, ANTHROPIC), f'  "{PIN}",\n', "")
    messages = check_tree(repo)
    assert_reports(messages, ANTHROPIC, "exactly one", "found 0")
    assert not any(OPENAI in message for message in messages), messages


def test_exempt_package_depending_on_semconv_fails(repo, exempt_openai):
    assert_reports(check_tree(repo), OPENAI, "NO_SEMCONV")


def test_exempt_package_with_leftover_pin_entry_fails(repo, exempt_openai):
    drop_semconv(repo)
    edit(repo / ".cz.toml", "version_files = [\n",
         f'version_files = [\n    "packages/{OPENAI}/pyproject.toml:{SEMCONV}>=",\n')
    assert_reports(check_tree(repo), OPENAI, "does not contain", f"{SEMCONV}>=")


def test_exempt_package_is_still_bumped_and_built(repo, exempt_openai):
    drop_semconv(repo)
    edit(repo / ".cz.toml", f'    "packages/{OPENAI}/pyproject.toml:^version",\n', "")
    edit(repo / ".cz.toml", f'    "packages/{OPENAI}/opentelemetry/instrumentation/openai/version.py",\n', "")
    edit(pyproject(repo), f'version = "{V}"', 'version = "0.64.2"')
    edit(project_json(repo), "build-release", "build")
    messages = check_tree(repo)
    for needle in ["is missing packages/", "version.py", "does not contain", "build-release"]:
        assert_reports(messages, OPENAI, needle)


def test_discover_packages_groups(repo):
    packages = {p.project: (p.group, p.depends_on_semconv) for p in rehearsal_checks.discover_packages(repo)}
    assert packages == {
        SEMCONV: ("semconv", False),
        OPENAI: ("instrumentation", True),
        ANTHROPIC: ("instrumentation", True),
        SDK: ("sdk", True),
    }


# check_dists


def requires(project):
    return [] if project == SEMCONV else [PIN, "httpx>=0.23"]


@pytest.fixture
def dist(tmp_path):
    path = tmp_path / "dist"
    path.mkdir()
    for project in PROJECTS:
        make_wheel(path, project, V, requires(project))
        make_sdist(path, project, V, requires(project))
    return path


def rebuild(dist, project, requirements):
    make_wheel(dist, project, V, requirements)
    make_sdist(dist, project, V, requirements)


def check_dists(repo, dist):
    return rehearsal_checks.check_dists(repo, dist, V)


def test_valid_dists_pass(repo, dist):
    (dist / "release-manifest.json").write_text("{}")
    assert check_dists(repo, dist) == []


def test_wrong_wheel_version_fails(repo, dist):
    wheel = make_wheel(dist, OPENAI, "0.64.2", requires(OPENAI))
    wheel.replace(dist / wheel.name.replace("0.64.2", V))
    assert_reports(check_dists(repo, dist), "instrumentation_openai", "0.64.2")


def test_wheel_filename_at_wrong_version_fails(repo, dist):
    (dist / f"opentelemetry_instrumentation_openai-{V}-py3-none-any.whl").unlink()
    make_wheel(dist, OPENAI, "0.64.2", requires(OPENAI))
    messages = check_dists(repo, dist)
    assert_reports(messages, OPENAI, "wheel")
    assert_reports(messages, "instrumentation_openai-0.64.2")


def test_direct_reference_fails(repo, dist):
    rebuild(dist, OPENAI, [PIN, "foo @ file:///tmp/foo"])
    assert_reports(check_dists(repo, dist), "instrumentation_openai", "file:///tmp/foo")


def test_pathspec_and_jsonpath_ng_pass(repo, dist):
    rebuild(dist, OPENAI, [PIN, "pathspec>=0.12", "jsonpath-ng>=1.6"])
    assert check_dists(repo, dist) == []


def test_stale_semconv_cap_fails(repo, dist):
    rebuild(dist, OPENAI, [f"{SEMCONV}>=0.5.1,<0.6.0"])
    assert_reports(check_dists(repo, dist), "instrumentation_openai", "<0.6.0")


def test_missing_semconv_requirement_fails(repo, dist):
    rebuild(dist, OPENAI, ["httpx>=0.23"])
    assert_reports(check_dists(repo, dist), "instrumentation_openai", "exactly one")


def test_pin_removed_from_tree_and_dists_fails(repo, dist):
    edit(pyproject(repo), f'  "{PIN}",\n', "")
    rebuild(dist, OPENAI, ["httpx>=0.23"])
    assert_reports(check_dists(repo, dist), "instrumentation_openai", "exactly one", "found 0")


def test_conditional_semconv_requirement_fails(repo, dist):
    rebuild(dist, OPENAI, [f'{PIN}; python_version < "3.12"'])
    assert_reports(check_dists(repo, dist), "instrumentation_openai", "marker")


def test_exempt_dists_without_semconv_pass(repo, dist, exempt_openai):
    drop_semconv(repo)
    rebuild(dist, OPENAI, ["httpx>=0.23"])
    assert check_dists(repo, dist) == []


@pytest.mark.parametrize("requirement", [PIN, f'{SEMCONV}<0.6.0; extra == "x"'])
def test_exempt_dists_requiring_semconv_fail(repo, dist, exempt_openai, requirement):
    drop_semconv(repo)
    rebuild(dist, OPENAI, [requirement])
    assert_reports(check_dists(repo, dist), "instrumentation_openai", "NO_SEMCONV")


def test_exempt_dists_are_still_required(repo, dist, exempt_openai, tmp_path):
    drop_semconv(repo)
    (dist / f"opentelemetry_instrumentation_openai-{V}.tar.gz").unlink()
    assert_reports(check_dists(repo, dist), OPENAI, "sdist")
    make_sdist(dist, OPENAI, V, ["httpx>=0.23"])
    manifest = rehearsal_checks.write_manifest(repo, dist, V, "a" * 40, tmp_path / "manifest.json")
    entries = [entry for entry in manifest["distributions"] if entry["project"] == OPENAI]
    assert [entry["group"] for entry in entries] == ["instrumentation", "instrumentation"]


def test_semconv_requiring_itself_fails(repo, dist):
    rebuild(dist, SEMCONV, [PIN])
    assert_reports(check_dists(repo, dist), "semantic_conventions_ai", "itself")


def test_specifier_order_accepted(repo, dist):
    rebuild(dist, OPENAI, [f"{SEMCONV}<1,>={V}"])
    assert check_dists(repo, dist) == []


def test_missing_sdist_fails(repo, dist):
    (dist / f"opentelemetry_instrumentation_openai-{V}.tar.gz").unlink()
    assert_reports(check_dists(repo, dist), OPENAI, "sdist")


@pytest.mark.parametrize(
    "filename",
    ["notes.txt", "other-0.65.0.tar.gz", "traceloop_sdk-0.65.0-py2-none-any.whl"],
)
def test_extra_file_fails(repo, dist, filename):
    (dist / filename).write_text("x")
    assert_reports(check_dists(repo, dist), "traceloop" if "traceloop" in filename else filename.split("-")[0])


def test_sdist_requires_differ_fails(repo, dist):
    make_sdist(dist, OPENAI, V, [PIN])
    assert_reports(check_dists(repo, dist), "instrumentation_openai", "Requires-Dist")


def test_sdist_with_uv_sources_fails(repo, dist):
    make_sdist(dist, OPENAI, V, requires(OPENAI), pyproject_extra=f"\n[tool.uv.sources]\n{SOURCE}\n")
    assert_reports(check_dists(repo, dist), "instrumentation_openai", "tool.uv.sources")


@pytest.mark.parametrize("suffix", ["-py3-none-any.whl", ".tar.gz"])
def test_corrupt_distribution_fails(repo, dist, suffix):
    (dist / f"opentelemetry_instrumentation_openai-{V}{suffix}").write_bytes(b"not an archive")
    assert_reports(check_dists(repo, dist), "instrumentation_openai", "cannot read")


def test_missing_dist_dir_fails(repo, tmp_path):
    assert_reports(check_dists(repo, tmp_path / "nowhere"), "nowhere")


# write_manifest

COMMIT = "a" * 40


def test_manifest_lists_exactly_expected_dists_with_sha256(repo, dist, tmp_path):
    out = dist / "release-manifest.json"
    manifest = rehearsal_checks.write_manifest(repo, dist, V, COMMIT, out)

    assert json.loads(out.read_text()) == manifest
    assert (manifest["schema"], manifest["version"], manifest["source_commit"]) == (1, V, COMMIT)
    entries = manifest["distributions"]
    filenames = [entry["filename"] for entry in entries]
    assert filenames == sorted(path.name for path in dist.iterdir() if path != out)
    assert sorted(entry["project"] for entry in entries) == sorted(PROJECTS * 2)
    for entry in entries:
        assert entry["sha256"] == hashlib.sha256((dist / entry["filename"]).read_bytes()).hexdigest()
        assert entry["version"] == V
    groups = {entry["project"]: entry["group"] for entry in entries}
    assert groups == {SEMCONV: "semconv", OPENAI: "instrumentation", ANTHROPIC: "instrumentation", SDK: "sdk"}


def test_manifest_refuses_incomplete_dists(repo, dist, tmp_path):
    (dist / f"opentelemetry_instrumentation_openai-{V}.tar.gz").unlink()
    out = tmp_path / "manifest.json"
    with pytest.raises(rehearsal_checks.CheckError, match=OPENAI):
        rehearsal_checks.write_manifest(repo, dist, V, COMMIT, out)
    assert not out.exists()


def test_manifest_refuses_short_commit(repo, dist, tmp_path):
    with pytest.raises(rehearsal_checks.CheckError, match="commit"):
        rehearsal_checks.write_manifest(repo, dist, V, "abc123", tmp_path / "manifest.json")


# CLI


def test_cli_check_tree_exit_codes(repo, capsys):
    argv = ["check-tree", "--repo", str(repo), "--version", V, "--commitizen-version", CZ_VERSION]
    assert rehearsal_checks.main(argv) == 0
    assert rehearsal_checks.main(argv + ["--previous-version", V]) == 1
    assert "not newer" in capsys.readouterr().out


def test_cli_check_dists_and_write_manifest(repo, dist, tmp_path, capsys):
    common = ["--repo", str(repo), "--dist-dir", str(dist), "--version", V]
    out = tmp_path / "manifest.json"
    assert rehearsal_checks.main(["check-dists", *common]) == 0
    assert rehearsal_checks.main(["write-manifest", *common, "--commit", COMMIT, "--out", str(out)]) == 0
    assert out.exists()
    assert rehearsal_checks.main(["write-manifest", *common, "--commit", "bad", "--out", str(out)]) == 1
    assert "commit" in capsys.readouterr().out
