"""Guard: coverage must actually measure this package's source.

`[tool.coverage.run] source` is a list of paths relative to the package root.
When it points at a directory that does not exist, coverage silently collects
nothing ("No data was collected." / "No data to report."), so a broken path is
invisible until someone looks at a coverage report.
"""

import tomllib
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def _coverage_sources():
    with (PACKAGE_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    return pyproject["tool"]["coverage"]["run"]["source"]


def test_coverage_section_exists():
    assert _coverage_sources(), "pyproject.toml must declare coverage sources"


def test_coverage_source_paths_exist():
    missing = [
        source
        for source in _coverage_sources()
        if not (PACKAGE_ROOT / source).is_dir()
    ]
    assert not missing, (
        f"[tool.coverage.run] source points at {missing}, which do not exist in "
        f"{PACKAGE_ROOT}. Coverage collects no data for these paths."
    )
