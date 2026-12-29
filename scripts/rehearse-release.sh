#!/bin/bash
# Rehearse a release of every package: bump, build, check and install them in a throwaway
# worktree of HEAD. Never commits, tags, pushes or uploads. Uncommitted changes are ignored.
#
# Usage: scripts/rehearse-release.sh [--no-bump | --increment MINOR] [--output-dir DIR]
#   --no-bump          HEAD is already bumped (a release tag): keep its version
#   --increment MINOR  bump the minor version instead of deriving the bump from the commits
#   --output-dir DIR   leave the verified distributions and release-manifest.json in DIR,
#                      which must be empty or not exist
set -euo pipefail

# Keep in sync with commitizen_version in .github/workflows/release.yml (check-tree verifies it).
COMMITIZEN_VERSION=4.20.6
COMMITIZEN_NOTHING_TO_BUMP=21

usage_error() {
    echo "Error: $1" >&2
    echo "Usage: $0 [--no-bump | --increment MINOR] [--output-dir DIR]" >&2
    exit 2
}

BUMP=true
INCREMENT=""
OUTPUT_DIR=""
while [ $# -gt 0 ]; do
    case "$1" in
        --no-bump)
            BUMP=false
            shift
            ;;
        --increment)
            [ "${2-}" = MINOR ] || usage_error "--increment only takes MINOR"
            INCREMENT="$2"
            shift 2
            ;;
        --output-dir)
            [ -n "${2-}" ] || usage_error "--output-dir needs a directory"
            OUTPUT_DIR="$2"
            shift 2
            ;;
        *)
            usage_error "unknown argument '$1'"
            ;;
    esac
done
if [ "$BUMP" = false ] && [ -n "$INCREMENT" ]; then
    usage_error "--increment can't be combined with --no-bump"
fi
if [ -n "$OUTPUT_DIR" ]; then
    case "$OUTPUT_DIR" in
        /*) ;;
        *) OUTPUT_DIR="$PWD/$OUTPUT_DIR" ;;
    esac
    if [ -e "$OUTPUT_DIR" ] || [ -L "$OUTPUT_DIR" ]; then
        [ -d "$OUTPUT_DIR" ] || usage_error "$OUTPUT_DIR is not a directory"
        existing="$(ls -A "$OUTPUT_DIR")" || usage_error "can't read $OUTPUT_DIR"
        [ -z "$existing" ] || usage_error "$OUTPUT_DIR is not empty"
    fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
WORK=""
NPM_PID=""

cleanup() {
    local status=$?
    trap - EXIT
    trap '' HUP INT TERM
    set +e
    if [ -n "$NPM_PID" ]; then
        kill "$NPM_PID" 2>/dev/null
        wait "$NPM_PID" 2>/dev/null
    fi
    if [ -n "$WORK" ]; then
        cd /
        local registered=false
        [ -e "$WORK/tree/.git" ] && registered=true
        # After Ctrl-C a build can still be writing for a moment, so try twice.
        rm -rf "$WORK" 2>/dev/null || { sleep 2; rm -rf "$WORK"; }
        # Not `git worktree prune`, which would also drop worktrees that aren't ours.
        [ "$registered" = false ] || git -C "$REPO" worktree remove --force "$WORK/tree"
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

WORK="$(mktemp -d)"
WORK="$(cd "$WORK" && pwd -P)"
TREE="$WORK/tree"
DIST="$WORK/dist"
# Outside every project, so that uv doesn't pick up settings from the caller's directory.
cd "$WORK"

# Otherwise uv runs the checks on an active virtualenv's Python, which may be too old for them.
export UV_PYTHON=3.11

# Nx shares its cache between the checkouts of a repository, and its daemon would outlive us.
export NX_DAEMON=false
export NX_CACHE_DIRECTORY="$TREE/.nx/cache"

STEP_START=""
step() {
    [ -z "$STEP_START" ] || echo "    ($((SECONDS - STEP_START))s)"
    STEP_START=$SECONDS
    [ $# -eq 0 ] || echo "==> $1"
}

commitizen() {
    (cd "$TREE" && uvx --from "commitizen==$COMMITIZEN_VERSION" cz "$@")
}

checks() {
    uv run --no-project --with packaging==25.0 python "$SCRIPT_DIR/release/rehearsal_checks.py" "$@"
}

bump() {
    local status=0
    commitizen bump --files-only --yes "$@" >"$WORK/bump.log" 2>&1 || status=$?
    # Commitizen warns about each of the old tags without a "v", which would bury the rest.
    sed "/^Invalid version tag: /d" "$WORK/bump.log"
    return "$status"
}

step "Create a worktree at HEAD"
git -C "$REPO" worktree add --detach "$TREE" HEAD
COMMIT="$(git -C "$TREE" rev-parse HEAD)"

# Only the build needs node_modules, so install them while the versions are checked.
(cd "$TREE" && exec npm ci --prefer-offline --no-audit --no-fund) >"$WORK/npm-ci.log" 2>&1 &
NPM_PID=$!

if [ "$BUMP" = true ]; then
    step "Bump the versions"
    PREVIOUS_VERSION="$(commitizen version --project)"
    if [ -n "$INCREMENT" ]; then
        bump --increment "$INCREMENT"
    else
        bump_status=0
        bump || bump_status=$?
        if [ "$bump_status" -eq "$COMMITIZEN_NOTHING_TO_BUMP" ]; then
            echo "No commit calls for a release, rehearsing a patch release"
            bump --increment PATCH
        elif [ "$bump_status" -ne 0 ]; then
            exit "$bump_status"
        fi
    fi
    VERSION="$(commitizen version --project)"
    step "Check the source tree at $VERSION"
    checks check-tree --repo "$TREE" --version "$VERSION" --commitizen-version "$COMMITIZEN_VERSION" \
        --previous-version "$PREVIOUS_VERSION"
else
    VERSION="$(commitizen version --project)"
    step "Check the source tree at $VERSION"
    checks check-tree --repo "$TREE" --version "$VERSION" --commitizen-version "$COMMITIZEN_VERSION"
fi

step "Finish npm ci"
npm_status=0
wait "$NPM_PID" || npm_status=$?
NPM_PID=""
if [ "$npm_status" -ne 0 ]; then
    cat "$WORK/npm-ci.log" >&2
    exit "$npm_status"
fi

step "Build the distributions"
(cd "$TREE" && npx nx run-many -t build-release --parallel=4 --skip-nx-cache --output-style=static)
mkdir "$DIST"
for file in "$TREE"/packages/*/dist/*; do
    name="$(basename "$file")"
    if [ -e "$DIST/$name" ]; then
        echo "Error: more than one package built $name" >&2
        exit 1
    fi
    cp "$file" "$DIST/$name"
done

step "Check the distributions"
checks check-dists --repo "$TREE" --dist-dir "$DIST" --version "$VERSION"

step "Install the wheels in a new venv"
uv venv --python 3.11 "$WORK/venv"
uv pip install --python "$WORK/venv/bin/python" "$DIST"/*.whl

step "Check the installed packages"
project_list="$(
    PYTHONPATH="$SCRIPT_DIR/release" PYTHONDONTWRITEBYTECODE=1 \
        uv run --no-project --with packaging==25.0 python - "$TREE" <<'PYTHON'
import sys
from pathlib import Path

from rehearsal_checks import discover_packages

for package in discover_packages(Path(sys.argv[1])):
    print(package.project)
PYTHON
)"
PROJECTS=()
while IFS= read -r project; do
    PROJECTS+=("$project")
done <<<"$project_list"
# The instrumentation modules aren't imported: several need their target library, an optional extra.
"$WORK/venv/bin/python" -I - "$VERSION" "${PROJECTS[@]}" <<'PYTHON'
import sys
from importlib.metadata import PackageNotFoundError, version

import opentelemetry.semconv_ai  # noqa: F401
import traceloop.sdk  # noqa: F401

expected, *projects = sys.argv[1:]
wrong = []
for project in projects:
    try:
        installed = version(project)
    except PackageNotFoundError:
        installed = "not installed"
    if installed != expected:
        wrong.append(f"{project}: installed version is {installed}, expected {expected}")
sys.exit("\n".join(wrong) or None)
PYTHON

step "Write the manifest"
DISTRIBUTIONS=("$DIST"/*)
checks write-manifest --repo "$TREE" --dist-dir "$DIST" --version "$VERSION" --commit "$COMMIT" \
    --out "$DIST/release-manifest.json"
if [ -n "$OUTPUT_DIR" ]; then
    mkdir -p "$OUTPUT_DIR"
    cp "$DIST"/* "$OUTPUT_DIR/"
    diff -r "$DIST" "$OUTPUT_DIR"
fi
step

echo "REHEARSAL OK version=$VERSION commit=$COMMIT projects=${#PROJECTS[@]} distributions=${#DISTRIBUTIONS[@]}"
