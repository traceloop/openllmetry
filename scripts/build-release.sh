#!/bin/bash
set -euo pipefail

# The backup is outside the package, so that it can't end up in the sdist.
BACKUP="$(mktemp)"
restore() {
    local status=$?
    trap - EXIT
    if ! cp -p "$BACKUP" pyproject.toml; then
        echo "Error: could not restore $PWD/pyproject.toml, the original is in $BACKUP" >&2
        exit 1
    fi
    rm -f "$BACKUP"
    exit "$status"
}
cp -p pyproject.toml "$BACKUP"
trap restore EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

# Remove [tool.uv.sources] section for release builds, and put it back afterwards
# This ensures packages are fetched from PyPI instead of local paths
# Use Python to safely remove the TOML section
python3 << 'EOF'
import re

with open('pyproject.toml', 'r') as f:
    content = f.read()

# Remove [tool.uv.sources] section and all its entries
# Matches from [tool.uv.sources] until the next section header or end of file
content = re.sub(r'\n?\[tool\.uv\.sources\][^\[]*', '', content)

with open('pyproject.toml', 'w') as f:
    f.write(content)
EOF

# Build using uv (which uses hatchling as backend)
uv build
