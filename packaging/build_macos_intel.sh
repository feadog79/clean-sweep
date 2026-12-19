#!/usr/bin/env bash
set -euo pipefail

# Local fallback build script for Intel macOS (x86_64).
# Run this directly on an Intel Mac to produce the same x86_64 .dmg spec and naming
# as the GitHub Actions macos-15-intel job.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

HOST_ARCH="$(uname -m)"
if [[ "${HOST_ARCH}" != "x86_64" ]]; then
  echo "ERROR: This script must be run on an Intel Mac (x86_64). Detected: ${HOST_ARCH}." >&2
  exit 1
fi

VERSION="$(python3 -c 'import tomllib, pathlib; print(tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]["version"])')"
DMG_PATH="dist/Clean-Sweep-${VERSION}-macos-x86_64.dmg"

echo "Building Clean Sweep v${VERSION} for macOS x86_64..."
uv sync --group packaging
uv run pyinstaller --noconfirm --clean packaging/clean_sweep.spec
uv run python packaging/smoke_test_bundle.py --bundle "dist/Clean Sweep.app"
./packaging/build_macos_dmg.sh x86_64

echo ""
echo "Intel macOS build complete: ${DMG_PATH}"
echo "To upload manually to an existing GitHub release tag:"
echo "  gh release upload \"v${VERSION}\" \"${DMG_PATH}\" --clobber"
