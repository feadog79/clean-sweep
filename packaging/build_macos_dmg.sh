#!/usr/bin/env bash
set -euo pipefail

# Build a drag-to-Applications .dmg from dist/Clean Sweep.app.
# Usage: ./packaging/build_macos_dmg.sh [arm64|x86_64]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ARCH="${1:-$(uname -m)}"
APP_PATH="${REPO_ROOT}/dist/Clean Sweep.app"

if [[ ! -d "${APP_PATH}" ]]; then
  echo "ERROR: ${APP_PATH} not found. Build the PyInstaller bundle first." >&2
  exit 1
fi

VERSION="$(python3 -c 'import tomllib, pathlib; print(tomllib.loads(pathlib.Path("'"${REPO_ROOT}/pyproject.toml"'").read_text())["project"]["version"])')"
DMG_NAME="Clean-Sweep-${VERSION}-macos-${ARCH}.dmg"
DMG_PATH="${REPO_ROOT}/dist/${DMG_NAME}"
STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/clean-sweep-dmg.XXXXXX")"
trap 'rm -rf "${STAGE_DIR}"' EXIT

cp -R "${APP_PATH}" "${STAGE_DIR}/Clean Sweep.app"
ln -s /Applications "${STAGE_DIR}/Applications"

rm -f "${DMG_PATH}"
hdiutil create \
  -volname "Clean Sweep" \
  -srcfolder "${STAGE_DIR}" \
  -ov \
  -format UDZO \
  "${DMG_PATH}"

echo "Built DMG: ${DMG_PATH}"
ls -lh "${DMG_PATH}"
