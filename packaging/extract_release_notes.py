"""Validate release tag against pyproject.toml and extract GitHub Release notes from CHANGELOG.md."""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

UNSIGNED_BETA_NOTES = """
## Installing (Unsigned Beta)

These beta builds are not code-signed or notarized yet, so your operating system will warn on first launch.

### macOS (Apple Silicon and Intel)
1. Open the `.dmg` file and drag **Clean Sweep** to **Applications**.
2. Try launching **Clean Sweep** once from **Applications**, then open **System Settings > Privacy & Security** and click **Open Anyway**.
3. Only if macOS says the app "is damaged" and refuses to offer Open Anyway, run this command in Terminal:
   ```bash
   xattr -cr "/Applications/Clean Sweep.app"
   ```
   This removes the downloaded quarantine flag so macOS will open the unsigned app.

### Windows (x64)
1. Run the installer (`.exe`) or extract the portable `.zip` and launch `Clean Sweep.exe`.
2. If Windows SmartScreen appears, click **More info**, then click **Run anyway**.
3. Uninstalling keeps your saved presets, settings, and logs in `%LOCALAPPDATA%\\Clean Sweep`.
"""


def read_pyproject_version(pyproject_path: Path) -> str:
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    version = data.get("project", {}).get("version")
    if not version or not isinstance(version, str):
        raise ValueError(f"Missing project.version in {pyproject_path}")
    return version.strip()


def normalize_tag_version(tag: str) -> str:
    cleaned = tag.strip()
    if cleaned.startswith("refs/tags/"):
        cleaned = cleaned[len("refs/tags/") :]
    if cleaned.startswith("v"):
        cleaned = cleaned[1:]
    return cleaned


def extract_changelog_section(changelog_text: str, version: str) -> str:
    pattern = re.compile(rf"^##\s+\[{re.escape(version)}\](?:\s*[-]\s*.*)?$", re.MULTILINE)
    match = pattern.search(changelog_text)
    if not match:
        raise ValueError(f"No CHANGELOG.md section found for version [{version}].")
    start = match.end()
    next_heading = re.search(r"^##\s+\[", changelog_text[start:], re.MULTILINE)
    end = start + next_heading.start() if next_heading else len(changelog_text)
    body = changelog_text[start:end].strip()
    if not body:
        raise ValueError(f"CHANGELOG.md section for version [{version}] is empty.")
    return body


def build_release_notes(
    *,
    tag: str,
    pyproject_path: Path,
    changelog_path: Path,
) -> tuple[str, str]:
    expected_version = read_pyproject_version(pyproject_path)
    tag_version = normalize_tag_version(tag)
    if tag_version != expected_version:
        raise ValueError(
            f"Git tag {tag!r} (version {tag_version}) does not match "
            f"pyproject.toml version {expected_version}."
        )
    changelog_text = changelog_path.read_text(encoding="utf-8")
    section = extract_changelog_section(changelog_text, expected_version)
    notes = f"# Clean Sweep v{expected_version}\n\n{section}\n{UNSIGNED_BETA_NOTES.lstrip()}"
    return expected_version, notes.rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify release tag matches pyproject.toml and extract CHANGELOG release notes."
    )
    parser.add_argument("--tag", required=True, help="Git tag name (e.g. v0.2.0)")
    parser.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    parser.add_argument("--changelog", type=Path, default=Path("CHANGELOG.md"))
    parser.add_argument("--out", type=Path, default=None, help="Optional output markdown file")
    args = parser.parse_args(argv)

    try:
        version, notes = build_release_notes(
            tag=args.tag,
            pyproject_path=args.pyproject,
            changelog_path=args.changelog,
        )
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(notes, encoding="utf-8")
    else:
        print(notes, end="")
    print(f"Verified version {version} for tag {args.tag}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
