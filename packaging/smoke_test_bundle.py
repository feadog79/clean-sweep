"""Smoke test for a built Pedestal RF PyInstaller --onedir bundle (macOS or Windows).

Checks:
1. Main executable exists and `record --help` exits 0.
2. Required bundled data files (licenses, pyproject.toml, brand assets, guide, UI SVGs) exist.
3. Qt/PySide6 dynamic libraries remain separate files (--onedir LGPL-3.0 check).
4. Offscreen GUI launch runs cleanly for 3 seconds and writes `Starting Pedestal RF v<ver>` to log.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

REQUIRED_RESOURCES = (
    "LICENSE",
    "THIRD_PARTY_LICENSES",
    "pyproject.toml",
    "assets/brand/pedestal-rf-dark-icon.svg",
    "assets/brand/pedestal-rf-light-wordmark.png",
    "assets/docs/getting_good_scans.md",
    "pedestal_rf/gui/assets/chevron_up.svg",
)


def _locate_bundle_paths(bundle: Path) -> tuple[Path, Path]:
    """Return `(executable_path, resources_root)` for a macOS .app or Windows/Linux onedir."""
    if bundle.suffix == ".app" and bundle.is_dir():
        exe = bundle / "Contents" / "MacOS" / "Pedestal RF"
        res_root = bundle / "Contents" / "Resources"
        return exe, res_root

    win_exe = bundle / "Pedestal RF.exe"
    nix_exe = bundle / "Pedestal RF"
    exe = win_exe if win_exe.exists() else nix_exe
    internal = bundle / "_internal"
    res_root = internal if internal.is_dir() else bundle
    return exe, res_root


def _check_separate_qt_libs(bundle: Path) -> list[Path]:
    """Verify PySide6/Qt libraries are shipped as separate dynamic library files."""
    if bundle.suffix == ".app":
        search_root = bundle / "Contents" / "Frameworks" / "PySide6"
        patterns = ("QtCore", "QtWidgets", "QtGui")
        found: list[Path] = []
        if search_root.is_dir():
            for p in search_root.rglob("*"):
                if p.is_file() and (
                    p.name in patterns or p.name.endswith(".dylib") or p.name.endswith(".so")
                ):
                    if any(tag in p.name for tag in ("QtCore", "QtWidgets", "QtGui")):
                        found.append(p)
        return found

    search_roots = [bundle / "_internal" / "PySide6", bundle / "PySide6"]
    found = []
    for root in search_roots:
        if root.is_dir():
            for p in root.rglob("*"):
                if p.is_file() and p.suffix.lower() in (".dll", ".so", ".dylib"):
                    if any(tag in p.name for tag in ("Qt6Core", "Qt6Widgets", "QtCore", "QtWidgets")):
                        found.append(p)
    return found


def _read_expected_version() -> str:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def run_smoke_test(bundle_path: Path) -> int:
    bundle = bundle_path.resolve()
    if not bundle.exists():
        print(f"FAIL: Bundle path does not exist: {bundle}")
        return 1

    exe, res_root = _locate_bundle_paths(bundle)
    if not exe.is_file():
        print(f"FAIL: Executable not found at {exe}")
        return 1
    print(f"OK: Found executable {exe}")

    missing = [rel for rel in REQUIRED_RESOURCES if not (res_root / rel).is_file()]
    if missing:
        print(f"FAIL: Missing bundled resources under {res_root}: {missing}")
        return 1
    print(f"OK: All {len(REQUIRED_RESOURCES)} required resources present under {res_root}")

    qt_libs = _check_separate_qt_libs(bundle)
    if not qt_libs:
        print(f"FAIL: No separate Qt/PySide6 dynamic libraries found inside {bundle} (LGPL onedir check)")
        return 1
    print(f"OK: Found {len(qt_libs)} separate Qt/PySide6 library files (LGPL onedir)")

    expected_ver = _read_expected_version()

    with tempfile.TemporaryDirectory(prefix="pedestal_rf_smoke_") as tmp_dir:
        tmp_home = Path(tmp_dir)
        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["HOME"] = str(tmp_home)
        env["USERPROFILE"] = str(tmp_home)
        env["LOCALAPPDATA"] = str(tmp_home / "AppData" / "Local")
        env["XDG_DATA_HOME"] = str(tmp_home / ".local" / "share")

        # 1. CLI help check
        cli_proc = subprocess.run(
            [str(exe), "record", "--help"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if cli_proc.returncode != 0:
            print(f"FAIL: `record --help` exited {cli_proc.returncode}")
            print(cli_proc.stdout)
            print(cli_proc.stderr)
            return 1
        help_text = (cli_proc.stdout or "") + (cli_proc.stderr or "")
        if "record" not in help_text.lower() or "--start" not in help_text:
            # Windows GUI executables (console=False) may suppress stdout unless redirected.
            if sys.platform != "win32":
                print(f"FAIL: `record --help` output did not look like CLI help:\n{help_text}")
                return 1
            print("OK: `record --help` exited 0 (GUI subsystem suppressed stdout on Windows)")
        else:
            print("OK: CLI `record --help` exited 0")

        # 2. Offscreen GUI launch for 3 seconds
        gui_proc = subprocess.Popen(
            [str(exe)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(3.0)
        exited = gui_proc.poll()
        if exited is not None:
            out, err = gui_proc.communicate(timeout=5)
            print(f"FAIL: GUI exited prematurely with code {exited}")
            print(out)
            print(err)
            return 1

        gui_proc.terminate()
        try:
            gui_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            gui_proc.kill()
            gui_proc.wait(timeout=5)
        print("OK: Offscreen GUI stayed alive for 3 seconds and terminated cleanly")

        # 3. Verify startup log entry with matching version
        log_candidates = list(tmp_home.rglob("pedestal-rf.log"))
        if not log_candidates:
            print(f"FAIL: Expected pedestal-rf.log inside temp profile {tmp_home}")
            return 1
        log_text = log_candidates[0].read_text(encoding="utf-8", errors="replace")
        needle = f"Starting Pedestal RF v{expected_ver}"
        if needle not in log_text:
            print(f"FAIL: Log {log_candidates[0]} did not contain {needle!r}:\n{log_text}")
            return 1
        print(f"OK: Log verified ({needle})")

    print("SMOKE TEST PASSED")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke test a built Pedestal RF bundle.")
    parser.add_argument("--bundle", required=True, type=Path, help="Path to Pedestal RF.app or dist/Pedestal RF folder")
    args = parser.parse_args(argv)
    return run_smoke_test(args.bundle)


if __name__ == "__main__":
    raise SystemExit(main())
