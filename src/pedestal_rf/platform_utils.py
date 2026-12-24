"""Cross-platform OS helpers for Pedestal RF (macOS Apple Silicon and Windows)."""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QWidget

APP_NAME = "Pedestal RF"
APP_TAGLINE = "RF scans you can trust."
APP_DIR_NAME = "Pedestal RF"
LEGACY_APP_DIR_NAMES: tuple[str, ...] = ("Clean Sweep", "tinySA-RF-Capture", "tinySA RF Capture")
LEGACY_LINUX_DIR_NAMES: tuple[str, ...] = (
    "clean-sweep",
    "Clean Sweep",
    "tinySA-RF-Capture",
    "tinySA RF Capture",
)
APP_SETTINGS_FILENAME = "settings.json"
APP_SETTINGS_SCHEMA_VERSION = 1
GITHUB_ISSUES_URL = "https://github.com/jw7997/pedestal-rf/issues"


@dataclass(frozen=True)
class LegacyMigrationResult:
    """Outcome of the one-time legacy app-data migration check."""

    already_done: bool
    migrated_files: int
    source_dirs: tuple[str, ...]
    date_utc: str


_LAST_MIGRATION_RESULT: LegacyMigrationResult | None = None


def load_app_settings(target_dir: Path) -> dict[str, Any]:
    """Load `settings.json` from `target_dir`, returning an empty dict if missing or invalid."""
    path = target_dir / APP_SETTINGS_FILENAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {}


def save_app_settings(target_dir: Path, settings: dict[str, Any]) -> Path:
    """Persist `settings.json` in `target_dir` with schema_version."""
    target_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(settings)
    payload.setdefault("schema_version", APP_SETTINGS_SCHEMA_VERSION)
    path = target_dir / APP_SETTINGS_FILENAME
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def get_bundle_root() -> Path:
    """Return the root directory for bundled resources (works in source and PyInstaller frozen builds)."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def get_resource_path(*parts: str) -> Path:
    """Locate a bundled asset or doc relative to the bundle root, package root, or repo root."""
    bundle_candidate = get_bundle_root().joinpath(*parts)
    if bundle_candidate.exists():
        return bundle_candidate
    pkg_parent_candidate = Path(__file__).resolve().parents[1].joinpath(*parts)
    if pkg_parent_candidate.exists():
        return pkg_parent_candidate
    repo_candidate = Path(__file__).resolve().parents[2].joinpath(*parts)
    if repo_candidate.exists():
        return repo_candidate
    return bundle_candidate


def get_log_dir() -> Path:
    """Return the per-user log directory for Pedestal RF."""
    log_dir = get_app_data_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def configure_app_logging(*, app_version: str) -> Path:
    """Configure rotating file logging plus stderr output and record startup metadata."""
    global _LAST_MIGRATION_RESULT
    log_path = get_log_dir() / "pedestal-rf.log"
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    resolved_target = str(log_path.resolve())
    has_file_handler = any(
        isinstance(h, RotatingFileHandler) and str(Path(h.baseFilename).resolve()) == resolved_target
        for h in root.handlers
    )
    if not has_file_handler:
        fh = RotatingFileHandler(
            log_path,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        fh.setFormatter(fmt)
        root.addHandler(fh)

    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler)
        for h in root.handlers
    ):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)

    log = logging.getLogger(__name__)
    log.info(
        "Starting %s v%s on %s (%s)",
        APP_NAME,
        app_version,
        platform.platform(),
        platform.machine(),
    )
    if _LAST_MIGRATION_RESULT is not None and not _LAST_MIGRATION_RESULT.already_done:
        res = _LAST_MIGRATION_RESULT
        _LAST_MIGRATION_RESULT = None
        if res.migrated_files > 0:
            log.info(
                "Migrated %d file(s) from legacy folder(s) (%s) into %s; recorded legacy_migration_done in %s.",
                res.migrated_files,
                ", ".join(res.source_dirs),
                get_app_data_dir(migrate_legacy=False),
                APP_SETTINGS_FILENAME,
            )
        else:
            log.info(
                "No legacy app data found to migrate; recorded legacy_migration_done in %s.",
                APP_SETTINGS_FILENAME,
            )
    return log_path


def install_exception_hook(parent_getter: Callable[[], QWidget | None] | None = None) -> None:
    """Install a top-level exception hook that logs crashes and shows a dialog when Qt is running."""
    prev_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb) -> None:
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.getLogger("pedestal_rf.crash").critical("Unhandled exception:\n%s", tb_text)
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            app = QApplication.instance()
            if app is not None:
                parent = parent_getter() if parent_getter is not None else None
                box = QMessageBox(parent)
                box.setIcon(QMessageBox.Icon.Critical)
                box.setWindowTitle(f"{APP_NAME} Error")
                box.setText("An unexpected error occurred.")
                box.setInformativeText(
                    f"{exc_value}\n\nDetails were saved to the log folder (Help > Open Log Folder)."
                )
                box.setDetailedText(tb_text)
                box.exec()
                return
        except Exception:
            pass
        prev_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


def default_auto_port_label() -> str:
    """Platform-appropriate placeholder text for automatic USB serial port selection."""
    if sys.platform == "win32":
        return "Auto (COM*)"
    return "Auto (/dev/cu.usbmodem*)"


def is_manual_serial_port_text(text: str) -> bool:
    """Return True if user-entered text looks like a direct serial port path on macOS/Linux/Windows."""
    cleaned = text.strip()
    return cleaned.startswith("/dev/") or is_windows_serial_port(cleaned)


def _default_app_data_paths() -> tuple[Path, tuple[Path, ...]]:
    """Return `(target_dir, legacy_dirs_in_priority_order)` for the current OS."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
        return base / APP_DIR_NAME, tuple(base / name for name in LEGACY_APP_DIR_NAMES)
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
        return base / APP_DIR_NAME, tuple(base / name for name in LEGACY_APP_DIR_NAMES)
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return base / "pedestal-rf", tuple(base / name for name in LEGACY_LINUX_DIR_NAMES)


def get_app_data_dir(*, migrate_legacy: bool = True) -> Path:
    """Return the per-user Pedestal RF data directory and run one-time legacy migration."""
    target, legacy_dirs = _default_app_data_paths()
    if migrate_legacy:
        migrate_legacy_app_data(target_dir=target, legacy_dirs=legacy_dirs)
    return target


def migrate_legacy_app_data(
    *,
    target_dir: Path | None = None,
    legacy_dirs: Sequence[Path] | None = None,
    legacy_dir: Path | None = None,
) -> LegacyMigrationResult:
    """Run one-time copy of missing legacy data into `Pedestal RF` and mark done.

    Checks legacy folders in priority order (`Clean Sweep`, `tinySA-RF-Capture`,
    `tinySA RF Capture`), skips `logs/` and `settings.json`, never overwrites existing
    files in `target_dir`, and never deletes legacy files. Records
    `legacy_migration_done: true` with date and source folders in `settings.json` even
    when no legacy folder is found, so subsequent launches never re-run migration.
    """
    global _LAST_MIGRATION_RESULT
    default_target, default_legacies = _default_app_data_paths()
    resolved_target = target_dir or default_target
    if legacy_dirs is not None:
        candidates = tuple(legacy_dirs)
    elif legacy_dir is not None:
        candidates = (legacy_dir,)
    else:
        candidates = default_legacies

    settings = load_app_settings(resolved_target)
    if settings.get("legacy_migration_done") is True:
        return LegacyMigrationResult(
            already_done=True,
            migrated_files=0,
            source_dirs=tuple(str(s) for s in settings.get("legacy_migration_sources", ())),
            date_utc=str(settings.get("legacy_migration_date", "")),
        )

    copied_count = 0
    used_sources: list[str] = []
    target_resolved = resolved_target.resolve()

    for candidate in candidates:
        try:
            if not candidate.exists() or not candidate.is_dir():
                continue
            if candidate.resolve() == target_resolved:
                continue
        except OSError:
            continue

        copied_from_candidate = False
        try:
            for src in candidate.rglob("*"):
                rel = src.relative_to(candidate)
                if rel.parts and rel.parts[0] == "logs":
                    continue
                if rel.as_posix() == APP_SETTINGS_FILENAME:
                    continue
                dst = resolved_target / rel
                if src.is_dir():
                    dst.mkdir(parents=True, exist_ok=True)
                elif src.is_file() and not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    copied_count += 1
                    copied_from_candidate = True
        except OSError:
            pass
        if copied_from_candidate:
            used_sources.append(str(candidate))

    now_iso = datetime.now(timezone.utc).isoformat()
    settings["legacy_migration_done"] = True
    settings["legacy_migration_date"] = now_iso
    settings["legacy_migration_sources"] = used_sources
    try:
        save_app_settings(resolved_target, settings)
    except OSError:
        pass

    result = LegacyMigrationResult(
        already_done=False,
        migrated_files=copied_count,
        source_dirs=tuple(used_sources),
        date_utc=now_iso,
    )
    _LAST_MIGRATION_RESULT = result
    return result


def ui_font_families() -> tuple[str, ...]:
    """Preferred UI sans-serif font stack for the active OS."""
    if sys.platform == "darwin":
        return (".AppleSystemUIFont", "SF Pro Text", "Helvetica Neue", "sans-serif")
    if sys.platform == "win32":
        return ("Segoe UI Variable Text", "Segoe UI", "Arial", "sans-serif")
    return ("Inter", "DejaVu Sans", "sans-serif")


def mono_font_families() -> tuple[str, ...]:
    """Preferred fixed-width numeric font stack for the active OS."""
    if sys.platform == "darwin":
        return ("SF Mono", "Menlo", "Monaco", "monospace")
    if sys.platform == "win32":
        return ("Cascadia Mono", "Consolas", "Courier New", "monospace")
    return ("JetBrains Mono", "DejaVu Sans Mono", "monospace")


def ui_font_css() -> str:
    return ", ".join(f'"{name}"' for name in ui_font_families())


def mono_font_css() -> str:
    return ", ".join(f'"{name}"' for name in mono_font_families())


def apply_dark_appearance(app: QGuiApplication | None = None) -> None:
    """Declare dark appearance to the OS so title bars and native dialogs render dark."""
    target = app or QGuiApplication.instance()
    if target is not None:
        style_hints = target.styleHints()
        if hasattr(style_hints, "setColorScheme") and hasattr(Qt, "ColorScheme"):
            style_hints.setColorScheme(Qt.ColorScheme.Dark)
            return

    if sys.platform == "darwin":
        try:
            from AppKit import NSApp, NSAppearance, NSAppearanceNameDarkAqua  # type: ignore[import-not-found]

            ns_app = NSApp()
            if ns_app is not None:
                ns_app.setAppearance_(NSAppearance.appearanceNamed_(NSAppearanceNameDarkAqua))
        except Exception:
            pass


def apply_window_dark_titlebar(window: QWidget) -> None:
    """Apply native dark titlebar hint on Windows 10/11 (macOS uses NSApp color scheme)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        hwnd = int(window.winId())
        value = ctypes.c_int(1)
        # DWMWA_USE_IMMERSIVE_DARK_MODE (20 on Win10 20H1+/Win11, 19 on older Win10)
        for attr in (20, 19):
            res = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(value), ctypes.sizeof(value)
            )
            if res == 0:
                break
    except Exception:
        pass


def reveal_button_label() -> str:
    """Platform-appropriate label for revealing an exported file."""
    if sys.platform == "win32":
        return "Show in Explorer"
    if sys.platform == "darwin":
        return "Reveal in Finder"
    return "Show in Folder"


def reveal_in_file_manager(path: str | Path) -> bool:
    """Reveal `path` in Finder (macOS), Explorer (Windows), or default file manager (Linux)."""
    target = Path(path).resolve()
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(target)])
            return True
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(target)])
            return True
        subprocess.Popen(["xdg-open", str(target.parent)])
        return True
    except Exception:
        return False


def is_windows_serial_port(device: str) -> bool:
    """Return True if `device` matches a Windows COM port name."""
    upper = device.strip().upper()
    return upper.startswith("COM") and upper[3:].isdigit()
