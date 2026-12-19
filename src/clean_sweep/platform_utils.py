"""Cross-platform OS helpers for Clean Sweep (macOS Apple Silicon and Windows)."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import sys
import traceback
from collections.abc import Callable
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QWidget

APP_NAME = "Clean Sweep"
APP_DIR_NAME = "Clean Sweep"
LEGACY_APP_DIR_NAME = "tinySA-RF-Capture"
GITHUB_ISSUES_URL = "https://github.com/feadog79/clean-sweep/issues"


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
    """Return the per-user log directory for Clean Sweep."""
    log_dir = get_app_data_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def configure_app_logging(*, app_version: str) -> Path:
    """Configure rotating file logging plus stderr output and record startup metadata."""
    log_path = get_log_dir() / "clean-sweep.log"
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

    logging.getLogger(__name__).info(
        "Starting %s v%s on %s (%s)",
        APP_NAME,
        app_version,
        platform.platform(),
        platform.machine(),
    )
    return log_path


def install_exception_hook(parent_getter: Callable[[], QWidget | None] | None = None) -> None:
    """Install a top-level exception hook that logs crashes and shows a dialog when Qt is running."""
    prev_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb) -> None:
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.getLogger("clean_sweep.crash").critical("Unhandled exception:\n%s", tb_text)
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


def get_app_data_dir(*, migrate_legacy: bool = True) -> Path:
    """Return the per-user Clean Sweep data directory and migrate legacy settings if present."""
    if sys.platform == "darwin":
        target = Path.home() / "Library" / "Application Support" / APP_DIR_NAME
        legacy = Path.home() / "Library" / "Application Support" / LEGACY_APP_DIR_NAME
    elif sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
        target = base / APP_DIR_NAME
        legacy = base / LEGACY_APP_DIR_NAME
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
        target = base / "clean-sweep"
        legacy = base / LEGACY_APP_DIR_NAME

    if migrate_legacy:
        migrate_legacy_app_data(target_dir=target, legacy_dir=legacy)
    return target


def migrate_legacy_app_data(
    *,
    target_dir: Path | None = None,
    legacy_dir: Path | None = None,
) -> bool:
    """Copy missing legacy `tinySA-RF-Capture` settings/cache into `Clean Sweep`.

    Never overwrites existing files in `target_dir` and never deletes legacy files.
    Returns True if at least one file was copied.
    """
    if target_dir is None or legacy_dir is None:
        if sys.platform == "darwin":
            base = Path.home() / "Library" / "Application Support"
            target_dir = target_dir or (base / APP_DIR_NAME)
            legacy_dir = legacy_dir or (base / LEGACY_APP_DIR_NAME)
        elif sys.platform == "win32":
            local_app_data = os.environ.get("LOCALAPPDATA")
            base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
            target_dir = target_dir or (base / APP_DIR_NAME)
            legacy_dir = legacy_dir or (base / LEGACY_APP_DIR_NAME)
        else:
            xdg = os.environ.get("XDG_DATA_HOME")
            base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
            target_dir = target_dir or (base / "clean-sweep")
            legacy_dir = legacy_dir or (base / LEGACY_APP_DIR_NAME)

    if not legacy_dir.exists() or not legacy_dir.is_dir():
        return False

    copied_any = False
    try:
        for src in legacy_dir.rglob("*"):
            rel = src.relative_to(legacy_dir)
            dst = target_dir / rel
            if src.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            elif src.is_file() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied_any = True
    except OSError:
        return copied_any
    return copied_any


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
