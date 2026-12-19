# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir specification for Clean Sweep (macOS Apple Silicon & Windows).

Uses a --onedir layout intentionally so PySide6/Qt shared libraries remain separate,
dynamically linked, replaceable files in accordance with LGPL-3.0 Section 4(d).
"""

from pathlib import Path
import sys
import tomllib

REPO_ROOT = Path(SPECPATH).resolve().parent
PYPROJECT = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
APP_VERSION = str(PYPROJECT.get("project", {}).get("version", "0.2.0"))

datas = [
    (str(REPO_ROOT / "LICENSE"), "."),
    (str(REPO_ROOT / "THIRD_PARTY_LICENSES"), "."),
    (str(REPO_ROOT / "pyproject.toml"), "."),
    (str(REPO_ROOT / "assets" / "brand"), "assets/brand"),
    (str(REPO_ROOT / "assets" / "docs"), "assets/docs"),
    (str(REPO_ROOT / "src" / "clean_sweep" / "gui" / "assets"), "clean_sweep/gui/assets"),
]

hiddenimports = [
    "serial.tools.list_ports",
    "serial.tools.list_ports_osx",
    "serial.tools.list_ports_windows",
    "pyqtgraph",
    "PySide6.QtSvg",
    "PySide6.QtPrintSupport",
]

excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtMultimedia",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "matplotlib",
    "tkinter",
]

a = Analysis(
    [str(REPO_ROOT / "src" / "clean_sweep" / "__main__.py")],
    pathex=[str(REPO_ROOT / "src")],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe_kwargs = {}
if sys.platform == "win32":
    exe_kwargs["icon"] = str(REPO_ROOT / "assets" / "brand" / "clean-sweep.ico")

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,  # --onedir keeps Qt/PySide6 libs separate & replaceable (LGPL)
    name="Clean Sweep",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch="arm64" if sys.platform == "darwin" else None,
    **exe_kwargs,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Clean Sweep",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Clean Sweep.app",
        icon=str(REPO_ROOT / "assets" / "brand" / "clean-sweep.icns"),
        bundle_identifier="org.cleansweep.app",
        info_plist={
            "CFBundleName": "Clean Sweep",
            "CFBundleDisplayName": "Clean Sweep",
            "CFBundleIdentifier": "org.cleansweep.app",
            "CFBundleShortVersionString": APP_VERSION,
            "CFBundleVersion": APP_VERSION,
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": False,
        },
    )
