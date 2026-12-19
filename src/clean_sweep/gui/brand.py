"""Brand artwork loader for Clean Sweep (outlined SVGs, crisp HiDPI pixmaps, app icon)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from clean_sweep.platform_utils import get_resource_path

BRAND_ASSETS_DIR = get_resource_path("assets", "brand")


def _render_svg_to_pixmap(svg_path: Path, width: int, height: int, *, dpr: float = 2.0) -> QPixmap:
    pw = max(1, int(round(width * dpr)))
    ph = max(1, int(round(height * dpr)))
    pix = QPixmap(pw, ph)
    pix.fill(Qt.GlobalColor.transparent)
    pix.setDevicePixelRatio(dpr)

    if svg_path.exists():
        renderer = QSvgRenderer(QByteArray(svg_path.read_bytes()))
        if renderer.isValid():
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            renderer.render(painter, QRectF(0.0, 0.0, float(width), float(height)))
            painter.end()
            return pix

    # Fallback plain dark square if assets were relocated
    painter = QPainter(pix)
    painter.fillRect(QRectF(0.0, 0.0, float(width), float(height)), QColor("#1E222A"))
    painter.end()
    return pix


def render_brand_icon_pixmap(size: int = 64, *, dpr: float = 2.0) -> QPixmap:
    """Render the Clean Sweep app icon (uses simplified small variant at <= 64 px)."""
    if size <= 64:
        svg = BRAND_ASSETS_DIR / "clean-sweep-icon-small.svg"
    else:
        svg = BRAND_ASSETS_DIR / "clean-sweep-dark-icon.svg"
    return _render_svg_to_pixmap(svg, size, size, dpr=dpr)


def render_header_lockup_pixmap(height: int = 28, *, dpr: float = 2.0) -> QPixmap:
    """Render the horizontal dark-theme Clean Sweep icon + outlined wordmark lockup."""
    svg = BRAND_ASSETS_DIR / "clean-sweep-header-lockup.svg"
    width = int(round(height * 4.9))
    if svg.exists():
        renderer = QSvgRenderer(QByteArray(svg.read_bytes()))
        if renderer.isValid():
            vb = renderer.viewBoxF()
            if vb.height() > 0:
                width = int(round(height * (vb.width() / vb.height())))
    return _render_svg_to_pixmap(svg, width, height, dpr=dpr)


def render_light_lockup_pixmap(height: int = 26, *, dpr: float = 2.0) -> QPixmap:
    """Render the horizontal light/print Clean Sweep icon + outlined wordmark lockup."""
    svg = BRAND_ASSETS_DIR / "clean-sweep-light-lockup.svg"
    width = int(round(height * 4.9))
    if svg.exists():
        renderer = QSvgRenderer(QByteArray(svg.read_bytes()))
        if renderer.isValid():
            vb = renderer.viewBoxF()
            if vb.height() > 0:
                width = int(round(height * (vb.width() / vb.height())))
    return _render_svg_to_pixmap(svg, width, height, dpr=dpr)


def get_app_icon() -> QIcon:
    """Build a multi-size QIcon from the Clean Sweep brand artwork."""
    icon = QIcon()
    macos_png = BRAND_ASSETS_DIR / "clean-sweep-macos-icon.png"
    for sz in (16, 24, 32, 48, 64):
        icon.addPixmap(render_brand_icon_pixmap(sz, dpr=1.0))
    if macos_png.exists():
        full = QPixmap(str(macos_png))
        if not full.isNull():
            icon.addPixmap(full)
    return icon
