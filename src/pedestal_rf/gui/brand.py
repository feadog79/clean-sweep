"""Brand artwork loader for Pedestal RF (SVG icons, light wordmark, header lockup, app icon)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

from pedestal_rf.platform_utils import APP_NAME, get_resource_path, ui_font_families

BRAND_ASSETS_DIR = get_resource_path("assets", "brand")


def _ui_font() -> str:
    fams = ui_font_families()
    return fams[1] if (len(fams) > 1 and fams[0].startswith(".")) else fams[0]


def _render_svg_to_pixmap(
    svg_path: Path,
    width: int,
    height: int,
    *,
    dpr: float = 2.0,
    rounded_frac: float = 0.0,
    border: bool = False,
) -> QPixmap:
    pw = max(1, int(round(width * dpr)))
    ph = max(1, int(round(height * dpr)))
    pix = QPixmap(pw, ph)
    pix.fill(Qt.GlobalColor.transparent)
    pix.setDevicePixelRatio(dpr)

    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    rect = QRectF(0.0, 0.0, float(width), float(height))
    radius = min(float(width), float(height)) * max(0.0, rounded_frac)
    if radius > 0.0:
        clip = QPainterPath()
        clip.addRoundedRect(rect, radius, radius)
        painter.setClipPath(clip)

    if svg_path.exists():
        renderer = QSvgRenderer(QByteArray(svg_path.read_bytes()))
        if renderer.isValid():
            renderer.render(painter, rect)
        else:
            painter.fillRect(rect, QColor("#1E222A"))
    else:
        painter.fillRect(rect, QColor("#1E222A"))

    if border and radius > 0.0:
        painter.setClipping(False)
        painter.setPen(QPen(QColor("#3A4252"), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)

    painter.end()
    return pix


def render_brand_icon_pixmap(
    size: int = 64,
    *,
    dpr: float = 2.0,
    rounded_frac: float = 0.0,
    border: bool = False,
) -> QPixmap:
    """Render the Pedestal RF app icon (uses simplified small variant at <= 64 px)."""
    if size <= 64:
        svg = BRAND_ASSETS_DIR / "pedestal-rf-icon-small.svg"
    else:
        svg = BRAND_ASSETS_DIR / "pedestal-rf-dark-icon.svg"
    return _render_svg_to_pixmap(svg, size, size, dpr=dpr, rounded_frac=rounded_frac, border=border)


def create_header_brand_widget(parent: QWidget | None = None) -> QWidget:
    """Build the dark-theme header lockup (28 px rounded icon + tracked PEDESTAL RF label)."""
    lockup = QWidget(parent)
    lockup.setObjectName("headerBrandLockup")
    lockup.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    lockup.setToolTip(APP_NAME)

    hlay = QHBoxLayout(lockup)
    hlay.setContentsMargins(0, 0, 4, 0)
    hlay.setSpacing(8)

    icon_lbl = QLabel(lockup)
    icon_lbl.setObjectName("headerBrandIcon")
    icon_lbl.setPixmap(render_brand_icon_pixmap(28, dpr=2.0, rounded_frac=0.18, border=True))
    icon_lbl.setFixedSize(28, 28)
    hlay.addWidget(icon_lbl)

    wordmark_lbl = QLabel("PEDESTAL RF", lockup)
    wordmark_lbl.setObjectName("headerBrandText")
    wordmark_lbl.setStyleSheet(
        f'color: #CBD5E1; font-family: "{_ui_font()}", sans-serif; '
        "font-size: 14px; font-weight: 700; letter-spacing: 2.2px; background: transparent;"
    )
    hlay.addWidget(wordmark_lbl)
    return lockup


def load_light_wordmark_pixmap() -> QPixmap:
    """Load the user-supplied light/print Pedestal RF stacked wordmark PNG untouched."""
    png = BRAND_ASSETS_DIR / "pedestal-rf-light-wordmark.png"
    if png.exists():
        pix = QPixmap(str(png))
        if not pix.isNull():
            return pix
    return QPixmap()


def get_app_icon() -> QIcon:
    """Build a multi-size QIcon from the Pedestal RF brand artwork."""
    icon = QIcon()
    macos_png = BRAND_ASSETS_DIR / "pedestal-rf-macos-icon.png"
    for sz in (16, 24, 32, 48, 64):
        icon.addPixmap(render_brand_icon_pixmap(sz, dpr=1.0, rounded_frac=0.14))
    if macos_png.exists():
        full = QPixmap(str(macos_png))
        if not full.isNull():
            icon.addPixmap(full)
    return icon
