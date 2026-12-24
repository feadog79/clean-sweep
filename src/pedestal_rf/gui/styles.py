"""Central token-driven dark stylesheet for Pedestal RF.

All colors and font stacks derive from `theme.DARK` and `platform_utils`.
Every stylesheet is strictly scoped by object name so native child dialogs
(`QMessageBox`, `QFileDialog`, `QInputDialog`) never inherit custom rules.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QGuiApplication

from pedestal_rf.gui.theme import DARK
from pedestal_rf.platform_utils import (
    apply_dark_appearance,
    get_resource_path,
    mono_font_css,
    ui_font_css,
)

_ASSETS_DIR = get_resource_path("pedestal_rf", "gui", "assets")
if not _ASSETS_DIR.exists():
    _ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_CHEVRON_UP_SVG = (_ASSETS_DIR / "chevron_up.svg").as_posix()
_CHEVRON_DOWN_SVG = (_ASSETS_DIR / "chevron_down.svg").as_posix()
_CHEVRON_UP_DISABLED_SVG = (_ASSETS_DIR / "chevron_up_disabled.svg").as_posix()
_CHEVRON_DOWN_DISABLED_SVG = (_ASSETS_DIR / "chevron_down_disabled.svg").as_posix()

_UI_FONT = ui_font_css()
_MONO_FONT = mono_font_css()


def apply_macos_dark_appearance(app: QGuiApplication | None = None) -> None:
    """Backward-compatible alias for cross-platform `apply_dark_appearance`."""
    apply_dark_appearance(app)


def _spinbox_stepper_css(scope: str = "") -> str:
    """Borderless tonal spinbox with crisp SVG chevrons and #3B82F6 focus ring."""
    prefix = f"{scope} " if scope else ""
    spin = f"{prefix}QSpinBox, {prefix}QDoubleSpinBox"
    up_btn = f"{prefix}QSpinBox::up-button, {prefix}QDoubleSpinBox::up-button"
    down_btn = f"{prefix}QSpinBox::down-button, {prefix}QDoubleSpinBox::down-button"
    up_arrow = f"{prefix}QSpinBox::up-arrow, {prefix}QDoubleSpinBox::up-arrow"
    down_arrow = f"{prefix}QSpinBox::down-arrow, {prefix}QDoubleSpinBox::down-arrow"
    return f"""
{spin} {{
    background-color: {DARK.bg_input};
    color: {DARK.text_primary};
    border: 1px solid transparent;
    border-radius: 7px;
    min-height: 28px;
    padding: 1px 24px 1px 9px;
    selection-background-color: {DARK.accent_fill};
    selection-color: {DARK.on_accent};
}}
{prefix}QSpinBox:hover,
{prefix}QDoubleSpinBox:hover {{
    background-color: {DARK.divider};
}}
{prefix}QSpinBox:focus,
{prefix}QDoubleSpinBox:focus {{
    border: 1.5px solid {DARK.accent};
    padding: 0px 23px 0px 8px;
}}
{prefix}QSpinBox:disabled,
{prefix}QDoubleSpinBox:disabled {{
    background-color: {DARK.disabled_bg};
    color: {DARK.disabled_text};
}}
{up_btn} {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 22px;
    height: 15px;
    top: 1px;
    right: 1px;
    background-color: transparent;
    border: none;
    border-left: 1px solid {DARK.divider};
    border-top-right-radius: 6px;
}}
{down_btn} {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 22px;
    height: 15px;
    bottom: 1px;
    right: 1px;
    background-color: transparent;
    border: none;
    border-left: 1px solid {DARK.divider};
    border-bottom-right-radius: 6px;
}}
{prefix}QSpinBox::up-button:hover,
{prefix}QDoubleSpinBox::up-button:hover,
{prefix}QSpinBox::down-button:hover,
{prefix}QDoubleSpinBox::down-button:hover {{
    background-color: {DARK.bg_raised};
}}
{prefix}QSpinBox::up-button:pressed,
{prefix}QDoubleSpinBox::up-button:pressed,
{prefix}QSpinBox::down-button:pressed,
{prefix}QDoubleSpinBox::down-button:pressed {{
    background-color: {DARK.bg_panel};
}}
{up_arrow} {{
    width: 10px;
    height: 6px;
    image: url("{_CHEVRON_UP_SVG}");
}}
{down_arrow} {{
    width: 10px;
    height: 6px;
    image: url("{_CHEVRON_DOWN_SVG}");
}}
{prefix}QSpinBox::up-arrow:disabled,
{prefix}QDoubleSpinBox::up-arrow:disabled,
{prefix}QSpinBox::up-arrow:off,
{prefix}QDoubleSpinBox::up-arrow:off {{
    image: url("{_CHEVRON_UP_DISABLED_SVG}");
}}
{prefix}QSpinBox::down-arrow:disabled,
{prefix}QDoubleSpinBox::down-arrow:disabled,
{prefix}QSpinBox::down-arrow:off,
{prefix}QDoubleSpinBox::down-arrow:off {{
    image: url("{_CHEVRON_DOWN_DISABLED_SVG}");
}}
"""


def _combobox_dropdown_css(scope: str = "") -> str:
    """Borderless tonal dropdown matching the Pedestal RF input system."""
    prefix = f"{scope} " if scope else ""
    return f"""
{prefix}QComboBox {{
    combobox-popup: 0;
    background-color: {DARK.bg_input};
    color: {DARK.text_primary};
    border: 1px solid transparent;
    border-radius: 7px;
    min-height: 28px;
    padding: 1px 26px 1px 9px;
}}
{prefix}QComboBox:hover {{
    background-color: {DARK.divider};
}}
{prefix}QComboBox:focus {{
    border: 1.5px solid {DARK.accent};
    padding: 0px 25px 0px 8px;
}}
{prefix}QComboBox:disabled {{
    background-color: {DARK.disabled_bg};
    color: {DARK.disabled_text};
}}
{prefix}QComboBox QAbstractItemView {{
    background-color: {DARK.bg_raised};
    border: 1px solid {DARK.divider};
    border-radius: 7px;
    padding: 3px;
    outline: 0px;
    color: {DARK.text_primary};
    selection-background-color: {DARK.accent_fill};
    selection-color: {DARK.on_accent};
}}
{prefix}QComboBox QAbstractItemView::item {{
    min-height: 23px;
    padding: 3px 8px;
    border-radius: 4px;
}}
{prefix}QComboBox QAbstractItemView::item:disabled {{
    color: {DARK.text_muted};
    background-color: transparent;
}}
{prefix}QComboBox::drop-down {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 22px;
    top: 1px;
    right: 1px;
    bottom: 1px;
    background-color: transparent;
    border: none;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}}
{prefix}QComboBox::drop-down:hover {{
    background-color: {DARK.bg_raised};
}}
{prefix}QComboBox::down-arrow {{
    width: 10px;
    height: 6px;
    image: url("{_CHEVRON_DOWN_SVG}");
}}
{prefix}QComboBox::down-arrow:disabled {{
    image: url("{_CHEVRON_DOWN_DISABLED_SVG}");
}}
{prefix}QComboBox QLineEdit {{
    border: none;
    background-color: transparent;
    color: {DARK.text_primary};
    padding: 0px;
}}
"""


MAIN_WINDOW_SHELL_STYLESHEET = f"""
QMainWindow#mainWindow {{
    background-color: {DARK.bg_base};
    color: {DARK.text_primary};
    font-family: {_UI_FONT};
}}
"""

STATUS_BAR_STYLESHEET = f"""
QStatusBar#mainStatusBar {{
    background-color: {DARK.bg_panel};
    border-top: 1px solid {DARK.divider};
    color: {DARK.text_secondary};
    font-size: 11px;
    font-family: {_UI_FONT};
}}
QStatusBar#mainStatusBar QLabel {{
    background-color: transparent;
    color: {DARK.text_secondary};
    font-size: 11px;
    padding: 0px 6px;
}}
QStatusBar#mainStatusBar QLabel[mono="true"] {{
    font-family: {_MONO_FONT};
}}
"""

_SHARED_CONTROL_RULES = f"""
QLabel#sectionHeader {{
    background-color: transparent;
    color: {DARK.text_muted};
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.9px;
    padding: 0px;
}}
QFrame#hairlineDivider {{
    background-color: {DARK.divider};
    border: none;
    max-height: 1px;
    min-height: 1px;
}}
QLabel#deviceInfoCard {{
    background-color: {DARK.bg_raised};
    border: none;
    border-radius: 8px;
    padding: 8px 10px;
    color: {DARK.text_primary};
    font-size: 11.5px;
}}
QLabel#compactSummaryLabel {{
    background-color: {DARK.bg_base};
    border: none;
    border-radius: 6px;
    padding: 5px 8px;
    color: {DARK.text_secondary};
    font-size: 11px;
    font-family: {_MONO_FONT};
}}
QLabel#inlineWarning {{
    background-color: {DARK.warning_bg};
    color: {DARK.warning};
    border: none;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel#inlineHint {{
    background-color: {DARK.info_bg};
    color: {DARK.accent_text};
    border: none;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11px;
}}
QLabel#plotCursorReadout {{
    background-color: rgba({DARK.hud_bg_rgba[0]}, {DARK.hud_bg_rgba[1]}, {DARK.hud_bg_rgba[2]}, 220);
    color: {DARK.text_primary};
    border: 1px solid rgba({DARK.hud_border_rgba[0]}, {DARK.hud_border_rgba[1]}, {DARK.hud_border_rgba[2]}, 32);
    border-radius: 10px;
    padding: 6px 12px;
    font-family: {_MONO_FONT};
    font-size: 14px;
    font-weight: 600;
}}
QLabel#plotStreamHud {{
    background-color: rgba({DARK.hud_bg_rgba[0]}, {DARK.hud_bg_rgba[1]}, {DARK.hud_bg_rgba[2]}, 210);
    color: {DARK.text_primary};
    border: 1px solid rgba({DARK.hud_border_rgba[0]}, {DARK.hud_border_rgba[1]}, {DARK.hud_border_rgba[2]}, 28);
    border-radius: 12px;
    padding: 4px 10px;
    font-family: {_MONO_FONT};
    font-size: 11px;
    font-weight: 500;
}}
QLabel#statusPill {{
    background-color: {DARK.bg_raised};
    color: {DARK.text_secondary};
    border: none;
    border-radius: 12px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel#statusPillConnected {{
    background-color: {DARK.success_bg};
    color: {DARK.success};
    border: none;
    border-radius: 12px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel#statusPillRecording {{
    background-color: {DARK.danger_bg};
    color: {DARK.danger};
    border: none;
    border-radius: 12px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 700;
    font-family: {_MONO_FONT};
}}
QLabel#statusPillSweeps {{
    background-color: {DARK.bg_raised};
    color: {DARK.text_primary};
    border: none;
    border-radius: 12px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 600;
    font-family: {_MONO_FONT};
}}
QLabel#headerBrandText {{
    color: {DARK.text_primary};
    background-color: transparent;
}}
QPushButton {{
    background-color: {DARK.bg_raised};
    color: {DARK.text_primary};
    border: none;
    border-radius: 7px;
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton:hover {{
    background-color: {DARK.bg_input};
}}
QPushButton:pressed {{
    background-color: {DARK.divider};
}}
QPushButton:disabled {{
    background-color: {DARK.disabled_bg};
    color: {DARK.disabled_text};
}}
QPushButton:focus {{
    border: 1.5px solid {DARK.accent};
}}
QPushButton[primary="true"] {{
    background-color: {DARK.accent_fill};
    color: {DARK.on_accent};
    font-weight: 600;
}}
QPushButton[primary="true"]:hover {{
    background-color: {DARK.accent_fill_hover};
}}
QPushButton[primary="true"]:disabled {{
    background-color: {DARK.disabled_bg};
    color: {DARK.disabled_text};
}}
QPushButton[danger="true"] {{
    background-color: {DARK.danger_bg};
    color: {DARK.danger};
    font-weight: 600;
    border: 1px solid {DARK.danger};
}}
QPushButton[danger="true"]:hover {{
    background-color: {DARK.danger};
    color: {DARK.on_accent};
}}
QPushButton#dirtyApplyBtn {{
    background-color: {DARK.warning_bg};
    color: {DARK.warning};
    font-weight: 600;
    border: 1px solid {DARK.warning};
}}
QPushButton#plotPillBtn {{
    background-color: {DARK.bg_raised};
    color: {DARK.text_primary};
    border: none;
    border-radius: 7px;
    padding: 4px 10px;
    font-size: 11.5px;
    font-weight: 500;
}}
QPushButton#plotPillBtn:hover {{
    background-color: {DARK.bg_input};
}}
QPushButton#plotPillBtn:checked {{
    background-color: {DARK.bg_input};
    color: {DARK.accent_text};
    border: 1px solid {DARK.accent};
}}
QPushButton#autoWfBtn {{
    background-color: {DARK.accent_fill};
    color: {DARK.on_accent};
    border: none;
    border-radius: 5px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#autoWfBtn:hover {{
    background-color: {DARK.accent_fill_hover};
}}
QPushButton#compactStepBtn {{
    background-color: {DARK.bg_raised};
    color: {DARK.text_secondary};
    border: none;
    border-radius: 6px;
    padding: 2px 6px;
    font-size: 10.5px;
    font-weight: 600;
}}
QPushButton#compactStepBtn:hover {{
    background-color: {DARK.bg_input};
    color: {DARK.text_primary};
}}
QPushButton#compactStepBtn:checked {{
    background-color: {DARK.accent_fill};
    color: {DARK.on_accent};
}}
QPushButton#compactStepBtn:disabled {{
    background-color: {DARK.disabled_bg};
    color: {DARK.disabled_text};
}}
QPushButton#collapseBtn {{
    background-color: transparent;
    color: {DARK.accent_text};
    border: none;
    padding: 2px 6px;
    font-size: 11px;
    font-weight: 600;
}}
QPushButton#collapseBtn:hover {{
    color: {DARK.text_primary};
}}
QPushButton#iconHeaderBtn {{
    background-color: {DARK.bg_raised};
    color: {DARK.text_secondary};
    border: none;
    border-radius: 6px;
    padding: 4px;
    min-width: 28px;
    max-width: 28px;
    min-height: 28px;
    max-height: 28px;
}}
QPushButton#iconHeaderBtn:hover {{
    background-color: {DARK.bg_input};
    color: {DARK.text_primary};
}}
QCheckBox {{
    color: {DARK.text_primary};
    background-color: transparent;
    spacing: 6px;
    font-size: 12px;
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid {DARK.divider};
    background-color: {DARK.bg_input};
}}
QCheckBox::indicator:hover {{
    border: 1px solid {DARK.accent};
}}
QCheckBox::indicator:checked {{
    background-color: {DARK.accent_fill};
    border: 1px solid {DARK.accent_fill};
}}
QCheckBox:disabled {{
    color: {DARK.disabled_text};
}}
QLineEdit {{
    background-color: {DARK.bg_input};
    color: {DARK.text_primary};
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 4px 8px;
    font-size: 12px;
}}
QLineEdit:focus {{
    border: 1.5px solid {DARK.accent};
}}
QProgressBar {{
    background-color: {DARK.bg_raised};
    border: none;
    border-radius: 5px;
    color: {DARK.text_primary};
    font-size: 10px;
    text-align: center;
}}
QProgressBar::chunk {{
    background-color: {DARK.accent_fill};
    border-radius: 5px;
}}
QTableWidget {{
    background-color: {DARK.bg_base};
    alternate-background-color: {DARK.bg_panel};
    color: {DARK.text_primary};
    border: none;
    gridline-color: {DARK.divider};
}}
QHeaderView::section {{
    background-color: {DARK.bg_raised};
    color: {DARK.text_secondary};
    border: none;
    border-bottom: 1px solid {DARK.divider};
    padding: 4px 6px;
    font-size: 11px;
    font-weight: 600;
}}
"""

MAIN_WINDOW_STYLESHEET = f"""
QWidget#mainCentralRoot {{
    background-color: {DARK.bg_base};
    color: {DARK.text_primary};
    font-family: {_UI_FONT};
    font-size: 12px;
}}
QWidget#quickActionBar {{
    background-color: {DARK.bg_panel};
    border-bottom: 1px solid {DARK.divider};
}}
QWidget#plotToolbar {{
    background-color: transparent;
}}
QWidget#plotRightPane {{
    background-color: {DARK.bg_base};
}}
QScrollArea#controlsScrollArea {{
    background-color: {DARK.bg_panel};
    border: none;
    border-right: 1px solid {DARK.divider};
}}
QWidget#controlsPanel {{
    background-color: {DARK.bg_panel};
}}
QWidget#transparentRow {{
    background-color: transparent;
}}
QFrame#sectionCard {{
    background-color: transparent;
    border: none;
}}
QFrame#sanityPanel {{
    background-color: {DARK.bg_panel};
    border: none;
    border-radius: 8px;
}}
QLabel {{
    background-color: transparent;
    color: {DARK.text_primary};
}}
QLabel[mono="true"] {{
    font-family: {_MONO_FONT};
}}
QLabel[secondary="true"] {{
    color: {DARK.text_secondary};
    font-size: 11.5px;
}}
QSplitter#mainSplitter::handle {{
    background-color: {DARK.divider};
    width: 1px;
}}
QSplitter#plotSplitter::handle {{
    background-color: {DARK.divider};
    height: 3px;
    margin: 2px 40px;
    border-radius: 1px;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px 0px;
}}
QScrollBar::handle:vertical {{
    background: {DARK.divider};
    border-radius: 4px;
    min-height: 24px;
}}
QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {{
    height: 0px;
}}
{_SHARED_CONTROL_RULES}
{_spinbox_stepper_css("QWidget#mainCentralRoot")}
{_combobox_dropdown_css("QWidget#mainCentralRoot")}
"""

OVERLAYS_POPOVER_STYLESHEET = f"""
QFrame#overlaysPopover {{
    background-color: {DARK.bg_panel};
    border: 1px solid {DARK.divider};
    border-radius: 10px;
    font-family: {_UI_FONT};
}}
QFrame#overlaysPopover QLabel {{
    background-color: transparent;
    color: {DARK.text_primary};
    font-size: 12px;
}}
QFrame#overlaysPopover QLabel#sectionHeader {{
    color: {DARK.text_muted};
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.9px;
}}
QFrame#overlaysPopover QLabel#overlayStatusBox {{
    background-color: {DARK.bg_base};
    border: 1px solid {DARK.divider};
    border-radius: 6px;
    padding: 8px 10px;
    color: {DARK.text_secondary};
    font-size: 11px;
    font-family: {_MONO_FONT};
}}
QFrame#overlaysPopover QLabel#inlineWarning {{
    background-color: {DARK.warning_bg};
    color: {DARK.warning};
    border: none;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 11px;
    font-weight: 600;
}}
{_SHARED_CONTROL_RULES}
{_spinbox_stepper_css("QFrame#overlaysPopover")}
{_combobox_dropdown_css("QFrame#overlaysPopover")}
"""
