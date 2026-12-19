"""Guided multi-step tinySA unit verification and internal spur mapping dialog."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QCloseEvent, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from clean_sweep.devices.base import SpectrumAnalyzerDriver
from clean_sweep.devices.profiles import TinySAProfile
from clean_sweep.devices.spurs import SpurMapResult
from clean_sweep.devices.verification import UnitVerificationResult
from clean_sweep.gui.theme import DARK
from clean_sweep.models import DeviceInfo, SweepSettings
from clean_sweep.platform_utils import mono_font_families, ui_font_families


def _ui_font_family() -> str:
    fams = ui_font_families()
    return fams[1] if len(fams) > 1 and fams[0].startswith(".") else fams[0]


def _mono_font_family() -> str:
    return mono_font_families()[0]
from clean_sweep.worker import SpurMapWorker, UnitVerifyWorker

DEFAULT_SPUR_MAP_DURATION_S = 120.0
DEFAULT_SPUR_THRESHOLD_DB = 6.0


def _build_dialog_stylesheet() -> str:
    """Return scoped QSS strictly targeting VerifyUnitDialog and its children."""
    ui_font = _ui_font_family()
    mono_font = _mono_font_family()
    t = DARK
    return f"""
    QDialog#verifyUnitDialog {{
        background-color: {t.bg_base};
        color: {t.text_primary};
        font-family: "{ui_font}", sans-serif;
        font-size: 13px;
    }}
    QDialog#verifyUnitDialog QLabel {{
        color: {t.text_primary};
        background: transparent;
    }}
    QDialog#verifyUnitDialog QLabel#stepPillActive {{
        background-color: {t.accent_fill};
        color: {t.on_accent};
        border-radius: 10px;
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 600;
    }}
    QDialog#verifyUnitDialog QLabel#stepPillDone {{
        background-color: {t.success_bg};
        color: {t.success};
        border-radius: 10px;
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 600;
    }}
    QDialog#verifyUnitDialog QLabel#stepPillIdle {{
        background-color: {t.bg_raised};
        color: {t.text_secondary};
        border-radius: 10px;
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 500;
    }}
    QDialog#verifyUnitDialog QLabel#stepTitle {{
        font-size: 17px;
        font-weight: 600;
        color: {t.text_primary};
    }}
    QDialog#verifyUnitDialog QLabel#stepSubtitle {{
        font-size: 12px;
        color: {t.text_secondary};
    }}
    QDialog#verifyUnitDialog QLabel#monoValue {{
        font-family: "{mono_font}", monospace;
        color: {t.text_primary};
    }}
    QDialog#verifyUnitDialog QFrame#surfaceCard {{
        background-color: {t.bg_panel};
        border: 1px solid {t.divider};
        border-radius: 8px;
    }}
    QDialog#verifyUnitDialog QFrame#infoCallout {{
        background-color: {t.info_bg};
        border: 1px solid {t.divider};
        border-radius: 8px;
    }}
    QDialog#verifyUnitDialog QFrame#reminderCallout {{
        background-color: {t.warning_bg};
        border: 1px solid {t.warning};
        border-radius: 8px;
    }}
    QDialog#verifyUnitDialog QFrame#bannerPass {{
        background-color: {t.success_bg};
        border: 1px solid {t.success};
        border-radius: 8px;
    }}
    QDialog#verifyUnitDialog QFrame#bannerFail {{
        background-color: {t.danger_bg};
        border: 1px solid {t.danger};
        border-radius: 8px;
    }}
    QDialog#verifyUnitDialog QFrame#bannerInfo {{
        background-color: {t.bg_raised};
        border: 1px solid {t.divider};
        border-radius: 8px;
    }}
    QDialog#verifyUnitDialog QFrame#hairline {{
        background-color: {t.divider};
        max-height: 1px;
        min-height: 1px;
    }}
    QDialog#verifyUnitDialog QPushButton {{
        background-color: {t.bg_raised};
        color: {t.text_primary};
        border: 1px solid {t.divider};
        border-radius: 6px;
        padding: 7px 14px;
        font-weight: 500;
        min-height: 18px;
    }}
    QDialog#verifyUnitDialog QPushButton:hover {{
        background-color: {t.bg_input};
    }}
    QDialog#verifyUnitDialog QPushButton:disabled {{
        color: {t.disabled_text};
        background-color: {t.disabled_bg};
    }}
    QDialog#verifyUnitDialog QPushButton#primaryBtn {{
        background-color: {t.accent_fill};
        color: {t.on_accent};
        border: 1px solid {t.accent_fill};
        font-weight: 600;
    }}
    QDialog#verifyUnitDialog QPushButton#primaryBtn:hover {{
        background-color: {t.accent_fill_hover};
        border-color: {t.accent_fill_hover};
    }}
    QDialog#verifyUnitDialog QPushButton#primaryBtn:disabled {{
        color: {t.disabled_text};
        background-color: {t.disabled_bg};
        border-color: {t.divider};
    }}
    QDialog#verifyUnitDialog QProgressBar {{
        background-color: {t.bg_input};
        border: 1px solid {t.divider};
        border-radius: 5px;
        height: 10px;
        text-align: center;
    }}
    QDialog#verifyUnitDialog QProgressBar::chunk {{
        background-color: {t.accent_fill};
        border-radius: 4px;
    }}
    QDialog#verifyUnitDialog QTableWidget {{
        background-color: {t.bg_panel};
        alternate-background-color: {t.bg_raised};
        color: {t.text_primary};
        border: 1px solid {t.divider};
        border-radius: 6px;
        gridline-color: {t.divider};
        font-family: "{mono_font}", monospace;
        font-size: 12px;
    }}
    QDialog#verifyUnitDialog QHeaderView::section {{
        background-color: {t.bg_raised};
        color: {t.text_secondary};
        border: none;
        border-bottom: 1px solid {t.divider};
        padding: 5px 8px;
        font-family: "{ui_font}", sans-serif;
        font-size: 11px;
        font-weight: 600;
    }}
    QDialog#verifyUnitDialog QRadioButton {{
        color: {t.text_primary};
        spacing: 8px;
    }}
    """


class CalConnectionDiagramWidget(QWidget):
    """Compact vector schematic showing the tinySA CAL port jumpered to the RF input."""

    def __init__(self, model_short_name: str = "tinySA Ultra", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._model_short_name = model_short_name
        self.setMinimumHeight(172)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_model_name(self, name: str) -> None:
        self._model_short_name = name
        self.update()

    def paintEvent(self, _event) -> None:
        t = DARK
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            w = float(self.width())
            h = float(self.height())

            # Outer subtle card background
            painter.setBrush(QColor(t.bg_plot))
            painter.setPen(QPen(QColor(t.divider), 1.0))
            painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 8.0, 8.0)

            # tinySA body centered near the bottom
            body_w = min(330.0, max(240.0, w - 230.0))
            body_h = 56.0
            body_x = (w - body_w) * 0.5
            body_y = h - body_h - 14.0

            painter.setBrush(QColor(t.bg_raised))
            painter.setPen(QPen(QColor(t.divider), 1.5))
            painter.drawRoundedRect(QRectF(body_x, body_y, body_w, body_h), 7.0, 7.0)

            # Model label inside chassis (elided cleanly so it never clips)
            painter.setPen(QColor(t.text_secondary))
            label_font = QFont(_ui_font_family(), 10)
            label_font.setBold(True)
            painter.setFont(label_font)
            body_title = painter.fontMetrics().elidedText(
                f"{self._model_short_name} (top edge)",
                Qt.TextElideMode.ElideMiddle,
                int(body_w - 20.0),
            )
            painter.drawText(
                QRectF(body_x + 10.0, body_y + 24.0, body_w - 20.0, 24.0),
                Qt.AlignmentFlag.AlignCenter,
                body_title,
            )

            # Two SMA ports: RF (left) and CAL (right)
            rf_x = body_x + body_w * 0.28
            cal_x = body_x + body_w * 0.72
            port_top_y = body_y - 16.0
            port_w = 24.0
            port_h = 16.0

            for px, lbl in ((rf_x, "RF"), (cal_x, "CAL")):
                painter.setBrush(QColor(t.warning))
                painter.setPen(QPen(QColor(t.divider), 1.0))
                painter.drawRoundedRect(QRectF(px - port_w * 0.5, port_top_y, port_w, port_h), 2.0, 2.0)
                # Knurled collar line
                painter.drawLine(
                    QPointF(px - port_w * 0.5, port_top_y + 6.0),
                    QPointF(px + port_w * 0.5, port_top_y + 6.0),
                )
                painter.setPen(QColor(t.text_primary))
                port_font = QFont(_mono_font_family(), 10)
                port_font.setBold(True)
                painter.setFont(port_font)
                painter.drawText(
                    QRectF(px - 26.0, body_y + 4.0, 52.0, 18.0),
                    Qt.AlignmentFlag.AlignCenter,
                    lbl,
                )

            # Arched coax jumper connecting CAL -> RF with headroom below pill
            cable_path = QPainterPath()
            cable_path.moveTo(rf_x, port_top_y)
            cable_path.cubicTo(
                rf_x,
                port_top_y - 54.0,
                cal_x,
                port_top_y - 54.0,
                cal_x,
                port_top_y,
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(t.accent), 5.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPath(cable_path)

            # Subtle inner highlight on cable
            painter.setPen(QPen(QColor(t.accent_text), 1.25, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPath(cable_path)

            # Jumper label pill sized dynamically to fit its text
            cap_font = QFont(_ui_font_family(), 10)
            cap_font.setBold(True)
            painter.setFont(cap_font)
            pill_text = "Short SMA coax jumper"
            pill_w = float(painter.fontMetrics().horizontalAdvance(pill_text) + 28)
            pill_h = 24.0
            pill_x = (w - pill_w) * 0.5
            pill_y = 10.0
            painter.setBrush(QColor(t.bg_panel))
            painter.setPen(QPen(QColor(t.divider), 1.0))
            painter.drawRoundedRect(QRectF(pill_x, pill_y, pill_w, pill_h), 12.0, 12.0)
            painter.setPen(QColor(t.accent_text))
            painter.drawText(
                QRectF(pill_x, pill_y, pill_w, pill_h),
                Qt.AlignmentFlag.AlignCenter,
                pill_text,
            )

            # Small "No antenna" side cue pointing to RF
            side_font = QFont(_ui_font_family(), 9)
            painter.setFont(side_font)
            painter.setPen(QColor(t.text_secondary))
            painter.drawText(
                QRectF(12.0, body_y - 10.0, max(40.0, body_x - 20.0), 34.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                "Remove antenna\nand feed cable",
            )
            painter.drawText(
                QRectF(body_x + body_w + 8.0, body_y - 10.0, max(40.0, w - (body_x + body_w) - 20.0), 34.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                "CAL output\n(turned off after)",
            )
        finally:
            painter.end()


def _format_mmss(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    m, s = divmod(secs, 60)
    return f"{m}:{s:02d}"


def build_troubleshooting_hints(
    result: UnitVerificationResult | None,
    error_message: str | None = None,
) -> list[str]:
    """Generate targeted troubleshooting hints from a CAL check failure or error."""
    if error_message:
        low = error_message.lower()
        hints = [f"Error detail: {error_message}"]
        if "keypad" in low:
            hints.append("Close the numeric keypad on the tinySA touchscreen, then retry.")
        elif "usb disk" in low:
            hints.append("Exit USB Disk (SD card) mode on the tinySA touchscreen, then retry.")
        elif "disconnect" in low or "serial" in low:
            hints.append("Reconnect the USB cable directly to your computer and click Retry Check.")
        else:
            hints.append("Check that the tinySA is powered on and not busy on its touchscreen, then retry.")
        return hints

    if result is None:
        return ["Check the CAL-to-RF jumper cable and run the check again."]

    hints: list[str] = []
    expected_level = result.expected_level_dbm
    tol_db = result.level_tolerance_db
    measured = result.measured_level_dbm
    freq_ok = result.freq_error_khz <= (result.step_khz + 1e-6)
    level_ok = abs(result.level_error_db) <= (tol_db + 1e-6)

    if not np.isfinite(measured):
        hints.append("The sweep did not return valid numeric data. Retry the check or save a diagnostic.")
    elif measured < -75.0:
        hints.append(
            "Signal is near the noise floor (below -75 dBm). Make sure a working short SMA jumper "
            "connects the CAL port tightly to the RF input."
        )
    elif measured < (expected_level - tol_db):
        hints.append(
            f"Signal is {abs(result.level_error_db):.1f} dB lower than expected "
            f"({expected_level:+.1f} dBm). Remove any inline attenuator, try a different short SMA jumper, "
            "or run the tinySA on-device Level Calibration."
        )
    elif not level_ok and measured > (expected_level + tol_db):
        hints.append(
            f"Signal is {result.level_error_db:+.1f} dB higher than expected "
            f"({expected_level:+.1f} dBm). Run the tinySA built-in Self Test and Level Calibration, "
            "and confirm the selected model profile matches your unit."
        )

    if not freq_ok and np.isfinite(measured):
        hints.append(
            f"Peak frequency is off by {result.freq_error_khz:.1f} kHz (limit {result.step_khz:.1f} kHz). "
            "Run the tinySA on-device Self Test and Frequency Calibration, or verify the model profile."
        )

    if not hints:
        hints.append("Re-seat the SMA jumper finger-tight and click Retry Check.")
    return hints


class VerifyUnitDialog(QDialog):
    """Guided 5-step dialog to connect, verify via CAL output, and optionally map internal spurs."""

    verification_completed = Signal(object)  # UnitVerificationResult
    spur_map_completed = Signal(object)      # SpurMapResult
    save_diagnostic_requested = Signal()

    STEP_CONNECT = 0
    STEP_CABLE = 1
    STEP_RUNNING = 2
    STEP_RESULTS = 3
    STEP_SPURS = 4

    _RUN_STAGE_ORDER = (
        ("pause_stream", "Pause live stream (if running)"),
        ("enable_cal", "Enable CAL output"),
        ("sweep", "Sweep 1 MHz span around CAL frequency"),
        ("disable_cal", "Turn CAL output off and restore settings"),
        ("evaluate", "Measure peak frequency and level"),
    )

    def __init__(
        self,
        *,
        driver: SpectrumAnalyzerDriver | None,
        profile: TinySAProfile,
        device_info: DeviceInfo | None,
        spur_settings: SweepSettings,
        last_verification: UnitVerificationResult | None = None,
        last_spur_map: SpurMapResult | None = None,
        stream_was_active: bool = False,
        connect_callback: Callable[[], tuple[SpectrumAnalyzerDriver | None, DeviceInfo | None, TinySAProfile | None]] | None = None,
        spur_map_duration_s: float = DEFAULT_SPUR_MAP_DURATION_S,
        spur_threshold_db: float = DEFAULT_SPUR_THRESHOLD_DB,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("verifyUnitDialog")
        self.setWindowTitle("Verify tinySA Unit")
        self.setMinimumSize(640, 560)
        self.resize(680, 610)
        self.setModal(True)

        self._driver = driver
        self._profile = profile
        self._device_info = device_info
        self._spur_settings = spur_settings
        self._last_verification = last_verification
        self._last_spur_map = last_spur_map
        self._stream_was_active = bool(stream_was_active)
        self._connect_callback = connect_callback
        self._spur_map_duration_s = float(spur_map_duration_s)
        self._spur_threshold_db = float(spur_threshold_db)

        self._verify_worker: UnitVerifyWorker | None = None
        self._spur_worker: SpurMapWorker | None = None
        self._current_result: UnitVerificationResult | None = None
        self._current_error: str | None = None
        self._current_spur_result: SpurMapResult | None = None
        self._ran_check: bool = False
        self._cleaned_up: bool = False

        self.setStyleSheet(_build_dialog_stylesheet())
        self._build_ui()

        # Start on Step 2 if already connected, otherwise guide connection in Step 1.
        if self._driver is not None and self._driver.is_connected and self._device_info is not None:
            self._go_to_step(self.STEP_CABLE)
        else:
            self._go_to_step(self.STEP_CONNECT)

    @property
    def ran_check(self) -> bool:
        """True if CAL verification or spur mapping ran during this dialog session."""
        return self._ran_check

    @property
    def current_step(self) -> int:
        return self._stack.currentIndex()

    @property
    def current_result(self) -> UnitVerificationResult | None:
        return self._current_result

    @property
    def current_spur_result(self) -> SpurMapResult | None:
        return self._current_spur_result

    # ------------------------------------------------------------------ UI construction

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(12)

        # Top step indicator bar
        step_row = QHBoxLayout()
        step_row.setSpacing(6)
        self._step_pills: list[QLabel] = []
        pill_titles = ("1. Connect", "2. Cable Setup", "3. Run Check", "4. Results", "5. Map Spurs")
        for text in pill_titles:
            pill = QLabel(text)
            pill.setObjectName("stepPillIdle")
            pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._step_pills.append(pill)
            step_row.addWidget(pill, 1)
        root.addLayout(step_row)

        divider = QFrame()
        divider.setObjectName("hairline")
        root.addWidget(divider)

        self._stack = QStackedWidget()
        root.addWidget(self._stack, 1)

        self._stack.addWidget(self._build_step1_connect())
        self._stack.addWidget(self._build_step2_cable())
        self._stack.addWidget(self._build_step3_running())
        self._stack.addWidget(self._build_step4_results())
        self._stack.addWidget(self._build_step5_spurs())

        self._refresh_device_summary_labels()

    def _build_step1_connect(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 4, 2, 0)
        layout.setSpacing(12)

        title = QLabel("Connect your tinySA over USB")
        title.setObjectName("stepTitle")
        layout.addWidget(title)

        sub = QLabel(
            "Clean Sweep will identify the model and firmware automatically before running the CAL check."
        )
        sub.setObjectName("stepSubtitle")
        sub.setWordWrap(True)
        layout.addWidget(sub)

        card = QFrame()
        card.setObjectName("surfaceCard")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(16, 14, 16, 14)
        c_lay.setSpacing(8)
        for line in (
            "1. Power on your tinySA unit.",
            "2. Connect the tinySA USB-C port directly to your computer (avoid unpowered hubs).",
            "3. Make sure the touchscreen is not on a numeric keypad or in USB Disk mode.",
        ):
            lbl = QLabel(line)
            lbl.setWordWrap(True)
            c_lay.addWidget(lbl)
        layout.addWidget(card)

        self._connect_status_label = QLabel("No tinySA unit connected yet.")
        self._connect_status_label.setObjectName("stepSubtitle")
        self._connect_status_label.setWordWrap(True)
        layout.addWidget(self._connect_status_label)

        layout.addStretch(1)

        btn_row = QHBoxLayout()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        self._connect_btn = QPushButton("Connect tinySA")
        self._connect_btn.setObjectName("primaryBtn")
        self._connect_btn.clicked.connect(self._on_connect_clicked)
        btn_row.addStretch(1)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self._connect_btn)
        layout.addLayout(btn_row)
        return page

    def _build_step2_cable(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 4, 2, 0)
        layout.setSpacing(10)

        title = QLabel("Connect CAL output to RF input")
        title.setObjectName("stepTitle")
        layout.addWidget(title)

        self._cable_device_summary = QLabel()
        self._cable_device_summary.setObjectName("stepSubtitle")
        self._cable_device_summary.setWordWrap(True)
        layout.addWidget(self._cable_device_summary)

        self._cable_diagram = CalConnectionDiagramWidget(self._profile.display_name)
        layout.addWidget(self._cable_diagram)

        checklist_card = QFrame()
        checklist_card.setObjectName("surfaceCard")
        ch_lay = QVBoxLayout(checklist_card)
        ch_lay.setContentsMargins(14, 11, 14, 11)
        ch_lay.setSpacing(6)
        for line in (
            "1. Disconnect any antenna, distribution feed, or external amplifier from RF.",
            "2. Connect a short SMA coax jumper from the CAL port to the RF input, finger-tight.",
            "3. Confirm the tinySA screen is not locked on a keypad or in USB Disk mode.",
        ):
            lbl = QLabel(line)
            lbl.setWordWrap(True)
            ch_lay.addWidget(lbl)
        layout.addWidget(checklist_card)

        self._what_happens_card = QFrame()
        self._what_happens_card.setObjectName("infoCallout")
        w_lay = QVBoxLayout(self._what_happens_card)
        w_lay.setContentsMargins(14, 10, 14, 10)
        self._what_happens_label = QLabel()
        self._what_happens_label.setWordWrap(True)
        self._what_happens_label.setStyleSheet(f"color: {DARK.text_secondary}; font-size: 12px;")
        w_lay.addWidget(self._what_happens_label)
        layout.addWidget(self._what_happens_card)

        layout.addStretch(1)

        btn_row = QHBoxLayout()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        self._run_check_btn = QPushButton("Run Verification Check")
        self._run_check_btn.setObjectName("primaryBtn")
        self._run_check_btn.clicked.connect(self._start_verification)
        btn_row.addStretch(1)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self._run_check_btn)
        layout.addLayout(btn_row)
        return page

    def _build_step3_running(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 4, 2, 0)
        layout.setSpacing(12)

        title = QLabel("Running CAL verification check")
        title.setObjectName("stepTitle")
        layout.addWidget(title)

        sub = QLabel("Keep the SMA jumper connected while Clean Sweep measures the reference tone.")
        sub.setObjectName("stepSubtitle")
        sub.setWordWrap(True)
        layout.addWidget(sub)

        self._verify_progress = QProgressBar()
        self._verify_progress.setRange(0, 0)
        layout.addWidget(self._verify_progress)

        card = QFrame()
        card.setObjectName("surfaceCard")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(16, 14, 16, 14)
        c_lay.setSpacing(9)
        self._run_stage_labels: dict[str, QLabel] = {}
        for key, text in self._RUN_STAGE_ORDER:
            lbl = QLabel(f"o  {text}")
            lbl.setStyleSheet(f"color: {DARK.text_secondary}; font-size: 13px;")
            self._run_stage_labels[key] = lbl
            c_lay.addWidget(lbl)
        layout.addWidget(card)

        self._run_status_note = QLabel("Starting verification sweep...")
        self._run_status_note.setObjectName("stepSubtitle")
        layout.addWidget(self._run_status_note)

        layout.addStretch(1)

        btn_row = QHBoxLayout()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addStretch(1)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)
        return page

    def _build_step4_results(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 0)
        layout.setSpacing(9)

        self._result_banner = QFrame()
        self._result_banner.setObjectName("bannerPass")
        b_lay = QVBoxLayout(self._result_banner)
        b_lay.setContentsMargins(14, 10, 14, 10)
        b_lay.setSpacing(2)
        self._result_headline = QLabel("Verification Passed")
        self._result_headline.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {DARK.success};")
        self._result_meta = QLabel("")
        self._result_meta.setStyleSheet(f"font-size: 12px; color: {DARK.text_secondary};")
        b_lay.addWidget(self._result_headline)
        b_lay.addWidget(self._result_meta)
        layout.addWidget(self._result_banner)

        # Compact mini CAL sweep preview
        self._cal_plot = pg.PlotWidget()
        self._cal_plot.setMinimumHeight(155)
        self._cal_plot.setMaximumHeight(180)
        self._cal_plot.setBackground(DARK.bg_plot)
        self._cal_plot.showGrid(x=True, y=True, alpha=0.22)
        self._cal_plot.setMouseEnabled(x=False, y=False)
        self._cal_plot.setMenuEnabled(False)
        self._cal_plot.hideButtons()
        self._cal_plot.setLabel("left", "Level", units="dBm", color=DARK.text_secondary)
        self._cal_plot.setLabel("bottom", "Frequency", units="MHz", color=DARK.text_secondary)
        self._cal_plot.getAxis("left").setTextPen(pg.mkPen(DARK.text_secondary))
        self._cal_plot.getAxis("bottom").setTextPen(pg.mkPen(DARK.text_secondary))
        self._cal_plot.getAxis("left").setPen(pg.mkPen(DARK.divider))
        self._cal_plot.getAxis("bottom").setPen(pg.mkPen(DARK.divider))

        self._cal_target_band = pg.LinearRegionItem(
            orientation="horizontal",
            brush=pg.mkBrush(QColor(DARK.success).red(), QColor(DARK.success).green(), QColor(DARK.success).blue(), 32),
            pen=pg.mkPen(DARK.success, width=0.8, style=Qt.PenStyle.DotLine),
            movable=False,
        )
        self._cal_plot.addItem(self._cal_target_band)
        self._cal_expected_line = pg.InfiniteLine(
            angle=90,
            pen=pg.mkPen(DARK.accent_text, width=1.2, style=Qt.PenStyle.DashLine),
        )
        self._cal_plot.addItem(self._cal_expected_line)
        self._cal_curve = self._cal_plot.plot(pen=pg.mkPen(DARK.trace_max, width=2.0))
        self._cal_peak_marker = pg.ScatterPlotItem(
            size=9,
            brush=pg.mkBrush(DARK.trace_max),
            pen=pg.mkPen(DARK.on_accent, width=1.2),
        )
        self._cal_plot.addItem(self._cal_peak_marker)
        layout.addWidget(self._cal_plot)

        # Structured comparison table
        self._result_table = QTableWidget(2, 6)
        self._result_table.setHorizontalHeaderLabels(
            ["Metric", "Measured", "Expected (Profile)", "Difference", "Limit", "Status"]
        )
        self._result_table.verticalHeader().setVisible(False)
        self._result_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._result_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self._result_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._result_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._result_table.setAlternatingRowColors(True)
        self._result_table.setFixedHeight(96)
        self._result_table.verticalHeader().setDefaultSectionSize(32)
        hdr = self._result_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self._result_table)

        # Troubleshooting card (visible on fail or error)
        self._troubleshoot_card = QFrame()
        self._troubleshoot_card.setObjectName("surfaceCard")
        tr_lay = QVBoxLayout(self._troubleshoot_card)
        tr_lay.setContentsMargins(12, 9, 12, 9)
        tr_lay.setSpacing(4)
        tr_title = QLabel("What to check next")
        tr_title.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {DARK.danger};")
        self._troubleshoot_body = QLabel("")
        self._troubleshoot_body.setWordWrap(True)
        self._troubleshoot_body.setStyleSheet(f"font-size: 12px; color: {DARK.text_primary};")
        tr_lay.addWidget(tr_title)
        tr_lay.addWidget(self._troubleshoot_body)
        self._troubleshoot_card.setVisible(False)
        layout.addWidget(self._troubleshoot_card)

        # Post-check hardware reminder callout (no blocking checkbox)
        reminder = QFrame()
        reminder.setObjectName("reminderCallout")
        r_lay = QVBoxLayout(reminder)
        r_lay.setContentsMargins(12, 8, 12, 8)
        self._result_reminder_label = QLabel(
            "Remove the CAL-to-RF jumper cable and reconnect your antenna before resuming scans. "
            "CAL output has been turned off."
        )
        self._result_reminder_label.setWordWrap(True)
        self._result_reminder_label.setStyleSheet(f"color: {DARK.warning}; font-size: 12px; font-weight: 500;")
        r_lay.addWidget(self._result_reminder_label)
        layout.addWidget(reminder)

        layout.addStretch(1)

        btn_row = QHBoxLayout()
        self._diag_btn = QPushButton("Save Device Diagnostic...")
        self._diag_btn.clicked.connect(self._on_save_diag_clicked)
        self._rerun_btn = QPushButton("Re-run Check")
        self._rerun_btn.clicked.connect(self._on_retry_clicked)
        self._map_spurs_btn = QPushButton("Map Internal Spurs (about 2 min)")
        self._map_spurs_btn.clicked.connect(self._open_spur_mapping_step)
        self._close_btn = QPushButton("Close")
        self._close_btn.clicked.connect(self.reject)
        self._done_btn = QPushButton("Done")
        self._done_btn.setObjectName("primaryBtn")
        self._done_btn.clicked.connect(self.accept)

        btn_row.addWidget(self._diag_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self._rerun_btn)
        btn_row.addWidget(self._map_spurs_btn)
        btn_row.addWidget(self._close_btn)
        btn_row.addWidget(self._done_btn)
        layout.addLayout(btn_row)
        return page

    def _build_step5_spurs(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 0)
        layout.setSpacing(10)

        self._spur_stack = QStackedWidget()
        layout.addWidget(self._spur_stack, 1)

        # Sub-state A: Setup
        setup_page = QWidget()
        s_lay = QVBoxLayout(setup_page)
        s_lay.setContentsMargins(0, 0, 0, 0)
        s_lay.setSpacing(10)

        s_title = QLabel("Map internal spurs (optional)")
        s_title.setObjectName("stepTitle")
        s_lay.addWidget(s_title)

        prompt_card = QFrame()
        prompt_card.setObjectName("infoCallout")
        p_lay = QVBoxLayout(prompt_card)
        p_lay.setContentsMargins(14, 11, 14, 11)
        prompt_lbl = QLabel(
            "For best results, replace the jumper with a 50 ohm terminator on RF. "
            "Otherwise leave the jumper connected; CAL output is off."
        )
        prompt_lbl.setWordWrap(True)
        p_lay.addWidget(prompt_lbl)
        s_lay.addWidget(prompt_card)

        term_card = QFrame()
        term_card.setObjectName("surfaceCard")
        t_lay = QVBoxLayout(term_card)
        t_lay.setContentsMargins(14, 12, 14, 12)
        t_lay.setSpacing(8)
        t_hdr = QLabel("What is connected to the RF input?")
        t_hdr.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {DARK.text_secondary};")
        t_lay.addWidget(t_hdr)

        self._term_group = QButtonGroup(self)
        self._radio_terminator = QRadioButton("50 ohm terminator on RF (recommended)")
        self._radio_terminator.setChecked(True)
        self._radio_jumper = QRadioButton("Jumper left connected (CAL output off)")
        self._term_group.addButton(self._radio_terminator)
        self._term_group.addButton(self._radio_jumper)
        t_lay.addWidget(self._radio_terminator)
        t_lay.addWidget(self._radio_jumper)

        self._spur_range_label = QLabel("")
        self._spur_range_label.setObjectName("stepSubtitle")
        self._spur_range_label.setWordWrap(True)
        t_lay.addWidget(self._spur_range_label)
        s_lay.addWidget(term_card)

        s_lay.addStretch(1)
        s_btns = QHBoxLayout()
        back_btn = QPushButton("Back")
        back_btn.clicked.connect(lambda: self._go_to_step(self.STEP_RESULTS))
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        start_label = (
            "Start Spur Mapping (2 min)"
            if self._spur_map_duration_s >= 60.0
            else f"Start Spur Mapping ({self._spur_map_duration_s:g} s)"
        )
        self._start_spur_btn = QPushButton(start_label)
        self._start_spur_btn.setObjectName("primaryBtn")
        self._start_spur_btn.clicked.connect(self._start_spur_mapping)
        s_btns.addWidget(back_btn)
        s_btns.addStretch(1)
        s_btns.addWidget(cancel_btn)
        s_btns.addWidget(self._start_spur_btn)
        s_lay.addLayout(s_btns)
        self._spur_stack.addWidget(setup_page)

        # Sub-state B: Running
        run_page = QWidget()
        r_lay = QVBoxLayout(run_page)
        r_lay.setContentsMargins(0, 0, 0, 0)
        r_lay.setSpacing(12)

        r_title = QLabel("Mapping internal spurs (CAL output off)")
        r_title.setObjectName("stepTitle")
        r_lay.addWidget(r_title)

        r_sub = QLabel(
            "Collecting Max Hold sweeps with no antenna attached. Bins more than 6 dB above the "
            "local noise floor will be recorded as internal spurs."
        )
        r_sub.setObjectName("stepSubtitle")
        r_sub.setWordWrap(True)
        r_lay.addWidget(r_sub)

        self._spur_progress = QProgressBar()
        self._spur_progress.setRange(0, 100)
        self._spur_progress.setValue(0)
        r_lay.addWidget(self._spur_progress)

        self._spur_run_stats = QLabel(f"Elapsed: 0:00 / {_format_mmss(self._spur_map_duration_s)}   Sweeps: 0")
        self._spur_run_stats.setObjectName("monoValue")
        r_lay.addWidget(self._spur_run_stats)
        r_lay.addStretch(1)

        r_btns = QHBoxLayout()
        self._spur_stop_early_btn = QPushButton("Stop Early and Analyze")
        self._spur_stop_early_btn.clicked.connect(self._stop_spur_mapping_early)
        spur_cancel_btn = QPushButton("Cancel")
        spur_cancel_btn.clicked.connect(self.reject)
        r_btns.addStretch(1)
        r_btns.addWidget(self._spur_stop_early_btn)
        r_btns.addWidget(spur_cancel_btn)
        r_lay.addLayout(r_btns)
        self._spur_stack.addWidget(run_page)

        # Sub-state C: Results
        res_page = QWidget()
        o_lay = QVBoxLayout(res_page)
        o_lay.setContentsMargins(0, 0, 0, 0)
        o_lay.setSpacing(9)

        self._spur_summary_banner = QFrame()
        self._spur_summary_banner.setObjectName("bannerInfo")
        sb_lay = QVBoxLayout(self._spur_summary_banner)
        sb_lay.setContentsMargins(14, 10, 14, 10)
        self._spur_summary_title = QLabel("Spur mapping complete")
        self._spur_summary_title.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {DARK.text_primary};")
        self._spur_summary_meta = QLabel("")
        self._spur_summary_meta.setStyleSheet(f"font-size: 12px; color: {DARK.text_secondary};")
        self._spur_summary_meta.setWordWrap(True)
        sb_lay.addWidget(self._spur_summary_title)
        sb_lay.addWidget(self._spur_summary_meta)
        o_lay.addWidget(self._spur_summary_banner)

        self._spur_table = QTableWidget(0, 4)
        self._spur_table.setHorizontalHeaderLabels(
            ["Frequency (MHz)", "Level (dBm)", "Above Floor (dB)", "Notes"]
        )
        self._spur_table.verticalHeader().setVisible(False)
        self._spur_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._spur_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self._spur_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._spur_table.setAlternatingRowColors(True)
        self._spur_table.verticalHeader().setDefaultSectionSize(28)
        s_hdr = self._spur_table.horizontalHeader()
        s_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        s_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        s_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        s_hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        o_lay.addWidget(self._spur_table, 1)

        spur_reminder = QFrame()
        spur_reminder.setObjectName("reminderCallout")
        sr_lay = QVBoxLayout(spur_reminder)
        sr_lay.setContentsMargins(12, 8, 12, 8)
        sr_lbl = QLabel(
            "Remove the terminator or jumper and reconnect your antenna before resuming scans. "
            "CAL output is off."
        )
        sr_lbl.setWordWrap(True)
        sr_lbl.setStyleSheet(f"color: {DARK.warning}; font-size: 12px; font-weight: 500;")
        sr_lay.addWidget(sr_lbl)
        o_lay.addWidget(spur_reminder)

        o_btns = QHBoxLayout()
        remap_btn = QPushButton("Re-map Spurs")
        remap_btn.clicked.connect(lambda: self._spur_stack.setCurrentIndex(0))
        done_btn = QPushButton("Done")
        done_btn.setObjectName("primaryBtn")
        done_btn.clicked.connect(self.accept)
        o_btns.addStretch(1)
        o_btns.addWidget(remap_btn)
        o_btns.addWidget(done_btn)
        o_lay.addLayout(o_btns)
        self._spur_stack.addWidget(res_page)

        return page

    # ------------------------------------------------------------------ Helpers

    def _go_to_step(self, step_idx: int) -> None:
        self._stack.setCurrentIndex(step_idx)
        for i, pill in enumerate(self._step_pills):
            if i == step_idx:
                pill.setObjectName("stepPillActive")
            elif i < step_idx:
                pill.setObjectName("stepPillDone")
            else:
                pill.setObjectName("stepPillIdle")
            pill.style().unpolish(pill)
            pill.style().polish(pill)
        if step_idx == self.STEP_CABLE:
            self._refresh_device_summary_labels()

    def _refresh_device_summary_labels(self) -> None:
        expected_mhz = float(self._profile.cal_freq_hz) / 1e6
        expected_dbm = float(self._profile.cal_expected_dbm)
        tol_db = float(self._profile.cal_level_tolerance_db)
        span_lo = max(self._profile.min_freq_hz / 1e6, expected_mhz - 0.5)
        span_hi = expected_mhz + 0.5

        if self._device_info is not None:
            tested_tag = "tested profile" if self._device_info.tested else "untested profile"
            last_txt = "No previous verification recorded."
            if self._last_verification is not None:
                status = "PASS" if self._last_verification.passed else "FAIL"
                ts = self._last_verification.verified_at_utc[:10]
                last_txt = f"Last check: {status} ({ts}, {self._last_verification.measured_level_dbm:+.1f} dBm)."
            self._cable_device_summary.setText(
                f"{self._device_info.model}  |  FW {self._device_info.firmware_version} ({tested_tag})  |  {last_txt}"
            )
            self._cable_diagram.set_model_name(self._device_info.model)
        else:
            self._cable_device_summary.setText(f"{self._profile.display_name}")
            self._cable_diagram.set_model_name(self._profile.display_name)

        pause_note = "The active live stream will be paused first. " if self._stream_was_active else ""
        self._what_happens_label.setText(
            f"{pause_note}Clean Sweep will enable the {expected_mhz:.3f} MHz CAL output "
            f"(profile target {expected_dbm:+.1f} dBm, +/-{tol_db:.1f} dB), sweep {span_lo:.1f} to "
            f"{span_hi:.1f} MHz at 10 kHz RBW with LNA off and 0 dB attenuation, turn CAL output back off, "
            "and restore your previous scan settings."
        )

        rbw_str = "Auto" if self._spur_settings.rbw_khz is None else f"{self._spur_settings.rbw_khz:g} kHz"
        self._spur_range_label.setText(
            f"Scan range: {self._spur_settings.start_hz / 1e6:.3f} to "
            f"{self._spur_settings.stop_hz / 1e6:.3f} MHz, step {self._spur_settings.step_khz:.1f} kHz, "
            f"RBW {rbw_str}, LNA off, CAL off. Results are saved for this unit and firmware."
        )

    def _set_run_stage(self, active_key: str) -> None:
        order = [k for k, _ in self._RUN_STAGE_ORDER]
        active_idx = order.index(active_key) if active_key in order else 0
        for idx, (key, text) in enumerate(self._RUN_STAGE_ORDER):
            lbl = self._run_stage_labels[key]
            if idx < active_idx:
                lbl.setText(f"[done]  {text}")
                lbl.setStyleSheet(f"color: {DARK.success}; font-size: 13px; font-weight: 500;")
            elif idx == active_idx:
                lbl.setText(f"[...]  {text}")
                lbl.setStyleSheet(f"color: {DARK.accent_text}; font-size: 13px; font-weight: 600;")
                self._run_status_note.setText(f"{text}...")
            else:
                lbl.setText(f"[ ]  {text}")
                lbl.setStyleSheet(f"color: {DARK.text_secondary}; font-size: 13px;")

    # ------------------------------------------------------------------ Actions

    def _on_connect_clicked(self) -> None:
        if self._connect_callback is None:
            self._connect_status_label.setText("No connection handler is available. Connect from the main window.")
            return
        self._connect_btn.setEnabled(False)
        try:
            driver, info, profile = self._connect_callback()
            if driver is not None and driver.is_connected and info is not None:
                self._driver = driver
                self._device_info = info
                if profile is not None:
                    self._profile = profile
                self._safe_cal_off()
                self._go_to_step(self.STEP_CABLE)
            else:
                self._connect_status_label.setText("Could not connect to a tinySA unit. Check USB cable and retry.")
        except Exception as exc:
            self._connect_status_label.setText(f"Connection failed: {exc}")
        finally:
            self._connect_btn.setEnabled(True)

    def _start_verification(self) -> None:
        if self._driver is None or not self._driver.is_connected:
            self._go_to_step(self.STEP_CONNECT)
            return
        self._current_result = None
        self._current_error = None
        self._ran_check = True
        self._go_to_step(self.STEP_RUNNING)
        self._set_run_stage("pause_stream")
        try:
            self._driver.stop_stream()
        except Exception:
            pass
        self._set_run_stage("enable_cal")

        worker = UnitVerifyWorker(self._driver, parent=self)
        worker.stage_changed.connect(self._set_run_stage)
        worker.verification_finished.connect(self._on_verify_finished)
        worker.verification_failed.connect(self._on_verify_failed)
        self._verify_worker = worker
        worker.start()

    def _on_verify_finished(self, result: UnitVerificationResult) -> None:
        self._verify_worker = None
        self._current_result = result
        self._current_error = None
        self._last_verification = result
        self._safe_cal_off()
        self.verification_completed.emit(result)
        self._populate_results_view(result, None)
        self._go_to_step(self.STEP_RESULTS)

    def _on_verify_failed(self, message: str) -> None:
        self._verify_worker = None
        self._current_result = None
        self._current_error = str(message)
        self._safe_cal_off()
        if self._cleaned_up:
            return
        self._populate_results_view(None, self._current_error)
        self._go_to_step(self.STEP_RESULTS)

    def _populate_results_view(
        self,
        result: UnitVerificationResult | None,
        error_message: str | None,
    ) -> None:
        profile_freq_mhz = float(self._profile.cal_freq_hz) / 1e6
        profile_level_dbm = float(self._profile.cal_expected_dbm)
        profile_tol_db = float(self._profile.cal_level_tolerance_db)

        if result is not None and result.passed:
            self._result_banner.setObjectName("bannerPass")
            self._result_headline.setText("Verification Passed")
            self._result_headline.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {DARK.success};")
            self._result_meta.setText(
                f"{result.model_name}  |  FW {result.firmware_version}  |  "
                f"{result.verified_at_utc[:19].replace('T', ' ')} UTC"
            )
            self._troubleshoot_card.setVisible(False)
            self._diag_btn.setVisible(False)
            self._rerun_btn.setText("Re-run Check")
            self._rerun_btn.setObjectName("")
            self._map_spurs_btn.setVisible(True)
            self._close_btn.setVisible(False)
            self._done_btn.setVisible(True)
            self._done_btn.setObjectName("primaryBtn")
        else:
            self._result_banner.setObjectName("bannerFail")
            self._result_headline.setText("Verification Error" if error_message else "Verification Failed")
            self._result_headline.setStyleSheet(f"font-size: 16px; font-weight: 700; color: {DARK.danger};")
            if result is not None:
                self._result_meta.setText(
                    f"{result.model_name}  |  FW {result.firmware_version}  |  "
                    f"{result.verified_at_utc[:19].replace('T', ' ')} UTC"
                )
            else:
                self._result_meta.setText(
                    f"{self._profile.display_name}  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                )
            hints = build_troubleshooting_hints(result, error_message)
            self._troubleshoot_body.setText("\n".join(f"- {h}" for h in hints))
            self._troubleshoot_card.setVisible(True)
            self._diag_btn.setVisible(True)
            self._rerun_btn.setText("Retry Check")
            self._rerun_btn.setObjectName("primaryBtn")
            self._map_spurs_btn.setVisible(False)
            self._close_btn.setVisible(True)
            self._done_btn.setVisible(False)

        for widget in (self._result_banner, self._rerun_btn, self._done_btn):
            widget.style().unpolish(widget)
            widget.style().polish(widget)

        # Populate comparison table strictly from result / profile values (no hardcoded defaults)
        if result is not None:
            exp_freq = result.expected_freq_mhz
            exp_lvl = result.expected_level_dbm
            tol_db = result.level_tolerance_db
            freq_ok = result.freq_error_khz <= (result.step_khz + 1e-6)
            lvl_ok = abs(result.level_error_db) <= (tol_db + 1e-6)
            meas_freq_txt = f"{result.measured_freq_mhz:.3f} MHz" if np.isfinite(result.measured_freq_mhz) and result.measured_freq_mhz > 0 else "N/A"
            freq_diff_txt = f"{result.freq_error_khz:.1f} kHz" if np.isfinite(result.freq_error_khz) else "N/A"
            freq_limit_txt = f"<= {result.step_khz:.1f} kHz" if result.step_khz > 0 else "<= 1 step"
            meas_lvl_txt = f"{result.measured_level_dbm:+.1f} dBm" if np.isfinite(result.measured_level_dbm) else "N/A"
            lvl_diff_txt = f"{result.level_error_db:+.1f} dB" if np.isfinite(result.level_error_db) else "N/A"
            rows = [
                ("Frequency", meas_freq_txt, f"{exp_freq:.3f} MHz", freq_diff_txt, freq_limit_txt, "PASS" if freq_ok else "FAIL", freq_ok),
                ("Level", meas_lvl_txt, f"{exp_lvl:+.1f} dBm", lvl_diff_txt, f"+/- {tol_db:.1f} dB", "PASS" if lvl_ok else "FAIL", lvl_ok),
            ]
        else:
            exp_freq = profile_freq_mhz
            exp_lvl = profile_level_dbm
            tol_db = profile_tol_db
            rows = [
                ("Frequency", "Error", f"{exp_freq:.3f} MHz", "N/A", "<= 1 step", "ERROR", False),
                ("Level", "Error", f"{exp_lvl:+.1f} dBm", "N/A", f"+/- {tol_db:.1f} dB", "ERROR", False),
            ]

        for r_idx, (metric, meas, exp, diff, limit, status, ok) in enumerate(rows):
            vals = (metric, meas, exp, diff, limit, status)
            for c_idx, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter if c_idx >= 1 else Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                if c_idx == 5:
                    item.setForeground(QBrush(QColor(DARK.success if ok else DARK.danger)))
                self._result_table.setItem(r_idx, c_idx, item)

        # Populate mini CAL spectrum plot
        self._cal_expected_line.setPos(exp_freq)
        self._cal_target_band.setRegion([exp_lvl - tol_db, exp_lvl + tol_db])
        if (
            result is not None
            and result.sweep_frequencies_hz is not None
            and result.sweep_amplitudes_dbm is not None
            and len(result.sweep_frequencies_hz) >= 2
        ):
            freqs_mhz = np.asarray(result.sweep_frequencies_hz, dtype=np.float64) / 1e6
            amps_dbm = np.asarray(result.sweep_amplitudes_dbm, dtype=np.float64)
            self._cal_curve.setData(freqs_mhz, amps_dbm)
            if np.isfinite(result.measured_level_dbm):
                self._cal_peak_marker.setData([result.measured_freq_mhz], [result.measured_level_dbm])
            else:
                self._cal_peak_marker.clear()
            y_lo = min(-105.0, float(np.nanmin(amps_dbm)) - 5.0)
            y_hi = max(exp_lvl + 12.0, float(np.nanmax(amps_dbm)) + 8.0)
            self._cal_plot.setXRange(float(np.min(freqs_mhz)), float(np.max(freqs_mhz)), padding=0.02)
            self._cal_plot.setYRange(y_lo, y_hi, padding=0.0)
        else:
            self._cal_curve.clear()
            self._cal_peak_marker.clear()
            self._cal_plot.setXRange(exp_freq - 0.5, exp_freq + 0.5, padding=0.02)
            self._cal_plot.setYRange(-105.0, exp_lvl + 12.0, padding=0.0)

    def _on_retry_clicked(self) -> None:
        self._go_to_step(self.STEP_CABLE)

    def _on_save_diag_clicked(self) -> None:
        self.save_diagnostic_requested.emit()

    # ------------------------------------------------------------------ Step 5: Internal spur mapping

    def _open_spur_mapping_step(self) -> None:
        self._safe_cal_off()
        self._refresh_device_summary_labels()
        self._spur_stack.setCurrentIndex(0)
        self._go_to_step(self.STEP_SPURS)

    def _start_spur_mapping(self) -> None:
        if self._driver is None or not self._driver.is_connected or self._device_info is None:
            self._go_to_step(self.STEP_CONNECT)
            return
        self._ran_check = True
        self._safe_cal_off()
        termination = "terminator" if self._radio_terminator.isChecked() else "jumper"
        self._spur_progress.setValue(0)
        self._spur_run_stats.setText(f"Elapsed: 0:00 / {_format_mmss(self._spur_map_duration_s)}   Sweeps: 0")
        self._spur_stop_early_btn.setEnabled(True)
        self._spur_stack.setCurrentIndex(1)

        worker = SpurMapWorker(
            self._driver,
            settings=self._spur_settings,
            device_info=self._device_info,
            termination=termination,
            duration_s=self._spur_map_duration_s,
            threshold_db=self._spur_threshold_db,
            parent=self,
        )
        worker.progress_updated.connect(self._on_spur_progress)
        worker.mapping_finished.connect(self._on_spur_mapping_finished)
        worker.mapping_failed.connect(self._on_spur_mapping_failed)
        self._spur_worker = worker
        worker.start()

    def _stop_spur_mapping_early(self) -> None:
        if self._spur_worker is not None and self._spur_worker.isRunning():
            self._spur_stop_early_btn.setEnabled(False)
            self._spur_worker.request_cancel(keep_partial=True)

    def _on_spur_progress(self, elapsed_s: float, total_s: float, sweep_count: int) -> None:
        pct = int(round(min(100.0, (100.0 * elapsed_s) / max(0.01, total_s))))
        self._spur_progress.setValue(pct)
        self._spur_run_stats.setText(
            f"Elapsed: {_format_mmss(elapsed_s)} / {_format_mmss(total_s)}   Sweeps: {sweep_count}"
        )

    def _on_spur_mapping_finished(self, result: SpurMapResult) -> None:
        self._spur_worker = None
        self._current_spur_result = result
        self._last_spur_map = result
        self._safe_cal_off()
        self.spur_map_completed.emit(result)
        self._populate_spur_results(result)
        self._spur_stack.setCurrentIndex(2)

    def _on_spur_mapping_failed(self, message: str) -> None:
        self._spur_worker = None
        self._safe_cal_off()
        if self._cleaned_up:
            return
        self._spur_summary_title.setText("Spur mapping stopped")
        self._spur_summary_meta.setText(str(message))
        self._spur_table.setRowCount(0)
        self._spur_stack.setCurrentIndex(2)

    def _populate_spur_results(self, result: SpurMapResult) -> None:
        term_label = "50 ohm terminator" if result.termination == "terminator" else "jumper (CAL off)"
        mult_count = sum(1 for s in result.spurs if s.is_30mhz_multiple)
        mult_note = f", {mult_count} multiple(s) of 30 MHz highlighted" if mult_count else ""
        self._spur_summary_title.setText(f"Found {len(result.spurs)} internal spur(s)")
        self._spur_summary_meta.setText(
            f"{result.start_mhz:.1f} to {result.stop_mhz:.1f} MHz  |  {result.sweep_count} sweep(s)  |  "
            f"RF load: {term_label}{mult_note}. Saved for {result.unit_id} ({result.firmware_version})."
        )
        self._spur_table.setRowCount(len(result.spurs))
        highlight_bg = QBrush(QColor(DARK.warning_bg))
        highlight_fg = QBrush(QColor(DARK.warning))
        for r_idx, spur in enumerate(result.spurs):
            note = ""
            if spur.is_30mhz_multiple and spur.harmonic_mhz is not None:
                mult_n = int(round(spur.harmonic_mhz / 30.0))
                note = f"Multiple of 30 MHz ({mult_n} x 30 MHz)"
            vals = (
                f"{spur.freq_mhz:.3f}",
                f"{spur.level_dbm:+.1f}",
                f"+{spur.above_floor_db:.1f}",
                note,
            )
            for c_idx, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter if c_idx < 3 else Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
                )
                if spur.is_30mhz_multiple:
                    item.setBackground(highlight_bg)
                    if c_idx == 3:
                        item.setForeground(highlight_fg)
                self._spur_table.setItem(r_idx, c_idx, item)

    # ------------------------------------------------------------------ Safety & exit cleanup

    def _safe_cal_off(self) -> None:
        if self._driver is None:
            return
        cal_off = getattr(self._driver, "ensure_cal_output_off", None)
        if callable(cal_off):
            try:
                cal_off()
            except Exception:
                pass

    def cancel_and_cleanup(self) -> None:
        """Stop any running worker thread and force `caloutput off` in a finally path."""
        self._cleaned_up = True
        try:
            if self._verify_worker is not None and self._verify_worker.isRunning():
                self._verify_worker.request_cancel()
                self._verify_worker.wait(2000)
                self._verify_worker = None
            if self._spur_worker is not None and self._spur_worker.isRunning():
                self._spur_worker.request_cancel(keep_partial=False)
                self._spur_worker.wait(2000)
                self._spur_worker = None
        finally:
            self._safe_cal_off()

    def accept(self) -> None:
        try:
            self.cancel_and_cleanup()
        finally:
            self._safe_cal_off()
        super().accept()

    def reject(self) -> None:
        try:
            self.cancel_and_cleanup()
        finally:
            self._safe_cal_off()
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        try:
            self.cancel_and_cleanup()
        finally:
            self._safe_cal_off()
        super().closeEvent(event)
