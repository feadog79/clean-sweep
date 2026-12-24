"""Export format picker, pre-export validation dialogs, snapshot renderer, and completion alerts."""

from __future__ import annotations

import html
import logging
import subprocess
import sys
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pedestal_rf.export_wwb import (
    AggregationMode,
    ExportFormat,
    GenericCsvExportResult,
    SanityCheckReport,
    SanityIssue,
    WwbExportResult,
)
from pedestal_rf.gui.widgets import FocusWheelComboBox, FocusWheelDoubleSpinBox
from pedestal_rf.models import coerce_enum
from pedestal_rf.presets import CheckProfile

logger = logging.getLogger(__name__)

_AGGREGATION_LABELS: dict[AggregationMode, str] = {
    AggregationMode.MAX_HOLD: "Max Hold",
    AggregationMode.AVERAGE: "Average",
    AggregationMode.LATEST: "Latest Sweep",
}

_GROUPED_FORMAT_SPEC: tuple[tuple[str, tuple[tuple[ExportFormat, str, str], ...]], ...] = (
    (
        "Coordination",
        (
            (
                ExportFormat.COORDINATION_CSV,
                "Coordination CSV (Wireless Workbench, SoundBase)",
                "Plain 2-column MHz,dBm. Also accepted by most coordination tools that take this format, such as IAS.",
            ),
            (
                ExportFormat.SENNHEISER_WSM,
                "Sennheiser WSM (untested)",
                "RF Explorer-compatible CSV for Sennheiser Wireless Systems Manager. Pending import verification.",
            ),
        ),
    ),
    (
        "Analysis & Reports",
        (
            (
                ExportFormat.SURVEY_REPORT_PDF,
                "Survey Report (PDF)",
                "One-page printable summary with scan details, plot, check results, and top 15 detected signals.",
            ),
            (
                ExportFormat.SIGNAL_LIST_CSV,
                "Signal List (CSV)",
                "Detected signals above noise floor + threshold, sorted strongest first with channel labels.",
            ),
            (
                ExportFormat.ANALYSIS_CSV,
                "Analysis CSV (with headers)",
                "Multi-column CSV with frequency, selected trace, Max Hold, and Average for spreadsheets or scripts.",
            ),
            (
                ExportFormat.SPECTRUM_SNAPSHOT,
                "Spectrum Snapshot (PNG)",
                "Saves the current plot and waterfall with active overlays and scan details in a corner.",
            ),
        ),
    ),
    (
        "Archive",
        (
            (
                ExportFormat.SESSION_ARCHIVE,
                "Replayable Session (.jsonl.gz)",
                "Saves every captured sweep in memory with metadata and segment boundaries so you can reopen or re-export later.",
            ),
        ),
    ),
)

_FORMAT_HELP: dict[ExportFormat, str] = {
    fmt: help_text
    for _group, items in _GROUPED_FORMAT_SPEC
    for fmt, _label, help_text in items
}


@dataclass(frozen=True)
class ExportDialogChoice:
    """User selection returned by ExportScanDialog."""

    export_format: ExportFormat
    aggregation: AggregationMode
    write_sidecar: bool
    label: str = ""
    antenna: str = ""
    location: str = ""
    signal_threshold_db: float = 10.0
    include_waterfall: bool = False
    light_theme: bool = False


@dataclass(frozen=True)
class RecordSessionChoice:
    """User selection returned by RecordSessionDialog."""

    label: str
    antenna: str
    location: str
    duration_s: int | None


_RECORD_DURATIONS: tuple[tuple[str, int | None], ...] = (
    ("Unlimited", None),
    ("1 min (Max Hold)", 60),
    ("2 min (Max Hold)", 120),
    ("5 min (Max Hold)", 300),
    ("10 min (Max Hold)", 600),
    ("15 min (Max Hold)", 900),
    ("30 min (Max Hold)", 1800),
)


def _create_metadata_fields(
    form: QFormLayout,
    *,
    initial_label: str,
    initial_antenna: str,
    initial_location: str,
) -> tuple[QLineEdit, QLineEdit, QLineEdit]:
    """Populate shared Label / Antenna / Location inputs in a QFormLayout."""
    label_edit = QLineEdit(initial_label)
    label_edit.setPlaceholderText("e.g. Pre-show soundcheck")
    form.addRow("Label:", label_edit)

    antenna_edit = QLineEdit(initial_antenna)
    antenna_edit.setPlaceholderText("e.g. Fin A output, whip")
    form.addRow("Antenna:", antenna_edit)

    location_edit = QLineEdit(initial_location)
    location_edit.setPlaceholderText("e.g. Main Theatre Stage Left")
    form.addRow("Location:", location_edit)
    return label_edit, antenna_edit, location_edit


def format_aggregation_label(mode: AggregationMode | str) -> str:
    """Return a human-friendly display label for an aggregation mode."""
    coerced = coerce_enum(mode, AggregationMode)
    return _AGGREGATION_LABELS[coerced]


def _fmt_num(val: float, decimals: int = 3) -> str:
    """Format a float without trailing fractional zeros."""
    return f"{val:.{decimals}f}".rstrip("0").rstrip(".")


def reveal_in_finder(path: Path) -> None:
    """Reveal the exported file in the OS file manager (Finder / Explorer)."""
    from pedestal_rf.platform_utils import reveal_in_file_manager

    if not reveal_in_file_manager(path):
        logger.warning("Failed to reveal %s in file manager", path)


def render_spectrum_snapshot_pixmap(
    base_pixmap: QPixmap,
    *,
    filename: str,
    range_text: str,
    trace_text: str,
    timestamp_text: str,
    light_theme: bool = False,
    is_simulated: bool = False,
) -> QPixmap:
    """Draw a legible corner badge (and optional SIMULATED header) onto a plot snapshot."""
    from pedestal_rf import __version__
    from pedestal_rf.gui.theme import DARK, LIGHT
    from pedestal_rf.platform_utils import APP_NAME

    tokens = LIGHT if light_theme else DARK
    result = QPixmap(base_pixmap)
    if result.isNull():
        return result

    lines = [
        f"{APP_NAME} v{__version__}",
        f"File: {filename}",
        f"Range: {range_text}",
        f"Trace: {trace_text}",
        f"Date: {timestamp_text}",
    ]
    if is_simulated:
        lines.insert(0, "Source: SIMULATED")

    painter = QPainter(result)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        if is_simulated:
            banner_h = 30.0
            painter.fillRect(QRectF(0.0, 0.0, float(result.width()), banner_h), QColor(tokens.warning_bg))
            painter.setPen(QPen(QColor(tokens.warning), 1.4))
            painter.drawLine(0, int(banner_h), int(result.width()), int(banner_h))
            banner_font = QFont()
            banner_font.setPointSize(11)
            banner_font.setBold(True)
            painter.setFont(banner_font)
            painter.setPen(QColor(tokens.warning))
            painter.drawText(
                QRectF(0.0, 0.0, float(result.width()), banner_h),
                Qt.AlignmentFlag.AlignCenter,
                "SIMULATED DATA (NOT FOR COORDINATION)",
            )

        font = QFont()
        font.setPointSize(11)
        font.setWeight(QFont.Weight.Medium)
        painter.setFont(font)

        fm = QFontMetrics(font)
        max_w = max(fm.horizontalAdvance(line) for line in lines)
        line_h = fm.height()
        pad_x = 12
        pad_y = 9
        margin = 14
        line_gap = 3
        box_w = float(max_w + 2 * pad_x)
        box_h = float(len(lines) * line_h + max(0, len(lines) - 1) * line_gap + 2 * pad_y)

        x = max(float(margin), float(result.width()) - box_w - float(margin))
        y = max(float(margin), float(result.height()) - box_h - float(margin))
        rect = QRectF(x, y, box_w, box_h)

        painter.setBrush(QColor(*tokens.hud_bg_rgba))
        painter.setPen(QPen(QColor(tokens.divider), 1.2))
        painter.drawRoundedRect(rect, 6.0, 6.0)

        painter.setPen(QColor(tokens.text_primary))
        text_y = int(round(y + pad_y + fm.ascent()))
        for line in lines:
            painter.drawText(int(round(x + pad_x)), text_y, line)
            text_y += line_h + line_gap
    finally:
        painter.end()
    return result


class RecordSessionDialog(QDialog):
    """Native macOS dialog for session metadata and timed recording duration."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        initial_label: str = "",
        initial_antenna: str = "",
        initial_location: str = "",
        initial_duration_s: int | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Record Session")
        self.setModal(True)
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        details_group = QGroupBox("Session Details")
        form = QFormLayout(details_group)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)
        self._label_edit, self._antenna_edit, self._location_edit = _create_metadata_fields(
            form,
            initial_label=initial_label,
            initial_antenna=initial_antenna,
            initial_location=initial_location,
        )

        self._duration_combo = FocusWheelComboBox()
        for label_text, secs in _RECORD_DURATIONS:
            self._duration_combo.addItem(label_text, secs)
        dur_idx = self._duration_combo.findData(initial_duration_s)
        if dur_idx >= 0:
            self._duration_combo.setCurrentIndex(dur_idx)
        form.addRow("Duration:", self._duration_combo)
        layout.addWidget(details_group)

        btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel,
            Qt.Orientation.Horizontal,
            self,
        )
        self._continue_btn: QPushButton = btn_box.addButton(
            "Continue...", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self._continue_btn.setDefault(True)
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)

    def choice(self) -> RecordSessionChoice:
        raw_dur = self._duration_combo.currentData()
        return RecordSessionChoice(
            label=self._label_edit.text().strip(),
            antenna=self._antenna_edit.text().strip(),
            location=self._location_edit.text().strip(),
            duration_s=None if raw_dur is None else int(raw_dur),
        )


def prompt_record_session_options(
    parent: QWidget,
    *,
    initial_label: str = "",
    initial_antenna: str = "",
    initial_location: str = "",
    initial_duration_s: int | None = None,
) -> RecordSessionChoice | None:
    """Open RecordSessionDialog prefilled with last-used metadata and duration."""
    dlg = RecordSessionDialog(
        parent,
        initial_label=initial_label,
        initial_antenna=initial_antenna,
        initial_location=initial_location,
        initial_duration_s=initial_duration_s,
    )
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    return dlg.choice()


class ExportScanDialog(QDialog):
    """Native macOS format-picker dialog with grouped formats for exporting captured RF scans."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        initial_format: ExportFormat | str = ExportFormat.COORDINATION_CSV,
        initial_trace: AggregationMode | str = AggregationMode.MAX_HOLD,
        initial_write_sidecar: bool = True,
        initial_label: str = "",
        initial_antenna: str = "",
        initial_location: str = "",
        check_profile: CheckProfile | str = CheckProfile.COORDINATION,
        initial_threshold_db: float = 10.0,
        initial_include_waterfall: bool = False,
        is_simulated: bool = False,
        truncation_notice: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Scan")
        self.setModal(True)
        self.setMinimumWidth(520)

        fmt = coerce_enum(initial_format, ExportFormat)
        trace = coerce_enum(initial_trace, AggregationMode)
        self._check_profile = coerce_enum(check_profile, CheckProfile)
        self._is_simulated = bool(is_simulated)
        self._truncation_notice = truncation_notice or ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        fmt_group = QGroupBox("Format")
        fmt_layout = QVBoxLayout(fmt_group)
        fmt_layout.setSpacing(6)

        self._format_combo = FocusWheelComboBox()
        model = QStandardItemModel(self._format_combo)
        self._format_combo.setModel(model)
        bold_font = QFont(self._format_combo.font())
        bold_font.setBold(True)
        selected_row = -1
        for group_name, items in _GROUPED_FORMAT_SPEC:
            hdr = QStandardItem(group_name)
            hdr.setEnabled(False)
            hdr.setSelectable(False)
            hdr.setFont(bold_font)
            model.appendRow(hdr)
            for format_val, label_text, _help_text in items:
                entry = QStandardItem(f"  {label_text}")
                entry.setData(format_val.value, Qt.ItemDataRole.UserRole)
                model.appendRow(entry)
                if format_val == fmt:
                    selected_row = model.rowCount() - 1
        if selected_row >= 0:
            self._format_combo.setCurrentIndex(selected_row)
        self._format_combo.currentIndexChanged.connect(self._sync_option_visibility)
        fmt_layout.addWidget(self._format_combo)

        self._format_help_label = QLabel()
        self._format_help_label.setWordWrap(True)
        self._format_help_label.setStyleSheet("color: #9ca3af; font-size: 11px;")
        fmt_layout.addWidget(self._format_help_label)

        self._preset_mismatch_warning = QLabel(
            "This preset isn't a mic-band scan. Coordination tools may not use it."
        )
        self._preset_mismatch_warning.setWordWrap(True)
        self._preset_mismatch_warning.setStyleSheet("color: #fcd34d; font-size: 11px;")
        self._preset_mismatch_warning.setVisible(False)
        fmt_layout.addWidget(self._preset_mismatch_warning)

        self._simulated_notice_label = QLabel()
        self._simulated_notice_label.setWordWrap(True)
        self._simulated_notice_label.setVisible(False)
        fmt_layout.addWidget(self._simulated_notice_label)

        self._truncation_notice_label = QLabel(self._truncation_notice)
        self._truncation_notice_label.setWordWrap(True)
        self._truncation_notice_label.setStyleSheet("color: #fcd34d; font-size: 11px;")
        self._truncation_notice_label.setVisible(bool(self._truncation_notice))
        fmt_layout.addWidget(self._truncation_notice_label)

        layout.addWidget(fmt_group)

        opts_group = QGroupBox("Trace and Options")
        opts_layout = QVBoxLayout(opts_group)
        opts_layout.setSpacing(8)

        trace_form = QFormLayout()
        trace_form.setContentsMargins(0, 0, 0, 0)
        trace_form.setHorizontalSpacing(10)
        self._trace_combo = FocusWheelComboBox()
        self._trace_combo.addItem("Max Hold", AggregationMode.MAX_HOLD)
        self._trace_combo.addItem("Average", AggregationMode.AVERAGE)
        self._trace_combo.addItem("Latest Sweep", AggregationMode.LATEST)
        trace_idx = self._trace_combo.findData(trace)
        if trace_idx >= 0:
            self._trace_combo.setCurrentIndex(trace_idx)
        self._trace_combo.currentIndexChanged.connect(self._sync_option_visibility)
        trace_form.addRow("Trace:", self._trace_combo)

        self._threshold_spin = FocusWheelDoubleSpinBox()
        self._threshold_spin.setRange(1.0, 40.0)
        self._threshold_spin.setSingleStep(1.0)
        self._threshold_spin.setDecimals(1)
        self._threshold_spin.setSuffix(" dB")
        self._threshold_spin.setValue(float(initial_threshold_db))
        self._threshold_spin.setToolTip("Signal detection threshold above the estimated noise floor.")
        self._threshold_label = QLabel("Signal threshold:")
        trace_form.addRow(self._threshold_label, self._threshold_spin)
        opts_layout.addLayout(trace_form)

        session_note_text = (
            "Saves the sweeps kept in memory."
            if self._truncation_notice
            else "Saves all captured sweeps in memory."
        )
        self._session_trace_note = QLabel(session_note_text)
        self._session_trace_note.setStyleSheet("color: #9ca3af; font-size: 11px;")
        self._session_trace_note.setVisible(False)
        opts_layout.addWidget(self._session_trace_note)

        self._trace_warning_label = QLabel(
            "Coordination tools expect Max Hold; other traces can hide intermittent signals."
        )
        self._trace_warning_label.setWordWrap(True)
        self._trace_warning_label.setStyleSheet("color: #fcd34d; font-size: 11px;")
        self._trace_warning_label.setVisible(False)
        opts_layout.addWidget(self._trace_warning_label)

        self._sidecar_chk = QCheckBox("Save scan info file (.meta.json)")
        self._sidecar_chk.setChecked(bool(initial_write_sidecar))
        opts_layout.addWidget(self._sidecar_chk)

        self._waterfall_chk = QCheckBox("Include waterfall")
        self._waterfall_chk.setChecked(bool(initial_include_waterfall))
        opts_layout.addWidget(self._waterfall_chk)

        self._light_theme_chk = QCheckBox("Light / print theme")
        self._light_theme_chk.setChecked(False)
        self._light_theme_chk.setToolTip("Export snapshot with a white background suited for printing.")
        opts_layout.addWidget(self._light_theme_chk)

        layout.addWidget(opts_group)

        details_group = QGroupBox("Scan Details")
        details_form = QFormLayout(details_group)
        details_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        details_form.setHorizontalSpacing(10)
        details_form.setVerticalSpacing(6)
        self._label_edit, self._antenna_edit, self._location_edit = _create_metadata_fields(
            details_form,
            initial_label=initial_label,
            initial_antenna=initial_antenna,
            initial_location=initial_location,
        )
        layout.addWidget(details_group)

        btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel,
            Qt.Orientation.Horizontal,
            self,
        )
        self._export_ok_btn: QPushButton = btn_box.addButton(
            "Export", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self._export_ok_btn.setDefault(True)
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)

        self._sync_option_visibility()

    def set_selected_format(self, fmt: ExportFormat | str) -> None:
        """Select a format entry in the grouped dropdown."""
        target = coerce_enum(fmt, ExportFormat).value
        for row in range(self._format_combo.count()):
            if self._format_combo.itemData(row, Qt.ItemDataRole.UserRole) == target:
                self._format_combo.setCurrentIndex(row)
                return

    def selected_format(self) -> ExportFormat:
        """Return currently selected ExportFormat."""
        raw = self._format_combo.currentData(Qt.ItemDataRole.UserRole)
        if raw is not None:
            return coerce_enum(raw, ExportFormat)
        return ExportFormat.COORDINATION_CSV

    def selected_trace(self) -> AggregationMode:
        """Return currently selected AggregationMode, coerced back from str if needed."""
        return coerce_enum(self._trace_combo.currentData(), AggregationMode)

    def write_sidecar(self) -> bool:
        """Return whether `.meta.json` sidecar export is enabled."""
        return self._sidecar_chk.isChecked()

    def choice(self) -> ExportDialogChoice:
        """Return structured choice for the accepted dialog state."""
        return ExportDialogChoice(
            export_format=self.selected_format(),
            aggregation=self.selected_trace(),
            write_sidecar=self.write_sidecar(),
            label=self._label_edit.text().strip(),
            antenna=self._antenna_edit.text().strip(),
            location=self._location_edit.text().strip(),
            signal_threshold_db=float(self._threshold_spin.value()),
            include_waterfall=self._waterfall_chk.isChecked(),
            light_theme=self._light_theme_chk.isChecked(),
        )

    def _sync_option_visibility(self) -> None:
        fmt = self.selected_format()
        trace = self.selected_trace()
        is_coord = fmt in (ExportFormat.COORDINATION_CSV, ExportFormat.SENNHEISER_WSM)
        is_session = fmt == ExportFormat.SESSION_ARCHIVE
        is_pdf = fmt == ExportFormat.SURVEY_REPORT_PDF
        is_png = fmt == ExportFormat.SPECTRUM_SNAPSHOT
        is_signal_list = fmt == ExportFormat.SIGNAL_LIST_CSV
        needs_threshold = is_pdf or is_signal_list

        self._format_help_label.setText(_FORMAT_HELP.get(fmt, ""))
        self._preset_mismatch_warning.setVisible(
            is_coord
            and not self._is_simulated
            and self._check_profile in (CheckProfile.SURVEY, CheckProfile.MINIMAL)
        )
        if self._is_simulated and is_coord:
            self._simulated_notice_label.setText(
                "Simulated scans can't be exported for coordination."
            )
            self._simulated_notice_label.setStyleSheet("color: #f87171; font-size: 11px; font-weight: 600;")
            self._simulated_notice_label.setVisible(True)
            self._export_ok_btn.setEnabled(False)
        elif self._is_simulated:
            self._simulated_notice_label.setText(
                "Simulated data: exported files will be tagged SIMULATED."
            )
            self._simulated_notice_label.setStyleSheet("color: #fcd34d; font-size: 11px;")
            self._simulated_notice_label.setVisible(True)
            self._export_ok_btn.setEnabled(True)
        else:
            self._simulated_notice_label.setVisible(False)
            self._export_ok_btn.setEnabled(True)
        self._trace_combo.setEnabled(not is_session and not is_pdf)
        self._session_trace_note.setVisible(is_session)
        self._trace_warning_label.setVisible(is_coord and trace != AggregationMode.MAX_HOLD)
        self._sidecar_chk.setVisible(is_coord)
        self._threshold_label.setVisible(needs_threshold)
        self._threshold_spin.setVisible(needs_threshold)
        self._waterfall_chk.setVisible(is_pdf)
        self._light_theme_chk.setVisible(is_png)


def prompt_export_options(
    parent: QWidget,
    *,
    initial_format: ExportFormat | str = ExportFormat.COORDINATION_CSV,
    initial_trace: AggregationMode | str = AggregationMode.MAX_HOLD,
    initial_write_sidecar: bool = True,
    initial_label: str = "",
    initial_antenna: str = "",
    initial_location: str = "",
    check_profile: CheckProfile | str = CheckProfile.COORDINATION,
    initial_threshold_db: float = 10.0,
    initial_include_waterfall: bool = False,
    is_simulated: bool = False,
    truncation_notice: str | None = None,
) -> ExportDialogChoice | None:
    """Open ExportScanDialog and return the chosen options, or None if cancelled."""
    dlg = ExportScanDialog(
        parent,
        initial_format=initial_format,
        initial_trace=initial_trace,
        initial_write_sidecar=initial_write_sidecar,
        initial_label=initial_label,
        initial_antenna=initial_antenna,
        initial_location=initial_location,
        check_profile=check_profile,
        initial_threshold_db=initial_threshold_db,
        initial_include_waterfall=initial_include_waterfall,
        is_simulated=is_simulated,
        truncation_notice=truncation_notice,
    )
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    return dlg.choice()


def _format_issues_html(issues: Sequence[SanityIssue], *, intro_html: str = "") -> str:
    """Format sanity issues into readable normal-weight HTML for QMessageBox.informativeText."""
    parts: list[str] = []
    if intro_html:
        parts.append(intro_html)
    for issue in issues:
        detail_html = "<br>".join(html.escape(line) for line in issue.detail.splitlines())
        if issue.code == "top_of_scale_clipping":
            parts.append(
                "<div style='background:#991b1b;color:#ffffff;padding:8px;"
                "border:2px solid #fca5a5;border-radius:4px;margin-top:8px;margin-bottom:8px;"
                "font-weight:normal;'>"
                f"<b style='font-size:13px;'>{html.escape(issue.title)}</b><br>{detail_html}"
                "</div>"
            )
        elif issue.severity.value == "block":
            parts.append(
                f"<p style='font-weight:normal;margin-top:8px;'>"
                f"<b style='color:#fca5a5;'>{html.escape(issue.title)}</b><br>{detail_html}</p>"
            )
        else:
            parts.append(
                f"<p style='font-weight:normal;margin-top:8px;'>"
                f"<b>{html.escape(issue.title)}</b><br>{detail_html}</p>"
            )
    return "".join(parts)


def show_error_dialog(
    parent: QWidget,
    title: str,
    message: str,
    exc: BaseException,
    *,
    log: logging.Logger | None = None,
) -> None:
    """Log the full traceback to console/logger and open a QMessageBox with Details."""
    target_log = log or logger
    tb_text = traceback.format_exc()
    if not tb_text or tb_text.strip() == "NoneType: None":
        tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    target_log.error("%s: %s\n%s", title, message, tb_text)
    if not logging.getLogger().handlers and not target_log.handlers:
        print(f"{title}: {message}\n{tb_text}", file=sys.stderr, flush=True)

    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Critical)
    box.setWindowTitle(title)
    box.setText(message)
    box.setInformativeText(str(exc))
    box.setDetailedText(tb_text)
    box.exec()


def make_question_icon_pixmap(size: int = 56) -> QPixmap:
    """Render a crisp HiDPI blue circular '?' badge for dark-mode question dialogs."""
    scale = 2.0
    px_size = int(round(size * scale))
    pixmap = QPixmap(px_size, px_size)
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(scale)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    inset = 2.0
    rect = QRectF(inset, inset, size - inset * 2.0, size - inset * 2.0)

    gradient = QLinearGradient(0.0, rect.top(), 0.0, rect.bottom())
    gradient.setColorAt(0.0, QColor("#3B82F6"))
    gradient.setColorAt(1.0, QColor("#1D4ED8"))
    painter.setBrush(gradient)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(rect)

    highlight_rect = rect.adjusted(0.75, 0.75, -0.75, -0.75)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(255, 255, 255, 55), 1.0))
    painter.drawEllipse(highlight_rect)

    font = QFont()
    font.setPixelSize(int(size * 0.60))
    font.setWeight(QFont.Weight.Bold)
    painter.setFont(font)
    painter.setPen(QColor("#FFFFFF"))
    painter.drawText(rect.adjusted(0.0, -1.0, 0.0, -1.0), Qt.AlignmentFlag.AlignCenter, "?")

    painter.end()
    return pixmap


def ask_yes_no_dialog(
    parent: QWidget,
    title: str,
    headline: str,
    body: str = "",
    *,
    yes_label: str = "Yes",
    no_label: str = "No",
) -> bool:
    """Show a dark-mode-friendly Yes/No prompt using the custom blue '?' badge."""
    box = QMessageBox(parent)
    box.setIconPixmap(make_question_icon_pixmap())
    box.setWindowTitle(title)
    box.setText(headline)
    if body:
        safe_body = html.escape(body).replace("\n", "<br/>")
        box.setInformativeText(f"<div style='font-weight:normal;'>{safe_body}</div>")
    yes_btn = box.addButton(yes_label, QMessageBox.ButtonRole.AcceptRole)
    box.addButton(no_label, QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(yes_btn)
    box.exec()
    return box.clickedButton() is yes_btn


def confirm_stop_stream_for_export(parent: QWidget) -> bool:
    """Ask whether to stop an active scan before snapshotting and exporting."""
    box = QMessageBox(parent)
    box.setIconPixmap(make_question_icon_pixmap())
    box.setWindowTitle("Stop Scan to Export")
    box.setText("Stop the live scan to export?")
    box.setInformativeText(
        "<div style='font-weight:normal;'>"
        "The live scan will pause and snapshot the current sweeps so the exported file stays consistent."
        "</div>"
    )
    stop_btn = box.addButton("Stop and Export", QMessageBox.ButtonRole.AcceptRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(stop_btn)
    box.exec()
    return box.clickedButton() is stop_btn


def show_wwb_blocked_dialog(
    parent: QWidget,
    report: SanityCheckReport,
    *,
    target_label: str = "coordination scan",
) -> None:
    """Show hard-block diagnostics (grouped per boundary) preventing coordination export."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Critical)
    box.setWindowTitle("Export Blocked")
    box.setText(f"Can't export {target_label}")
    box.setInformativeText(_format_issues_html(report.blocks))
    box.addButton(QMessageBox.StandardButton.Ok)
    box.exec()


def confirm_wwb_warnings_dialog(parent: QWidget, report: SanityCheckReport) -> bool:
    """Display pre-export coordination warnings (clipping prominent) and ask to proceed."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Review Scan Before Exporting")
    box.setText("Check this scan before exporting")
    box.setInformativeText(_format_issues_html(report.warnings))
    export_anyway_btn = box.addButton("Export Anyway", QMessageBox.ButtonRole.AcceptRole)
    cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(cancel_btn)
    box.exec()
    return box.clickedButton() is export_anyway_btn


def confirm_generic_warnings_dialog(parent: QWidget, report: SanityCheckReport) -> bool:
    """Display all blocks and warnings for Analysis CSV without hard blocking."""
    all_issues = (*report.blocks, *report.warnings)
    if not all_issues:
        return True
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Review Scan Before Exporting")
    box.setText("Check this scan before exporting")
    intro = (
        "<p style='font-weight:normal;'>"
        "These issues will not block an analysis CSV export, but you may want to review them first."
        "</p>"
    )
    box.setInformativeText(_format_issues_html(all_issues, intro_html=intro))
    export_anyway_btn = box.addButton("Export Anyway", QMessageBox.ButtonRole.AcceptRole)
    cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(cancel_btn)
    box.exec()
    return box.clickedButton() is export_anyway_btn


def show_export_complete_dialog(
    parent: QWidget,
    *,
    headline: str,
    lines: Sequence[str],
    output_path: Path,
) -> None:
    """Show a clean native macOS completion dialog with Reveal in Finder."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Information)
    box.setWindowTitle("Export Complete")
    box.setText(headline)

    html_lines = "<br>".join(html.escape(line) if line else "" for line in lines)
    box.setInformativeText(f"<div style='font-weight:normal;'>{html_lines}</div>")
    from pedestal_rf.platform_utils import reveal_button_label

    reveal_btn = box.addButton(reveal_button_label(), QMessageBox.ButtonRole.ActionRole)
    ok_btn = box.addButton(QMessageBox.StandardButton.Ok)
    box.setDefaultButton(ok_btn)
    box.exec()
    if box.clickedButton() is reveal_btn:
        reveal_in_finder(output_path)


def show_wwb_export_complete_dialog(parent: QWidget, result: WwbExportResult) -> None:
    """Show a clean completion dialog for a Coordination CSV export."""
    sweep_word = "sweep" if result.sweep_count == 1 else "sweeps"
    lines = [
        f"File: {result.output_path.name}",
        (
            f"Scan: {_fmt_num(result.start_mhz)} to {_fmt_num(result.stop_mhz)} MHz, "
            f"{format_aggregation_label(result.aggregation)}, "
            f"{result.sweep_count} {sweep_word} "
            f"({result.point_count:,} points, {_fmt_num(result.min_step_khz, 1)} kHz step)"
        ),
    ]
    if result.metadata_path is not None:
        lines.append(f"Scan info: Saved alongside the CSV as {result.metadata_path.name}")
    if result.resampled_to_25khz:
        lines.append(
            "Decimated to 25 kHz minimum step (max-of-bin) to preserve peaks."
        )
    for warn in result.hardware_warnings:
        lines.append(f"Warning: {warn}")
    lines.append("")
    lines.append("Ready to import into Wireless Workbench or SoundBase.")
    show_export_complete_dialog(
        parent,
        headline="Saved Coordination CSV",
        lines=lines,
        output_path=result.output_path,
    )


def show_generic_export_complete_dialog(parent: QWidget, result: GenericCsvExportResult) -> None:
    """Show a clean completion dialog for an analysis CSV export."""
    sweep_word = "sweep" if result.sweep_count == 1 else "sweeps"
    lines = [
        f"File: {result.output_path.name}",
        (
            f"Scan: {_fmt_num(result.start_mhz)} to {_fmt_num(result.stop_mhz)} MHz, "
            f"{result.sweep_count} {sweep_word} ({result.point_count:,} points)"
        ),
        "Includes frequency, selected trace, Max Hold, and Average columns.",
    ]
    show_export_complete_dialog(
        parent,
        headline="Saved analysis CSV",
        lines=lines,
        output_path=result.output_path,
    )
