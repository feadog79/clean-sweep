"""Main PySide6 desktop window for tinySA Ultra+ RF scan capture and multi-format export."""

from __future__ import annotations

import html
import logging
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QPoint, QSize, Qt, QTimer
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QFont,
    QGuiApplication,
    QStandardItem,
    QStandardItemModel,
    QTextOption,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from pedestal_rf.devices import (
    ALL_SIMULATED_MODELS,
    SUPPORTED_HARDWARE_MODELS,
    DeviceError,
    DiagnosticDumpSample,
    ALL_SIMULATED_RFE_MODELS,
    FrequencyRangeError,
    ReplayDriver,
    RFExplorerDriver,
    RFExplorerModel,
    RFExplorerProfile,
    SimulatedDriver,
    SpectrumAnalyzerDriver,
    SUPPORTED_RFE_MODELS,
    TinySADriver,
    TinySAModel,
    TinySAProfile,
    UnitVerificationResult,
    UnitVerificationStore,
    UnsupportedDeviceError,
    discover_rfe_ports,
    discover_tinysa_ports,
    get_rfe_profile,
    get_tinysa_profile,
    write_device_diagnostic_zip,
)
from pedestal_rf.devices.protocol import (
    TINYSA4_MAX_POINTS,
    TINYSA4_RBW_STEPS_KHZ,
    check_rbw_step_ratio,
    estimate_sweep_time_s,
    points_for_step,
    rbw_for_step,
)
from pedestal_rf.devices.segmented import (
    SegmentSizeComparison,
    SessionBoundarySummary,
    detect_occupied_tv_channels,
    evaluate_session_overlaps,
    plan_segments,
    planned_join_ranges_mhz,
    tv_channels_from_grids,
)
from pedestal_rf.devices.spurs import InternalSpur, SpurMapResult, SpurMapStore
from pedestal_rf.devices.verification import has_signal_above_noise_floor
from pedestal_rf.export_wwb import (
    AggregationMode,
    ExportFormat,
    ExportPreferences,
    ExportPrefsStore,
    GenericCsvExportResult,
    SIMULATED_COORDINATION_BLOCK_MSG,
    SanityCheckReport,
    WwbExportResult,
    build_default_export_filename,
    ensure_simulated_filename,
    export_sweeps_to_generic_csv,
    export_sweeps_to_session_archive,
    export_sweeps_to_wsm_csv,
    export_sweeps_to_wwb_csv,
    is_simulated_scan,
    run_pre_export_sanity_checks,
    scan_datetime_local,
    scan_timestamp_epoch,
    write_export_metadata_sidecar,
)
from pedestal_rf.gui.export_dialogs import (
    ask_yes_no_dialog,
    confirm_generic_warnings_dialog,
    confirm_stop_stream_for_export,
    confirm_wwb_warnings_dialog,
    format_aggregation_label,
    make_question_icon_pixmap,
    prompt_export_options,
    prompt_record_session_options,
    render_spectrum_snapshot_pixmap,
    show_error_dialog,
    show_export_complete_dialog,
    show_generic_export_complete_dialog,
    show_wwb_blocked_dialog,
    show_wwb_export_complete_dialog,
)
from pedestal_rf.gui.brand import (
    create_header_brand_widget,
    get_app_icon,
)
from pedestal_rf.gui.sanity_panel import SanityCheckPanel
from pedestal_rf.gui.spectrum_widget import SpectrumWaterfallWidget
from pedestal_rf.gui.styles import (
    MAIN_WINDOW_SHELL_STYLESHEET,
    MAIN_WINDOW_STYLESHEET,
    OVERLAYS_POPOVER_STYLESHEET,
    STATUS_BAR_STYLESHEET,
    apply_macos_dark_appearance,
)
from pedestal_rf.gui.help_dialogs import (
    AboutPedestalDialog,
    GettingGoodScansDialog,
    ReportIssueDialog,
)
from pedestal_rf.gui.theme import DARK
from pedestal_rf.gui.verify_dialog import VerifyUnitDialog
from pedestal_rf.gui.widgets import (
    FocusWheelComboBox,
    FocusWheelDoubleSpinBox,
    FocusWheelSpinBox,
    SegmentedPillBar,
    ToggleSwitch,
)
from pedestal_rf.platform_utils import (
    APP_NAME,
    apply_window_dark_titlebar,
    default_auto_port_label,
    get_app_data_dir,
    get_log_dir,
    is_manual_serial_port_text,
    reveal_in_file_manager,
)
from pedestal_rf.models import (
    NORMAL_MODE_MAX_HZ,
    NORMAL_MODE_MIN_HZ,
    ULTRA_MODE_MAX_HZ,
    DeviceInfo,
    SafetyLevel,
    Sweep,
    SweepSettings,
    coerce_enum,
    evaluate_input_safety,
)
from pedestal_rf.overlays import LocalRfLookupResult
from pedestal_rf.presets import PresetCategory, PresetStore, ScanPreset
from pedestal_rf.recording import SessionRecorder
from pedestal_rf.reference_compare import compare_with_reference_scan, load_reference_trace
from pedestal_rf.report_pdf import export_survey_report_pdf
from pedestal_rf.signal_list import export_sweeps_to_signal_list_csv
from pedestal_rf.worker import (
    AcquisitionWorker,
    DiagnosticCaptureWorker,
    OverlayFetchWorker,
    SegmentTestWorker,
    UnitVerifyWorker,
)

MAX_IN_MEMORY_SWEEPS = 2000
logger = logging.getLogger(__name__)


class _SelectableStatusLabel(QLabel):
    """Auto-sizing, mouse-selectable read-only status label matching QPlainTextEdit API."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

    def setPlainText(self, text: str) -> None:
        self.setText(text)

    def toPlainText(self) -> str:
        return self.text()

    def isReadOnly(self) -> bool:
        return True


class _ElidedStatusLabel(QLabel):
    """Status bar label that elides long text instead of widening the main window."""

    def __init__(self, text: str = "", *, min_width: int = 80, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full_text = text
        self._min_w = max(40, int(min_width))
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(self._min_w)
        self.setText(text)

    def minimumSizeHint(self) -> QSize:
        return QSize(self._min_w, super().minimumSizeHint().height())

    def setText(self, text: str) -> None:
        self._full_text = str(text)
        self.setToolTip(self._full_text)
        self._apply_elided()

    def text(self) -> str:
        return self._full_text

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_elided()

    def _apply_elided(self) -> None:
        avail = self.width() - 4
        if avail <= 20:
            super().setText(self._full_text)
            return
        elided = self.fontMetrics().elidedText(
            self._full_text, Qt.TextElideMode.ElideRight, avail
        )
        super().setText(elided)


def _make_compact_combo() -> FocusWheelComboBox:
    """Create a wheel-protected combo box that expands without forcing horizontal overflow."""
    combo = FocusWheelComboBox()
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(8)
    combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return combo


def _make_compact_form() -> QFormLayout:
    """Create a compact QFormLayout that grows fields smoothly inside the sidebar."""
    form = QFormLayout()
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    form.setContentsMargins(0, 0, 0, 0)
    form.setHorizontalSpacing(8)
    form.setVerticalSpacing(5)
    return form


def _make_section_card(title: str) -> tuple[QFrame, QVBoxLayout]:
    """Create a Level-1 dark section card with a small uppercase section header."""
    card = QFrame()
    card.setObjectName("sectionCard")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(9, 8, 9, 9)
    layout.setSpacing(6)
    header = QLabel(title.upper())
    header.setObjectName("sectionHeader")
    layout.addWidget(header)
    return card, layout


def _format_duration_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _repolish(widget: QWidget) -> None:
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)


class MainWindow(QMainWindow):
    """Main desktop application window for tinySA Ultra+ real-time RF capture."""

    def __init__(
        self,
        *,
        preset_store: PresetStore | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(get_app_icon())
        self.setObjectName("mainWindow")
        target_w, target_h = 1420, 900
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            if avail.width() >= 1024 and avail.height() >= 680:
                target_w = min(target_w, avail.width() - 16)
                target_h = min(target_h, avail.height() - 16)
        self.resize(target_w, target_h)
        apply_macos_dark_appearance()
        apply_window_dark_titlebar(self)

        self._driver: SpectrumAnalyzerDriver | None = None
        self._device_info: DeviceInfo | None = None
        self._active_profile: TinySAProfile | RFExplorerProfile = get_tinysa_profile(
            TinySAModel.ULTRA_PLUS_ZS406
        )
        self._model_override: TinySAModel | None = None
        self._rfe_model_override: RFExplorerModel | None = None
        self._force_rfe_integrity_checks: bool = False
        self._last_verification: UnitVerificationResult | None = None
        self._unsupported_probe: UnsupportedDeviceError | None = None
        self._verification_store = UnitVerificationStore(
            (preset_store.path.parent if preset_store is not None else get_app_data_dir())
            / "unit_verifications.json"
        )
        self._spur_store = SpurMapStore(
            (preset_store.path.parent if preset_store is not None else get_app_data_dir())
            / "internal_spurs.json"
        )
        self._active_internal_spurs: list[InternalSpur] = []
        self._active_spur_map: SpurMapResult | None = None
        self._check_antenna_on_next_sweep: bool = False
        self._active_verify_dialog: VerifyUnitDialog | None = None
        self._last_trace_by_preset: dict[str, tuple[object, object]] = {}
        self._worker: AcquisitionWorker | None = None
        self._retired_workers: list[AcquisitionWorker] = []
        self._overlay_worker: OverlayFetchWorker | None = None
        self._seg_test_worker: SegmentTestWorker | None = None
        self._verify_worker: UnitVerifyWorker | None = None
        self._diag_worker: DiagnosticCaptureWorker | None = None
        self._pending_diag_path: Path | None = None
        self._last_overlay_result: LocalRfLookupResult | None = None
        self._logged_tv_source_this_session: bool = False
        self._recorder: SessionRecorder | None = None
        self._session_recording_path: Path | None = None
        self._replay_path: Path | None = None
        self._preset_store = preset_store or PresetStore()
        self._export_prefs_store = ExportPrefsStore(
            self._preset_store.path.parent / "export_prefs.json"
        )
        prefs = self._export_prefs_store.prefs
        self._session_label: str = prefs.last_label
        self._session_antenna: str = prefs.last_antenna
        self._session_location: str = prefs.last_location

        self._captured_sweeps: deque[Sweep] = deque(maxlen=MAX_IN_MEMORY_SWEEPS)
        self._recent_sweep_times: deque[float] = deque(maxlen=10)
        self._total_sweep_count: int = 0
        self._last_measured_sweep_s: float | None = None
        self._last_planned_seg_count: int = 1
        self._last_planned_joins: list[tuple[float, float]] = []
        self._last_safety_level: SafetyLevel = SafetyLevel.OK
        self._active_preset: ScanPreset = self._preset_store.all_presets()[0]
        self._session_preset: ScanPreset | None = None
        self._center_span_active: bool = False
        self._fixed_span_mhz: float = 2.0
        self._last_estimated_sweep_s: float = 0.0
        self._locked_step_hz: float | None = None
        self._rbw_manual_override: bool = False
        self._suppress_rbw_sync: bool = False
        self._settings_dirty: bool = False
        self._settings_applied_to_driver: bool = False
        self._stream_pulse_phase: bool = True

        # Timed recording & streaming pulse timers
        self._record_started_mono: float | None = None
        self._record_target_seconds: int | None = None
        self._record_timer = QTimer(self)
        self._record_timer.setInterval(500)
        self._record_timer.timeout.connect(self._on_recording_timer_tick)

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(550)
        self._pulse_timer.timeout.connect(self._on_stream_pulse_tick)

        self._build_ui()
        self._build_menus()
        self._apply_stylesheet()
        self._populate_model_combo()
        self._populate_presets()
        self._apply_capabilities_to_ui()
        self._apply_preset(self._preset_store.all_presets()[0])  # Default: 450-616 MHz @ 100 kHz
        self._spectrum_widget.set_split_ratio(prefs.plot_split_ratio)
        self._set_settings_dirty(False)
        self._refresh_ports()
        self._update_rbw_and_step_display()
        self._update_controls_state()
        if self._preset_store.load_warning:
            logger.warning("%s", self._preset_store.load_warning)
            self._preset_warning_banner.setText(self._preset_store.load_warning)
            self._preset_warning_banner.setVisible(True)

    # ------------------------------------------------------------------ UI setup

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("mainCentralRoot")
        self._central_root = root
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(8, 6, 8, 6)
        root_layout.setSpacing(6)
        self.setCentralWidget(root)

        # Prominent RF Input Safety Alert Banner (hidden when OK)
        self._safety_banner = QLabel()
        self._safety_banner.setWordWrap(True)
        self._safety_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._safety_banner.setVisible(False)
        root_layout.addWidget(self._safety_banner)

        # Segment overlap mismatch banner (hidden when segments agree <= 3 dB)
        self._overlap_banner = QLabel()
        self._overlap_banner.setWordWrap(True)
        self._overlap_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._overlap_banner.setVisible(False)
        root_layout.addWidget(self._overlap_banner)

        # Post-verification no-signal antenna check banner (hidden by default)
        self._no_signal_banner = QFrame()
        self._no_signal_banner.setObjectName("noSignalBanner")
        self._no_signal_banner.setStyleSheet(
            f"QFrame#noSignalBanner {{ background-color: {DARK.warning_bg}; "
            f"border: 1px solid {DARK.warning}; border-radius: 6px; }}"
        )
        ns_lay = QHBoxLayout(self._no_signal_banner)
        ns_lay.setContentsMargins(12, 5, 10, 5)
        ns_lay.setSpacing(10)
        self._no_signal_label = QLabel("No signals detected. Is the antenna connected?")
        self._no_signal_label.setStyleSheet(
            f"color: {DARK.warning}; font-weight: 600; background: transparent;"
        )
        self._no_signal_dismiss_btn = QPushButton("Dismiss")
        self._no_signal_dismiss_btn.clicked.connect(lambda: self._no_signal_banner.setVisible(False))
        ns_lay.addWidget(self._no_signal_label, 1)
        ns_lay.addWidget(self._no_signal_dismiss_btn)
        self._no_signal_banner.setVisible(False)
        root_layout.addWidget(self._no_signal_banner)

        # Damaged presets warning banner (hidden unless preset load skipped entries or backed up file)
        self._preset_warning_banner = QLabel()
        self._preset_warning_banner.setWordWrap(True)
        self._preset_warning_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preset_warning_banner.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._preset_warning_banner.setStyleSheet(
            f"background-color: {DARK.warning_bg}; color: {DARK.warning}; "
            f"border: 1px solid {DARK.warning}; border-radius: 6px; "
            f"font-weight: 600; padding: 5px 12px;"
        )
        self._preset_warning_banner.setVisible(False)
        root_layout.addWidget(self._preset_warning_banner)

        # Top action & live status bar
        root_layout.addWidget(self._build_quick_action_bar())

        # Main horizontal splitter: slim sidebar on left, plot-first pane on right
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setObjectName("mainSplitter")
        splitter.setChildrenCollapsible(False)
        root_layout.addWidget(splitter, stretch=1)

        self._spectrum_widget = SpectrumWaterfallWidget()
        self._spectrum_widget.cursor_moved.connect(self._on_cursor_moved)
        self._spectrum_widget.splitter_ratio_changed.connect(self._on_plot_split_changed)

        self._controls_scroll = QScrollArea()
        self._controls_scroll.setObjectName("controlsScrollArea")
        self._controls_scroll.setWidgetResizable(True)
        self._controls_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._controls_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._controls_scroll.setMinimumWidth(342)
        self._controls_scroll.setMaximumWidth(400)

        self._controls_container = QWidget()
        self._controls_container.setObjectName("controlsPanel")
        self._controls_container.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        controls_layout = QVBoxLayout(self._controls_container)
        controls_layout.setContentsMargins(6, 6, 6, 6)
        controls_layout.setSpacing(10)

        controls_layout.addWidget(self._build_connection_section())
        div = QFrame()
        div.setObjectName("hairlineDivider")
        controls_layout.addWidget(div)
        controls_layout.addWidget(self._build_rf_settings_section())
        controls_layout.addStretch(1)

        self._controls_scroll.setWidget(self._controls_container)
        splitter.addWidget(self._controls_scroll)

        right_pane = QWidget()
        right_pane.setObjectName("plotRightPane")
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(5)
        right_layout.addWidget(self._build_plot_toolbar())

        self._sweep_progress_bar = QProgressBar()
        self._sweep_progress_bar.setTextVisible(True)
        self._sweep_progress_bar.setProperty("mono", True)
        self._sweep_progress_bar.setFormat("Sweep: %v / %m pts (%p%)")
        self._sweep_progress_bar.setFixedHeight(14)
        self._sweep_progress_bar.setRange(0, 100)
        self._sweep_progress_bar.setValue(0)
        self._sweep_progress_bar.setVisible(False)
        right_layout.addWidget(self._sweep_progress_bar)

        right_layout.addWidget(self._spectrum_widget, stretch=1)
        right_layout.addWidget(self._build_sanity_panel())
        splitter.addWidget(right_pane)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([352, 1028])

        self._build_overlays_popover()

        # Compact status bar at window bottom (elided so long hover text never widens window)
        status_bar = QStatusBar()
        status_bar.setObjectName("mainStatusBar")
        self._status_bar_widget = status_bar
        self.setStatusBar(status_bar)
        self._status_conn = _ElidedStatusLabel("Not connected", min_width=80)
        self._status_step_rbw = QLabel("Step: -- | RBW: 100 kHz")
        self._status_step_rbw.setProperty("mono", True)
        self._status_step_rbw.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self._status_sweep = QLabel("Sweeps: 0")
        self._status_sweep.setProperty("mono", True)
        self._status_sweep.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self._status_time = QLabel("Measured: --")
        self._status_time.setProperty("mono", True)
        self._status_time.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self._status_cursor = _ElidedStatusLabel("Cursor: --", min_width=100)
        self._status_cursor.setProperty("mono", True)
        status_bar.addWidget(self._status_conn, 1)
        status_bar.addWidget(self._status_cursor, 2)
        status_bar.addPermanentWidget(self._status_step_rbw)
        status_bar.addPermanentWidget(self._status_time)
        status_bar.addPermanentWidget(self._status_sweep)

    def _build_quick_action_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("quickActionBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        # Pedestal RF horizontal lockup (small icon + tracked wordmark)
        brand_widget = create_header_brand_widget(bar)
        layout.addWidget(brand_widget)
        layout.addSpacing(4)

        self._toggle_inspector_btn = QPushButton("☰")
        self._toggle_inspector_btn.setObjectName("iconHeaderBtn")
        self._toggle_inspector_btn.setCheckable(True)
        self._toggle_inspector_btn.setChecked(True)
        self._toggle_inspector_btn.setToolTip("Show or hide the left inspector sidebar.")
        self._toggle_inspector_btn.toggled.connect(self._on_toggle_inspector)
        layout.addWidget(self._toggle_inspector_btn)
        layout.addSpacing(6)

        self._bar_connect_btn = QPushButton("Connect")
        self._bar_connect_btn.clicked.connect(self._on_bar_connect_clicked)
        self._bar_stream_btn = QPushButton("Start Stream")
        self._bar_stream_btn.setProperty("primary", True)
        self._bar_stream_btn.clicked.connect(self._on_bar_stream_clicked)
        self._bar_record_btn = QPushButton("Record Session...")
        self._bar_record_btn.clicked.connect(self._on_toggle_recording)
        self._bar_export_btn = QPushButton("Export...")
        self._bar_export_btn.setProperty("primary", True)
        self._bar_export_btn.setToolTip(
            "Choose export format (Coordination CSV, Sennheiser WSM, Survey Report PDF, Signal List, Analysis CSV, Session, or PNG)."
        )
        self._bar_export_btn.clicked.connect(self._on_export_clicked)

        layout.addWidget(self._bar_connect_btn)
        layout.addWidget(self._bar_stream_btn)
        layout.addWidget(self._bar_record_btn)
        layout.addWidget(self._bar_export_btn)
        layout.addStretch(1)

        # Live status strip
        self._top_conn_badge = QLabel("● Disconnected")
        self._top_conn_badge.setObjectName("statusPill")
        self._top_stream_badge = QLabel("● Streaming")
        self._top_stream_badge.setObjectName("statusPillConnected")
        self._top_stream_badge.setVisible(False)
        self._top_rec_badge = QLabel("● REC 00:00")
        self._top_rec_badge.setObjectName("statusPillRecording")
        self._top_rec_badge.setProperty("mono", True)
        self._top_rec_badge.setVisible(False)
        self._top_sweep_badge = QLabel("Sweeps:     0")
        self._top_sweep_badge.setObjectName("statusPillSweeps")
        self._top_sweep_badge.setProperty("mono", True)

        layout.addWidget(self._top_conn_badge)
        layout.addWidget(self._top_stream_badge)
        layout.addWidget(self._top_rec_badge)
        layout.addWidget(self._top_sweep_badge)
        return bar

    def _on_toggle_inspector(self, visible: bool) -> None:
        self._controls_scroll.setVisible(bool(visible))

    def _build_plot_toolbar(self) -> QWidget:
        toolbar = QWidget()
        toolbar.setObjectName("plotToolbar")
        layout = QHBoxLayout(toolbar)
        layout.setContentsMargins(10, 5, 10, 4)
        layout.setSpacing(6)

        self._trace_pills = SegmentedPillBar(
            [
                ("Live", "live", DARK.trace_live),
                ("Max", "max", DARK.trace_max),
                ("Avg", "avg", DARK.trace_avg),
            ],
            multi=True,
            height=30,
        )
        self._trace_pills.setMinimumWidth(198)
        self._trace_pills.set_checked("live", True)
        self._trace_pills.set_checked("max", True)
        self._trace_pills.set_checked("avg", True)
        self._chk_live = self._trace_pills.button("live")
        self._chk_max = self._trace_pills.button("max")
        self._chk_avg = self._trace_pills.button("avg")
        self._chk_live.toggled.connect(
            lambda v: (
                self._spectrum_widget.set_trace_visibility(live=v),
                self._spectrum_widget.set_cursor_trace("live") if v else None,
            )
        )
        self._chk_max.toggled.connect(
            lambda v: (
                self._spectrum_widget.set_trace_visibility(max_hold=v),
                self._spectrum_widget.set_cursor_trace("max") if v else None,
            )
        )
        self._chk_avg.toggled.connect(
            lambda v: (
                self._spectrum_widget.set_trace_visibility(average=v),
                self._spectrum_widget.set_cursor_trace("avg") if v else None,
            )
        )

        self._clear_hold_btn = QPushButton("Clear")
        self._clear_hold_btn.setObjectName("plotPillBtn")
        self._clear_hold_btn.setToolTip("Clear Max Hold, Average, and Waterfall history.")
        self._clear_hold_btn.clicked.connect(self._on_clear_max_avg_clicked)

        self._reset_zoom_btn = QPushButton("Reset Zoom")
        self._reset_zoom_btn.setObjectName("plotPillBtn")
        self._reset_zoom_btn.clicked.connect(self._spectrum_widget.reset_view_range)

        self._fit_y_btn = QPushButton("Fit")
        self._fit_y_btn.setObjectName("plotPillBtn")
        self._fit_y_btn.setToolTip("Auto-fit vertical dBm scale to visible traces.")
        self._fit_y_btn.clicked.connect(self._spectrum_widget.fit_y_range)

        self._chk_show_joins = QPushButton("Joins")
        self._chk_show_joins.setObjectName("plotPillBtn")
        self._chk_show_joins.setCheckable(True)
        self._chk_show_joins.setToolTip("Show ticks along the frequency axis at planned segment joins.")
        self._chk_show_joins.setChecked(False)
        self._chk_show_joins.toggled.connect(self._spectrum_widget.set_show_planned_joins)

        self._wf_min_spin = FocusWheelSpinBox()
        self._wf_min_spin.setProperty("mono", True)
        self._wf_min_spin.setRange(-150, -20)
        self._wf_min_spin.setSingleStep(5)
        self._wf_min_spin.setValue(-118)
        self._wf_min_spin.setSuffix(" dB")
        self._wf_min_spin.setFixedWidth(92)
        self._wf_min_spin.setToolTip("Waterfall floor level (dBm, 5 dB per step)")
        self._wf_min_spin.valueChanged.connect(self._on_waterfall_levels_changed)

        self._wf_max_spin = FocusWheelSpinBox()
        self._wf_max_spin.setProperty("mono", True)
        self._wf_max_spin.setRange(-100, 20)
        self._wf_max_spin.setSingleStep(5)
        self._wf_max_spin.setValue(-25)
        self._wf_max_spin.setSuffix(" dB")
        self._wf_max_spin.setFixedWidth(86)
        self._wf_max_spin.setToolTip("Waterfall ceiling level (dBm, 5 dB per step)")
        self._wf_max_spin.valueChanged.connect(self._on_waterfall_levels_changed)

        self._wf_auto_btn = QPushButton("Auto")
        self._wf_auto_btn.setObjectName("autoWfBtn")
        self._wf_auto_btn.setToolTip("Auto-fit waterfall contrast to current noise floor and peak.")
        self._wf_auto_btn.clicked.connect(self._on_waterfall_auto_clicked)

        self._overlays_btn = QPushButton("Overlays ▾")
        self._overlays_btn.setObjectName("plotPillBtn")
        self._overlays_btn.setToolTip("Configure US band overlays, local FCC TV stations, and T-Band warnings.")
        self._overlays_btn.clicked.connect(self._toggle_overlays_popover)

        layout.addWidget(self._trace_pills)
        layout.addWidget(self._clear_hold_btn)
        layout.addWidget(self._reset_zoom_btn)
        layout.addWidget(self._fit_y_btn)
        layout.addWidget(self._chk_show_joins)
        layout.addWidget(self._overlays_btn)
        layout.addStretch(1)
        wf_lbl = QLabel("WF")
        wf_lbl.setProperty("secondary", True)
        layout.addWidget(wf_lbl)
        layout.addWidget(self._wf_min_spin)
        layout.addWidget(self._wf_max_spin)
        layout.addWidget(self._wf_auto_btn)
        return toolbar

    def _build_connection_section(self) -> QFrame:
        card, layout = _make_section_card("DEVICE")
        form = _make_compact_form()

        self._driver_combo = _make_compact_combo()
        self._driver_combo.addItem("tinySA (USB)", "tinysa")
        self._driver_combo.addItem("RF Explorer (USB) [Untested]", "rfexplorer")
        self._driver_combo.addItem("Simulated", "simulated")
        self._driver_combo.addItem("Recorded Session Replay", "replay")
        self._driver_combo.currentIndexChanged.connect(self._on_driver_mode_changed)
        form.addRow("Source:", self._driver_combo)

        self._model_combo = _make_compact_combo()
        self._model_combo.currentIndexChanged.connect(self._on_model_combo_changed)
        self._model_row_label = QLabel("Model:")
        form.addRow(self._model_row_label, self._model_combo)

        port_row = QHBoxLayout()
        port_row.setSpacing(4)
        port_row.setContentsMargins(0, 0, 0, 0)
        self._port_combo = _make_compact_combo()
        self._port_combo.setEditable(True)
        self._refresh_ports_btn = QPushButton("Refresh")
        self._refresh_ports_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._refresh_ports_btn.clicked.connect(self._refresh_ports)
        port_row.addWidget(self._port_combo, 1)
        port_row.addWidget(self._refresh_ports_btn)
        self._port_row_widget = QWidget()
        self._port_row_widget.setObjectName("transparentRow")
        self._port_row_widget.setLayout(port_row)
        self._port_row_label = QLabel("Port:")
        form.addRow(self._port_row_label, self._port_row_widget)

        replay_row = QHBoxLayout()
        replay_row.setContentsMargins(0, 0, 0, 0)
        replay_row.setSpacing(4)
        self._replay_file_label = QLabel("No session selected")
        self._replay_file_label.setWordWrap(True)
        self._browse_replay_btn = QPushButton("Open...")
        self._browse_replay_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._browse_replay_btn.clicked.connect(self._browse_replay_file)
        replay_row.addWidget(self._replay_file_label, 1)
        replay_row.addWidget(self._browse_replay_btn)
        self._replay_row_widget = QWidget()
        self._replay_row_widget.setObjectName("transparentRow")
        self._replay_row_widget.setLayout(replay_row)
        self._replay_row_label = QLabel("Session:")
        form.addRow(self._replay_row_label, self._replay_row_widget)

        layout.addLayout(form)

        self._replay_controls = QWidget()
        self._replay_controls.setObjectName("transparentRow")
        replay_ctl_layout = QHBoxLayout(self._replay_controls)
        replay_ctl_layout.setContentsMargins(0, 0, 0, 0)
        replay_ctl_layout.setSpacing(6)
        self._replay_speed_combo = _make_compact_combo()
        for spd in (0.5, 1.0, 2.0, 5.0):
            self._replay_speed_combo.addItem(f"{spd:g}x", spd)
        self._replay_speed_combo.setCurrentIndex(1)
        self._replay_speed_combo.currentIndexChanged.connect(self._on_replay_options_changed)
        self._replay_loop_chk = QCheckBox("Loop")
        self._replay_loop_chk.setChecked(False)
        self._replay_loop_chk.toggled.connect(self._on_replay_options_changed)
        replay_ctl_layout.addWidget(QLabel("Speed:"))
        replay_ctl_layout.addWidget(self._replay_speed_combo, 1)
        replay_ctl_layout.addWidget(self._replay_loop_chk)
        self._replay_controls.setVisible(False)
        layout.addWidget(self._replay_controls)

        self._sim_overload_chk = QCheckBox("Test safety alert (-2 dBm)")
        self._sim_overload_chk.setToolTip(
            "Injects a simulated -2 dBm carrier to verify the RF input safety warning banner."
        )
        self._sim_overload_chk.setVisible(False)
        self._sim_overload_chk.toggled.connect(self._on_sim_overload_toggled)
        layout.addWidget(self._sim_overload_chk)

        self._device_info_label = QLabel("Not connected")
        self._device_info_label.setWordWrap(True)
        self._device_info_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._device_info_label.setObjectName("deviceInfoCard")
        layout.addWidget(self._device_info_label)

        dev_actions = QHBoxLayout()
        dev_actions.setContentsMargins(0, 0, 0, 0)
        dev_actions.setSpacing(4)
        self._verify_unit_btn = QPushButton("Verify this unit")
        self._verify_unit_btn.setToolTip(
            "Run the built-in 30 MHz CAL output check to verify level and frequency accuracy."
        )
        self._verify_unit_btn.clicked.connect(self._on_verify_unit_clicked)
        self._inline_diag_btn = QPushButton("Save diagnostic")
        self._inline_diag_btn.setToolTip(
            "Save a device diagnostic ZIP (version, info, raw scanraw dumps, CAL check). No user files or paths."
        )
        self._inline_diag_btn.setVisible(False)
        self._inline_diag_btn.clicked.connect(self._on_save_diagnostic_clicked)
        dev_actions.addWidget(self._verify_unit_btn, 1)
        dev_actions.addWidget(self._inline_diag_btn, 1)
        layout.addLayout(dev_actions)

        return card

    def _build_rf_settings_section(self) -> QFrame:
        card, layout = _make_section_card("RF SETTINGS")

        mode_form = _make_compact_form()
        self._scan_mode_combo = _make_compact_combo()
        self._scan_mode_combo.addItem("Normal (0.1-900 MHz)", False)
        self._scan_mode_combo.addItem("Ultra (0.1-5400 MHz)", True)
        self._scan_mode_combo.setVisible(False)
        self._scan_mode_combo.currentIndexChanged.connect(self._on_scan_mode_changed)

        self._mode_pills = SegmentedPillBar(
            [("Normal (0.1-900)", 0, None), ("Ultra (5.4 GHz)", 1, None)],
            multi=False,
            height=28,
        )
        self._mode_pills.set_current(0)
        self._mode_pills.setToolTip(
            "Normal mode: 100 kHz to 900 MHz (fundamental, best for UHF wireless mics).\n"
            "Ultra mode: 100 kHz to 5.4 GHz (harmonic mixing for 1.9 GHz DECT, 2.4 GHz and 5 GHz)."
        )
        self._mode_pills.selection_changed.connect(self._on_mode_pill_selected)
        mode_form.addRow("Mode:", self._mode_pills)

        self._preset_combo = _make_compact_combo()
        self._preset_combo.currentIndexChanged.connect(self._on_preset_selection_changed)
        mode_form.addRow("Preset:", self._preset_combo)
        layout.addLayout(mode_form)

        preset_btns = QHBoxLayout()
        preset_btns.setSpacing(4)
        self._load_preset_btn = QPushButton("Load")
        self._load_preset_btn.clicked.connect(self._on_load_preset)
        self._dup_preset_btn = QPushButton("Duplicate")
        self._dup_preset_btn.setToolTip("Create an editable copy of the selected preset in My Presets.")
        self._dup_preset_btn.clicked.connect(self._on_duplicate_preset)
        self._save_preset_btn = QPushButton("Save...")
        self._save_preset_btn.clicked.connect(self._on_save_preset)
        self._del_preset_btn = QPushButton("Delete")
        self._del_preset_btn.clicked.connect(self._on_delete_preset)
        preset_btns.addWidget(self._load_preset_btn, 1)
        preset_btns.addWidget(self._dup_preset_btn, 1)
        preset_btns.addWidget(self._save_preset_btn, 1)
        preset_btns.addWidget(self._del_preset_btn, 1)
        layout.addLayout(preset_btns)

        freq_grid = QGridLayout()
        freq_grid.setContentsMargins(0, 2, 0, 0)
        freq_grid.setHorizontalSpacing(6)
        freq_grid.setVerticalSpacing(4)

        self._start_mhz_spin = FocusWheelDoubleSpinBox(shift_step=6.0)
        self._start_mhz_spin.setProperty("mono", True)
        self._start_mhz_spin.setRange(NORMAL_MODE_MIN_HZ / 1e6, ULTRA_MODE_MAX_HZ / 1e6)
        self._start_mhz_spin.setDecimals(3)
        self._start_mhz_spin.setSingleStep(1.0)
        self._start_mhz_spin.setSuffix(" MHz")
        self._start_mhz_spin.setValue(450.0)
        self._start_mhz_spin.setToolTip(
            "Start frequency: 1 MHz per click (Shift+click or Shift+arrow for 6 MHz TV channel)."
        )
        self._start_mhz_spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._start_mhz_spin.valueChanged.connect(self._on_span_or_points_changed)

        self._stop_mhz_spin = FocusWheelDoubleSpinBox(shift_step=6.0)
        self._stop_mhz_spin.setProperty("mono", True)
        self._stop_mhz_spin.setRange(0.2, ULTRA_MODE_MAX_HZ / 1e6)
        self._stop_mhz_spin.setDecimals(3)
        self._stop_mhz_spin.setSingleStep(1.0)
        self._stop_mhz_spin.setSuffix(" MHz")
        self._stop_mhz_spin.setValue(616.0)
        self._stop_mhz_spin.setToolTip(
            "Stop frequency: 1 MHz per click (Shift+click or Shift+arrow for 6 MHz TV channel)."
        )
        self._stop_mhz_spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._stop_mhz_spin.valueChanged.connect(self._on_span_or_points_changed)

        self._points_spin = FocusWheelSpinBox()
        self._points_spin.setProperty("mono", True)
        self._points_spin.setRange(51, TINYSA4_MAX_POINTS)
        self._points_spin.setSingleStep(50)
        self._points_spin.setValue(1661)
        self._points_spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._points_spin.valueChanged.connect(self._on_span_or_points_changed)

        self._set_100k_btn = QPushButton("100k")
        self._set_100k_btn.setObjectName("compactStepBtn")
        self._set_100k_btn.setCheckable(True)
        self._set_100k_btn.setFixedWidth(38)
        self._set_100k_btn.setToolTip(
            "Lock Points to 100 kHz step (fast default UHF scan). Click again to unlock custom Points."
        )
        self._set_100k_btn.clicked.connect(lambda: self._on_step_lock_button_clicked(100_000.0))

        self._set_25k_btn = QPushButton("25k")
        self._set_25k_btn.setObjectName("compactStepBtn")
        self._set_25k_btn.setCheckable(True)
        self._set_25k_btn.setFixedWidth(34)
        self._set_25k_btn.setToolTip(
            "Lock Points to 25 kHz step (coordination quality). Click again to unlock custom Points."
        )
        self._set_25k_btn.clicked.connect(lambda: self._on_step_lock_button_clicked(25_000.0))

        pts_hdr_layout = QHBoxLayout()
        pts_hdr_layout.setContentsMargins(0, 0, 0, 0)
        pts_hdr_layout.setSpacing(3)
        pts_hdr_layout.addWidget(QLabel("Points"))
        pts_hdr_layout.addStretch(1)
        pts_hdr_layout.addWidget(self._set_100k_btn)
        pts_hdr_layout.addWidget(self._set_25k_btn)
        pts_hdr_widget = QWidget()
        pts_hdr_widget.setObjectName("transparentRow")
        pts_hdr_widget.setLayout(pts_hdr_layout)

        self._rbw_combo = _make_compact_combo()
        for rbw_khz in TINYSA4_RBW_STEPS_KHZ:
            label = f"{int(rbw_khz)} kHz" if rbw_khz.is_integer() else f"{rbw_khz:g} kHz"
            self._rbw_combo.addItem(label, rbw_khz)
        self._rbw_combo.activated.connect(self._on_rbw_manually_selected)
        self._rbw_combo.currentIndexChanged.connect(self._on_rbw_index_changed)

        self._start_label = QLabel("Start")
        self._stop_label = QLabel("Stop")
        self._center_label = QLabel("Center")
        self._span_label = QLabel("Span (fixed)")
        self._center_mhz_spin = FocusWheelDoubleSpinBox(shift_step=1.0)
        self._center_mhz_spin.setProperty("mono", True)
        self._center_mhz_spin.setRange(NORMAL_MODE_MIN_HZ / 1e6 + 1.0, ULTRA_MODE_MAX_HZ / 1e6 - 1.0)
        self._center_mhz_spin.setDecimals(3)
        self._center_mhz_spin.setSingleStep(0.1)
        self._center_mhz_spin.setSuffix(" MHz")
        self._center_mhz_spin.setValue(500.0)
        self._center_mhz_spin.setToolTip("Center frequency for fixed-span spot check.")
        self._center_mhz_spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._center_mhz_spin.valueChanged.connect(self._on_center_freq_changed)
        self._span_mhz_label = QLabel("2.000 MHz")
        self._span_mhz_label.setObjectName("compactSummaryLabel")
        self._span_mhz_label.setProperty("mono", True)
        self._span_mhz_label.setMinimumHeight(28)
        self._span_mhz_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self._center_label.setVisible(False)
        self._span_label.setVisible(False)
        self._center_mhz_spin.setVisible(False)
        self._span_mhz_label.setVisible(False)

        freq_grid.addWidget(self._start_label, 0, 0)
        freq_grid.addWidget(self._stop_label, 0, 1)
        freq_grid.addWidget(self._center_label, 0, 0)
        freq_grid.addWidget(self._span_label, 0, 1)
        freq_grid.addWidget(self._start_mhz_spin, 1, 0)
        freq_grid.addWidget(self._stop_mhz_spin, 1, 1)
        freq_grid.addWidget(self._center_mhz_spin, 1, 0)
        freq_grid.addWidget(self._span_mhz_label, 1, 1)
        freq_grid.addWidget(pts_hdr_widget, 2, 0)
        freq_grid.addWidget(QLabel("RBW (≥ step)"), 2, 1)
        freq_grid.addWidget(self._points_spin, 3, 0)
        freq_grid.addWidget(self._rbw_combo, 3, 1)
        freq_grid.setColumnStretch(0, 1)
        freq_grid.setColumnStretch(1, 1)
        layout.addLayout(freq_grid)

        self._ultra_warning_label = QLabel(
            "⚠ > 900 MHz requires Ultra mode (currently Normal). Switch Mode to Ultra to scan up to 5.4 GHz."
        )
        self._ultra_warning_label.setWordWrap(True)
        self._ultra_warning_label.setObjectName("inlineWarning")
        self._ultra_warning_label.setVisible(False)
        layout.addWidget(self._ultra_warning_label)

        self._high_input_banner = QLabel(
            "Connect antenna to HIGH input port (240-960 MHz, no spur removal)."
        )
        self._high_input_banner.setWordWrap(True)
        self._high_input_banner.setObjectName("inlineWarning")
        self._high_input_banner.setVisible(False)
        layout.addWidget(self._high_input_banner)

        self._rbw_warning_label = QLabel()
        self._rbw_warning_label.setWordWrap(True)
        self._rbw_warning_label.setObjectName("inlineWarning")
        self._rbw_warning_label.setVisible(False)
        layout.addWidget(self._rbw_warning_label)

        self._wide_narrow_hint_label = QLabel()
        self._wide_narrow_hint_label.setWordWrap(True)
        self._wide_narrow_hint_label.setObjectName("inlineHint")
        self._wide_narrow_hint_label.setVisible(False)
        layout.addWidget(self._wide_narrow_hint_label)

        self._sweep_time_warning_label = QLabel()
        self._sweep_time_warning_label.setWordWrap(True)
        self._sweep_time_warning_label.setObjectName("inlineWarning")
        self._sweep_time_warning_label.setVisible(False)
        layout.addWidget(self._sweep_time_warning_label)

        # Single compact fixed-width line combining Step, Segs, Joins, Sweep Time
        self._rf_summary_label = QLabel("-- kHz · 1 seg · 0 joins · -- s")
        self._rf_summary_label.setObjectName("compactSummaryLabel")
        self._rf_summary_label.setProperty("mono", True)
        self._rf_summary_label.setWordWrap(True)
        layout.addWidget(self._rf_summary_label)

        info_form = _make_compact_form()
        seg_row = QHBoxLayout()
        seg_row.setContentsMargins(0, 0, 0, 0)
        seg_row.setSpacing(4)
        self._seg_size_spin = FocusWheelSpinBox()
        self._seg_size_spin.setProperty("mono", True)
        self._seg_size_spin.setRange(100, 2000)
        self._seg_size_spin.setSingleStep(50)
        self._seg_size_spin.setValue(450)
        self._seg_size_spin.setSuffix(" pts")
        self._seg_size_spin.setToolTip(
            "Maximum points per segment (default 450). Scans above this split into ~2 MHz overlapping segments."
        )
        self._seg_size_spin.valueChanged.connect(self._on_rf_param_edited)
        self._test_900_btn = QPushButton("Test 900")
        self._test_900_btn.setFixedWidth(72)
        self._test_900_btn.setToolTip(
            "Empirically compare a single 900-pt sweep vs two 450-pt segments over 20 MHz."
        )
        self._test_900_btn.clicked.connect(self._on_test_900_clicked)
        seg_row.addWidget(self._seg_size_spin, 1)
        seg_row.addWidget(self._test_900_btn)
        seg_widget = QWidget()
        seg_widget.setObjectName("transparentRow")
        seg_widget.setLayout(seg_row)
        info_form.addRow("Seg Size:", seg_widget)

        self._lna_checkbox = ToggleSwitch("Built-in LNA (default OFF)")
        self._lna_checkbox.setChecked(False)
        self._lna_checkbox.setToolTip(
            "Built-in LNA (+16-20 dB sensitivity). Mutually exclusive with internal attenuator; "
            "keep OFF near strong RF or amplified antenna distribution outputs."
        )
        self._lna_checkbox.toggled.connect(self._on_lna_toggled)
        info_form.addRow("Preamp:", self._lna_checkbox)

        self._atten_combo = _make_compact_combo()
        self._atten_combo.addItem("Auto (unlocked)", None)
        for db in range(0, 32):
            self._atten_combo.addItem(f"{db} dB (fixed)", db)
        self._atten_combo.setCurrentIndex(1)  # Default fixed 0 dB
        self._atten_combo.setToolTip(
            "Internal step attenuator (fixed dB recommended; Auto is locked to fixed dB during recording)."
        )
        self._atten_combo.currentIndexChanged.connect(lambda _: self._mark_settings_dirty())
        info_form.addRow("Atten:", self._atten_combo)

        self._offset_db_spin = FocusWheelDoubleSpinBox()
        self._offset_db_spin.setProperty("mono", True)
        self._offset_db_spin.setRange(-40.0, 40.0)
        self._offset_db_spin.setDecimals(1)
        self._offset_db_spin.setSingleStep(0.5)
        self._offset_db_spin.setValue(0.0)
        self._offset_db_spin.setSuffix(" dB")
        self._offset_db_spin.setToolTip(
            "Software cable/pad/amp offset added to all displayed and exported dBm readings "
            "(+ for cable/inline pad loss, - for active amp gain). Hardware safety still checks raw SMA input."
        )
        self._offset_db_spin.valueChanged.connect(lambda _: self._mark_settings_dirty())
        info_form.addRow("Offset:", self._offset_db_spin)
        layout.addLayout(info_form)

        self._apply_settings_btn = QPushButton("Apply RF Settings")
        self._apply_settings_btn.setProperty("primary", True)
        self._apply_settings_btn.clicked.connect(self._on_apply_settings_clicked)
        layout.addWidget(self._apply_settings_btn)

        return card

    def _build_overlays_popover(self) -> None:
        """Create the floating Overlays popover containing US bands, ZIP lookup, TV, and T-Band controls."""
        pop = QFrame(self, Qt.WindowType.Popup)
        pop.setObjectName("overlaysPopover")
        pop.setMinimumWidth(380)
        layout = QVBoxLayout(pop)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        header = QLabel("RF OVERLAYS (TV, T-BAND, US BANDS)")
        header.setObjectName("sectionHeader")
        layout.addWidget(header)

        self._chk_us_bands = ToggleSwitch("US Spectrum Bands (0.1-5400 MHz)")
        self._chk_us_bands.setChecked(False)
        self._chk_us_bands.toggled.connect(self._spectrum_widget.set_show_us_bands)
        layout.addWidget(self._chk_us_bands)

        zip_row = QHBoxLayout()
        zip_row.setSpacing(5)
        self._zip_edit = QLineEdit()
        self._zip_edit.setPlaceholderText("ZIP (e.g. 10001)")
        self._zip_edit.setMaxLength(5)
        self._zip_edit.setMinimumWidth(90)
        self._zip_edit.returnPressed.connect(lambda: self._start_overlay_lookup(force_refresh=False))

        self._radius_spin = FocusWheelSpinBox()
        self._radius_spin.setProperty("mono", True)
        self._radius_spin.setRange(5, 150)
        self._radius_spin.setSingleStep(5)
        self._radius_spin.setValue(50)
        self._radius_spin.setSuffix(" mi")
        self._radius_spin.setFixedWidth(82)

        self._lookup_tv_btn = QPushButton("Lookup")
        self._lookup_tv_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._lookup_tv_btn.clicked.connect(lambda: self._start_overlay_lookup(force_refresh=False))

        self._refresh_tv_btn = QPushButton("↻")
        self._refresh_tv_btn.setFixedWidth(28)
        self._refresh_tv_btn.setToolTip("Force refresh from FCC (bypass local offline cache)")
        self._refresh_tv_btn.clicked.connect(lambda: self._start_overlay_lookup(force_refresh=True))

        zip_row.addWidget(self._zip_edit, 1)
        zip_row.addWidget(self._radius_spin)
        zip_row.addWidget(self._lookup_tv_btn)
        zip_row.addWidget(self._refresh_tv_btn)
        layout.addLayout(zip_row)

        self._chk_detected_tv = ToggleSwitch("TV channels detected in this scan")
        self._chk_detected_tv.setChecked(True)
        self._chk_detected_tv.toggled.connect(self._spectrum_widget.set_show_detected_tv)
        layout.addWidget(self._chk_detected_tv)

        self._chk_tv_overlay = ToggleSwitch("FCC TV database")
        self._chk_tv_overlay.setChecked(True)
        self._chk_tv_overlay.toggled.connect(self._spectrum_widget.set_show_tv_stations)
        layout.addWidget(self._chk_tv_overlay)

        self._chk_lptv = ToggleSwitch("Include LPTV")
        self._chk_lptv.setChecked(False)
        self._chk_lptv.toggled.connect(self._on_include_lptv_toggled)
        lptv_row = QHBoxLayout()
        lptv_row.setContentsMargins(20, 0, 0, 0)
        lptv_row.addWidget(self._chk_lptv)
        layout.addLayout(lptv_row)

        self._chk_tband = ToggleSwitch("Public Safety T-Band (Ch 14-20)")
        self._chk_tband.setChecked(True)
        self._chk_tband.toggled.connect(self._spectrum_widget.set_show_tband)
        layout.addWidget(self._chk_tband)

        self._chk_internal_spurs = ToggleSwitch("Internal Spurs (0 mapped)")
        self._chk_internal_spurs.setChecked(True)
        self._chk_internal_spurs.toggled.connect(self._spectrum_widget.set_show_internal_spurs)
        layout.addWidget(self._chk_internal_spurs)

        self._overlay_status_text = _SelectableStatusLabel(
            "Enter a 5-digit US ZIP to load local FCC TV & T-Band data."
        )
        self._overlay_status_text.setObjectName("overlayStatusBox")
        layout.addWidget(self._overlay_status_text)

        self._tband_warning_label = QLabel()
        self._tband_warning_label.setWordWrap(True)
        self._tband_warning_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._tband_warning_label.setObjectName("inlineWarning")
        self._tband_warning_label.setVisible(False)
        layout.addWidget(self._tband_warning_label)

        pop.setStyleSheet(OVERLAYS_POPOVER_STYLESHEET)
        self._overlays_popover = pop

    def _resize_overlays_popover(self) -> None:
        self._overlays_popover.layout().activate()
        self._overlays_popover.adjustSize()
        if self._overlays_popover.isVisible():
            btn_rect = self._overlays_btn.rect()
            below_right = self._overlays_btn.mapToGlobal(QPoint(btn_rect.width(), btn_rect.height() + 4))
            x = max(8, below_right.x() - self._overlays_popover.width())
            self._overlays_popover.move(x, below_right.y())

    def _toggle_overlays_popover(self) -> None:
        if self._overlays_popover.isVisible():
            self._overlays_popover.hide()
            return
        self._overlays_popover.adjustSize()
        btn_rect = self._overlays_btn.rect()
        below_right = self._overlays_btn.mapToGlobal(QPoint(btn_rect.width(), btn_rect.height() + 4))
        x = max(8, below_right.x() - self._overlays_popover.width())
        y = below_right.y()
        self._overlays_popover.move(x, y)
        self._overlays_popover.show()
        self._overlays_popover.raise_()

    def _apply_stylesheet(self) -> None:
        self.setStyleSheet(MAIN_WINDOW_SHELL_STYLESHEET)
        self._central_root.setStyleSheet(MAIN_WINDOW_STYLESHEET)
        self._status_bar_widget.setStyleSheet(STATUS_BAR_STYLESHEET)

    # ------------------------------------------------------------------ Helpers

    def _current_driver_mode(self) -> str:
        return str(self._driver_combo.currentData())

    def _is_streaming(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _is_recording(self) -> bool:
        return self._recorder is not None and self._recorder.is_open

    def _is_segment_testing(self) -> bool:
        return self._seg_test_worker is not None and self._seg_test_worker.isRunning()

    def _is_ultra_mode_selected(self) -> bool:
        return bool(self._scan_mode_combo.currentData())

    def _set_settings_dirty(self, dirty: bool) -> None:
        self._settings_dirty = bool(dirty)
        self._apply_settings_btn.setText("Apply RF Settings *" if self._settings_dirty else "Apply RF Settings")
        self._apply_settings_btn.setObjectName("dirtyApplyBtn" if self._settings_dirty else "")
        _repolish(self._apply_settings_btn)

    def _mark_settings_dirty(self) -> None:
        if self._driver is not None and self._driver.is_connected and self._current_driver_mode() != "replay":
            self._set_settings_dirty(True)

    def _persist_prefs(self, **changes: object) -> None:
        cur = self._export_prefs_store.prefs
        updated = ExportPreferences(
            last_format=changes.get("last_format", cur.last_format),  # type: ignore[arg-type]
            last_trace=changes.get("last_trace", cur.last_trace),  # type: ignore[arg-type]
            write_sidecar=bool(changes.get("write_sidecar", cur.write_sidecar)),
            last_label=str(changes.get("last_label", cur.last_label)),
            last_antenna=str(changes.get("last_antenna", cur.last_antenna)),
            last_location=str(changes.get("last_location", cur.last_location)),
            last_duration_s=changes.get("last_duration_s", cur.last_duration_s),  # type: ignore[arg-type]
            plot_split_ratio=float(changes.get("plot_split_ratio", cur.plot_split_ratio)),  # type: ignore[arg-type]
            format_by_preset=changes.get("format_by_preset", cur.format_by_preset),  # type: ignore[arg-type]
            signal_threshold_db=float(changes.get("signal_threshold_db", cur.signal_threshold_db)),  # type: ignore[arg-type]
            include_waterfall_in_pdf=bool(changes.get("include_waterfall_in_pdf", cur.include_waterfall_in_pdf)),
        )
        self._export_prefs_store.save(updated)

    def _on_plot_split_changed(self, ratio: float) -> None:
        self._persist_prefs(plot_split_ratio=ratio)

    def _reset_session_state(self) -> None:
        self._captured_sweeps.clear()
        self._total_sweep_count = 0
        self._session_recording_path = None
        self._session_preset = None
        self._last_measured_sweep_s = None
        self._recent_sweep_times.clear()
        self._spectrum_widget.reset_traces()
        self._spectrum_widget.set_detected_tv_channels([])
        self._safety_banner.setVisible(False)
        self._overlap_banner.setVisible(False)
        self._sanity_panel.clear()
        self._status_sweep.setText("Sweeps: 0")
        self._status_time.setText("Measured: --")
        self._update_rf_summary_line()
        self._update_top_status_strip()

    def _build_menus(self) -> None:
        menu_bar = self.menuBar()
        device_menu = menu_bar.addMenu("Device")

        self._action_verify_unit = QAction("Verify this unit...", self)
        self._action_verify_unit.triggered.connect(self._on_verify_unit_clicked)
        device_menu.addAction(self._action_verify_unit)

        self._action_compare_ref = QAction("Compare with reference scan...", self)
        self._action_compare_ref.triggered.connect(self._on_compare_reference_clicked)
        device_menu.addAction(self._action_compare_ref)

        self._action_rfe_integrity = QAction("Run RF Explorer integrity checks", self, checkable=True)
        self._action_rfe_integrity.setChecked(False)
        self._action_rfe_integrity.toggled.connect(self._on_rfe_integrity_toggled)
        device_menu.addAction(self._action_rfe_integrity)

        override_menu = device_menu.addMenu("Model Override")
        self._override_group = QActionGroup(self)
        self._override_group.setExclusive(True)
        self._override_actions: dict[TinySAModel | None, QAction] = {}
        auto_act = QAction("Auto-detect", self, checkable=True)
        auto_act.setChecked(True)
        auto_act.triggered.connect(lambda: self._set_model_override(None))
        self._override_group.addAction(auto_act)
        override_menu.addAction(auto_act)
        self._override_actions[None] = auto_act
        for m in SUPPORTED_HARDWARE_MODELS:
            prof = get_tinysa_profile(m)
            act = QAction(prof.display_name, self, checkable=True)
            act.triggered.connect(lambda _checked=False, mdl=m: self._set_model_override(mdl))
            self._override_group.addAction(act)
            override_menu.addAction(act)
            self._override_actions[m] = act

        device_menu.addSeparator()
        self._action_disconnect = QAction("Disconnect", self)
        self._action_disconnect.triggered.connect(self._on_disconnect_clicked)
        device_menu.addAction(self._action_disconnect)

        help_menu = menu_bar.addMenu("Help")
        self._action_good_scans = QAction("Getting Good Scans...", self)
        self._action_good_scans.triggered.connect(self._on_getting_good_scans_clicked)
        help_menu.addAction(self._action_good_scans)

        self._action_report_issue = QAction("Report an Issue...", self)
        self._action_report_issue.triggered.connect(self._on_report_issue_clicked)
        help_menu.addAction(self._action_report_issue)

        self._action_open_logs = QAction("Open Log Folder", self)
        self._action_open_logs.triggered.connect(self._on_open_log_folder_clicked)
        help_menu.addAction(self._action_open_logs)

        self._action_save_diagnostic = QAction("Save device diagnostic...", self)
        self._action_save_diagnostic.triggered.connect(self._on_save_diagnostic_clicked)
        help_menu.addAction(self._action_save_diagnostic)
        help_menu.addSeparator()
        self._action_about = QAction(f"About {APP_NAME}...", self)
        self._action_about.triggered.connect(self._on_about_clicked)
        help_menu.addAction(self._action_about)

    def _on_getting_good_scans_clicked(self) -> None:
        dlg = GettingGoodScansDialog(self)
        dlg.exec()

    def _on_report_issue_clicked(self) -> None:
        dlg = ReportIssueDialog(
            self,
            on_save_diagnostic=self._on_save_diagnostic_clicked,
        )
        dlg.exec()

    def _on_open_log_folder_clicked(self) -> None:
        reveal_in_file_manager(get_log_dir())

    def _on_about_clicked(self) -> None:
        dlg = AboutPedestalDialog(self)
        dlg.exec()

    def _populate_model_combo(self) -> None:
        mode = self._current_driver_mode()
        self._model_combo.blockSignals(True)
        try:
            self._model_combo.clear()
            if mode == "simulated":
                for mdl in ALL_SIMULATED_MODELS:
                    prof = get_tinysa_profile(mdl)
                    suffix = " (sim)" if mdl == TinySAModel.BASIC else ""
                    self._model_combo.addItem(f"{prof.display_name}{suffix}", mdl.value)
                for rfe_mdl in ALL_SIMULATED_RFE_MODELS:
                    rprof = get_rfe_profile(rfe_mdl)
                    self._model_combo.addItem(f"{rprof.display_name} (sim)", rfe_mdl.value)
                target_val = self._active_profile.model.value
                idx = self._model_combo.findData(target_val)
                self._model_combo.setCurrentIndex(idx if idx >= 0 else 0)
            elif mode == "tinysa":
                self._model_combo.addItem("Auto-detect", None)
                for mdl in SUPPORTED_HARDWARE_MODELS:
                    prof = get_tinysa_profile(mdl)
                    self._model_combo.addItem(prof.display_name, mdl.value)
                target_val = None if self._model_override is None else self._model_override.value
                idx = self._model_combo.findData(target_val)
                self._model_combo.setCurrentIndex(idx if idx >= 0 else 0)
            elif mode == "rfexplorer":
                self._model_combo.addItem("Auto-detect", None)
                for rfe_mdl in SUPPORTED_RFE_MODELS:
                    rprof = get_rfe_profile(rfe_mdl)
                    self._model_combo.addItem(rprof.display_name, rfe_mdl.value)
                target_val = None if self._rfe_model_override is None else self._rfe_model_override.value
                idx = self._model_combo.findData(target_val)
                self._model_combo.setCurrentIndex(idx if idx >= 0 else 0)
        finally:
            self._model_combo.blockSignals(False)

    def _set_model_override(self, model: TinySAModel | None) -> None:
        self._model_override = model
        act = self._override_actions.get(model)
        if act is not None:
            act.setChecked(True)
        if isinstance(self._driver, TinySADriver):
            self._driver.set_model_override(model)
            self._active_profile = self._driver.profile
            if self._driver.is_connected:
                self._device_info = self._driver.identify()
        elif model is not None:
            self._active_profile = get_tinysa_profile(model)
        else:
            self._active_profile = get_tinysa_profile(TinySAModel.ULTRA_PLUS_ZS406)
        if self._current_driver_mode() == "tinysa":
            self._populate_model_combo()
        self._apply_capabilities_to_ui()
        self._refresh_device_info_label()
        self._update_controls_state()

    def _on_model_combo_changed(self) -> None:
        mode = self._current_driver_mode()
        raw_val = self._model_combo.currentData()
        if mode == "simulated":
            if raw_val is None:
                return
            raw_str = str(raw_val)
            if raw_str.startswith("rfe_"):
                mdl: TinySAModel | RFExplorerModel = RFExplorerModel(raw_str)
                self._active_profile = get_rfe_profile(mdl)
            else:
                mdl = TinySAModel(raw_str)
                self._active_profile = get_tinysa_profile(mdl)
            if isinstance(self._driver, SimulatedDriver):
                self._device_info = self._driver.set_model(mdl)
            self._seg_size_spin.blockSignals(True)
            self._seg_size_spin.setValue(self._active_profile.default_segment_size)
            self._seg_size_spin.blockSignals(False)
            self._apply_capabilities_to_ui()
            self._refresh_device_info_label()
            self._update_controls_state()
        elif mode == "tinysa":
            mdl_opt = None if raw_val is None else TinySAModel(str(raw_val))
            self._set_model_override(mdl_opt)
        elif mode == "rfexplorer":
            rfe_opt = None if raw_val is None else RFExplorerModel(str(raw_val))
            self._rfe_model_override = rfe_opt
            if isinstance(self._driver, RFExplorerDriver):
                self._driver.set_model_override(rfe_opt)
                self._active_profile = self._driver.profile
                if self._driver.is_connected:
                    self._device_info = self._driver.identify()
            elif rfe_opt is not None:
                self._active_profile = get_rfe_profile(rfe_opt)
            else:
                self._active_profile = get_rfe_profile(RFExplorerModel.WSUB1G)
            self._apply_capabilities_to_ui()
            self._refresh_device_info_label()
            self._update_controls_state()

    def _apply_capabilities_to_ui(self) -> None:
        """Update Mode labels, RBW steps, preset enabled states, and bounds from active profile."""
        caps = (
            self._driver.get_capabilities()
            if (self._driver is not None and self._driver.is_connected and self._current_driver_mode() != "replay")
            else self._active_profile.to_capabilities(simulated=(self._current_driver_mode() == "simulated"))
        )
        profile = self._active_profile
        self._spectrum_widget.set_max_safe_input_dbm(caps.max_safe_input_dbm, caps.model_name)

        # Update Mode dropdown labels dynamically
        prev_ultra = self._is_ultra_mode_selected()
        self._scan_mode_combo.blockSignals(True)
        try:
            self._scan_mode_combo.clear()
            if caps.supports_high_input and caps.high_input_min_hz and caps.high_input_max_hz:
                self._scan_mode_combo.addItem(
                    f"{caps.dual_port_main_label} (0.1-{caps.normal_max_freq_hz // 1_000_000} MHz)", False
                )
                self._scan_mode_combo.addItem(
                    f"{caps.dual_port_high_label} ({caps.high_input_min_hz // 1_000_000}-{caps.high_input_max_hz // 1_000_000} MHz)",
                    True,
                )
                use_high = self._stop_mhz_spin.value() > (caps.normal_max_freq_hz / 1e6)
                self._scan_mode_combo.setCurrentIndex(1 if use_high else 0)
                if hasattr(self, "_mode_pills"):
                    self._mode_pills.set_label(0, caps.dual_port_main_label)
                    self._mode_pills.set_label(1, caps.dual_port_high_label)
                    self._mode_pills.button(1).setVisible(True)
                    self._mode_pills.set_current(1 if use_high else 0)
            else:
                self._scan_mode_combo.addItem(
                    f"Normal (0.1-{caps.normal_max_freq_hz // 1_000_000} MHz)", False
                )
                if caps.supports_ultra:
                    self._scan_mode_combo.addItem(
                        f"Ultra (0.1-{int(round(caps.max_freq_hz / 1e6))} MHz)", True
                    )
                    self._scan_mode_combo.setCurrentIndex(1 if prev_ultra else 0)
                    if hasattr(self, "_mode_pills"):
                        self._mode_pills.set_label(
                            0, f"Normal (0.1-{caps.normal_max_freq_hz // 1_000_000})"
                        )
                        self._mode_pills.set_label(
                            1, f"Ultra ({caps.max_freq_hz / 1e9:.1f} GHz)"
                        )
                        self._mode_pills.button(1).setVisible(True)
                        self._mode_pills.set_current(1 if prev_ultra else 0)
                else:
                    self._scan_mode_combo.setCurrentIndex(0)
                    if hasattr(self, "_mode_pills"):
                        self._mode_pills.set_label(
                            0, f"Normal (0.1-{caps.normal_max_freq_hz // 1_000_000})"
                        )
                        self._mode_pills.button(1).setVisible(False)
                        self._mode_pills.set_current(0)
        finally:
            self._scan_mode_combo.blockSignals(False)

        # Update RBW dropdown steps dynamically
        prev_rbw = self._rbw_combo.currentData()
        self._suppress_rbw_sync = True
        try:
            self._rbw_combo.clear()
            for rbw_khz in caps.rbw_options_khz:
                label = f"{int(rbw_khz)} kHz" if float(rbw_khz).is_integer() else f"{rbw_khz:g} kHz"
                self._rbw_combo.addItem(label, float(rbw_khz))
            if prev_rbw is not None:
                idx = self._rbw_combo.findData(float(prev_rbw))
                if idx >= 0:
                    self._rbw_combo.setCurrentIndex(idx)
                else:
                    # Pick nearest allowed RBW >= previous value
                    above = [r for r in caps.rbw_options_khz if r >= float(prev_rbw)]
                    fallback = above[0] if above else caps.rbw_options_khz[-1]
                    fb_idx = self._rbw_combo.findData(float(fallback))
                    if fb_idx >= 0:
                        self._rbw_combo.setCurrentIndex(fb_idx)
        finally:
            self._suppress_rbw_sync = False

        if not caps.supports_lna and self._lna_checkbox.isChecked():
            self._lna_checkbox.setChecked(False)

        # Update Attenuator dropdown options (continuous dB vs discrete RF Explorer values)
        prev_atten = self._atten_combo.currentData()
        self._atten_combo.blockSignals(True)
        try:
            self._atten_combo.clear()
            if caps.attenuation_options_db is not None:
                if not caps.attenuation_options_db:
                    self._atten_combo.addItem("None (no attenuator)", None)
                else:
                    for db in caps.attenuation_options_db:
                        label = f"{db} dB (Direct)" if db == 0 else f"-{db} dB (fixed)"
                        self._atten_combo.addItem(label, int(db))
                    idx = self._atten_combo.findData(prev_atten)
                    self._atten_combo.setCurrentIndex(idx if idx >= 0 else 0)
            else:
                self._atten_combo.addItem("Auto (unlocked)", None)
                for db in range(caps.attenuation_min_db, caps.attenuation_max_db + 1):
                    self._atten_combo.addItem(f"{db} dB (fixed)", db)
                idx = self._atten_combo.findData(prev_atten)
                self._atten_combo.setCurrentIndex(idx if idx >= 0 else 1)
        finally:
            self._atten_combo.blockSignals(False)

        # Clamp segment size ceiling for classic 112-point RF Explorer models
        if caps.device_family == "rfexplorer":
            self._seg_size_spin.blockSignals(True)
            self._seg_size_spin.setRange(112, max(112, caps.max_points_per_sweep))
            if self._seg_size_spin.value() > caps.max_points_per_sweep:
                self._seg_size_spin.setValue(caps.default_points)
            self._seg_size_spin.blockSignals(False)
        else:
            self._seg_size_spin.blockSignals(True)
            self._seg_size_spin.setRange(100, 2000)
            self._seg_size_spin.blockSignals(False)

        # Hide CAL verification button & action for devices without a CAL output
        self._verify_unit_btn.setVisible(caps.supports_cal_verification)
        self._action_verify_unit.setVisible(caps.supports_cal_verification)

        # Gate presets in dropdown based on active profile capabilities
        ultra_selected = bool(self._is_ultra_mode_selected()) and caps.supports_ultra
        model = self._preset_combo.model()
        if isinstance(model, QStandardItemModel):
            for row in range(model.rowCount()):
                item = model.item(row)
                if item is None:
                    continue
                preset = item.data(Qt.ItemDataRole.UserRole)
                if not isinstance(preset, ScanPreset):
                    continue
                reason = profile.preset_incompatibility_reason(preset, ultra_mode=ultra_selected)
                if reason:
                    item.setEnabled(False)
                    item.setSelectable(False)
                    base_tip = preset.description or preset.name
                    item.setToolTip(f"{base_tip}\nUnavailable: {reason}.")
                else:
                    item.setEnabled(True)
                    item.setSelectable(True)
                    item.setToolTip(preset.description or preset.name)

        self._sync_hardware_bounds_to_mode()
        self._update_rbw_and_step_display()

    def _refresh_device_info_label(self) -> None:
        if self._unsupported_probe is not None:
            self._device_info_label.setText(str(self._unsupported_probe))
            self._device_info_label.setToolTip(self._unsupported_probe.info_text)
            self._inline_diag_btn.setVisible(True)
            return
        if self._device_info is None:
            self._device_info_label.setText("Not connected")
            self._device_info_label.setToolTip("")
            self._inline_diag_btn.setVisible(False)
            return

        info = self._device_info
        if info.device_family == "rfexplorer":
            lines = [
                f"{info.model}",
                f"FW: {info.firmware_version}  |  Reference compare in Device menu",
                "Untested hardware profile (save diagnostic to help verify).",
                "Use a DC block when connecting to antenna distribution outputs that may carry bias power.",
            ]
            if isinstance(self._driver, RFExplorerDriver) and self._driver.used_conservative_fallback:
                lines.append("Unrecognized RF Explorer variant; using conservative WSUB1G limits.")
            self._device_info_label.setText("\n".join(lines))
            self._device_info_label.setToolTip(info.hardware_info)
            self._inline_diag_btn.setVisible(True)
            return

        ver = self._verification_store.get(info.device_id, info.model_id, info.firmware_version)
        self._last_verification = ver
        ver_line = "Verified on this unit" if (ver is not None and ver.passed) else "Not verified"
        lines = [
            f"{info.model}",
            f"FW: {info.firmware_version}  |  {ver_line}",
        ]
        if not info.tested:
            lines.append("Untested hardware profile (run Verify or save diagnostic).")
        elif isinstance(self._driver, TinySADriver) and self._driver.used_conservative_fallback:
            lines.append("Unrecognized tinySA4 variant; using conservative ZS405 limits.")
        self._device_info_label.setText("\n".join(lines))
        self._device_info_label.setToolTip(info.hardware_info)
        self._inline_diag_btn.setVisible(not info.tested)

    def _current_verification_dict(self) -> dict[str, object] | None:
        if self._device_info is None:
            return None
        ver = self._verification_store.get(
            self._device_info.device_id,
            self._device_info.model_id,
            self._device_info.firmware_version,
        )
        return ver.to_dict() if ver is not None else None

    def _populate_presets(self, select_name: str | None = None) -> None:
        self._preset_combo.blockSignals(True)
        try:
            model = QStandardItemModel(self._preset_combo)
            self._preset_combo.setModel(model)
            header_font = QFont(self._preset_combo.font())
            header_font.setBold(True)
            select_row = -1
            first_preset_row = -1

            for category_name, presets in self._preset_store.presets_by_category():
                hdr = QStandardItem(category_name)
                hdr.setEnabled(False)
                hdr.setSelectable(False)
                hdr.setFont(header_font)
                model.appendRow(hdr)
                for preset in presets:
                    row_idx = model.rowCount()
                    if first_preset_row < 0:
                        first_preset_row = row_idx
                    item = QStandardItem(f"  {preset.name}")
                    item.setData(preset, Qt.ItemDataRole.UserRole)
                    item.setToolTip(preset.description or preset.name)
                    model.appendRow(item)
                    if select_name and preset.name == select_name:
                        select_row = row_idx

            if select_row >= 0:
                self._preset_combo.setCurrentIndex(select_row)
            elif first_preset_row >= 0:
                self._preset_combo.setCurrentIndex(first_preset_row)
        finally:
            self._preset_combo.blockSignals(False)

        cur = self._preset_combo.currentData()
        if isinstance(cur, ScanPreset):
            self._preset_combo.setToolTip(cur.description or cur.name)

    def _set_center_span_mode(
        self,
        enabled: bool,
        *,
        center_mhz: float = 500.0,
        span_mhz: float = 2.0,
    ) -> None:
        self._center_span_active = bool(enabled)
        self._fixed_span_mhz = max(0.2, float(span_mhz))
        self._start_label.setVisible(not enabled)
        self._stop_label.setVisible(not enabled)
        self._start_mhz_spin.setVisible(not enabled)
        self._stop_mhz_spin.setVisible(not enabled)
        self._center_label.setVisible(enabled)
        self._span_label.setVisible(enabled)
        self._center_mhz_spin.setVisible(enabled)
        self._span_mhz_label.setVisible(enabled)
        if enabled:
            self._span_mhz_label.setText(f"{self._fixed_span_mhz:.3f} MHz")
            self._center_mhz_spin.blockSignals(True)
            self._center_mhz_spin.setValue(float(center_mhz))
            self._center_mhz_spin.blockSignals(False)

    def _on_center_freq_changed(self) -> None:
        if not self._center_span_active:
            return
        center = float(self._center_mhz_spin.value())
        half = 0.5 * self._fixed_span_mhz
        start_mhz = max(NORMAL_MODE_MIN_HZ / 1e6, center - half)
        stop_mhz = min(ULTRA_MODE_MAX_HZ / 1e6, center + half)
        self._start_mhz_spin.blockSignals(True)
        self._stop_mhz_spin.blockSignals(True)
        self._start_mhz_spin.setValue(round(start_mhz, 3))
        self._stop_mhz_spin.setValue(round(stop_mhz, 3))
        self._start_mhz_spin.blockSignals(False)
        self._stop_mhz_spin.blockSignals(False)
        if len(self._captured_sweeps) == 0 and stop_mhz > start_mhz:
            self._spectrum_widget.set_frequency_range(start_mhz, stop_mhz)
        self._update_rbw_and_step_display()
        self._mark_settings_dirty()

    def _build_sanity_panel(self) -> SanityCheckPanel:
        self._sanity_panel = SanityCheckPanel()
        self._boundary_table = self._sanity_panel.table
        return self._sanity_panel

    def _apply_preset(self, preset: ScanPreset) -> None:
        self._active_preset = preset
        mode_idx = self._scan_mode_combo.findData(bool(preset.ultra_mode))
        if mode_idx >= 0:
            self._scan_mode_combo.setCurrentIndex(mode_idx)
        self._sync_hardware_bounds_to_mode()

        if preset.center_span_mode:
            span = float(preset.fixed_span_mhz or (preset.stop_mhz - preset.start_mhz))
            center = float(preset.default_center_mhz or 0.5 * (preset.start_mhz + preset.stop_mhz))
            start_val = round(center - 0.5 * span, 3)
            stop_val = round(center + 0.5 * span, 3)
            self._set_center_span_mode(True, center_mhz=center, span_mhz=span)
        else:
            start_val = preset.start_mhz
            stop_val = preset.stop_mhz
            self._set_center_span_mode(False)

        self._start_mhz_spin.blockSignals(True)
        self._stop_mhz_spin.blockSignals(True)
        self._points_spin.blockSignals(True)
        self._start_mhz_spin.setValue(start_val)
        self._stop_mhz_spin.setValue(stop_val)
        self._points_spin.setValue(preset.points)
        self._start_mhz_spin.blockSignals(False)
        self._stop_mhz_spin.blockSignals(False)
        self._points_spin.blockSignals(False)

        start_hz = int(round(start_val * 1e6))
        stop_hz = int(round(stop_val * 1e6))
        if stop_hz > start_hz and preset.points == points_for_step(start_hz, stop_hz, 100_000.0):
            self._locked_step_hz = 100_000.0
        elif stop_hz > start_hz and preset.points == points_for_step(start_hz, stop_hz, 25_000.0):
            self._locked_step_hz = 25_000.0
        else:
            self._locked_step_hz = None

        step_khz = ((stop_val - start_val) * 1e3) / max(1, preset.points - 1)
        if preset.rbw_khz is None:
            target_rbw = rbw_for_step(step_khz)
            self._rbw_manual_override = False
        else:
            target_rbw = float(preset.rbw_khz)
            self._rbw_manual_override = abs(target_rbw - rbw_for_step(step_khz)) > 1e-6
        self._select_rbw_value(target_rbw)

        self._lna_checkbox.setChecked(preset.lna)
        if not preset.lna:
            att_idx = self._atten_combo.findData(
                0 if preset.attenuation_db is None else preset.attenuation_db
            )
            self._atten_combo.setCurrentIndex(att_idx if att_idx >= 0 else 1)

        # Apply preset default overlays and channel plan
        has_tv_grid = bool(preset.channel_grids)
        self._chk_detected_tv.setChecked(has_tv_grid)
        self._spectrum_widget.set_show_detected_tv(has_tv_grid)
        if not has_tv_grid and len(self._captured_sweeps) == 0:
            self._spectrum_widget.set_detected_tv_channels([])
        self._chk_tv_overlay.setChecked(bool(preset.default_tv_overlay))
        self._chk_tband.setChecked(bool(preset.default_tband_overlay))
        self._spectrum_widget.set_channel_plan(preset.channel_plan)

        # Select this preset in the grouped dropdown if present
        for row in range(self._preset_combo.count()):
            data = self._preset_combo.itemData(row, Qt.ItemDataRole.UserRole)
            if isinstance(data, ScanPreset) and data.name == preset.name:
                self._preset_combo.blockSignals(True)
                self._preset_combo.setCurrentIndex(row)
                self._preset_combo.blockSignals(False)
                break

        if len(self._captured_sweeps) == 0 and stop_val > start_val:
            self._spectrum_widget.set_frequency_range(start_val, stop_val)
        self._preset_combo.setToolTip(preset.description or preset.name)
        self._sync_step_lock_ui()
        self._update_rbw_and_step_display()
        self._mark_settings_dirty()

    def _select_rbw_value(self, rbw_khz: float) -> None:
        self._suppress_rbw_sync = True
        try:
            idx = self._rbw_combo.findData(float(rbw_khz))
            if idx >= 0:
                self._rbw_combo.setCurrentIndex(idx)
        finally:
            self._suppress_rbw_sync = False

    def _sync_hardware_bounds_to_mode(self) -> None:
        ultra = self._is_ultra_mode_selected()
        if self._driver is not None and self._driver.is_connected:
            caps = self._driver.get_capabilities()
            min_mhz = caps.min_freq_hz / 1e6
            if caps.supports_high_input and caps.high_input_max_hz is not None:
                max_mhz = (caps.high_input_max_hz if ultra else caps.normal_max_freq_hz) / 1e6
            else:
                max_mhz = (caps.max_freq_hz if ultra else caps.normal_max_freq_hz) / 1e6
        else:
            caps = self._active_profile.to_capabilities()
            min_mhz = caps.min_freq_hz / 1e6
            if caps.supports_high_input and caps.high_input_max_hz is not None:
                max_mhz = (caps.high_input_max_hz if ultra else caps.normal_max_freq_hz) / 1e6
            else:
                max_mhz = (caps.max_freq_hz if ultra else caps.normal_max_freq_hz) / 1e6
        self._spectrum_widget.set_hardware_bounds(min_mhz, max_mhz)

    def _refresh_ports(self) -> None:
        current = self._port_combo.currentText().strip()
        self._port_combo.clear()
        if self._current_driver_mode() == "rfexplorer":
            rfe_ports = discover_rfe_ports(include_usbserial_fallback=True)
            for p in rfe_ports:
                tag = "[CP210x]" if p.vid_pid_match else "[serial]"
                label = f"{p.device}  {tag} {p.description}".strip()
                self._port_combo.addItem(label, p.device)
            if not rfe_ports:
                self._port_combo.addItem("No RF Explorer detected (click Refresh)", "")
            elif current:
                idx = self._port_combo.findText(current)
                if idx >= 0:
                    self._port_combo.setCurrentIndex(idx)
            return
        ports = discover_tinysa_ports(include_usbmodem_fallback=True)
        for p in ports:
            self._port_combo.addItem(p.device, p.device)
        if not ports:
            self._port_combo.addItem(default_auto_port_label(), "")
        elif current:
            idx = self._port_combo.findText(current)
            if idx >= 0:
                self._port_combo.setCurrentIndex(idx)

    def _update_top_status_strip(self) -> None:
        connected = self._driver is not None and self._driver.is_connected
        streaming = self._is_streaming()
        recording = self._is_recording()

        if connected:
            if not self._settings_applied_to_driver and self._current_driver_mode() != "replay":
                self._top_conn_badge.setText("● Connected (settings pending)")
                self._top_conn_badge.setObjectName("statusPill")
            else:
                self._top_conn_badge.setText("● Connected")
                self._top_conn_badge.setObjectName("statusPillConnected")
        else:
            self._top_conn_badge.setText("● Disconnected")
            self._top_conn_badge.setObjectName("statusPill")
        _repolish(self._top_conn_badge)

        if streaming:
            dot = "●" if self._stream_pulse_phase else "○"
            self._top_stream_badge.setText(f"{dot} Streaming")
            self._top_stream_badge.setVisible(True)
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        else:
            self._pulse_timer.stop()
            self._top_stream_badge.setVisible(False)

        self._top_rec_badge.setVisible(recording)
        self._top_sweep_badge.setText(f"Sweeps: {self._total_sweep_count:5d}")

    def _on_stream_pulse_tick(self) -> None:
        if not self._is_streaming():
            self._pulse_timer.stop()
            self._top_stream_badge.setVisible(False)
            return
        self._stream_pulse_phase = not self._stream_pulse_phase
        dot = "●" if self._stream_pulse_phase else "○"
        self._top_stream_badge.setText(f"{dot} Streaming")

    def _update_controls_state(self) -> None:
        mode = self._current_driver_mode()
        connected = self._driver is not None and self._driver.is_connected
        streaming = self._is_streaming()
        recording = self._is_recording()
        seg_testing = self._is_segment_testing()
        busy = streaming or recording or seg_testing
        is_tinysa = mode == "tinysa"
        is_rfe = mode == "rfexplorer"
        is_usb = is_tinysa or is_rfe
        is_replay = mode == "replay"
        is_sim = mode == "simulated"

        self._driver_combo.setEnabled(not connected)
        self._model_row_label.setVisible(is_usb or is_sim)
        self._model_combo.setVisible(is_usb or is_sim)
        self._model_combo.setEnabled((is_usb or is_sim) and not busy)
        self._port_row_label.setVisible(is_usb)
        self._port_row_widget.setVisible(is_usb)
        self._port_combo.setEnabled(is_usb and not connected)
        self._refresh_ports_btn.setEnabled(is_usb and not connected)

        self._replay_row_label.setVisible(is_replay)
        self._replay_row_widget.setVisible(is_replay)
        self._browse_replay_btn.setEnabled(is_replay and not connected)
        self._replay_controls.setVisible(is_replay)

        self._sim_overload_chk.setVisible(is_sim)
        self._sim_overload_chk.setEnabled(is_sim and connected)

        rf_editable = (not is_replay) and (not recording) and (not seg_testing)
        self._scan_mode_combo.setEnabled(rf_editable)
        self._mode_pills.setEnabled(rf_editable)
        self._preset_combo.setEnabled(rf_editable)
        self._load_preset_btn.setEnabled(rf_editable)
        self._dup_preset_btn.setEnabled(rf_editable)
        self._save_preset_btn.setEnabled(rf_editable)
        current_preset = self._preset_combo.currentData()
        self._del_preset_btn.setEnabled(
            rf_editable and isinstance(current_preset, ScanPreset) and not current_preset.builtin
        )
        self._start_mhz_spin.setEnabled(rf_editable)
        self._stop_mhz_spin.setEnabled(rf_editable)
        self._center_mhz_spin.setEnabled(rf_editable)
        self._set_100k_btn.setEnabled(rf_editable)
        self._set_25k_btn.setEnabled(rf_editable)
        self._sync_step_lock_ui(rf_editable=rf_editable)
        self._rbw_combo.setEnabled(rf_editable)
        self._seg_size_spin.setEnabled(rf_editable)
        self._test_900_btn.setEnabled(connected and not is_replay and not busy)

        # Attenuation & LNA respect active hardware capabilities and lock during recording
        caps = (
            self._driver.get_capabilities()
            if (self._driver is not None and self._driver.is_connected and not is_replay)
            else self._active_profile.to_capabilities()
        )
        self._rbw_combo.setEnabled(rf_editable and not caps.rbw_auto_only)
        self._test_900_btn.setEnabled(
            connected and not is_replay and not busy and caps.device_family == "tinysa"
        )
        basic_high_selected = (
            caps.supports_high_input
            and self._stop_mhz_spin.value() > (caps.normal_max_freq_hz / 1e6)
        )
        has_atten_choices = (
            caps.attenuation_options_db is None or len(caps.attenuation_options_db) > 0
        )
        atten_allowed = has_atten_choices and (caps.attenuator_on_high_input or not basic_high_selected)
        self._lna_checkbox.setEnabled(rf_editable and caps.supports_lna)
        self._atten_combo.setEnabled(
            rf_editable and atten_allowed and not (caps.supports_lna and self._lna_checkbox.isChecked())
        )
        self._offset_db_spin.setEnabled(not recording and not seg_testing)
        self._apply_settings_btn.setEnabled(connected and rf_editable)

        show_verify = (not is_rfe) and (not is_replay) and caps.supports_cal_verification
        can_verify = (
            show_verify
            and (not seg_testing)
            and (self._verify_worker is None)
        )
        self._verify_unit_btn.setVisible(show_verify)
        self._verify_unit_btn.setEnabled(can_verify)
        self._action_verify_unit.setVisible(show_verify)
        self._action_verify_unit.setEnabled(can_verify)
        self._action_compare_ref.setEnabled(len(self._captured_sweeps) > 0)
        self._action_disconnect.setEnabled(connected and not seg_testing)

        self._clear_hold_btn.setEnabled(not recording)

        has_sweeps = len(self._captured_sweeps) > 0
        self._bar_connect_btn.setText("Disconnect" if connected else "Connect")
        self._bar_connect_btn.setEnabled((not connected) or (connected and not seg_testing))
        self._bar_stream_btn.setText("Stop Stream" if streaming else "Start Stream")
        self._bar_stream_btn.setProperty("danger", streaming)
        self._bar_stream_btn.setProperty("primary", not streaming)
        _repolish(self._bar_stream_btn)
        self._bar_stream_btn.setEnabled((connected and not seg_testing) if not streaming else True)
        self._bar_record_btn.setText("Stop Recording" if recording else "Record Session...")
        self._bar_record_btn.setProperty("danger", recording)
        _repolish(self._bar_record_btn)
        self._bar_record_btn.setEnabled(connected and not is_replay and not seg_testing)
        self._bar_export_btn.setEnabled(has_sweeps and not seg_testing)
        self._spectrum_widget.set_stream_hud(streaming, self._last_measured_sweep_s)

        self._update_top_status_strip()

    def _current_avoid_ranges_mhz(self) -> tuple[tuple[float, float], ...]:
        """Return 6 MHz Public Safety T-Band channels flagged by the current location overlay."""
        if self._last_overlay_result is None or not self._last_overlay_result.tband_matches:
            return ()
        seen: set[tuple[float, float]] = set()
        ranges: list[tuple[float, float]] = []
        for match in self._last_overlay_result.tband_matches:
            for _ch, lo_mhz, hi_mhz in match.channel_ranges_mhz:
                key = (float(lo_mhz), float(hi_mhz))
                if key not in seen:
                    seen.add(key)
                    ranges.append(key)
        return tuple(sorted(ranges))

    def _update_rf_summary_line(self, step_khz: float | None = None) -> None:
        if step_khz is None:
            start_hz = int(round(self._start_mhz_spin.value() * 1e6))
            stop_hz = int(round(self._stop_mhz_spin.value() * 1e6))
            points = max(2, self._points_spin.value())
            step_khz = (stop_hz - start_hz) / (points - 1) / 1e3 if stop_hz > start_hz else 0.0
        if step_khz <= 0.0:
            self._rf_summary_label.setText("Invalid frequency span")
            self._rf_summary_label.setToolTip("")
            return

        seg_count = self._last_planned_seg_count
        joins = self._last_planned_joins
        seg_word = "1 seg" if seg_count == 1 else f"{seg_count} segs"
        join_word = f"{len(joins)} join" if len(joins) == 1 else f"{len(joins)} joins"
        time_part = (
            f"{self._last_measured_sweep_s:.2f} s"
            if self._last_measured_sweep_s is not None
            else (
                f"est ~{self._last_estimated_sweep_s:.1f} s"
                if self._last_estimated_sweep_s > 0.0
                else "-- s"
            )
        )
        self._rf_summary_label.setText(f"{step_khz:.1f} kHz · {seg_word} · {join_word} · {time_part}")

        tip_parts = [f"Step: {step_khz:.2f} kHz", f"Segments: {seg_count}"]
        if joins:
            centers = ", ".join(f"{0.5 * (lo + hi):.1f}" for lo, hi in joins)
            ranges = ", ".join(
                f"Seg {idx + 1}->{idx + 2}: {lo:.1f}-{hi:.1f} MHz"
                for idx, (lo, hi) in enumerate(joins)
            )
            tip_parts.append(f"Joins: {centers} MHz ({ranges})")
        else:
            tip_parts.append("Joins: None (single sweep)")
        if self._last_estimated_sweep_s > 0.0:
            tip_parts.append(f"Estimated single pass: ~{self._last_estimated_sweep_s:.1f} s")
        if self._recent_sweep_times:
            avg_t = sum(self._recent_sweep_times) / len(self._recent_sweep_times)
            tip_parts.append(
                f"Measured sweep: {self._last_measured_sweep_s or avg_t:.2f} s (avg {avg_t:.2f} s)"
            )
        else:
            tip_parts.append("Measured sweep: awaiting sweep")
        self._rf_summary_label.setToolTip("\n".join(tip_parts))

    def _current_tv_join_preferences(
        self,
    ) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
        """Return `(tv_channels_mhz, occupied_tv_channels_mhz)` for smart segment joins."""
        preset = self._active_preset
        if preset is None or not preset.channel_grids:
            return (), ()
        tv_channels = tv_channels_from_grids(preset.channel_grids)
        if not tv_channels:
            return (), ()
        cached = self._last_trace_by_preset.get(preset.name)
        if cached is not None:
            freqs_hz, amps_dbm = cached
            occupied = detect_occupied_tv_channels(freqs_hz, amps_dbm, tv_channels)
            return tv_channels, occupied
        return tv_channels, ()

    def _update_rbw_and_step_display(self) -> None:
        start_hz = int(round(self._start_mhz_spin.value() * 1e6))
        stop_hz = int(round(self._stop_mhz_spin.value() * 1e6))
        points = self._points_spin.value()
        seg_size = self._seg_size_spin.value()
        ultra = self._is_ultra_mode_selected() and self._active_profile.supports_ultra
        caps = self._active_profile.to_capabilities()
        normal_max_hz = caps.normal_max_freq_hz
        if caps.supports_high_input:
            is_high = stop_hz > normal_max_hz
            if caps.device_family == "rfexplorer":
                mode_tag = "EXP" if is_high else "MAIN"
                self._high_input_banner.setText(
                    f"Connect antenna to {caps.dual_port_high_label} "
                    f"({(caps.high_input_min_hz or 0) // 1_000_000}-{(caps.high_input_max_hz or 0) // 1_000_000} MHz). "
                    f"Main SMA covers 0.05-{normal_max_hz // 1_000_000} MHz."
                )
            else:
                mode_tag = "HIGH" if is_high else "LOW"
                self._high_input_banner.setText(
                    "Connect antenna to HIGH input port (240-960 MHz, no spur removal)."
                )
            self._ultra_warning_label.setVisible(False)
            self._high_input_banner.setVisible(is_high)
        else:
            mode_tag = "Ultra" if ultra else "Normal"
            over_normal = (not ultra) and (
                (stop_hz > normal_max_hz) or (start_hz > normal_max_hz)
            )
            self._ultra_warning_label.setText(
                f"⚠ > {normal_max_hz // 1_000_000} MHz requires Ultra mode (currently Normal). "
                f"Switch Mode to Ultra to scan up to {caps.max_freq_hz / 1e9:.1f} GHz."
            )
            self._ultra_warning_label.setVisible(over_normal)
            self._high_input_banner.setVisible(False)

        if stop_hz <= start_hz:
            self._last_planned_seg_count = 1
            self._last_planned_joins = []
            self._update_rf_summary_line(0.0)
            self._rbw_warning_label.setVisible(False)
            self._wide_narrow_hint_label.setVisible(False)
            self._status_step_rbw.setText(f"{mode_tag} | Step: --")
            return

        step_khz = (stop_hz - start_hz) / max(1, points - 1) / 1e3
        span_mhz = (stop_hz - start_hz) / 1e6
        if not self._rbw_manual_override:
            self._select_rbw_value(rbw_for_step(step_khz))

        rbw = self._rbw_combo.currentData()
        rbw_text = f"{float(rbw):g} kHz" if rbw is not None else "--"

        avoid_ranges = self._current_avoid_ranges_mhz()
        segments = plan_segments(
            start_hz,
            stop_hz,
            points,
            max_points_per_segment=seg_size,
            overlap_hz=2_000_000.0,
            avoid_ranges_mhz=avoid_ranges,
        )
        seg_count = len(segments)
        joins = planned_join_ranges_mhz(segments)
        est_s = sum(
            estimate_sweep_time_s(
                s.start_hz,
                s.stop_hz,
                s.points,
                float(rbw) if rbw is not None else None,
            )
            for s in segments
        )
        self._last_estimated_sweep_s = est_s
        self._last_planned_seg_count = seg_count
        self._last_planned_joins = joins
        self._spectrum_widget.set_planned_joins(joins)
        self._update_rf_summary_line(step_khz)
        self._status_step_rbw.setText(f"{mode_tag} | Step: {step_khz:5.1f} kHz | RBW: {rbw_text}")

        if est_s > 30.0:
            self._sweep_time_warning_label.setText(
                f"⚠ Slow scan: estimated ~{est_s:.0f} s per single pass."
            )
            self._sweep_time_warning_label.setVisible(True)
        else:
            self._sweep_time_warning_label.setVisible(False)

        rbw_warn = check_rbw_step_ratio(rbw, step_khz)
        if rbw_warn:
            self._rbw_warning_label.setText(f"⚠ {rbw_warn}")
            self._rbw_warning_label.setVisible(True)
        else:
            self._rbw_warning_label.setVisible(False)

        if step_khz <= 25.5 and span_mhz > 50.0:
            self._wide_narrow_hint_label.setText(
                f"ℹ {step_khz:.1f} kHz step over {span_mhz:g} MHz ({points:,} pts, {seg_count} segs, "
                f"est ~{est_s:.0f} s/sweep) will take a long time per sweep. "
                "Use a narrower span (≤50 MHz) for 25 kHz or 100 kHz for wide surveys."
            )
            self._wide_narrow_hint_label.setVisible(True)
        else:
            self._wide_narrow_hint_label.setVisible(False)

    def _read_ui_rf_params(self) -> tuple[int, int, int, float, bool, int | None, bool, float, int]:
        start_hz = int(round(self._start_mhz_spin.value() * 1e6))
        stop_hz = int(round(self._stop_mhz_spin.value() * 1e6))
        points = int(self._points_spin.value())
        rbw = float(self._rbw_combo.currentData())
        lna = self._lna_checkbox.isChecked()
        atten = None if lna else self._atten_combo.currentData()
        ultra = self._is_ultra_mode_selected() and self._active_profile.supports_ultra
        offset_db = float(self._offset_db_spin.value())
        seg_size = int(self._seg_size_spin.value())
        return start_hz, stop_hz, points, rbw, lna, atten, ultra, offset_db, seg_size

    def _update_safety_banner(self, sweep: Sweep) -> None:
        caps = (
            self._driver.get_capabilities()
            if (self._driver is not None and self._driver.is_connected and self._current_driver_mode() != "replay")
            else self._active_profile.to_capabilities()
        )
        assessment = evaluate_input_safety(
            sweep.frequencies_hz,
            sweep.amplitudes_dbm,
            raw_peak_dbm=sweep.raw_peak_dbm,
            max_safe_input_dbm=caps.max_safe_input_dbm,
        )
        self._last_safety_level = assessment.level

        if assessment.level == SafetyLevel.DANGER:
            self._safety_banner.setText(f"🚨 {assessment.message}")
            self._safety_banner.setStyleSheet(
                "background-color: #991b1b; color: #ffffff; border: 2px solid #fca5a5; "
                "border-radius: 6px; padding: 6px 10px; font-weight: 700; font-size: 13px;"
            )
            self._safety_banner.setVisible(True)
        elif assessment.level == SafetyLevel.WARNING:
            self._safety_banner.setText(f"⚠ {assessment.message}")
            self._safety_banner.setStyleSheet(
                "background-color: #854d0e; color: #fef9c3; border: 2px solid #facc15; "
                "border-radius: 6px; padding: 6px 10px; font-weight: 600; font-size: 12px;"
            )
            self._safety_banner.setVisible(True)
        else:
            self._safety_banner.setVisible(False)

    def _update_sanity_panel_and_overlap_banner(self) -> None:
        summaries: list[SessionBoundarySummary] = evaluate_session_overlaps(list(self._captured_sweeps))
        self._sanity_panel.update_summaries(summaries)
        if not summaries:
            self._overlap_banner.setVisible(False)
            return

        from pedestal_rf.devices.segmented import BoundaryStatus

        failed = [b for b in summaries if b.status == BoundaryStatus.FAIL]
        inconsistent = [b for b in summaries if b.status == BoundaryStatus.INCONSISTENT]
        inconclusive = [b for b in summaries if b.status == BoundaryStatus.INCONCLUSIVE]
        provisional = [b for b in summaries if b.status == BoundaryStatus.PROVISIONAL]

        def _fmt_locs(bounds: list[SessionBoundarySummary]) -> str:
            return ", ".join(
                f"{0.5 * (b.overlap_start_mhz + b.overlap_stop_mhz):.1f} MHz" for b in bounds
            )

        if failed:
            self._overlap_banner.setText("🛑 " + " | ".join(b.summary for b in failed[:2]))
            self._overlap_banner.setStyleSheet(
                "background-color: #991b1b; color: #ffffff; border: 2px solid #fca5a5; "
                "border-radius: 6px; padding: 6px 10px; font-weight: 700; font-size: 12px;"
            )
            self._overlap_banner.setVisible(True)
        elif inconsistent or inconclusive or provisional:
            parts: list[str] = []
            if inconsistent:
                parts.append(f"{len(inconsistent)} inconsistent ({_fmt_locs(inconsistent)})")
            if inconclusive:
                parts.append(f"{len(inconclusive)} inconclusive ({_fmt_locs(inconclusive)})")
            if provisional:
                min_p = min(b.conclusive_passes for b in provisional)
                parts.append(f"{len(provisional)} provisional ({min_p}/3 passes)")
            self._overlap_banner.setText(
                "⚠ Segment overlap needs review: " + "; ".join(parts) + "."
            )
            self._overlap_banner.setStyleSheet(
                "background-color: #854d0e; color: #fef9c3; border: 2px solid #facc15; "
                "border-radius: 6px; padding: 6px 10px; font-weight: 600; font-size: 12px;"
            )
            self._overlap_banner.setVisible(True)
        else:
            self._overlap_banner.setVisible(False)

    # ------------------------------------------------------------------ Slots

    def _on_driver_mode_changed(self) -> None:
        self._populate_model_combo()
        mode = self._current_driver_mode()
        if mode == "tinysa":
            self._active_profile = (
                get_tinysa_profile(self._model_override)
                if self._model_override is not None
                else get_tinysa_profile(TinySAModel.ULTRA_PLUS_ZS406)
            )
        elif mode == "rfexplorer":
            self._active_profile = (
                get_rfe_profile(self._rfe_model_override)
                if self._rfe_model_override is not None
                else get_rfe_profile(RFExplorerModel.WSUB1G)
            )
            self._refresh_ports()
        self._apply_capabilities_to_ui()
        self._update_controls_state()

    def _on_rfe_integrity_toggled(self, checked: bool) -> None:
        self._force_rfe_integrity_checks = bool(checked)
        self._update_sanity_panel_and_overlap_banner()

    def _on_compare_reference_clicked(self) -> None:
        if not self._captured_sweeps:
            QMessageBox.information(
                self,
                "Compare with Reference Scan",
                "Capture or load a scan before comparing against a reference.",
            )
            return
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Select Reference Scan",
            "",
            "Scans (*.csv *.jsonl.gz *.jsonl);;All Files (*)",
        )
        if not path_str:
            return
        try:
            from pedestal_rf.export_wwb import aggregate_sweeps

            ref_f, ref_a, ref_label = load_reference_trace(path_str)
            cur_f, cur_a = aggregate_sweeps(list(self._captured_sweeps), mode=AggregationMode.MAX_HOLD)
            res = compare_with_reference_scan(cur_f, cur_a, ref_f, ref_a)
        except Exception as exc:
            self._show_error_dialog("Compare Error", "Could not compare against reference scan", exc)
            return

        base_offset_db = float(self._captured_sweeps[-1].settings.cable_offset_db)
        new_offset_db = round(base_offset_db + float(res.suggested_offset_db), 1)
        min_offset = float(self._offset_db_spin.minimum())
        max_offset = float(self._offset_db_spin.maximum())
        offset_in_range = min_offset <= new_offset_db <= max_offset

        lines = [
            f"Reference: {ref_label}",
            f"Matched TV channels: {len(res.matched_channels)}",
            f"Median offset (current - ref): {res.median_offset_db:+.2f} dB",
            f"Spread across channels: {res.spread_db:.2f} dB (pass limit: 2.0 dB)",
            f"Frequency shift: {res.freq_misalignment_khz:+.1f} kHz",
        ]
        if res.matched_channels:
            lines.append(f"Scan offset used: {base_offset_db:+.1f} dB")
            lines.append(
                f"Suggested offset change: {res.suggested_offset_db:+.1f} dB (new offset: {new_offset_db:+.1f} dB)"
            )
            if abs(res.suggested_offset_db) >= 0.1 and not offset_in_range:
                lines.append(
                    f"Resulting offset ({new_offset_db:+.1f} dB) is outside the allowed range "
                    f"({min_offset:+.1f} to {max_offset:+.1f} dB) and cannot be applied automatically."
                )
            lines.append("")
            for ch in res.matched_channels[:8]:
                lines.append(
                    f"Ch {ch.channel} ({ch.start_mhz:g}-{ch.stop_mhz:g} MHz): "
                    f"{ch.current_dbm:+.1f} vs {ch.reference_dbm:+.1f} dBm ({ch.offset_db:+.1f} dB)"
                )

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information if res.passed else QMessageBox.Icon.Warning)
        box.setWindowTitle("Compare with Reference Scan")
        headline = (
            "Reference comparison passed"
            if res.passed
            else "Reference comparison flagged a mismatch"
        )
        box.setText(headline)
        safe_html = "<br/>".join(html.escape(line) for line in lines)
        box.setInformativeText(f"<div style='font-weight:normal;'>{safe_html}</div>")
        apply_btn = None
        if res.matched_channels and abs(res.suggested_offset_db) >= 0.1 and offset_in_range:
            apply_btn = box.addButton(
                f"Apply Offset ({new_offset_db:+.1f} dB)",
                QMessageBox.ButtonRole.AcceptRole,
            )
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()
        if apply_btn is not None and box.clickedButton() is apply_btn:
            self._offset_db_spin.setValue(new_offset_db)
            self._status_conn.setText(
                f"Applied reference offset: {new_offset_db:+.1f} dB (change {res.suggested_offset_db:+.1f} dB)."
            )

    def _on_mode_pill_selected(self, idx: object) -> None:
        if isinstance(idx, int) and 0 <= idx < self._scan_mode_combo.count():
            self._scan_mode_combo.setCurrentIndex(idx)

    def _on_scan_mode_changed(self) -> None:
        if hasattr(self, "_mode_pills"):
            self._mode_pills.set_current(self._scan_mode_combo.currentIndex())
        self._apply_capabilities_to_ui()
        self._mark_settings_dirty()

    def _on_span_or_points_changed(self) -> None:
        if self._locked_step_hz is not None:
            start_hz = int(round(self._start_mhz_spin.value() * 1e6))
            stop_hz = int(round(self._stop_mhz_spin.value() * 1e6))
            if stop_hz > start_hz:
                pts = points_for_step(start_hz, stop_hz, self._locked_step_hz)
                clamped = max(51, min(TINYSA4_MAX_POINTS, pts))
                if self._points_spin.value() != clamped:
                    self._points_spin.blockSignals(True)
                    self._points_spin.setValue(clamped)
                    self._points_spin.blockSignals(False)
        self._rbw_manual_override = False
        self._update_rbw_and_step_display()
        self._mark_settings_dirty()

    def _on_rbw_manually_selected(self) -> None:
        self._rbw_manual_override = True

    def _on_rbw_index_changed(self) -> None:
        if not self._suppress_rbw_sync:
            self._update_rbw_and_step_display()
            self._mark_settings_dirty()

    def _on_rf_param_edited(self) -> None:
        self._update_rbw_and_step_display()
        self._mark_settings_dirty()

    def _on_waterfall_levels_changed(self) -> None:
        lo = float(self._wf_min_spin.value())
        hi = float(self._wf_max_spin.value())
        if hi < lo + 5.0:
            self._wf_max_spin.blockSignals(True)
            self._wf_max_spin.setValue(int(lo + 5))
            self._wf_max_spin.blockSignals(False)
            hi = lo + 5.0
        self._spectrum_widget.set_waterfall_levels(lo, hi)

    def _on_waterfall_auto_clicked(self) -> None:
        levels = self._spectrum_widget.auto_waterfall_levels()
        if levels is None:
            return
        self._wf_min_spin.blockSignals(True)
        self._wf_max_spin.blockSignals(True)
        self._wf_min_spin.setValue(int(round(levels[0])))
        self._wf_max_spin.setValue(int(round(levels[1])))
        self._wf_min_spin.blockSignals(False)
        self._wf_max_spin.blockSignals(False)

    def _on_clear_max_avg_clicked(self) -> None:
        if self._is_recording():
            return
        self._spectrum_widget.clear_max_and_average()
        if self._captured_sweeps:
            latest = self._captured_sweeps[-1]
            self._captured_sweeps.clear()
            self._captured_sweeps.append(latest)
            self._total_sweep_count = 1
        else:
            self._total_sweep_count = 0
            self._session_recording_path = None
            self._session_preset = None
        self._status_sweep.setText(f"Sweeps: {self._total_sweep_count}")
        self._update_sanity_panel_and_overlap_banner()
        self._update_controls_state()

    def _on_bar_connect_clicked(self) -> None:
        if self._driver is not None and self._driver.is_connected:
            self._on_disconnect_clicked()
        else:
            self._on_connect_clicked()

    def _on_bar_stream_clicked(self) -> None:
        if self._is_streaming():
            self._on_stop_stream_clicked()
        else:
            self._on_start_stream_clicked()

    def _on_preset_selection_changed(self) -> None:
        preset = self._preset_combo.currentData()
        if isinstance(preset, ScanPreset):
            self._preset_combo.setToolTip(preset.description or preset.name)
        self._update_controls_state()

    def _sync_step_lock_ui(self, *, rf_editable: bool | None = None) -> None:
        if rf_editable is None:
            is_replay = self._current_driver_mode() == "replay"
            recording = self._is_recording()
            seg_testing = self._is_segment_testing()
            rf_editable = (not is_replay) and (not recording) and (not seg_testing)

        locked_100k = self._locked_step_hz == 100_000.0
        locked_25k = self._locked_step_hz == 25_000.0
        self._set_100k_btn.blockSignals(True)
        self._set_25k_btn.blockSignals(True)
        self._set_100k_btn.setChecked(locked_100k)
        self._set_25k_btn.setChecked(locked_25k)
        self._set_100k_btn.blockSignals(False)
        self._set_25k_btn.blockSignals(False)

        self._points_spin.setEnabled(rf_editable and self._locked_step_hz is None)
        if locked_100k:
            self._points_spin.setToolTip(
                "Locked to 100 kHz step. Click 100k again to unlock custom Points."
            )
        elif locked_25k:
            self._points_spin.setToolTip(
                "Locked to 25 kHz step. Click 25k again to unlock custom Points."
            )
        else:
            self._points_spin.setToolTip("Number of frequency points across the span.")

    def _set_step_lock(self, step_hz: float | None) -> None:
        self._locked_step_hz = step_hz
        self._sync_step_lock_ui()

    def _on_step_lock_button_clicked(self, step_hz: float) -> None:
        if self._locked_step_hz == step_hz:
            self._set_step_lock(None)
        else:
            self._apply_step_target(step_hz)

    def _apply_step_target(self, step_hz: float) -> None:
        start_hz = int(round(self._start_mhz_spin.value() * 1e6))
        stop_hz = int(round(self._stop_mhz_spin.value() * 1e6))
        if stop_hz <= start_hz:
            return
        pts = points_for_step(start_hz, stop_hz, step_hz)
        if pts > TINYSA4_MAX_POINTS:
            QMessageBox.information(
                self,
                "Step Points",
                f"Span requires {pts:,} points for {step_hz / 1e3:g} kHz step "
                f"(clamped to {TINYSA4_MAX_POINTS:,}).",
            )
            pts = TINYSA4_MAX_POINTS
        self._locked_step_hz = step_hz
        self._rbw_manual_override = False
        self._points_spin.blockSignals(True)
        self._points_spin.setValue(max(51, pts))
        self._points_spin.blockSignals(False)
        self._sync_step_lock_ui()
        self._update_rbw_and_step_display()
        self._mark_settings_dirty()

    def _on_lna_toggled(self, checked: bool) -> None:
        self._atten_combo.setEnabled(
            not checked and self._current_driver_mode() != "replay" and not self._is_recording()
        )
        if checked:
            self._atten_combo.setCurrentIndex(1)  # 0 dB while LNA active
        self._mark_settings_dirty()

    def _on_load_preset(self) -> None:
        preset = self._preset_combo.currentData()
        if isinstance(preset, ScanPreset):
            self._apply_preset(preset)
            self._update_controls_state()

    def _on_duplicate_preset(self) -> None:
        source = self._preset_combo.currentData()
        if not isinstance(source, ScanPreset):
            source = self._active_preset
        default_name = f"{source.name} (Copy)"
        name, ok = QInputDialog.getText(
            self,
            "Duplicate Preset",
            "Name for the editable copy (saved in My Presets):",
            text=default_name,
        )
        if not ok or not name.strip():
            return
        try:
            copy = self._preset_store.duplicate_preset(source, name.strip())
        except ValueError as exc:
            QMessageBox.warning(self, "Duplicate Preset", str(exc))
            return
        self._populate_presets(select_name=copy.name)
        self._apply_preset(copy)
        self._update_controls_state()

    def _on_save_preset(self) -> None:
        current = self._preset_combo.currentData()
        if isinstance(current, ScanPreset) and not current.builtin:
            default_name = current.name
            prompt_msg = "Update preset name or save as a new copy in My Presets:"
        else:
            default_name = ""
            prompt_msg = "Preset name (saved in My Presets; built-in presets are read-only):"
        name, ok = QInputDialog.getText(
            self,
            "Save Scan Preset",
            prompt_msg,
            text=default_name,
        )
        if not ok or not name.strip():
            return
        start_hz, stop_hz, points, rbw, lna, atten, ultra, _, _ = self._read_ui_rf_params()
        step_khz = ((stop_hz - start_hz) / max(1, points - 1)) / 1e3
        preset = ScanPreset(
            name=name.strip(),
            category=PresetCategory.MY_PRESETS.value,
            start_mhz=round(start_hz / 1e6, 3),
            stop_mhz=round(stop_hz / 1e6, 3),
            points=points,
            step_khz=round(step_khz, 4),
            rbw_khz=rbw,
            lna=lna,
            attenuation_db=atten,
            ultra_mode=ultra,
            known_edges_mhz=self._active_preset.known_edges_mhz,
            channel_grids=self._active_preset.channel_grids,
            channel_plan_id=self._active_preset.channel_plan_id,
            check_profile=self._active_preset.check_profile,
            default_tv_overlay=self._chk_tv_overlay.isChecked(),
            default_tband_overlay=self._chk_tband.isChecked(),
            center_span_mode=self._center_span_active,
            default_center_mhz=(
                float(self._center_mhz_spin.value()) if self._center_span_active else None
            ),
            fixed_span_mhz=(self._fixed_span_mhz if self._center_span_active else None),
        )
        try:
            saved = self._preset_store.save_preset(preset)
        except ValueError as exc:
            QMessageBox.warning(self, "Save Preset", str(exc))
            return
        self._populate_presets(select_name=saved.name)
        self._active_preset = saved
        self._update_controls_state()

    def _on_delete_preset(self) -> None:
        preset = self._preset_combo.currentData()
        if isinstance(preset, ScanPreset) and not preset.builtin:
            self._preset_store.delete_preset(preset.name)
            self._populate_presets()
            self._update_controls_state()

    def _on_test_900_clicked(self) -> None:
        if self._driver is None or not self._driver.is_connected or self._is_streaming():
            return
        if self._seg_test_worker is not None and self._seg_test_worker.isRunning():
            return
        start_hz = max(NORMAL_MODE_MIN_HZ, int(round(self._start_mhz_spin.value() * 1e6)))
        if start_hz + 20_000_000 > (ULTRA_MODE_MAX_HZ if self._is_ultra_mode_selected() else NORMAL_MODE_MAX_HZ):
            start_hz = 470_000_000

        self._test_900_btn.setEnabled(False)
        self._status_conn.setText("Running empirical 900-pt vs 2×450-pt comparison over 20 MHz...")
        worker = SegmentTestWorker(
            self._driver,
            start_hz=start_hz,
            span_hz=20_000_000,
            large_points=900,
            small_segment_size=450,
            parent=self,
        )
        worker.test_finished.connect(self._on_segment_test_finished)
        worker.test_failed.connect(self._on_segment_test_failed)
        self._seg_test_worker = worker
        worker.start()
        self._update_controls_state()

    def _on_segment_test_finished(self, result: SegmentSizeComparison) -> None:
        self._seg_test_worker = None
        self._update_controls_state()
        self._status_conn.setText("Empirical segment test complete.")
        if result.within_1db:
            if ask_yes_no_dialog(
                self,
                "Empirical Segment Test Passed",
                "Update Segment Size to 900 points now?",
                result.summary,
                yes_label="Update to 900",
                no_label="Keep Current",
            ):
                self._seg_size_spin.setValue(result.single_points)
                self._on_apply_settings_clicked()
        else:
            QMessageBox.warning(self, "Empirical Segment Test", result.summary)

    def _on_segment_test_failed(self, message: str) -> None:
        self._seg_test_worker = None
        self._update_controls_state()
        QMessageBox.warning(self, "Empirical Segment Test Failed", message)

    def _browse_replay_file(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Open Recorded tinySA Session",
            "",
            "tinySA Recordings (*.jsonl *.jsonl.gz);;All Files (*)",
        )
        if path_str:
            self._replay_path = Path(path_str)
            self._replay_file_label.setText(self._replay_path.name)

    def _on_connect_clicked(self) -> None:
        mode = self._current_driver_mode()
        try:
            driver: SpectrumAnalyzerDriver
            port_arg: str | None = None

            if mode == "tinysa":
                driver = TinySADriver(model_override=self._model_override)
                data_port = self._port_combo.currentData()
                text_port = self._port_combo.currentText().strip()
                if data_port:
                    port_arg = str(data_port)
                elif text_port and is_manual_serial_port_text(text_port):
                    port_arg = text_port
            elif mode == "rfexplorer":
                driver = RFExplorerDriver(model_override=self._rfe_model_override)
                data_port = self._port_combo.currentData()
                text_port = self._port_combo.currentText().strip()
                if data_port:
                    port_arg = str(data_port)
                elif text_port and is_manual_serial_port_text(text_port):
                    port_arg = text_port
            elif mode == "simulated":
                raw_model = self._model_combo.currentData()
                raw_str = str(raw_model) if raw_model else TinySAModel.ULTRA_PLUS_ZS406.value
                driver = SimulatedDriver(model=raw_str)
                self._sim_overload_chk.setChecked(False)
            elif mode == "replay":
                if self._replay_path is None:
                    self._browse_replay_file()
                if self._replay_path is None:
                    return
                driver = ReplayDriver(
                    self._replay_path,
                    speed=float(self._replay_speed_combo.currentData()),
                    loop=self._replay_loop_chk.isChecked(),
                )
                port_arg = str(self._replay_path)
            else:
                return

            self._unsupported_probe = None
            info = driver.connect(port_arg)
            self._driver = driver
            self._device_info = info
            if isinstance(driver, (TinySADriver, RFExplorerDriver, SimulatedDriver)):
                self._active_profile = driver.profile
            self._load_internal_spurs_for_unit(info)
            self._reset_session_state()
            self._apply_capabilities_to_ui()

            if mode != "replay":
                self._settings_applied_to_driver = False
                applied = False
                try:
                    applied = self._apply_settings_to_driver(driver)
                except FrequencyRangeError as exc:
                    self._show_ultra_mode_warning(str(exc))
                except DeviceError as exc:
                    QMessageBox.warning(self, "Configuration Error", str(exc))
                if applied:
                    self._status_conn.setText(f"Connected: {info.model} ({info.firmware_version})")
                else:
                    self._set_settings_dirty(True)
                    self._status_conn.setText(
                        f"Connected to {info.model}, but RF settings were not applied. "
                        "Fix settings and click Apply."
                    )
            elif isinstance(driver, ReplayDriver) and driver.session_metadata:
                self._settings_applied_to_driver = True
                meta = driver.session_metadata
                if meta.notes and not self._session_label:
                    self._session_label = meta.notes
                if meta.antenna and not self._session_antenna:
                    self._session_antenna = meta.antenna
                if meta.location and not self._session_location:
                    self._session_location = meta.location
                self._status_conn.setText(
                    f"Loaded replay ({driver.total_sweeps} sweeps): "
                    f"{self._replay_path.name if self._replay_path else ''}"
                )
                if driver.recovery_warning:
                    self._status_conn.setText(driver.recovery_warning)
                    QMessageBox.information(
                        self,
                        "Incomplete Recording Recovered",
                        driver.recovery_warning,
                    )
            else:
                self._settings_applied_to_driver = True

            self._refresh_device_info_label()
            self._update_controls_state()

            # For untested models, prompt once on first connect to run the CAL check
            if mode == "tinysa" and not info.tested:
                already_verified = self._verification_store.get(
                    info.device_id, info.model_id, info.firmware_version
                )
                if already_verified is None and not self._verification_store.has_prompted_untested(
                    info.device_id, info.model_id, info.firmware_version
                ):
                    self._verification_store.mark_prompted_untested(
                        info.device_id, info.model_id, info.firmware_version
                    )
                    if ask_yes_no_dialog(
                        self,
                        "Untested Hardware Profile",
                        f"Run the 30 MHz CAL check on {info.model}?",
                        f"{info.model} has not been verified on real hardware yet. "
                        "Would you like to run the built-in 30 MHz CAL check now?",
                        yes_label="Run Check",
                        no_label="Not Now",
                    ):
                        self._on_verify_unit_clicked()

        except UnsupportedDeviceError as exc:
            self._unsupported_probe = exc
            if self._driver is not None:
                self._driver.disconnect()
                self._driver = None
            self._device_info = None
            self._refresh_device_info_label()
            QMessageBox.warning(self, "Unsupported Device", str(exc))
            self._status_conn.setText(str(exc))
            self._update_controls_state()
        except FrequencyRangeError as exc:
            self._show_ultra_mode_warning(str(exc))
            if self._driver is not None:
                self._driver.disconnect()
                self._driver = None
            self._update_controls_state()
        except DeviceError as exc:
            QMessageBox.warning(self, "Connection Error", str(exc))
            self._status_conn.setText(f"Connection failed: {exc}")
            self._update_controls_state()

    def _on_disconnect_clicked(self) -> None:
        stopped = self._stop_worker(show_warning=True)
        if not stopped and self._worker is not None:
            if self._worker not in self._retired_workers:
                self._retired_workers.append(self._worker)
            self._worker = None
        self._stop_recording()
        if self._driver is not None:
            self._driver.disconnect()
            self._driver = None
        self._device_info = None
        self._unsupported_probe = None
        self._recent_sweep_times.clear()
        self._last_measured_sweep_s = None
        self._session_recording_path = None
        self._settings_applied_to_driver = False
        self._set_settings_dirty(False)
        self._refresh_device_info_label()
        self._status_conn.setText("Not connected")
        self._safety_banner.setVisible(False)
        self._overlap_banner.setVisible(False)
        self._no_signal_banner.setVisible(False)
        self._clear_internal_spurs()
        self._sanity_panel.clear()
        self._update_rf_summary_line()
        self._update_controls_state()

    def _apply_settings_to_driver(self, driver: SpectrumAnalyzerDriver) -> bool:
        start_hz, stop_hz, points, rbw, lna, atten, ultra, offset_db, seg_size = (
            self._read_ui_rf_params()
        )
        caps = driver.get_capabilities() if driver.is_connected else self._active_profile.to_capabilities()
        normal_max_hz = caps.normal_max_freq_hz
        max_hz = caps.max_freq_hz
        min_hz = caps.min_freq_hz
        if (
            not caps.supports_high_input
            and not ultra
            and (stop_hz > normal_max_hz or start_hz > normal_max_hz)
        ):
            self._show_ultra_mode_warning(
                f"Requested range ({start_hz / 1e6:.3f}-{stop_hz / 1e6:.3f} MHz) exceeds Normal mode "
                f"({normal_max_hz / 1e6:.0f} MHz).\n\n"
                f"Ultra mode is NOT enabled automatically. Select 'Ultra (0.1-{max_hz / 1e6:.0f} MHz)' in the Mode "
                f"dropdown if you want to scan above {normal_max_hz / 1e6:.0f} MHz."
            )
            if self._driver is not None and self._driver.is_connected:
                self._set_settings_dirty(True)
            return False
        if ultra and stop_hz > max_hz:
            QMessageBox.warning(
                self,
                "Frequency Range Error",
                f"Stop frequency cannot exceed {max_hz / 1e9:.1f} GHz on {self._active_profile.display_name}.",
            )
            if self._driver is not None and self._driver.is_connected:
                self._set_settings_dirty(True)
            return False
        if start_hz < min_hz:
            QMessageBox.warning(
                self,
                "Frequency Range Error",
                f"Start frequency must be at least {min_hz / 1e3:.0f} kHz.",
            )
            if self._driver is not None and self._driver.is_connected:
                self._set_settings_dirty(True)
            return False
        self._sync_hardware_bounds_to_mode()
        driver.configure(
            start_hz=start_hz,
            stop_hz=stop_hz,
            points=points,
            rbw=rbw,
            lna=lna,
            attenuation=atten,
            ultra_mode=ultra,
            cable_offset_db=offset_db,
            segment_size=seg_size,
            overlap_mhz=2.0,
            avoid_ranges_mhz=self._current_avoid_ranges_mhz(),
        )
        self._spectrum_widget.set_frequency_range(start_hz / 1e6, stop_hz / 1e6)
        self._settings_applied_to_driver = True
        self._set_settings_dirty(False)
        return True

    def _show_ultra_mode_warning(self, message: str) -> None:
        self._ultra_warning_label.setVisible(True)
        normal_max_mhz = self._active_profile.normal_max_freq_hz // 1_000_000
        QMessageBox.warning(self, f"Normal Mode Limit ({normal_max_mhz} MHz)", message)

    def _on_apply_settings_clicked(self) -> None:
        if self._driver is None or not self._driver.is_connected:
            return
        was_streaming = self._is_streaming()
        if was_streaming and not self._stop_worker():
            self._update_controls_state()
            return
        try:
            applied = self._apply_settings_to_driver(self._driver)
            if applied:
                self._reset_session_state()
                self._status_conn.setText("Settings applied.")
                if was_streaming:
                    self._start_worker()
        except FrequencyRangeError as exc:
            self._show_ultra_mode_warning(str(exc))
        except DeviceError as exc:
            QMessageBox.warning(self, "Configuration Error", str(exc))
        finally:
            self._update_controls_state()

    def _on_start_stream_clicked(self) -> None:
        if self._driver is None or not self._driver.is_connected or self._is_segment_testing():
            return
        if (self._settings_dirty or not self._settings_applied_to_driver) and self._current_driver_mode() != "replay":
            try:
                if not self._apply_settings_to_driver(self._driver):
                    return
                self._reset_session_state()
            except FrequencyRangeError as exc:
                self._show_ultra_mode_warning(str(exc))
                return
            except DeviceError as exc:
                QMessageBox.warning(self, "Configuration Error", str(exc))
                return
        self._start_worker()

    def _on_stop_stream_clicked(self) -> None:
        if not self._stop_worker():
            self._update_controls_state()
            return
        self._status_conn.setText("Stream paused.")
        self._update_controls_state()

    def _prune_retired_workers(self) -> None:
        self._retired_workers = [w for w in self._retired_workers if w.isRunning()]

    def _start_worker(self) -> bool:
        self._prune_retired_workers()
        if self._driver is None or self._is_streaming():
            return False
        if self._current_driver_mode() != "replay" and not self._settings_applied_to_driver:
            self._status_conn.setText(
                "RF settings were not applied. Fix settings and click Apply before scanning."
            )
            return False
        if self._retired_workers:
            msg = "A previous scan is still shutting down. Wait for it to finish before starting another scan."
            self._status_conn.setText(msg)
            QMessageBox.warning(self, "Scan Still Running", msg)
            return False
        if not self._captured_sweeps:
            self._session_preset = self._active_preset
        worker = AcquisitionWorker(self._driver, parent=self)
        worker.sweep_received.connect(
            lambda sweep, w=worker: self._on_worker_sweep_received(w, sweep)
        )
        worker.sweep_progress.connect(
            lambda done, total, w=worker: self._on_worker_sweep_progress(w, done, total)
        )
        worker.disconnected.connect(
            lambda reason, w=worker: self._on_worker_disconnected(w, reason)
        )
        worker.error_occurred.connect(
            lambda message, w=worker: self._on_worker_error_from(w, message)
        )
        worker.stream_finished.connect(
            lambda w=worker: self._on_worker_stream_finished(w)
        )
        worker.finished.connect(self._prune_retired_workers)
        self._worker = worker
        worker.start()
        self._status_conn.setText(
            f"Streaming from {self._device_info.model if self._device_info else 'device'}..."
        )
        self._update_controls_state()
        return True

    def _on_worker_sweep_progress(
        self, worker: AcquisitionWorker, done_pts: int, total_pts: int
    ) -> None:
        if worker is not self._worker:
            return
        self._on_sweep_progress(done_pts, total_pts)

    def _on_sweep_progress(self, done_pts: int, total_pts: int) -> None:
        if total_pts > 0:
            self._sweep_progress_bar.setRange(0, total_pts)
            self._sweep_progress_bar.setValue(done_pts)
            self._sweep_progress_bar.setVisible(True)

    def _stop_worker(self, *, timeout_ms: int = 3000, show_warning: bool = True) -> bool:
        self._pulse_timer.stop()
        if self._worker is not None:
            worker = self._worker
            worker.request_stop()
            stopped = worker.wait(timeout_ms)
            if not stopped and worker.isRunning():
                msg = (
                    "The current scan did not stop in time. Wait for it to finish "
                    "or disconnect the device before starting another scan."
                )
                self._status_conn.setText("Could not stop the active scan in time.")
                if show_warning:
                    QMessageBox.warning(self, "Scan Still Running", msg)
                return False
            self._worker = None
        self._sweep_progress_bar.setVisible(False)
        return True

    def _on_worker_sweep_received(self, worker: AcquisitionWorker, sweep: Sweep) -> None:
        if worker is not self._worker:
            return
        self._on_sweep_received(sweep)

    def _on_sweep_received(self, sweep: Sweep) -> None:
        if self._session_preset is None:
            self._session_preset = self._active_preset
        self._total_sweep_count += 1
        self._captured_sweeps.append(sweep)
        if self._active_preset is not None:
            self._last_trace_by_preset[self._active_preset.name] = (
                sweep.frequencies_hz,
                sweep.amplitudes_dbm,
            )

        self._spectrum_widget.update_sweep(sweep)
        self._update_detected_tv_overlay()
        self._update_safety_banner(sweep)
        self._update_sanity_panel_and_overlap_banner()

        if self._check_antenna_on_next_sweep:
            self._check_antenna_on_next_sweep = False
            preset_has_tv_grid = bool(self._active_preset is not None and self._active_preset.channel_grids)
            if preset_has_tv_grid and not has_signal_above_noise_floor(
                sweep.amplitudes_dbm, threshold_db=10.0
            ):
                self._no_signal_banner.setVisible(True)
            else:
                self._no_signal_banner.setVisible(False)

        if self._recorder is not None and self._recorder.is_open:
            try:
                self._recorder.write_sweep(sweep)
                self._refresh_recording_status_label()
            except Exception as exc:
                self._stop_recording()
                QMessageBox.warning(self, "Recording Error", f"Stopped recording: {exc}")

        self._status_sweep.setText(f"Sweeps: {self._total_sweep_count:5d}")
        self._top_sweep_badge.setText(f"Sweeps: {self._total_sweep_count:5d}")
        if sweep.frequencies_hz.size >= 2:
            step_khz = sweep.settings.step_khz
            rbw = sweep.settings.rbw_khz
            rbw_str = "Auto" if rbw is None else f"{rbw:g} kHz"
            mode_tag = "Ultra" if sweep.settings.ultra_mode else "Normal"
            self._status_step_rbw.setText(f"{mode_tag} | Step: {step_khz:5.1f} kHz | RBW: {rbw_str}")

        if sweep.sweep_time_s > 0:
            self._last_measured_sweep_s = sweep.sweep_time_s
            self._recent_sweep_times.append(sweep.sweep_time_s)
            avg_t = sum(self._recent_sweep_times) / len(self._recent_sweep_times)
            hz_rate = 1.0 / avg_t
            seg_info = f" ({sweep.segment_count} segs)" if sweep.segment_count > 1 else ""
            self._status_time.setText(
                f"Measured: {sweep.sweep_time_s:5.2f} s ({hz_rate:4.2f} Hz) [{sweep.raw_mode}]{seg_info}"
            )
            self._update_rf_summary_line()

        if not self._bar_export_btn.isEnabled():
            self._bar_export_btn.setEnabled(True)

    def _on_worker_disconnected(self, worker: AcquisitionWorker, reason: str) -> None:
        if worker is not self._worker:
            return
        self._on_device_disconnected(reason)

    def _on_device_disconnected(self, reason: str) -> None:
        """Handle mid-stream USB disconnect gracefully without crashing."""
        self._stop_recording()
        if self._driver is not None:
            self._driver.disconnect()
            self._driver = None
        self._device_info = None
        self._settings_applied_to_driver = False
        self._set_settings_dirty(False)
        self._status_conn.setText(f"Disconnected: {reason}. Reconnect USB and click Connect.")
        self._device_info_label.setText(f"Disconnected: {reason}")
        self._refresh_ports()
        self._update_controls_state()

    def _on_worker_error_from(self, worker: AcquisitionWorker, message: str) -> None:
        if worker is not self._worker:
            return
        self._on_worker_error(message)

    def _on_worker_error(self, message: str) -> None:
        self._status_conn.setText(f"Error: {message}")
        QMessageBox.warning(self, "Acquisition Error", message)
        self._update_controls_state()

    def _on_worker_stream_finished(self, worker: AcquisitionWorker) -> None:
        if worker is not self._worker:
            return
        self._on_stream_finished()

    def _on_stream_finished(self) -> None:
        self._worker = None
        self._sweep_progress_bar.setVisible(False)
        self._update_controls_state()

    def _on_cursor_moved(self, freq_mhz: float, level_dbm: float, overlay_context: str) -> None:
        if overlay_context:
            self._status_cursor.setText(
                f"Cursor: {freq_mhz:8.3f} MHz, {level_dbm:+6.1f} dBm | {overlay_context}"
            )
        else:
            self._status_cursor.setText(f"Cursor: {freq_mhz:8.3f} MHz, {level_dbm:+6.1f} dBm")

    def _start_overlay_lookup(self, *, force_refresh: bool = False) -> None:
        zip_code = self._zip_edit.text().strip()
        if not zip_code:
            self._overlay_status_text.setPlainText("Enter a 5-digit US ZIP code first.")
            self._resize_overlays_popover()
            return
        if self._overlay_worker is not None and self._overlay_worker.isRunning():
            return

        radius = float(self._radius_spin.value())
        self._lookup_tv_btn.setEnabled(False)
        self._refresh_tv_btn.setEnabled(False)
        self._overlay_status_text.setPlainText(
            f"Looking up FCC TV & T-Band within {radius:.0f} mi of {zip_code}..."
        )
        self._resize_overlays_popover()

        worker = OverlayFetchWorker(
            zip_code,
            radius_miles=radius,
            force_refresh=force_refresh,
            parent=self,
        )
        worker.lookup_succeeded.connect(self._on_overlay_lookup_succeeded)
        worker.lookup_failed.connect(self._on_overlay_lookup_failed)
        self._overlay_worker = worker
        worker.start()

    def _on_overlay_lookup_succeeded(self, result: LocalRfLookupResult) -> None:
        self._lookup_tv_btn.setEnabled(True)
        self._refresh_tv_btn.setEnabled(True)
        self._overlay_worker = None
        self.apply_overlay_result(result)

    def apply_overlay_result(self, result: LocalRfLookupResult) -> None:
        """Apply a LocalRfLookupResult (from live FCC lookup or cache) to the plot and popover."""
        self._last_overlay_result = result
        include_lptv = self._chk_lptv.isChecked()
        self._spectrum_widget.set_local_tv_stations(list(result.stations), include_lptv=include_lptv)
        self._spectrum_widget.set_tband_matches(list(result.tband_matches))

        full_count = sum(1 for s in result.stations if s.is_full_power)
        lptv_count = len(result.stations) - full_count
        source_text = result.source_label or ("cached" if result.from_cache else "FCC TV Query (live)")
        if not self._logged_tv_source_this_session:
            logger.info("Active TV data source: %s", source_text)
            self._logged_tv_source_this_session = True
        loc = result.location
        lines = [
            f"{loc.place_name}, {loc.state} ({loc.zip_code}), {result.radius_miles:.0f} mi",
            f"Source: {source_text}",
            f"Full-power TV: {full_count}  |  LPTV/Class A: {lptv_count}",
        ]
        if result.warning_message:
            lines.append(result.warning_message)
        self._overlay_status_text.setPlainText("\n".join(lines))

        if result.tband_matches:
            parts = []
            for m in result.tband_matches:
                chs = ", ".join(str(c) for c in m.metro.channels)
                parts.append(f"{m.metro.short_name} ({m.distance_miles:.1f} mi): Ch {chs}")
            self._tband_warning_label.setText(
                "⚠ Public Safety T-Band LMR (≤50 mi): " + "; ".join(parts)
            )
            self._tband_warning_label.setVisible(True)
            self._overlays_btn.setText("Overlays ▾ (!)")
        else:
            self._tband_warning_label.setVisible(False)
            self._overlays_btn.setText("Overlays ▾")
        self._resize_overlays_popover()
        self._update_rbw_and_step_display()
        self._mark_settings_dirty()

    def _effective_data_preset(self) -> ScanPreset:
        if self._captured_sweeps and self._session_preset is not None:
            return self._session_preset
        return self._active_preset

    def _update_detected_tv_overlay(self) -> None:
        preset = self._effective_data_preset()
        max_hold = self._spectrum_widget._max_hold_dbm
        freqs_hz = self._spectrum_widget._freqs_hz
        if preset is None or not preset.channel_grids or max_hold is None or freqs_hz is None:
            self._spectrum_widget.set_detected_tv_channels([])
            return
        tv_channels = tv_channels_from_grids(preset.channel_grids)
        occupied = detect_occupied_tv_channels(freqs_hz, max_hold, tv_channels)
        labeled: list[tuple[float, float, str]] = []
        for lo_mhz, hi_mhz in occupied:
            mid = 0.5 * (lo_mhz + hi_mhz)
            lbl = None
            for grid in preset.channel_grids:
                lbl = grid.label_for_freq(mid)
                if lbl:
                    break
            labeled.append((lo_mhz, hi_mhz, lbl or f"TV {lo_mhz:.0f}"))
        self._spectrum_widget.set_detected_tv_channels(labeled)

    def _on_overlay_lookup_failed(self, message: str) -> None:
        logger.warning("Overlay lookup failed: %s", message)
        self._lookup_tv_btn.setEnabled(True)
        self._refresh_tv_btn.setEnabled(True)
        self._overlay_worker = None
        self._overlay_status_text.setPlainText(f"Lookup failed: {message}")
        self._resize_overlays_popover()

    def _on_include_lptv_toggled(self, checked: bool) -> None:
        self._spectrum_widget.set_include_lptv(checked)

    def _on_replay_options_changed(self) -> None:
        if isinstance(self._driver, ReplayDriver):
            self._driver.set_playback_options(
                speed=float(self._replay_speed_combo.currentData()),
                loop=self._replay_loop_chk.isChecked(),
            )

    def _on_sim_overload_toggled(self, checked: bool) -> None:
        if isinstance(self._driver, SimulatedDriver):
            self._driver.set_overload_test_level(-2.0 if checked else None)

    def _default_recording_range_mhz(self) -> tuple[float, float]:
        """Return the actual frequency range (start_mhz, stop_mhz) for a new recording filename."""
        if self._current_driver_mode() == "replay":
            if self._captured_sweeps:
                s = self._captured_sweeps[-1].settings
                return s.start_hz / 1e6, s.stop_hz / 1e6
            if isinstance(self._driver, ReplayDriver):
                s = self._driver._settings
                return s.start_hz / 1e6, s.stop_hz / 1e6
        return float(self._start_mhz_spin.value()), float(self._stop_mhz_spin.value())

    def _prepare_settings_for_recording(self) -> bool:
        """Lock Auto attenuation and apply any pending RF settings before recording starts."""
        if self._current_driver_mode() == "replay":
            return True
        if self._driver is None or not self._driver.is_connected:
            return False

        atten_locked = False
        if not self._lna_checkbox.isChecked() and self._atten_combo.currentData() is None:
            fixed_db = 0
            if isinstance(self._driver, TinySADriver):
                try:
                    fixed_db = self._driver.query_attenuation_db()
                except Exception:
                    fixed_db = 0
            idx = self._atten_combo.findData(fixed_db)
            if idx >= 0:
                self._atten_combo.setCurrentIndex(idx)
            atten_locked = True

        if not self._settings_dirty and self._settings_applied_to_driver and not atten_locked:
            return True

        if self._is_streaming() and not self._stop_worker():
            return False
        try:
            applied = self._apply_settings_to_driver(self._driver)
        except FrequencyRangeError as exc:
            self._show_ultra_mode_warning(str(exc))
            return False
        except DeviceError as exc:
            QMessageBox.warning(self, "Configuration Error", str(exc))
            return False
        if not applied:
            return False
        self._reset_session_state()
        return True

    def _lock_attenuation_before_recording(self) -> bool:
        """Never allow Auto attenuation during recording; lock to fixed integer dB."""
        return self._prepare_settings_for_recording()

    def _refresh_recording_status_label(self) -> None:
        if self._recorder is None or not self._recorder.is_open:
            self._top_rec_badge.setVisible(False)
            return
        elapsed_s = (
            time.monotonic() - self._record_started_mono
            if self._record_started_mono is not None
            else 0.0
        )
        elapsed_str = _format_duration_mmss(elapsed_s)
        if self._record_target_seconds is not None:
            target_str = _format_duration_mmss(self._record_target_seconds)
            self._top_rec_badge.setText(f"● REC {elapsed_str}/{target_str}")
        else:
            self._top_rec_badge.setText(f"● REC {elapsed_str}")
        self._top_rec_badge.setVisible(True)

    def _on_recording_timer_tick(self) -> None:
        if not self._is_recording():
            self._record_timer.stop()
            return
        self._refresh_recording_status_label()
        if self._record_started_mono is not None and self._record_target_seconds is not None:
            elapsed = time.monotonic() - self._record_started_mono
            if elapsed >= self._record_target_seconds:
                count = self._recorder.sweep_count if self._recorder else 0
                self._stop_recording()
                self._stop_worker(show_warning=False)
                self._update_sanity_panel_and_overlap_banner()
                self._update_controls_state()
                self._status_conn.setText(
                    f"Timed recording complete ({count} sweeps, stream stopped). Ready to export."
                )

    def _on_toggle_recording(self) -> None:
        if self._is_recording():
            saved_path = self._recorder.path if self._recorder else Path("")
            count = self._recorder.sweep_count if self._recorder else 0
            self._stop_recording()
            self._status_conn.setText(f"Saved {count} sweeps to {saved_path.name}.")
            self._update_controls_state()
            return

        if self._device_info is None:
            return

        prefs = self._export_prefs_store.prefs
        choice = prompt_record_session_options(
            self,
            initial_label=self._session_label or prefs.last_label,
            initial_antenna=self._session_antenna or prefs.last_antenna,
            initial_location=self._session_location or prefs.last_location,
            initial_duration_s=prefs.last_duration_s,
        )
        if choice is None:
            return

        self._session_label = choice.label
        self._session_antenna = choice.antenna
        self._session_location = choice.location
        self._persist_prefs(
            last_label=choice.label,
            last_antenna=choice.antenna,
            last_location=choice.location,
            last_duration_s=choice.duration_s,
        )

        if not self._prepare_settings_for_recording():
            return

        start_mhz, stop_mhz = self._default_recording_range_mhz()
        venue = choice.location or choice.label
        default_name = build_default_export_filename(
            start_mhz,
            stop_mhz,
            venue=venue,
            trace_label="Session",
            extension=".jsonl.gz",
        )
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Save RF Scan Recording",
            default_name,
            "Compressed Session (*.jsonl.gz);;JSON Lines Session (*.jsonl)",
        )
        if not path_str:
            return

        self.start_recording_to_path(
            Path(path_str),
            label=choice.label,
            antenna=choice.antenna,
            location=choice.location,
            duration_s=choice.duration_s,
        )

    def start_recording_to_path(
        self,
        path: Path,
        *,
        label: str | None = None,
        antenna: str | None = None,
        location: str | None = None,
        duration_s: int | None = None,
    ) -> bool:
        """Lock attenuation, start session recorder, and start timed Max-Hold capture if selected."""
        if self._device_info is None:
            return False

        if not self._prepare_settings_for_recording():
            return False

        try:
            eff_label = self._session_label if label is None else label
            eff_antenna = self._session_antenna if antenna is None else antenna
            eff_location = self._session_location if location is None else location
            recorder = SessionRecorder(
                path,
                self._device_info,
                notes=eff_label,
                antenna=eff_antenna,
                location=eff_location,
                extra={"unit_verification": self._current_verification_dict()},
            )
            recorder.open()
            self._recorder = recorder
            self._session_recording_path = Path(path)
            self._record_started_mono = time.monotonic()
            self._record_target_seconds = None if duration_s is None else int(duration_s)

            if self._record_target_seconds is not None:
                self._reset_session_state()

            self._bar_record_btn.setText("Stop Recording")
            self._bar_record_btn.setProperty("danger", True)
            _repolish(self._bar_record_btn)
            self._record_timer.start()
            self._refresh_recording_status_label()

            if not self._is_streaming():
                self._start_worker()
            self._update_controls_state()
            return True
        except Exception as exc:
            self._stop_recording()
            QMessageBox.warning(self, "Recording Error", f"Could not open recording file: {exc}")
            return False

    def _stop_recording(self) -> None:
        self._record_timer.stop()
        self._record_started_mono = None
        self._record_target_seconds = None
        self._top_rec_badge.setVisible(False)
        if self._recorder is not None:
            try:
                self._recorder.close()
            finally:
                self._recorder = None
        self._bar_record_btn.setText("Record Session...")
        self._bar_record_btn.setProperty("danger", False)
        _repolish(self._bar_record_btn)
        self._update_controls_state()

    def _show_error_dialog(self, title: str, message: str, exc: BaseException) -> None:
        show_error_dialog(self, title, message, exc, log=logger)

    def _stop_stream_if_running_for_export(self, *, auto_confirm: bool | None = None) -> bool:
        """If a live scan/recording is running, prompt to stop it cleanly before snapshotting."""
        if not self._is_streaming() and not self._is_recording():
            return True

        if auto_confirm is None:
            if not confirm_stop_stream_for_export(self):
                return False
        elif not auto_confirm:
            return False

        self._stop_recording()
        if not self._stop_worker():
            return False
        self._status_conn.setText("Stream stopped for export.")
        self._update_sanity_panel_and_overlap_banner()
        self._update_controls_state()
        return True

    def _active_recording_path(self) -> Path | None:
        if self._recorder is not None:
            return self._recorder.path
        if self._session_recording_path is not None:
            return self._session_recording_path
        if self._current_driver_mode() == "replay" and self._replay_path is not None:
            return self._replay_path
        return None

    def _memory_truncation_notice(self, sweeps_used: int) -> str | None:
        if self._total_sweep_count <= sweeps_used:
            return None
        msg = (
            f"Uses the last {sweeps_used:,} of {self._total_sweep_count:,} sweeps "
            "(on-screen Max Hold includes earlier sweeps)."
        )
        rec_path = self._active_recording_path()
        if rec_path is not None:
            msg += f" The recording ({rec_path.name}) has every sweep."
        return msg

    def _snapshot_for_export(
        self,
        mode: AggregationMode,
    ) -> tuple[tuple[Sweep, ...], SanityCheckReport]:
        """Freeze an immutable sweep snapshot and preset-aware sanity report."""
        sweeps_snapshot = tuple(self._captured_sweeps)
        rfe_flag: bool | None = True if self._force_rfe_integrity_checks else None
        report = run_pre_export_sanity_checks(
            sweeps_snapshot,
            aggregation=mode,
            preset=self._effective_data_preset(),
            run_rfe_integrity=rfe_flag,
        )
        return sweeps_snapshot, report

    def export_wwb_to_path(
        self,
        output_path: str | Path,
        *,
        aggregation: AggregationMode | str | None = None,
        stop_if_running: bool | None = None,
        allow_warnings: bool = True,
        write_sidecar: bool = True,
        allow_simulated: bool = False,
    ) -> WwbExportResult | None:
        """Stop stream if requested, snapshot captures, and export Coordination CSV + optional sidecar."""
        if not self._captured_sweeps:
            raise ValueError("No sweeps captured yet to export.")
        if not self._stop_stream_if_running_for_export(auto_confirm=stop_if_running):
            return None

        mode = coerce_enum(
            self._export_prefs_store.prefs.last_trace if aggregation is None else aggregation,
            AggregationMode,
        )
        sweeps_snapshot, report = self._snapshot_for_export(mode)
        rec_path = self._active_recording_path()
        return export_sweeps_to_wwb_csv(
            output_path,
            sweeps_snapshot,
            aggregation=mode,
            enforce_min_step=True,
            device_info=self._device_info,
            session_label=self._session_label,
            antenna=self._session_antenna,
            location=self._session_location,
            allow_warnings=allow_warnings,
            write_metadata_sidecar=write_sidecar,
            sanity_report=report,
            preset=self._effective_data_preset(),
            allow_simulated=allow_simulated,
            total_sweeps_captured=self._total_sweep_count,
            recording_file=rec_path.name if rec_path is not None else None,
        )

    def export_generic_to_path(
        self,
        output_path: str | Path,
        *,
        aggregation: AggregationMode | str | None = None,
        stop_if_running: bool | None = None,
    ) -> GenericCsvExportResult | None:
        """Stop stream if requested, snapshot captures, and export Analysis CSV."""
        if not self._captured_sweeps:
            raise ValueError("No sweeps captured yet to export.")
        if not self._stop_stream_if_running_for_export(auto_confirm=stop_if_running):
            return None

        mode = coerce_enum(
            self._export_prefs_store.prefs.last_trace if aggregation is None else aggregation,
            AggregationMode,
        )
        sweeps_snapshot = tuple(self._captured_sweeps)
        return export_sweeps_to_generic_csv(
            output_path,
            sweeps_snapshot,
            aggregation=mode,
            session_label=self._session_label,
        )

    def _on_export_clicked(self) -> None:
        if not self._captured_sweeps:
            QMessageBox.information(self, "Export Scan", "No sweeps captured yet to export.")
            return
        if not self._stop_stream_if_running_for_export():
            return

        prefs = self._export_prefs_store.prefs
        data_preset = self._effective_data_preset()
        default_fmt = prefs.resolve_format_for_preset(
            data_preset.name,
            data_preset.check_profile,
        )
        is_sim = is_simulated_scan(tuple(self._captured_sweeps), self._device_info)
        rec_path = self._active_recording_path()
        rec_file = rec_path.name if rec_path is not None else None
        trunc_notice = self._memory_truncation_notice(len(self._captured_sweeps))
        choice = prompt_export_options(
            self,
            initial_format=default_fmt,
            initial_trace=prefs.last_trace,
            initial_write_sidecar=prefs.write_sidecar,
            initial_label=self._session_label or prefs.last_label,
            initial_antenna=self._session_antenna or prefs.last_antenna,
            initial_location=self._session_location or prefs.last_location,
            check_profile=data_preset.check_profile,
            initial_threshold_db=prefs.signal_threshold_db,
            initial_include_waterfall=prefs.include_waterfall_in_pdf,
            is_simulated=is_sim,
            truncation_notice=trunc_notice,
        )
        if choice is None:
            return

        self._session_label = choice.label
        self._session_antenna = choice.antenna
        self._session_location = choice.location
        self._persist_prefs(
            last_format=choice.export_format,
            last_trace=choice.aggregation,
            write_sidecar=choice.write_sidecar,
            last_label=choice.label,
            last_antenna=choice.antenna,
            last_location=choice.location,
            format_by_preset=prefs.with_preset_format(
                data_preset.name, choice.export_format
            ),
            signal_threshold_db=choice.signal_threshold_db,
            include_waterfall_in_pdf=choice.include_waterfall,
        )

        sweeps_snapshot = tuple(self._captured_sweeps)
        if not sweeps_snapshot:
            QMessageBox.information(self, "Export Scan", "No sweeps captured yet to export.")
            return

        latest = sweeps_snapshot[-1]
        start_mhz = float(min(latest.frequencies_hz[0], latest.frequencies_hz[-1])) / 1e6
        stop_mhz = float(max(latest.frequencies_hz[0], latest.frequencies_hz[-1])) / 1e6
        scan_dt = scan_datetime_local(sweeps_snapshot)
        venue = choice.location or choice.label
        label = choice.label
        antenna = choice.antenna
        location = choice.location

        fmt = choice.export_format
        mode = choice.aggregation
        is_sim = is_simulated_scan(sweeps_snapshot, self._device_info)

        if fmt in (ExportFormat.COORDINATION_CSV, ExportFormat.SENNHEISER_WSM):
            if is_sim:
                QMessageBox.warning(self, "Export Blocked", SIMULATED_COORDINATION_BLOCK_MSG)
                return
            try:
                sweeps_snapshot, report = self._snapshot_for_export(mode)
            except Exception as exc:
                self._show_error_dialog("Export Error", "Failed to prepare export snapshot", exc)
                return

            if report.has_blocks:
                target = "Sennheiser WSM CSV" if fmt == ExportFormat.SENNHEISER_WSM else "coordination scan"
                show_wwb_blocked_dialog(self, report, target_label=target)
                return

            if report.warnings and not confirm_wwb_warnings_dialog(self, report):
                return

            default_name = build_default_export_filename(
                start_mhz,
                stop_mhz,
                venue=venue,
                trace_label=format_aggregation_label(mode),
                extension=".csv",
                now=scan_dt,
            )
            title = (
                "Export Sennheiser WSM CSV"
                if fmt == ExportFormat.SENNHEISER_WSM
                else "Export Coordination CSV"
            )
            path_str, _ = QFileDialog.getSaveFileName(self, title, default_name, "CSV File (*.csv)")
            if not path_str:
                return

            try:
                if fmt == ExportFormat.COORDINATION_CSV:
                    result = export_sweeps_to_wwb_csv(
                        path_str,
                        sweeps_snapshot,
                        aggregation=mode,
                        enforce_min_step=True,
                        device_info=self._device_info,
                        session_label=label,
                        antenna=antenna,
                        location=location,
                        allow_warnings=True,
                        write_metadata_sidecar=choice.write_sidecar,
                        sanity_report=report,
                        preset=data_preset,
                        unit_verification=self._current_verification_dict(),
                        total_sweeps_captured=self._total_sweep_count,
                        recording_file=rec_file,
                    )
                    show_wwb_export_complete_dialog(self, result)
                else:
                    wsm_res = export_sweeps_to_wsm_csv(
                        path_str,
                        sweeps_snapshot,
                        aggregation=mode,
                        device_info=self._device_info,
                        session_label=label,
                        antenna=antenna,
                        location=location,
                        allow_warnings=True,
                        write_metadata_sidecar=choice.write_sidecar,
                        sanity_report=report,
                        preset=data_preset,
                        unit_verification=self._current_verification_dict(),
                        total_sweeps_captured=self._total_sweep_count,
                        recording_file=rec_file,
                    )
                    sweep_word = "sweep" if wsm_res.sweep_count == 1 else "sweeps"
                    wsm_lines = [
                        f"File: {wsm_res.output_path.name}",
                        (
                            f"Scan: {wsm_res.start_mhz:.1f} to {wsm_res.stop_mhz:.1f} MHz, "
                            f"{format_aggregation_label(wsm_res.aggregation)}, "
                            f"{wsm_res.sweep_count} {sweep_word} ({wsm_res.point_count:,} points)"
                        ),
                    ]
                    if wsm_res.metadata_path is not None:
                        wsm_lines.append(
                            f"Scan info: Saved alongside the CSV as {wsm_res.metadata_path.name}"
                        )
                    wsm_lines.append("")
                    wsm_lines.append("Saved in RF Explorer WSM-compatible layout (pending import check).")
                    show_export_complete_dialog(
                        self,
                        headline="Saved Sennheiser WSM CSV",
                        lines=wsm_lines,
                        output_path=wsm_res.output_path,
                    )
            except Exception as exc:
                self._show_error_dialog("Export Error", "Failed to export CSV", exc)
            return

        if fmt == ExportFormat.SURVEY_REPORT_PDF:
            default_name = build_default_export_filename(
                start_mhz,
                stop_mhz,
                venue=venue,
                trace_label="Survey Report",
                extension=".pdf",
                is_simulated=is_sim,
                now=scan_dt,
            )
            path_str, _ = QFileDialog.getSaveFileName(
                self, "Save Survey Report", default_name, "PDF Document (*.pdf)"
            )
            if not path_str:
                return
            try:
                path_obj = ensure_simulated_filename(path_str, is_simulated=is_sim)
                sweeps_snapshot, report = self._snapshot_for_export(AggregationMode.MAX_HOLD)
                spec_pix = self._spectrum_widget.render_report_spectrum_pixmap()
                wf_pix = (
                    self._spectrum_widget.render_report_waterfall_pixmap()
                    if choice.include_waterfall
                    else None
                )
                pdf_res = export_survey_report_pdf(
                    path_obj,
                    sweeps_snapshot,
                    preset=data_preset,
                    device_info=self._device_info,
                    sanity_report=report,
                    signal_threshold_db=choice.signal_threshold_db,
                    session_label=label,
                    antenna=antenna,
                    location=location,
                    plot_pixmap=spec_pix,
                    waterfall_pixmap=wf_pix,
                    include_waterfall=choice.include_waterfall,
                    internal_spurs=self._active_internal_spurs,
                    tv_stations=self._last_overlay_result.stations if self._last_overlay_result is not None else (),
                    is_simulated=is_sim,
                    total_sweeps_captured=self._total_sweep_count,
                    recording_path=rec_path,
                )
                if is_sim:
                    latest_s = sweeps_snapshot[-1]
                    write_export_metadata_sidecar(
                        pdf_res.output_path,
                        format_id="survey_report_pdf",
                        freqs_hz=latest_s.frequencies_hz,
                        min_step_khz=latest_s.settings.step_khz,
                        resampled_to_25khz=False,
                        aggregation=AggregationMode.MAX_HOLD,
                        sweep_count=len(sweeps_snapshot),
                        duration_s=max(0.0, float(sweeps_snapshot[-1].timestamp - sweeps_snapshot[0].timestamp)) if len(sweeps_snapshot) >= 2 else float(latest_s.sweep_time_s),
                        device_info=self._device_info,
                        settings_dict=latest_s.settings.to_dict(),
                        session_label=label,
                        antenna=antenna,
                        location=location,
                        sanity_report=report,
                        preset_name=data_preset.name,
                        is_simulated=True,
                        scan_timestamp=scan_timestamp_epoch(sweeps_snapshot),
                        total_sweeps_captured=self._total_sweep_count,
                        recording_file=rec_file,
                    )
                page_word = "page" if pdf_res.page_count == 1 else "pages"
                show_export_complete_dialog(
                    self,
                    headline="Saved survey report",
                    lines=[
                        f"File: {pdf_res.output_path.name}",
                        (
                            f"Report: {pdf_res.page_count} {page_word}, "
                            f"{pdf_res.signal_count} detected signal(s), "
                            f"{pdf_res.start_mhz:.1f} to {pdf_res.stop_mhz:.1f} MHz"
                        ),
                    ],
                    output_path=pdf_res.output_path,
                )
            except Exception as exc:
                self._show_error_dialog("Export Error", "Failed to save survey report PDF", exc)
            return

        if fmt == ExportFormat.SIGNAL_LIST_CSV:
            default_name = build_default_export_filename(
                start_mhz,
                stop_mhz,
                venue=venue,
                trace_label="Signals",
                extension=".csv",
                is_simulated=is_sim,
                now=scan_dt,
            )
            path_str, _ = QFileDialog.getSaveFileName(
                self, "Export Signal List CSV", default_name, "CSV File (*.csv)"
            )
            if not path_str:
                return
            try:
                path_obj = ensure_simulated_filename(path_str, is_simulated=is_sim)
                sig_res = export_sweeps_to_signal_list_csv(
                    path_obj,
                    sweeps_snapshot,
                    aggregation=mode,
                    threshold_db=choice.signal_threshold_db,
                    preset=data_preset,
                    internal_spurs=self._active_internal_spurs,
                    tv_stations=self._last_overlay_result.stations if self._last_overlay_result is not None else (),
                )
                if is_sim:
                    latest_s = sweeps_snapshot[-1]
                    write_export_metadata_sidecar(
                        sig_res.output_path,
                        format_id="signal_list_csv",
                        freqs_hz=latest_s.frequencies_hz,
                        min_step_khz=latest_s.settings.step_khz,
                        resampled_to_25khz=False,
                        aggregation=mode,
                        sweep_count=len(sweeps_snapshot),
                        duration_s=max(0.0, float(sweeps_snapshot[-1].timestamp - sweeps_snapshot[0].timestamp)) if len(sweeps_snapshot) >= 2 else float(latest_s.sweep_time_s),
                        device_info=self._device_info,
                        settings_dict=latest_s.settings.to_dict(),
                        session_label=label,
                        antenna=antenna,
                        location=location,
                        sanity_report=None,
                        preset_name=data_preset.name,
                        is_simulated=True,
                        scan_timestamp=scan_timestamp_epoch(sweeps_snapshot),
                        total_sweeps_captured=self._total_sweep_count,
                        recording_file=rec_file,
                    )
                show_export_complete_dialog(
                    self,
                    headline="Saved signal list CSV",
                    lines=[
                        f"File: {sig_res.output_path.name}",
                        (
                            f"Detected: {sig_res.signal_count} signal(s) above "
                            f"{sig_res.noise_floor_dbm + sig_res.threshold_db:.1f} dBm "
                            f"(+{sig_res.threshold_db:g} dB threshold)"
                        ),
                        "Sorted strongest first with channel labels where available.",
                    ],
                    output_path=sig_res.output_path,
                )
            except Exception as exc:
                self._show_error_dialog("Export Error", "Failed to export signal list CSV", exc)
            return

        if fmt == ExportFormat.ANALYSIS_CSV:
            try:
                sweeps_snapshot, report = self._snapshot_for_export(mode)
            except Exception as exc:
                self._show_error_dialog("Export Error", "Failed to prepare analysis CSV snapshot", exc)
                return

            if not confirm_generic_warnings_dialog(self, report):
                return

            default_name = build_default_export_filename(
                start_mhz,
                stop_mhz,
                venue=venue,
                trace_label=format_aggregation_label(mode),
                extension=".csv",
                is_simulated=is_sim,
                now=scan_dt,
            )
            path_str, _ = QFileDialog.getSaveFileName(
                self, "Export Analysis CSV", default_name, "CSV File (*.csv)"
            )
            if not path_str:
                return
            try:
                gen_res = export_sweeps_to_generic_csv(
                    path_str,
                    sweeps_snapshot,
                    aggregation=mode,
                    session_label=label,
                    device_info=self._device_info,
                    antenna=antenna,
                    location=location,
                    total_sweeps_captured=self._total_sweep_count,
                    recording_file=rec_file,
                )
                show_generic_export_complete_dialog(self, gen_res)
            except Exception as exc:
                self._show_error_dialog("Export Error", "Failed to export analysis CSV", exc)
            return

        if fmt == ExportFormat.SESSION_ARCHIVE:
            default_name = build_default_export_filename(
                start_mhz,
                stop_mhz,
                venue=venue,
                trace_label="Session",
                extension=".jsonl.gz",
                is_simulated=is_sim,
                now=scan_dt,
            )
            path_str, _ = QFileDialog.getSaveFileName(
                self,
                "Save Replayable Session",
                default_name,
                "Compressed Session (*.jsonl.gz);;JSON Lines Session (*.jsonl)",
            )
            if not path_str:
                return
            try:
                arch_res = export_sweeps_to_session_archive(
                    path_str,
                    sweeps_snapshot,
                    device_info=self._device_info,
                    notes=label,
                    antenna=antenna,
                    location=location,
                    extra={"unit_verification": self._current_verification_dict()},
                )
                sweep_word = "sweep" if arch_res.sweep_count == 1 else "sweeps"
                show_export_complete_dialog(
                    self,
                    headline="Saved replayable session",
                    lines=[
                        f"File: {arch_res.output_path.name}",
                        (
                            f"Scan: {arch_res.start_mhz:.1f} to {arch_res.stop_mhz:.1f} MHz, "
                            f"{arch_res.sweep_count} {sweep_word} ({arch_res.point_count:,} points/sweep)"
                        ),
                        "Open this file later in Recorded Session Replay to review or re-export.",
                    ],
                    output_path=arch_res.output_path,
                )
            except Exception as exc:
                self._show_error_dialog("Export Error", "Failed to save session archive", exc)
            return

        if fmt == ExportFormat.SPECTRUM_SNAPSHOT:
            default_name = build_default_export_filename(
                start_mhz,
                stop_mhz,
                venue=venue,
                trace_label=format_aggregation_label(mode),
                extension=".png",
                is_simulated=is_sim,
                now=scan_dt,
            )
            path_str, _ = QFileDialog.getSaveFileName(
                self, "Save Spectrum Snapshot", default_name, "PNG Image (*.png)"
            )
            if not path_str:
                return
            try:
                out_path = ensure_simulated_filename(Path(path_str), is_simulated=is_sim)
                if out_path.suffix.lower() != ".png":
                    out_path = out_path.with_suffix(".png")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                sweeps_snapshot, _ = self._snapshot_for_export(mode)
                if choice.light_theme:
                    from pedestal_rf.report_pdf import render_survey_plot_pixmap

                    raw_pix = render_survey_plot_pixmap(
                        sweeps_snapshot, preset=data_preset, width=1280, height=620
                    )
                else:
                    raw_pix = self._spectrum_widget.grab()
                range_text = f"{start_mhz:.1f} to {stop_mhz:.1f} MHz"
                trace_text = format_aggregation_label(mode)
                stamp_text = scan_datetime_local(sweeps_snapshot).strftime("%Y-%m-%d %H:%M")
                annotated = render_spectrum_snapshot_pixmap(
                    raw_pix,
                    filename=out_path.name,
                    range_text=range_text,
                    trace_text=trace_text,
                    timestamp_text=stamp_text,
                    light_theme=choice.light_theme,
                    is_simulated=is_sim,
                )
                if not annotated.save(str(out_path), "PNG"):
                    raise OSError(f"Failed to write PNG image to {out_path}")
                if is_sim:
                    latest_s = sweeps_snapshot[-1]
                    write_export_metadata_sidecar(
                        out_path,
                        format_id="spectrum_snapshot_png",
                        freqs_hz=latest_s.frequencies_hz,
                        min_step_khz=latest_s.settings.step_khz,
                        resampled_to_25khz=False,
                        aggregation=mode,
                        sweep_count=len(sweeps_snapshot),
                        duration_s=max(0.0, float(sweeps_snapshot[-1].timestamp - sweeps_snapshot[0].timestamp)) if len(sweeps_snapshot) >= 2 else float(latest_s.sweep_time_s),
                        device_info=self._device_info,
                        settings_dict=latest_s.settings.to_dict(),
                        session_label=label,
                        antenna=antenna,
                        location=location,
                        sanity_report=None,
                        preset_name=data_preset.name,
                        is_simulated=True,
                        scan_timestamp=scan_timestamp_epoch(sweeps_snapshot),
                        total_sweeps_captured=self._total_sweep_count,
                        recording_file=rec_file,
                    )
                show_export_complete_dialog(
                    self,
                    headline="Saved spectrum snapshot",
                    lines=[
                        f"File: {out_path.name}",
                        f"Scan: {range_text}, {trace_text}",
                        "Includes the current plot, waterfall, and active overlays.",
                    ],
                    output_path=out_path,
                )
            except Exception as exc:
                self._show_error_dialog("Export Error", "Failed to save spectrum snapshot", exc)

    def _load_internal_spurs_for_unit(self, info: DeviceInfo) -> None:
        mapped = self._spur_store.get(info.device_id, info.firmware_version)
        self._active_spur_map = mapped
        self._active_internal_spurs = list(mapped.spurs) if mapped is not None else []
        self._spectrum_widget.set_internal_spurs(self._active_internal_spurs)
        self._chk_internal_spurs.setText(f"Internal Spurs ({len(self._active_internal_spurs)} mapped)")

    def _clear_internal_spurs(self) -> None:
        self._active_spur_map = None
        self._active_internal_spurs = []
        self._spectrum_widget.set_internal_spurs([])
        self._chk_internal_spurs.setText("Internal Spurs (0 mapped)")

    def _build_current_spur_settings(self) -> SweepSettings:
        start_hz, stop_hz, points, rbw, _lna, atten, ultra, _offset_db, seg_size = (
            self._read_ui_rf_params()
        )
        return SweepSettings(
            start_hz=start_hz,
            stop_hz=stop_hz,
            points=points,
            rbw_khz=rbw,
            lna=False,
            attenuation_db=0 if atten is None else atten,
            ultra_mode=ultra,
            cable_offset_db=0.0,
            segment_size=seg_size,
        )

    def _connect_for_verify_dialog(
        self,
    ) -> tuple[SpectrumAnalyzerDriver | None, DeviceInfo | None, TinySAProfile | None]:
        self._on_connect_clicked()
        if self._driver is not None and self._driver.is_connected and self._device_info is not None:
            prof = self._active_profile if isinstance(self._active_profile, TinySAProfile) else None
            return self._driver, self._device_info, prof
        return None, None, None

    def _on_verify_unit_clicked(self) -> None:
        if self._current_driver_mode() == "replay":
            QMessageBox.information(
                self, "Verify tinySA Unit", "Connect to a tinySA unit to run CAL verification."
            )
            return
        if self._current_driver_mode() == "rfexplorer" or isinstance(self._driver, RFExplorerDriver):
            QMessageBox.information(
                self,
                "Verify tinySA Unit",
                "RF Explorer units do not have a built-in CAL output. Use Device > Compare with reference scan instead.",
            )
            return
        if self._is_recording():
            box = QMessageBox(self)
            box.setIconPixmap(make_question_icon_pixmap())
            box.setWindowTitle("Verify tinySA Unit")
            box.setText("Stop recording before verifying this unit")
            box.setInformativeText(
                "CAL verification pauses scanning and injects a reference signal. "
                "Stop the active recording first so it does not capture the CAL tone."
            )
            stop_btn = box.addButton("Stop Recording", QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(stop_btn)
            box.exec()
            if box.clickedButton() is not stop_btn:
                return
            self._stop_recording()
            if not self._stop_worker():
                return

        stream_was_active = self._is_streaming()
        if stream_was_active and not self._stop_worker():
            return

        profile = (
            self._active_profile
            if isinstance(self._active_profile, TinySAProfile)
            else get_tinysa_profile(TinySAModel.ULTRA_PLUS_ZS406)
        )
        dlg = VerifyUnitDialog(
            driver=self._driver,
            profile=profile,
            device_info=self._device_info,
            spur_settings=self._build_current_spur_settings(),
            last_verification=self._last_verification,
            last_spur_map=self._active_spur_map,
            stream_was_active=stream_was_active,
            connect_callback=self._connect_for_verify_dialog,
            parent=self,
        )
        self._active_verify_dialog = dlg
        dlg.verification_completed.connect(self._on_verify_finished)
        dlg.spur_map_completed.connect(self._on_spur_map_completed)
        dlg.save_diagnostic_requested.connect(self._on_save_diagnostic_clicked)
        try:
            dlg.exec()
        finally:
            self._active_verify_dialog = None
            cal_off = getattr(self._driver, "ensure_cal_output_off", None)
            if callable(cal_off):
                try:
                    cal_off()
                except Exception:
                    pass
            if dlg.ran_check:
                self._check_antenna_on_next_sweep = True
                self._no_signal_banner.setVisible(False)
            self._update_controls_state()

    def _on_verify_finished(self, result: UnitVerificationResult) -> None:
        self._verify_worker = None
        self._verification_store.save_result(result)
        self._last_verification = result
        self._refresh_device_info_label()
        self._update_controls_state()
        self._status_conn.setText(
            "CAL verification passed." if result.passed else "CAL verification failed."
        )

    def _on_spur_map_completed(self, result: SpurMapResult) -> None:
        self._spur_store.save_result(result)
        self._active_spur_map = result
        self._active_internal_spurs = list(result.spurs)
        self._spectrum_widget.set_internal_spurs(self._active_internal_spurs)
        self._chk_internal_spurs.setText(f"Internal Spurs ({len(self._active_internal_spurs)} mapped)")
        self._status_conn.setText(
            f"Mapped {len(result.spurs)} internal spur(s) for {result.unit_id}."
        )

    def _on_verify_failed(self, message: str) -> None:
        self._verify_worker = None
        self._update_controls_state()
        self._status_conn.setText(f"CAL verification error: {message}")
        QMessageBox.warning(self, "Unit Verification Error", message)

    def _on_save_diagnostic_clicked(self) -> None:
        prefix = (
            "rfexplorer-diagnostic"
            if isinstance(self._driver, RFExplorerDriver)
            or self._current_driver_mode() == "rfexplorer"
            else "tinysa-diagnostic"
        )
        default_name = f"{prefix}-{datetime.now().strftime('%Y-%m-%d_%H%M%S')}.zip"
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Save Device Diagnostic",
            default_name,
            "ZIP Archive (*.zip)",
        )
        if not path_str:
            return
        out_path = Path(path_str)
        if self._driver is not None and self._driver.is_connected and self._current_driver_mode() != "replay":
            if self._is_streaming() and not self._stop_worker():
                return
            self._pending_diag_path = out_path
            worker = DiagnosticCaptureWorker(self._driver, parent=self)
            worker.dumps_finished.connect(self._on_diag_dumps_finished)
            worker.dumps_failed.connect(self._on_diag_dumps_failed)
            self._diag_worker = worker
            self._status_conn.setText("Collecting device diagnostic data...")
            worker.start()
            return
        self._finish_write_diagnostic(out_path, [])

    def _on_diag_dumps_finished(self, dumps: list[DiagnosticDumpSample]) -> None:
        self._diag_worker = None
        out_path = self._pending_diag_path
        self._pending_diag_path = None
        if out_path is not None:
            self._finish_write_diagnostic(out_path, dumps)

    def _on_diag_dumps_failed(self, message: str) -> None:
        self._diag_worker = None
        out_path = self._pending_diag_path
        self._pending_diag_path = None
        if out_path is not None:
            self._finish_write_diagnostic(out_path, [])
            self._status_conn.setText(f"Saved diagnostic metadata (raw dump skipped: {message}).")

    def _finish_write_diagnostic(self, out_path: Path, dumps: list[DiagnosticDumpSample]) -> None:
        if self._unsupported_probe is not None:
            version_text = self._unsupported_probe.version_text
            info_text = self._unsupported_probe.info_text
            detected_profile = self._unsupported_probe.detected_model
            firmware_version = version_text
            ver_result = None
        elif isinstance(self._driver, RFExplorerDriver):
            version_text = (
                self._driver.model_info.raw_line if self._driver.model_info else self._driver.c0_raw_text
            )
            info_text = self._driver.c0_raw_text
            detected_profile = self._driver.profile.model.value
            firmware_version = self._device_info.firmware_version if self._device_info else ""
            ver_result = None
        elif isinstance(self._driver, TinySADriver):
            version_text = self._driver.version_text
            info_text = self._driver.info_text
            detected_profile = self._driver.profile.model.value
            firmware_version = self._device_info.firmware_version if self._device_info else version_text
            ver_result = self._last_verification
        elif self._device_info is not None:
            version_text = self._device_info.firmware_version
            info_text = self._device_info.hardware_info
            detected_profile = self._device_info.model_id
            firmware_version = self._device_info.firmware_version
            ver_result = self._last_verification
        else:
            version_text = ""
            info_text = ""
            detected_profile = "not_connected"
            firmware_version = ""
            ver_result = None

        saved = write_device_diagnostic_zip(
            out_path,
            version_text=version_text,
            info_text=info_text,
            detected_profile=detected_profile,
            model_override=(None if self._model_override is None else self._model_override.value),
            firmware_version=firmware_version,
            raw_dumps=dumps,
            verification_result=ver_result,
        )
        self._status_conn.setText(f"Saved device diagnostic to {saved.name}.")
        show_export_complete_dialog(
            self,
            headline="Saved device diagnostic",
            lines=[
                f"File: {saved.name}",
                f"Profile: {detected_profile} ({len(dumps)} raw dump(s))",
                "Contains version/info strings, raw dumps, and CAL check only. No user files or paths.",
            ],
            output_path=saved,
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        self._pulse_timer.stop()
        if self._active_verify_dialog is not None:
            try:
                self._active_verify_dialog.cancel_and_cleanup()
            except Exception:
                pass
        self._stop_worker(show_warning=False)
        if self._overlay_worker is not None and self._overlay_worker.isRunning():
            self._overlay_worker.wait(1500)
        if self._seg_test_worker is not None and self._seg_test_worker.isRunning():
            self._seg_test_worker.wait(1500)
        if self._verify_worker is not None and self._verify_worker.isRunning():
            self._verify_worker.wait(1500)
        if self._diag_worker is not None and self._diag_worker.isRunning():
            self._diag_worker.wait(1500)
        self._stop_recording()
        if self._driver is not None:
            cal_off = getattr(self._driver, "ensure_cal_output_off", None)
            if callable(cal_off):
                try:
                    cal_off()
                except Exception:
                    pass
            self._driver.disconnect()
        super().closeEvent(event)
