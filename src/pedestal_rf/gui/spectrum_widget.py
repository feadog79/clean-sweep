"""Real-time pyqtgraph spectrum trace, toggleable RF overlays, and rolling waterfall display."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontDatabase, QGradient, QLinearGradient, QPixmap
from PySide6.QtWidgets import QLabel, QSplitter, QVBoxLayout, QWidget

from pedestal_rf.channel_plans import ChannelPlan
from pedestal_rf.devices.spurs import InternalSpur
from pedestal_rf.export_wwb import clamp_split_ratio
from pedestal_rf.gui.theme import DARK
from pedestal_rf.models import (
    INPUT_DANGER_DBM,
    INPUT_WARNING_DBM,
    NORMAL_MODE_MAX_HZ,
    NORMAL_MODE_MIN_HZ,
    Sweep,
)
from pedestal_rf.overlays import (
    US_SPECTRUM_BANDS,
    BandCategory,
    TBandMatch,
    TvStation,
)
from pedestal_rf.platform_utils import mono_font_families

DEFAULT_Y_MIN_DBM = -110.0
DEFAULT_Y_MAX_DBM = -10.0


def _build_inferno_colormap() -> np.ndarray:
    """256-entry perceptual Inferno RGBA lookup table so weak RF signals stay distinct."""
    stops = np.linspace(0.0, 1.0, 11)
    colors = np.array(
        [
            [0, 0, 4, 255],
            [20, 11, 52, 255],
            [59, 15, 112, 255],
            [100, 21, 110, 255],
            [140, 41, 129, 255],
            [182, 54, 121, 255],
            [222, 73, 104, 255],
            [247, 112, 92, 255],
            [254, 159, 109, 255],
            [253, 213, 157, 255],
            [252, 255, 164, 255],
        ],
        dtype=np.float64,
    )
    cmap = pg.ColorMap(stops, colors)
    return cmap.getLookupTable(0.0, 1.0, 256)


def _monospace_font(point_size: int, *, bold: bool = False) -> QFont:
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    font.setFamilies(list(mono_font_families()))
    font.setPointSize(point_size)
    if bold:
        font.setWeight(QFont.Weight.Bold)
    return font


def _max_hold_fill_brush() -> QBrush:
    """Subtle vertical amber gradient fill underneath the Max Hold trace."""
    grad = QLinearGradient(0.0, 0.0, 0.0, 1.0)
    grad.setCoordinateMode(QGradient.CoordinateMode.ObjectBoundingMode)
    grad.setColorAt(0.0, QColor(*DARK.max_fill_rgba_top))
    grad.setColorAt(0.55, QColor(*DARK.max_fill_rgba_mid))
    grad.setColorAt(1.0, QColor(*DARK.max_fill_rgba_bot))
    return QBrush(grad)


@dataclass
class _OverlayVisual:
    """Single shaded frequency band + zoom-aware label attached to the spectrum plot."""

    start_mhz: float
    stop_mhz: float
    region: pg.LinearRegionItem
    label: pg.TextItem
    min_span_fraction: float


_BAND_STYLES: dict[BandCategory, tuple[tuple[int, int, int, int], str, str]] = {
    # category -> (RGBA fill, border color, label text color)
    BandCategory.WIRELESS_SAFE: (DARK.overlay_safe_rgba, DARK.overlay_safe_border, DARK.overlay_safe_text),
    BandCategory.ISM_WIFI: (DARK.overlay_ism_rgba, DARK.overlay_ism_border, DARK.overlay_ism_text),
    BandCategory.BROADCAST: (DARK.overlay_broadcast_rgba, DARK.overlay_broadcast_border, DARK.overlay_broadcast_text),
    BandCategory.PROHIBITED: (DARK.overlay_prohibited_rgba, DARK.overlay_prohibited_border, DARK.overlay_prohibited_text),
    BandCategory.LAND_MOBILE: (DARK.overlay_lmr_rgba, DARK.overlay_lmr_border, DARK.overlay_lmr_text),
    BandCategory.TBAND: (DARK.tband_fill_rgba, DARK.overlay_tband_border, DARK.overlay_tband_text),
}


class SpectrumWaterfallWidget(QWidget):
    """Dual-pane real-time spectrum trace (top) and waterfall spectrogram (bottom)."""

    cursor_moved = Signal(float, float, str)  # (freq_mhz, level_dbm, overlay_context)
    splitter_ratio_changed = Signal(float)

    def __init__(
        self,
        *,
        waterfall_rows: int = 180,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._waterfall_rows = max(20, int(waterfall_rows))

        # Running trace state
        self._freqs_hz: np.ndarray | None = None
        self._latest_dbm: np.ndarray | None = None
        self._max_hold_dbm: np.ndarray | None = None
        self._avg_sum_dbm: np.ndarray | None = None
        self._avg_count: int = 0
        self._waterfall_buf: np.ndarray | None = None
        self._waterfall_levels: tuple[float, float] = (-118.0, -25.0)
        self._split_ratio: float = 0.70
        self._suppress_split_signal: bool = False

        self._show_live = True
        self._show_max_hold = True
        self._show_average = True
        self._cursor_trace: str = "max"  # "max", "avg", or "live"
        self._last_cursor_mhz: float | None = None
        self._hw_min_mhz: float = NORMAL_MODE_MIN_HZ / 1e6  # 0.1 MHz (100 kHz)
        self._hw_max_mhz: float = NORMAL_MODE_MAX_HZ / 1e6  # 900.0 MHz

        # Overlay state
        self._show_us_bands = False
        self._show_tv_stations = True
        self._show_detected_tv = True
        self._include_lptv = False
        self._show_tband = True
        self._tv_stations: list[TvStation] = []
        self._detected_tv_channels: list[tuple[float, float, str]] = []
        self._tband_matches: list[TBandMatch] = []

        self._band_visuals: list[_OverlayVisual] = []
        self._tv_visuals: list[_OverlayVisual] = []
        self._detected_tv_visuals: list[_OverlayVisual] = []
        self._tband_visuals: list[_OverlayVisual] = []
        self._channel_plan: ChannelPlan | None = None
        self._channel_plan_visuals: list[_OverlayVisual] = []
        self._show_planned_joins = False
        self._planned_joins_mhz: list[tuple[float, float]] = []
        self._join_lines: list[pg.PlotCurveItem] = []
        self._show_internal_spurs = True
        self._internal_spurs: list[InternalSpur] = []
        self._spur_labels: list[pg.TextItem] = []

        self._setup_ui()

    def _setup_ui(self) -> None:
        pg.setConfigOptions(antialias=False, background=DARK.bg_plot, foreground=DARK.text_primary)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._plot_splitter = QSplitter(Qt.Orientation.Vertical)
        self._plot_splitter.setObjectName("plotSplitter")
        self._plot_splitter.setChildrenCollapsible(False)
        self._plot_splitter.setHandleWidth(5)
        self._plot_splitter.splitterMoved.connect(self._on_splitter_moved)
        layout.addWidget(self._plot_splitter)

        # --- Top pane: Live Spectrum + floating top-right fixed-width cursor readout ---
        self._spec_container = QWidget()
        self._spec_container.installEventFilter(self)
        spec_layout = QVBoxLayout(self._spec_container)
        spec_layout.setContentsMargins(0, 0, 0, 0)
        spec_layout.setSpacing(0)

        self._spec_graphics = pg.GraphicsLayoutWidget()
        self._spec_graphics.ci.setContentsMargins(2, 2, 4, 0)
        spec_layout.addWidget(self._spec_graphics)

        self._spec_plot = self._spec_graphics.addPlot(row=0, col=0)
        axis_label_style = {"font-size": "11pt", "color": DARK.text_secondary}
        tick_font = _monospace_font(10)

        self._spec_plot.setLabel("left", "Level", units="dBm", **axis_label_style)
        self._spec_plot.setLabel("bottom", "Frequency", units="MHz", **axis_label_style)
        left_ax = self._spec_plot.getAxis("left")
        bottom_ax = self._spec_plot.getAxis("bottom")
        left_ax.setWidth(66)
        left_ax.setTickFont(tick_font)
        bottom_ax.setTickFont(tick_font)
        left_ax.setPen(pg.mkPen(DARK.divider))
        bottom_ax.setPen(pg.mkPen(DARK.divider))
        left_ax.setTextPen(pg.mkPen(DARK.text_secondary))
        bottom_ax.setTextPen(pg.mkPen(DARK.text_secondary))

        # Faint gridlines well below any trace intensity
        self._spec_plot.showGrid(x=True, y=True, alpha=0.09)
        self._spec_plot.enableAutoRange(x=False, y=False)
        self._spec_plot.setLimits(
            xMin=self._hw_min_mhz,
            xMax=self._hw_max_mhz,
            yMin=-160.0,
            yMax=30.0,
        )
        self._spec_plot.setXRange(450.0, 616.0, padding=0.0)
        self._spec_plot.setYRange(DEFAULT_Y_MIN_DBM, DEFAULT_Y_MAX_DBM, padding=0.02)
        self._spec_plot.setMouseEnabled(x=True, y=True)

        self._legend = self._spec_plot.addLegend(
            offset=(14, 12),
            brush=pg.mkBrush(*DARK.hud_bg_rgba),
            pen=pg.mkPen(DARK.divider),
            labelTextSize="10pt",
            labelTextColor=DARK.text_primary,
        )
        # Hide redundant in-plot legend; plot toolbar directly above has Live | Max | Avg pills.
        self._legend.setVisible(False)

        # Safety caution threshold line at 0 dBm (updated dynamically per active model)
        self._danger_line = pg.InfiniteLine(
            pos=0.0,
            angle=0,
            pen=pg.mkPen(QColor(*DARK.caution_line_rgba), width=1.2, style=Qt.PenStyle.DashLine),
            label="Caution (0 dBm)",
            labelOpts={
                "position": 0.90,
                "color": DARK.danger,
                "anchors": [(1.0, 1.0), (1.0, 1.0)],
            },
        )
        self._danger_line.setToolTip("tinySA Ultra max safe input +6 dBm (at 0 dB atten)")
        self._danger_line.label.setToolTip("tinySA Ultra max safe input +6 dBm (at 0 dB atten)")
        self._warn_line = pg.InfiniteLine(
            pos=INPUT_WARNING_DBM,
            angle=0,
            pen=pg.mkPen(QColor(DARK.warning), width=0.9, style=Qt.PenStyle.DotLine),
        )
        self._spec_plot.addItem(self._danger_line, ignoreBounds=True)
        self._spec_plot.addItem(self._warn_line, ignoreBounds=True)

        # Traces (drawn back-to-front above overlay bands; strictly NON-BLUE)
        self._max_curve = self._spec_plot.plot(
            pen=pg.mkPen(DARK.trace_max, width=1.9),
            fillLevel=-115.0,
            fillBrush=_max_hold_fill_brush(),
            name="Max Hold",
        )
        self._max_curve.setZValue(10)
        self._avg_curve = self._spec_plot.plot(
            pen=pg.mkPen(DARK.trace_avg, width=1.5),
            name="Average",
        )
        self._avg_curve.setZValue(11)
        self._live_curve = self._spec_plot.plot(
            pen=pg.mkPen(DARK.trace_live, width=1.0),
            name="Live",
        )
        self._live_curve.setZValue(12)

        # Join tick scatter along the bottom frequency axis
        self._join_scatter = pg.ScatterPlotItem(
            size=9,
            symbol="t1",
            pen=pg.mkPen(DARK.join_tick, width=1.0),
            brush=pg.mkBrush(DARK.join_tick),
        )
        self._join_scatter.setZValue(18)
        self._spec_plot.addItem(self._join_scatter, ignoreBounds=True)

        # Internal spur markers (toggled via Overlays popover)
        self._spur_scatter = pg.ScatterPlotItem(
            size=8,
            symbol="d",
            pen=pg.mkPen(DARK.warning, width=1.0),
            brush=pg.mkBrush(DARK.warning),
        )
        self._spur_scatter.setZValue(19)
        self._spec_plot.addItem(self._spur_scatter, ignoreBounds=True)

        # Peak marker dot & monospace label
        self._peak_scatter = pg.ScatterPlotItem(
            size=9,
            pen=pg.mkPen(DARK.peak_dot_border, width=1.2),
            brush=pg.mkBrush(DARK.peak_dot_bg),
        )
        self._peak_scatter.setZValue(20)
        self._spec_plot.addItem(self._peak_scatter, ignoreBounds=True)
        self._peak_label = pg.TextItem(color=DARK.text_primary, anchor=(0.5, 1.2))
        self._peak_label.setFont(_monospace_font(10, bold=True))
        self._peak_label.setZValue(21)
        self._peak_label.setVisible(False)
        self._spec_plot.addItem(self._peak_label, ignoreBounds=True)

        # Hover crosshair
        self._vline = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen(DARK.cursor_crosshair, width=0.9, style=Qt.PenStyle.DashLine)
        )
        self._hline = pg.InfiniteLine(
            angle=0, movable=False, pen=pg.mkPen(DARK.cursor_crosshair, width=0.9, style=Qt.PenStyle.DashLine)
        )
        self._vline.setZValue(25)
        self._hline.setZValue(25)
        self._vline.setVisible(False)
        self._hline.setVisible(False)
        self._spec_plot.addItem(self._vline, ignoreBounds=True)
        self._spec_plot.addItem(self._hline, ignoreBounds=True)

        # Top-left floating streaming HUD pill
        self._stream_hud = QLabel(self._spec_container)
        self._stream_hud.setObjectName("plotStreamHud")
        self._stream_hud.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._stream_hud.setVisible(False)

        # Top-right floating fixed-width cursor / peak readout with active trace badge
        self._cursor_readout = QLabel(self._spec_container)
        self._cursor_readout.setObjectName("plotCursorReadout")
        self._cursor_readout.setWordWrap(True)
        self._cursor_readout.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._cursor_readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._set_idle_readout()

        # --- Bottom pane: Waterfall Spectrogram ---
        self._wf_graphics = pg.GraphicsLayoutWidget()
        self._wf_graphics.ci.setContentsMargins(2, 6, 4, 4)
        self._wf_plot = self._wf_graphics.addPlot(row=0, col=0)
        self._wf_plot.setLabel("left", "History", units="sweeps", **axis_label_style)
        self._wf_plot.setLabel("bottom", "Frequency", units="MHz", **axis_label_style)
        wf_left = self._wf_plot.getAxis("left")
        wf_bottom = self._wf_plot.getAxis("bottom")
        wf_left.setWidth(66)
        wf_left.setTickFont(tick_font)
        wf_bottom.setTickFont(tick_font)
        wf_left.setPen(pg.mkPen(DARK.divider))
        wf_bottom.setPen(pg.mkPen(DARK.divider))
        wf_left.setTextPen(pg.mkPen(DARK.text_secondary))
        wf_bottom.setTextPen(pg.mkPen(DARK.text_secondary))

        self._wf_plot.enableAutoRange(x=False, y=False)
        self._wf_plot.setLimits(
            xMin=self._hw_min_mhz,
            xMax=self._hw_max_mhz,
            yMin=0.0,
            yMax=float(self._waterfall_rows),
        )
        self._wf_plot.setXLink(self._spec_plot)
        self._wf_plot.setYRange(0, self._waterfall_rows, padding=0.0)
        self._wf_plot.invertY(True)  # Row 0 = newest sweep at top

        self._wf_image = pg.ImageItem()
        self._wf_image.setLookupTable(_build_inferno_colormap())
        self._wf_plot.addItem(self._wf_image)

        self._plot_splitter.addWidget(self._spec_container)
        self._plot_splitter.addWidget(self._wf_graphics)
        self._plot_splitter.setStretchFactor(0, 7)
        self._plot_splitter.setStretchFactor(1, 3)
        self.set_split_ratio(0.70)

        self._build_us_band_overlays()
        self._spec_plot.sigRangeChanged.connect(self._on_plot_range_changed)

        self._mouse_proxy = pg.SignalProxy(
            self._spec_plot.scene().sigMouseMoved,
            rateLimit=30,
            slot=self._on_mouse_moved,
        )

    def eventFilter(self, watched, event) -> bool:
        if watched is self._spec_container and event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.Show,
        ):
            self._position_cursor_readout()
        return super().eventFilter(watched, event)

    def _position_cursor_readout(self) -> None:
        max_w = max(220, int(self._spec_container.width() * 0.55))
        self._cursor_readout.setMaximumWidth(max_w)
        self._cursor_readout.adjustSize()
        margin_right = 16
        margin_top = 12
        x = max(8, self._spec_container.width() - self._cursor_readout.width() - margin_right)
        self._cursor_readout.move(x, margin_top)
        self._cursor_readout.raise_()
        if hasattr(self, "_stream_hud"):
            self._stream_hud.adjustSize()
            self._stream_hud.move(80, 12)
            self._stream_hud.raise_()

    def set_max_safe_input_dbm(
        self,
        max_safe_input_dbm: float | None,
        model_name: str = "",
    ) -> None:
        """Update the 0 dBm caution line tooltip for the active analyzer model."""
        name = model_name.strip()
        if max_safe_input_dbm is None:
            tip = f"{name or 'Analyzer'} caution at 0 dBm (check analyzer max safe input spec)"
        else:
            tip = f"{name or 'tinySA'} max safe input +{max_safe_input_dbm:.0f} dBm (at 0 dB atten)"
        self._danger_line.setToolTip(tip)
        self._danger_line.label.setToolTip(tip)

    def set_stream_hud(self, streaming: bool, sweep_time_s: float | None = None) -> None:
        """Show/update the floating top-left streaming status HUD pill over the plot."""
        if not streaming:
            self._stream_hud.setVisible(False)
            return
        if sweep_time_s is not None and sweep_time_s > 0.0:
            text = f"<span style='color:{DARK.success};'>●</span> Streaming · {sweep_time_s:.2f} s/pass"
        else:
            text = f"<span style='color:{DARK.success};'>●</span> Streaming"
        self._stream_hud.setText(text)
        self._stream_hud.setVisible(True)
        self._position_cursor_readout()

    def set_cursor_trace(self, trace_mode: str) -> None:
        """Select which trace (`max`, `avg`, or `live`) the cursor readout tracks."""
        mode = trace_mode.lower()
        if mode in ("max", "avg", "live"):
            self._cursor_trace = mode
            self._refresh_cursor_readout()

    def _effective_cursor_trace(self) -> tuple[str, str, np.ndarray | None]:
        """Return `(label, color_hex, trace_array)` for the selected visible trace."""
        avg_arr = (
            self._avg_sum_dbm / self._avg_count
            if (self._avg_sum_dbm is not None and self._avg_count > 0)
            else None
        )
        mapping = {
            "max": ("MAX", DARK.trace_max, self._max_hold_dbm if self._show_max_hold else None),
            "avg": ("AVG", DARK.trace_avg, avg_arr if self._show_average else None),
            "live": ("LIVE", DARK.trace_live, self._latest_dbm if self._show_live else None),
        }
        lbl, col, arr = mapping[self._cursor_trace]
        if arr is not None:
            return lbl, col, arr
        for key in ("max", "avg", "live"):
            lbl, col, arr = mapping[key]
            if arr is not None:
                return lbl, col, arr
        return "MAX", DARK.trace_max, None

    def _set_readout_text(
        self,
        main_line: str,
        sub_line: str = "",
        *,
        badge_label: str = "MAX",
        badge_color: str = DARK.trace_max,
    ) -> None:
        badge_html = (
            f"<span style='font-size:10pt;font-weight:700;color:{badge_color};"
            f"letter-spacing:0.6px;margin-right:8px;'>{badge_label}</span>&nbsp;&nbsp;"
        )
        line_html = (
            f"<div style='font-size:13.5pt;font-weight:600;color:{DARK.text_primary};'>"
            f"{badge_html}{main_line}</div>"
        )
        if sub_line:
            text = (
                line_html
                + f"<div style='font-size:9.5pt;font-weight:500;color:{DARK.accent_text};'>{sub_line}</div>"
            )
        else:
            text = line_html
        self._cursor_readout.setText(text)
        self._position_cursor_readout()

    def _set_idle_readout(self) -> None:
        self._set_readout_text("---.--- MHz   ---.- dBm", badge_label="MAX", badge_color=DARK.trace_max)

    def _refresh_cursor_readout(self) -> None:
        if self._freqs_hz is None or self._freqs_hz.size == 0:
            self._set_idle_readout()
            return
        lbl, col, arr = self._effective_cursor_trace()
        if arr is None or arr.size == 0:
            self._set_idle_readout()
            return
        freqs_mhz = self._freqs_hz / 1e6
        if self._last_cursor_mhz is not None and self._vline.isVisible():
            idx = int(np.argmin(np.abs(freqs_mhz - self._last_cursor_mhz)))
            f_val = float(freqs_mhz[idx])
            lv_val = float(arr[idx])
            ctx = self.describe_overlays_at(f_val)
            self._set_readout_text(
                f"{f_val:8.3f} MHz  {lv_val:+6.1f} dBm",
                ctx,
                badge_label=lbl,
                badge_color=col,
            )
        else:
            peak_idx = int(np.argmax(arr))
            f_val = float(freqs_mhz[peak_idx])
            lv_val = float(arr[peak_idx])
            self._set_readout_text(
                f"{f_val:8.3f} MHz  {lv_val:+6.1f} dBm",
                "Peak",
                badge_label=lbl,
                badge_color=col,
            )

    # ------------------------------------------------------------------ Splitter

    def split_ratio(self) -> float:
        """Return the current top-pane fraction (0.35 to 0.88)."""
        sizes = self._plot_splitter.sizes()
        total = sum(sizes)
        if total > 0:
            return clamp_split_ratio(sizes[0] / float(total))
        return self._split_ratio

    def set_split_ratio(self, ratio: float) -> None:
        """Apply spectrum/waterfall height split fraction without emitting change signal."""
        clamped = clamp_split_ratio(ratio)
        self._split_ratio = clamped
        total = sum(self._plot_splitter.sizes())
        if total <= 0:
            total = 1000
        top = max(120, int(round(total * clamped)))
        bottom = max(80, total - top)
        self._suppress_split_signal = True
        try:
            self._plot_splitter.setSizes([top, bottom])
        finally:
            self._suppress_split_signal = False

    def _on_splitter_moved(self, _pos: int, _index: int) -> None:
        if self._suppress_split_signal:
            return
        ratio = self.split_ratio()
        self._split_ratio = ratio
        self.splitter_ratio_changed.emit(ratio)

    # ------------------------------------------------------------------ Overlays

    def _clear_visual_list(self, visuals: list[_OverlayVisual]) -> None:
        for vis in visuals:
            self._spec_plot.removeItem(vis.region)
            self._spec_plot.removeItem(vis.label)
        visuals.clear()

    def _add_overlay_region(
        self,
        *,
        start_mhz: float,
        stop_mhz: float,
        label_text: str,
        fill_rgba: tuple[int, int, int, int],
        border_color: str,
        text_color: str,
        z_value: float,
        min_span_fraction: float,
        border_style: Qt.PenStyle = Qt.PenStyle.SolidLine,
        label_font_pt: int = 10,
        visible: bool,
    ) -> _OverlayVisual:
        region = pg.LinearRegionItem(
            values=(start_mhz, stop_mhz),
            orientation="vertical",
            brush=pg.mkBrush(*fill_rgba),
            pen=pg.mkPen(border_color, width=0.9, style=border_style),
            movable=False,
        )
        region.setZValue(z_value)
        region.setVisible(visible)
        self._spec_plot.addItem(region, ignoreBounds=True)

        label = pg.TextItem(
            text=label_text,
            color=text_color,
            anchor=(0.5, 0.0),
            fill=pg.mkBrush(11, 17, 32, 165),
        )
        font = QFont()
        font.setPointSize(label_font_pt)
        font.setWeight(QFont.Weight.DemiBold)
        label.setFont(font)
        label.setZValue(z_value + 15)
        label.setVisible(False)
        self._spec_plot.addItem(label, ignoreBounds=True)

        return _OverlayVisual(
            start_mhz=start_mhz,
            stop_mhz=stop_mhz,
            region=region,
            label=label,
            min_span_fraction=min_span_fraction,
        )

    def _build_us_band_overlays(self) -> None:
        self._clear_visual_list(self._band_visuals)
        for band in US_SPECTRUM_BANDS:
            fill, border, text_color = _BAND_STYLES[band.category]
            vis = self._add_overlay_region(
                start_mhz=band.start_mhz,
                stop_mhz=band.stop_mhz,
                label_text=band.short_label,
                fill_rgba=fill,
                border_color=border,
                text_color=text_color,
                z_value=-30.0,
                min_span_fraction=0.06,
                border_style=Qt.PenStyle.DotLine,
                visible=self._show_us_bands,
            )
            self._band_visuals.append(vis)
        self._refresh_overlay_labels()

    def _rebuild_tv_overlays(self) -> None:
        self._clear_visual_list(self._tv_visuals)
        active = [
            s for s in self._tv_stations if (s.is_full_power or self._include_lptv)
        ]
        by_channel: dict[int, list[TvStation]] = defaultdict(list)
        for station in active:
            by_channel[station.rf_channel].append(station)

        for rf_ch, group in sorted(by_channel.items()):
            has_full = any(s.is_full_power for s in group)
            all_silent = all(s.is_silent for s in group)
            primary = group[0]
            if all_silent:
                label_text = f"Ch {rf_ch} (silent)" if has_full else f"Ch {rf_ch} LP (silent)"
                fill = (148, 163, 184, 14)
                border = "#64748b"
                text_color = "#94a3b8"
                style = Qt.PenStyle.DotLine
            elif has_full:
                label_text = f"Ch {rf_ch}"
                fill = (251, 146, 60, 22)
                border = "#c2410c"
                text_color = "#fdba74"
                style = Qt.PenStyle.DotLine
            else:
                label_text = f"Ch {rf_ch} LP"
                fill = (167, 139, 250, 20)
                border = "#7c3aed"
                text_color = "#ddd6fe"
                style = Qt.PenStyle.DashLine

            vis = self._add_overlay_region(
                start_mhz=primary.start_mhz,
                stop_mhz=primary.stop_mhz,
                label_text=label_text,
                fill_rgba=fill,
                border_color=border,
                text_color=text_color,
                z_value=-20.0,
                min_span_fraction=0.022,
                border_style=style,
                visible=self._show_tv_stations,
            )
            self._tv_visuals.append(vis)
        self._refresh_overlay_labels()

    def _rebuild_detected_tv_overlays(self) -> None:
        self._clear_visual_list(self._detected_tv_visuals)
        for lo_mhz, hi_mhz, label in self._detected_tv_channels:
            vis = self._add_overlay_region(
                start_mhz=lo_mhz,
                stop_mhz=hi_mhz,
                label_text=label,
                fill_rgba=DARK.tv_fill_rgba,
                border_color=DARK.overlay_broadcast_border,
                text_color=DARK.text_primary,
                z_value=-24.0,
                min_span_fraction=0.022,
                border_style=Qt.PenStyle.DashLine,
                label_font_pt=9,
                visible=self._show_detected_tv,
            )
            self._detected_tv_visuals.append(vis)
        self._refresh_overlay_labels()

    def _rebuild_tband_overlays(self) -> None:
        self._clear_visual_list(self._tband_visuals)
        by_channel: dict[int, tuple[float, float, list[str]]] = {}
        for match in self._tband_matches:
            for ch, lo_mhz, hi_mhz in match.channel_ranges_mhz:
                if ch not in by_channel:
                    by_channel[ch] = (lo_mhz, hi_mhz, [])
                by_channel[ch][2].append(match.metro.short_name)

        fill, border, text_color = _BAND_STYLES[BandCategory.TBAND]
        for ch, (lo_mhz, hi_mhz, _metros) in sorted(by_channel.items()):
            vis = self._add_overlay_region(
                start_mhz=lo_mhz,
                stop_mhz=hi_mhz,
                label_text=f"T{ch}",
                fill_rgba=fill,
                border_color=border,
                text_color=text_color,
                z_value=-12.0,
                min_span_fraction=0.022,
                border_style=Qt.PenStyle.SolidLine,
                visible=self._show_tband,
            )
            self._tband_visuals.append(vis)
        self._refresh_overlay_labels()

    def _rebuild_channel_plan_overlays(self) -> None:
        self._clear_visual_list(self._channel_plan_visuals)
        plan = self._channel_plan
        if plan is None:
            self._refresh_overlay_labels()
            return
        for ch in plan.channels:
            half_mhz = max(0.00625, 0.5 * (ch.bandwidth_khz / 1000.0))
            vis = self._add_overlay_region(
                start_mhz=ch.center_mhz - half_mhz,
                stop_mhz=ch.center_mhz + half_mhz,
                label_text=ch.label,
                fill_rgba=(56, 189, 248, 22),
                border_color="#38bdf8",
                text_color="#bae6fd",
                z_value=-16.0,
                min_span_fraction=0.018,
                border_style=Qt.PenStyle.DotLine,
                label_font_pt=9,
                visible=True,
            )
            self._channel_plan_visuals.append(vis)
        self._refresh_overlay_labels()

    def set_channel_plan(self, plan: ChannelPlan | None) -> None:
        """Display subtle markers/labels for a preset's named channel plan."""
        self._channel_plan = plan
        self._rebuild_channel_plan_overlays()

    def render_report_spectrum_pixmap(self) -> QPixmap:
        """Grab the live spectrum widget showing Max Hold and Average with active overlays."""
        prev_live, prev_max, prev_avg = self._show_live, self._show_max_hold, self._show_average
        prev_v, prev_h = self._vline.isVisible(), self._hline.isVisible()
        self._vline.setVisible(False)
        self._hline.setVisible(False)
        self.set_trace_visibility(live=False, max_hold=True, average=True)
        try:
            return self._spec_container.grab()
        finally:
            self._vline.setVisible(prev_v)
            self._hline.setVisible(prev_h)
            self.set_trace_visibility(live=prev_live, max_hold=prev_max, average=prev_avg)

    def render_report_waterfall_pixmap(self) -> QPixmap:
        """Grab the live waterfall widget for optional PDF report page 2."""
        return self._wf_graphics.grab()

    def _on_plot_range_changed(self) -> None:
        self._refresh_overlay_labels()
        self._update_peak_label_anchor()
        self._refresh_join_ticks()
        self._refresh_spur_markers()

    def _refresh_overlay_labels(self) -> None:
        """Show overlay labels only when inside the current viewport and wide enough to stay readable."""
        (x_lo, x_hi), (_y_lo, y_hi) = self._spec_plot.viewRange()
        span_x = max(1e-6, x_hi - x_lo)
        span_y = max(1.0, y_hi - _y_lo)

        def _update_group(visuals: list[_OverlayVisual], enabled: bool, top_fraction: float) -> None:
            y_pos = y_hi - span_y * top_fraction
            for vis in visuals:
                vis.region.setVisible(enabled)
                if not enabled:
                    vis.label.setVisible(False)
                    continue
                overlap_lo = max(x_lo, vis.start_mhz)
                overlap_hi = min(x_hi, vis.stop_mhz)
                visible_width = overlap_hi - overlap_lo
                if visible_width <= 0.0 or (visible_width / span_x) < vis.min_span_fraction:
                    vis.label.setVisible(False)
                else:
                    center_x = 0.5 * (overlap_lo + overlap_hi)
                    in_top_right_readout = (center_x - x_lo) / span_x > 0.74 and top_fraction < 0.14
                    if in_top_right_readout:
                        vis.label.setVisible(False)
                    else:
                        vis.label.setPos(center_x, y_pos)
                        vis.label.setVisible(True)

        _update_group(self._tv_visuals, self._show_tv_stations, 0.022)
        _update_group(self._detected_tv_visuals, self._show_detected_tv, 0.058)
        _update_group(self._tband_visuals, self._show_tband, 0.095)
        _update_group(self._channel_plan_visuals, self._channel_plan is not None, 0.04)
        _update_group(self._band_visuals, self._show_us_bands, 0.165)

    def set_show_us_bands(self, enabled: bool) -> None:
        self._show_us_bands = bool(enabled)
        self._refresh_overlay_labels()

    def set_show_tv_stations(self, enabled: bool) -> None:
        self._show_tv_stations = bool(enabled)
        self._refresh_overlay_labels()

    def set_show_detected_tv(self, enabled: bool) -> None:
        self._show_detected_tv = bool(enabled)
        self._refresh_overlay_labels()

    def set_detected_tv_channels(self, channels: Sequence[tuple[float, float, str]]) -> None:
        normalized = [(float(lo), float(hi), str(lbl)) for lo, hi, lbl in channels]
        if normalized == self._detected_tv_channels:
            return
        self._detected_tv_channels = normalized
        self._rebuild_detected_tv_overlays()

    def set_include_lptv(self, include_lptv: bool) -> None:
        self._include_lptv = bool(include_lptv)
        self._rebuild_tv_overlays()

    def set_local_tv_stations(self, stations: list[TvStation], *, include_lptv: bool | None = None) -> None:
        self._tv_stations = list(stations)
        if include_lptv is not None:
            self._include_lptv = bool(include_lptv)
        self._rebuild_tv_overlays()

    def set_show_tband(self, enabled: bool) -> None:
        self._show_tband = bool(enabled)
        self._refresh_overlay_labels()

    def set_tband_matches(self, matches: list[TBandMatch]) -> None:
        self._tband_matches = list(matches)
        self._rebuild_tband_overlays()

    def set_planned_joins(self, joins_mhz: Sequence[tuple[float, float]]) -> None:
        self._planned_joins_mhz = [(float(lo), float(hi)) for lo, hi in joins_mhz]
        self._refresh_join_ticks()

    def set_show_planned_joins(self, enabled: bool) -> None:
        self._show_planned_joins = bool(enabled)
        self._refresh_join_ticks()

    def set_internal_spurs(self, spurs: Sequence[InternalSpur]) -> None:
        self._internal_spurs = list(spurs)
        self._refresh_spur_markers()

    def set_show_internal_spurs(self, enabled: bool) -> None:
        self._show_internal_spurs = bool(enabled)
        self._refresh_spur_markers()

    def _refresh_spur_markers(self) -> None:
        """Render small 'internal' markers for mapped internal spurs inside the viewport."""
        for lbl in self._spur_labels:
            self._spec_plot.removeItem(lbl)
        self._spur_labels.clear()

        if not self._show_internal_spurs or not self._internal_spurs:
            self._spur_scatter.clear()
            return

        (x_lo, x_hi), (y_lo, y_hi) = self._spec_plot.viewRange()
        span_x = max(1e-6, x_hi - x_lo)
        marker_y = y_hi - 0.065 * max(1.0, y_hi - y_lo)
        visible = [sp for sp in self._internal_spurs if x_lo <= sp.freq_mhz <= x_hi]
        if not visible:
            self._spur_scatter.clear()
            return

        self._spur_scatter.setData(
            [sp.freq_mhz for sp in visible],
            [marker_y] * len(visible),
        )
        font = _monospace_font(8, bold=True)
        for sp in visible[:24]:
            if (sp.freq_mhz - x_lo) / span_x > 0.78:
                continue
            txt = pg.TextItem(text="internal", color=DARK.warning, anchor=(0.5, -0.15))
            txt.setFont(font)
            txt.setPos(sp.freq_mhz, marker_y)
            txt.setZValue(19)
            self._spec_plot.addItem(txt, ignoreBounds=True)
            self._spur_labels.append(txt)

    def _refresh_join_ticks(self) -> None:
        """Render small tick markers on the bottom frequency axis instead of full-height lines."""
        for item in self._join_lines:
            self._spec_plot.removeItem(item)
        self._join_lines.clear()

        if not self._show_planned_joins or not self._planned_joins_mhz:
            self._join_scatter.clear()
            return

        (_x_lo, _x_hi), (y_lo, y_hi) = self._spec_plot.viewRange()
        tick_h = max(1.5, 0.04 * (y_hi - y_lo))
        centers = [0.5 * (lo_mhz + hi_mhz) for lo_mhz, hi_mhz in self._planned_joins_mhz]
        tick_pen = pg.mkPen("#38bdf8", width=2.0)

        for center in centers:
            stub = pg.PlotCurveItem(
                [center, center],
                [y_lo, y_lo + tick_h],
                pen=tick_pen,
            )
            stub.setZValue(17)
            self._spec_plot.addItem(stub, ignoreBounds=True)
            self._join_lines.append(stub)

        self._join_scatter.setData(centers, [y_lo + tick_h] * len(centers))

    def describe_overlays_at(self, freq_mhz: float) -> str:
        """Return a concise description of active overlays covering `freq_mhz` for cursor readout."""
        parts: list[str] = []

        if self._show_tband and self._tband_matches:
            for match in self._tband_matches:
                for ch, lo, hi in match.channel_ranges_mhz:
                    if lo <= freq_mhz <= hi:
                        parts.append(f"T-Band Ch {ch} ({match.metro.short_name}, {match.distance_miles:.0f} mi)")

        if self._show_tv_stations and self._tv_stations:
            hits = [
                s
                for s in self._tv_stations
                if (s.is_full_power or self._include_lptv) and s.start_mhz <= freq_mhz <= s.stop_mhz
            ]
            if hits:
                ch = hits[0].rf_channel
                names = ", ".join(
                    f"{s.call_sign} ({s.distance_mi:.0f}mi{'' if s.is_full_power else ' LP'}{', silent' if s.is_silent else ''})"
                    for s in hits[:2]
                )
                more = f" +{len(hits) - 2}" if len(hits) > 2 else ""
                parts.append(f"TV Ch {ch}: {names}{more}")

        if self._show_detected_tv and self._detected_tv_channels:
            for lo, hi, label in self._detected_tv_channels:
                if lo <= freq_mhz <= hi:
                    display = label.replace("TV ", "TV Ch ", 1) if label.startswith("TV ") else label
                    parts.append(f"{display} (detected in scan)")
                    break

        if self._channel_plan is not None:
            ch_lbl = self._channel_plan.label_for_freq(freq_mhz, tolerance_khz=12.5)
            if ch_lbl:
                parts.append(ch_lbl)

        if self._show_internal_spurs and self._internal_spurs:
            for sp in self._internal_spurs:
                if abs(freq_mhz - sp.freq_mhz) <= 0.15:
                    mult_tag = " (30 MHz mult)" if sp.is_30mhz_multiple else ""
                    parts.append(f"Internal spur {sp.freq_mhz:.3f} MHz{mult_tag}")
                    break

        if self._show_us_bands:
            for band in US_SPECTRUM_BANDS:
                if band.start_mhz <= freq_mhz <= band.stop_mhz:
                    parts.append(band.name)
                    break

        return " | ".join(parts)

    # ------------------------------------------------------------------ Interaction & traces

    def _on_mouse_moved(self, evt) -> None:
        pos = evt[0]
        if self._spec_plot.sceneBoundingRect().contains(pos):
            mouse_point = self._spec_plot.vb.mapSceneToView(pos)
            freq_mhz = float(mouse_point.x())
            level_dbm = float(mouse_point.y())
            self._last_cursor_mhz = freq_mhz
            self._vline.setPos(freq_mhz)
            self._hline.setPos(level_dbm)
            self._vline.setVisible(True)
            self._hline.setVisible(True)
            context = self.describe_overlays_at(freq_mhz)
            lbl, col, arr = self._effective_cursor_trace()
            if arr is not None and self._freqs_hz is not None and self._freqs_hz.size == arr.size:
                idx = int(np.argmin(np.abs((self._freqs_hz / 1e6) - freq_mhz)))
                sampled_dbm = float(arr[idx])
                self._set_readout_text(
                    f"{freq_mhz:8.3f} MHz  {sampled_dbm:+6.1f} dBm",
                    context,
                    badge_label=lbl,
                    badge_color=col,
                )
                self.cursor_moved.emit(freq_mhz, sampled_dbm, context)
            else:
                self._set_readout_text(
                    f"{freq_mhz:8.3f} MHz  {level_dbm:+6.1f} dBm",
                    context,
                    badge_label=lbl,
                    badge_color=col,
                )
                self.cursor_moved.emit(freq_mhz, level_dbm, context)
        else:
            self._last_cursor_mhz = None
            self._vline.setVisible(False)
            self._hline.setVisible(False)
            self._refresh_cursor_readout()

    def set_trace_visibility(
        self,
        *,
        live: bool | None = None,
        max_hold: bool | None = None,
        average: bool | None = None,
    ) -> None:
        if live is not None:
            self._show_live = live
            self._live_curve.setVisible(live)
        if max_hold is not None:
            self._show_max_hold = max_hold
            self._max_curve.setVisible(max_hold)
        if average is not None:
            self._show_average = average
            self._avg_curve.setVisible(average)
        self._redraw_curves()

    def set_waterfall_levels(self, min_dbm: float, max_dbm: float) -> None:
        lo = float(min_dbm)
        hi = max(lo + 5.0, float(max_dbm))
        self._waterfall_levels = (lo, hi)
        if self._waterfall_buf is not None:
            self._wf_image.setLevels(self._waterfall_levels)

    def auto_waterfall_levels(self) -> tuple[float, float] | None:
        """Fit waterfall contrast levels to the active noise floor and peak signal."""
        sample = self._latest_dbm if self._latest_dbm is not None else self._waterfall_buf
        if sample is None or sample.size == 0:
            return None
        lo = round(float(np.percentile(sample, 15)) - 6.0, 1)
        hi = round(max(float(np.max(sample)) + 5.0, lo + 45.0), 1)
        lo = max(-150.0, min(-20.0, lo))
        hi = max(-100.0, min(20.0, hi))
        self.set_waterfall_levels(lo, hi)
        return self._waterfall_levels

    def fit_y_range(self) -> tuple[float, float]:
        """Auto-fit the spectrum Y-axis cleanly to visible traces."""
        traces: list[np.ndarray] = []
        if self._show_live and self._latest_dbm is not None:
            traces.append(self._latest_dbm)
        if self._show_max_hold and self._max_hold_dbm is not None:
            traces.append(self._max_hold_dbm)
        if self._show_average and self._avg_sum_dbm is not None and self._avg_count > 0:
            traces.append(self._avg_sum_dbm / self._avg_count)
        if not traces and self._latest_dbm is not None:
            traces.append(self._latest_dbm)

        if not traces:
            self._spec_plot.setYRange(DEFAULT_Y_MIN_DBM, DEFAULT_Y_MAX_DBM, padding=0.02)
            return (DEFAULT_Y_MIN_DBM, DEFAULT_Y_MAX_DBM)

        stacked = np.concatenate(traces)
        lo_raw = float(np.percentile(stacked, 1)) - 6.0
        hi_raw = float(np.max(stacked)) + 10.0
        if float(np.max(stacked)) >= -15.0:
            hi_raw = max(hi_raw, 5.0)
        lo = max(-155.0, lo_raw)
        hi = min(25.0, max(lo + 25.0, hi_raw))
        self._spec_plot.setYRange(lo, hi, padding=0.0)
        return (lo, hi)

    def set_hardware_bounds(self, min_mhz: float, max_mhz: float) -> None:
        """Set absolute hardware scan capability bounds (e.g. 0.1-900.0 MHz or 0.1-5400.0 MHz)."""
        self._hw_min_mhz = max(0.0, float(min_mhz))
        self._hw_max_mhz = max(self._hw_min_mhz + 0.1, float(max_mhz))

    def set_frequency_range(self, start_mhz: float, stop_mhz: float) -> None:
        """Set the visible frequency range clamped strictly within hardware bounds and active span."""
        lo = max(self._hw_min_mhz, min(self._hw_max_mhz - 0.1, float(start_mhz)))
        hi = min(self._hw_max_mhz, max(lo + 0.1, float(stop_mhz)))
        self._spec_plot.setLimits(
            xMin=lo,
            xMax=hi,
            maxXRange=hi - lo,
            yMin=-160.0,
            yMax=30.0,
        )
        self._wf_plot.setLimits(
            xMin=lo,
            xMax=hi,
            maxXRange=hi - lo,
            yMin=0.0,
            yMax=float(self._waterfall_rows),
        )
        self._spec_plot.setXRange(lo, hi, padding=0.0)
        self._refresh_overlay_labels()

    def reset_traces(self) -> None:
        """Clear max-hold, average, and waterfall history."""
        self._freqs_hz = None
        self._latest_dbm = None
        self._max_hold_dbm = None
        self._avg_sum_dbm = None
        self._avg_count = 0
        self._waterfall_buf = None
        self._live_curve.clear()
        self._max_curve.clear()
        self._avg_curve.clear()
        self._peak_scatter.clear()
        self._peak_label.setText("")
        self._peak_label.setVisible(False)
        self._wf_image.clear()
        self._set_idle_readout()

    def clear_max_and_average(self) -> None:
        """Reset only max-hold and rolling average while keeping waterfall history."""
        if self._latest_dbm is not None:
            self._max_hold_dbm = self._latest_dbm.copy()
            self._avg_sum_dbm = self._latest_dbm.copy()
            self._avg_count = 1
            self._redraw_curves()
        else:
            self._max_hold_dbm = None
            self._avg_sum_dbm = None
            self._avg_count = 0

    def reset_view_range(self) -> None:
        """Fit X-axis to current sweep span and restore default dBm Y-axis (-110 to -10 dBm)."""
        if self._freqs_hz is not None and self._freqs_hz.size >= 2:
            self.set_frequency_range(
                float(self._freqs_hz[0]) / 1e6,
                float(self._freqs_hz[-1]) / 1e6,
            )
        self._spec_plot.setYRange(DEFAULT_Y_MIN_DBM, DEFAULT_Y_MAX_DBM, padding=0.02)

    def update_sweep(self, sweep: Sweep) -> None:
        """Ingest a new Sweep and update spectrum curves and waterfall image."""
        freqs_hz = sweep.frequencies_hz
        amps_dbm = sweep.amplitudes_dbm
        if freqs_hz.size == 0 or amps_dbm.size == 0:
            return

        grid_changed = (
            self._freqs_hz is None
            or self._freqs_hz.shape != freqs_hz.shape
            or not np.allclose(self._freqs_hz, freqs_hz, rtol=0.0, atol=1.0)
        )

        if grid_changed:
            self._freqs_hz = freqs_hz.copy()
            self._max_hold_dbm = amps_dbm.copy()
            self._avg_sum_dbm = amps_dbm.copy()
            self._avg_count = 1
            self._waterfall_buf = np.full(
                (self._waterfall_rows, freqs_hz.size),
                self._waterfall_levels[0],
                dtype=np.float32,
            )
            self.set_frequency_range(
                float(freqs_hz[0]) / 1e6,
                float(freqs_hz[-1]) / 1e6,
            )
        else:
            assert self._max_hold_dbm is not None
            assert self._avg_sum_dbm is not None
            np.maximum(self._max_hold_dbm, amps_dbm, out=self._max_hold_dbm)
            self._avg_sum_dbm += amps_dbm
            self._avg_count += 1

        self._latest_dbm = amps_dbm.copy()

        assert self._waterfall_buf is not None
        self._waterfall_buf[1:] = self._waterfall_buf[:-1]
        self._waterfall_buf[0] = amps_dbm.astype(np.float32, copy=False)

        self._redraw_curves()
        self._redraw_waterfall()

    def _redraw_curves(self) -> None:
        if self._freqs_hz is None or self._latest_dbm is None:
            return

        freqs_mhz = self._freqs_hz / 1e6

        if self._show_live:
            self._live_curve.setData(freqs_mhz, self._latest_dbm)
        if self._show_max_hold and self._max_hold_dbm is not None:
            self._max_curve.setData(freqs_mhz, self._max_hold_dbm)
        if self._show_average and self._avg_sum_dbm is not None and self._avg_count > 0:
            self._avg_curve.setData(freqs_mhz, self._avg_sum_dbm / self._avg_count)

        # Highlight peak of highest-priority visible trace (Max Hold -> Live -> Average)
        active_trace: np.ndarray | None = None
        if self._show_live and self._latest_dbm is not None:
            active_trace = self._latest_dbm
        elif self._show_max_hold and self._max_hold_dbm is not None:
            active_trace = self._max_hold_dbm
        elif self._show_average and self._avg_sum_dbm is not None and self._avg_count > 0:
            active_trace = self._avg_sum_dbm / self._avg_count

        if active_trace is None or active_trace.size == 0:
            self._peak_scatter.clear()
            self._peak_label.setVisible(False)
            return

        peak_idx = int(np.argmax(active_trace))
        peak_mhz = float(freqs_mhz[peak_idx])
        peak_dbm = float(active_trace[peak_idx])
        dot_color = (
            DARK.danger
            if peak_dbm >= INPUT_DANGER_DBM
            else DARK.warning
            if peak_dbm >= INPUT_WARNING_DBM
            else DARK.trace_avg
        )
        self._peak_scatter.setBrush(pg.mkBrush(dot_color))
        self._peak_scatter.setData([peak_mhz], [peak_dbm])
        self._peak_label.setText(f"{peak_mhz:.3f} MHz ({peak_dbm:+.1f} dBm)")
        self._peak_label.setPos(peak_mhz, peak_dbm)
        self._peak_label.setVisible(True)
        self._update_peak_label_anchor()
        self._refresh_cursor_readout()

    def _update_peak_label_anchor(self) -> None:
        if not self._peak_label.isVisible():
            return
        pos = self._peak_label.pos()
        px, py = float(pos.x()), float(pos.y())
        (x_lo, x_hi), (y_lo, y_hi) = self._spec_plot.viewRange()
        span_x = max(1e-6, x_hi - x_lo)
        span_y = max(1.0, y_hi - y_lo)
        fx = (px - x_lo) / span_x
        fy = (py - y_lo) / span_y
        ax = 0.0 if fx < 0.14 else (1.0 if fx > 0.86 else 0.5)
        ay = -0.2 if fy > 0.86 else 1.2
        self._peak_label.setAnchor((ax, ay))

    def _redraw_waterfall(self) -> None:
        if self._freqs_hz is None or self._waterfall_buf is None or self._freqs_hz.size < 2:
            return

        start_mhz = float(self._freqs_hz[0]) / 1e6
        stop_mhz = float(self._freqs_hz[-1]) / 1e6
        span_mhz = max(1e-6, stop_mhz - start_mhz)

        self._wf_image.setImage(
            self._waterfall_buf.T,
            autoLevels=False,
            levels=self._waterfall_levels,
        )
        self._wf_image.setRect(start_mhz, 0.0, span_mhz, float(self._waterfall_rows))
