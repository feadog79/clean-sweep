"""Survey Report PDF exporter built on PySide6 QPdfWriter (zero extra dependencies)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QMarginsF, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QLinearGradient,
    QPageLayout,
    QPageSize,
    QPainter,
    QPainterPath,
    QPdfWriter,
    QPen,
    QPixmap,
)

from pedestal_rf import __version__
from pedestal_rf.devices.spurs import InternalSpur
from pedestal_rf.export_wwb import (
    AggregationMode,
    SanityCheckReport,
    aggregate_sweeps,
    is_simulated_scan,
    run_pre_export_sanity_checks,
    scan_datetime_local,
)
from pedestal_rf.models import DeviceInfo, Sweep
from pedestal_rf.overlays.fcc_tv import TvStation
from pedestal_rf.platform_utils import APP_NAME, APP_TAGLINE, ui_font_families
from pedestal_rf.presets import ScanPreset
from pedestal_rf.signal_list import detect_signals


def _pdf_font(size: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Return a cross-platform UI font for PDF rendering (no hardcoded Helvetica)."""
    fams = ui_font_families()
    family = fams[1] if (len(fams) > 1 and fams[0].startswith(".")) else fams[0]
    return QFont(family, size, weight)


@dataclass(frozen=True)
class SurveyReportExportResult:
    """Summary of a completed Survey Report PDF export."""

    output_path: Path
    page_count: int
    signal_count: int
    sweep_count: int
    start_mhz: float
    stop_mhz: float
    include_waterfall: bool


def _format_duration_text(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    if secs < 60:
        return f"{secs} s"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins:02d}m {rem:02d}s"


def render_survey_plot_pixmap(
    sweeps: Sequence[Sweep],
    *,
    preset: ScanPreset | None = None,
    width: int = 1600,
    height: int = 560,
) -> QPixmap:
    """Render Max Hold and Average spectrum traces with preset overlays via QPainter."""
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    img.fill(QColor("#0b1120"))

    freqs_hz, max_dbm = aggregate_sweeps(sweeps, mode=AggregationMode.MAX_HOLD)
    _, avg_dbm = aggregate_sweeps(sweeps, mode=AggregationMode.AVERAGE)
    freqs_mhz = freqs_hz / 1e6
    x_lo = float(np.min(freqs_mhz))
    x_hi = float(np.max(freqs_mhz))
    x_span = max(1e-6, x_hi - x_lo)

    y_lo = min(-110.0, float(np.percentile(avg_dbm, 1)) - 5.0)
    y_hi = max(-10.0, float(np.max(max_dbm)) + 8.0)
    y_span = max(20.0, y_hi - y_lo)

    pad_l, pad_r, pad_t, pad_b = 88.0, 28.0, 34.0, 56.0
    plot = QRectF(pad_l, pad_t, width - pad_l - pad_r, height - pad_t - pad_b)

    def map_x(mhz: float) -> float:
        return plot.left() + ((mhz - x_lo) / x_span) * plot.width()

    def map_y(dbm: float) -> float:
        return plot.bottom() - ((dbm - y_lo) / y_span) * plot.height()

    painter = QPainter(img)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        # Preset channel grid overlays
        if preset is not None and preset.channel_grids:
            for grid in preset.channel_grids:
                count = int(round((grid.stop_mhz - grid.start_mhz) / grid.width_mhz))
                for i in range(max(0, count)):
                    ch_lo = max(x_lo, grid.start_mhz + i * grid.width_mhz)
                    ch_hi = min(x_hi, grid.start_mhz + (i + 1) * grid.width_mhz)
                    if ch_hi <= ch_lo:
                        continue
                    rect = QRectF(map_x(ch_lo), plot.top(), map_x(ch_hi) - map_x(ch_lo), plot.height())
                    painter.fillRect(rect, QColor(251, 146, 60, 22))
                    painter.setPen(QPen(QColor(194, 65, 12, 70), 1.0))
                    painter.drawLine(QPointF(rect.left(), rect.top()), QPointF(rect.left(), rect.bottom()))
                    if rect.width() >= 28.0:
                        painter.setPen(QColor("#fdba74"))
                        painter.setFont(_pdf_font(9))
                        painter.drawText(
                            QRectF(rect.left(), rect.top() + 3, rect.width(), 16),
                            Qt.AlignmentFlag.AlignCenter,
                            f"{grid.first_channel + i}",
                        )

        # Preset named channel plan markers
        if preset is not None and preset.channel_plan is not None:
            plan = preset.channel_plan
            painter.setPen(QPen(QColor(56, 189, 248, 60), 1.0))
            for ch in plan.channels:
                if x_lo <= ch.center_mhz <= x_hi:
                    cx = map_x(ch.center_mhz)
                    painter.drawLine(QPointF(cx, plot.top()), QPointF(cx, plot.bottom()))

        # Subtle gridlines & ticks
        grid_pen = QPen(QColor(100, 116, 139, 55), 1.0)
        tick_font = _pdf_font(11)
        painter.setFont(tick_font)

        y_step = 20.0 if y_span > 80.0 else 10.0
        y_tick = np.ceil(y_lo / y_step) * y_step
        while y_tick <= y_hi:
            py = map_y(float(y_tick))
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(plot.left(), py), QPointF(plot.right(), py))
            painter.setPen(QColor("#cbd5e1"))
            painter.drawText(
                QRectF(0, py - 10, pad_l - 10, 20),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{y_tick:.0f}",
            )
            y_tick += y_step

        x_ticks = 8
        for i in range(x_ticks + 1):
            fx = x_lo + (x_span * i) / x_ticks
            px = map_x(fx)
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(px, plot.top()), QPointF(px, plot.bottom()))
            painter.setPen(QColor("#cbd5e1"))
            fmt = f"{fx:.1f}" if x_span < 30.0 else f"{fx:.0f}"
            painter.drawText(
                QRectF(px - 36, plot.bottom() + 6, 72, 22),
                Qt.AlignmentFlag.AlignCenter,
                fmt,
            )

        # Clip traces to plot area
        painter.save()
        painter.setClipRect(plot)

        def build_path(amps: np.ndarray) -> QPainterPath:
            path = QPainterPath()
            stride = max(1, int(amps.size // 1200))
            pts_f = freqs_mhz[::stride]
            pts_a = amps[::stride]
            for idx in range(pts_f.size):
                pt = QPointF(map_x(float(pts_f[idx])), map_y(float(pts_a[idx])))
                if idx == 0:
                    path.moveTo(pt)
                else:
                    path.lineTo(pt)
            if pts_f.size > 0 and (amps.size - 1) % stride != 0:
                path.lineTo(QPointF(map_x(float(freqs_mhz[-1])), map_y(float(amps[-1]))))
            return path

        max_path = build_path(max_dbm)
        fill_path = QPainterPath(max_path)
        fill_path.lineTo(QPointF(map_x(float(freqs_mhz[-1])), plot.bottom()))
        fill_path.lineTo(QPointF(map_x(float(freqs_mhz[0])), plot.bottom()))
        fill_path.closeSubpath()
        grad = QLinearGradient(0, plot.top(), 0, plot.bottom())
        grad.setColorAt(0.0, QColor(245, 158, 11, 75))
        grad.setColorAt(1.0, QColor(245, 158, 11, 8))
        painter.fillPath(fill_path, grad)

        painter.setPen(QPen(QColor("#f59e0b"), 2.0))
        painter.drawPath(max_path)

        avg_path = build_path(avg_dbm)
        painter.setPen(QPen(QColor("#22d3ee"), 1.6))
        painter.drawPath(avg_path)
        painter.restore()

        # Frame border and axis titles
        painter.setPen(QPen(QColor("#475569"), 1.2))
        painter.drawRect(plot)
        painter.setPen(QColor("#e2e8f0"))
        painter.setFont(_pdf_font(12, QFont.Weight.DemiBold))
        painter.drawText(
            QRectF(plot.left(), height - 26, plot.width(), 22),
            Qt.AlignmentFlag.AlignCenter,
            "Frequency (MHz)",
        )
        painter.save()
        painter.translate(22, plot.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-80, -12, 160, 24), Qt.AlignmentFlag.AlignCenter, "Level (dBm)")
        painter.restore()

        # Compact top-right legend
        leg_rect = QRectF(plot.right() - 250, plot.top() + 8, 240, 28)
        painter.setBrush(QColor(15, 23, 42, 220))
        painter.setPen(QPen(QColor("#475569"), 1.0))
        painter.drawRoundedRect(leg_rect, 4, 4)
        painter.setFont(_pdf_font(11))
        painter.setPen(QPen(QColor("#f59e0b"), 2.6))
        painter.drawLine(QPointF(leg_rect.left() + 12, leg_rect.center().y()), QPointF(leg_rect.left() + 34, leg_rect.center().y()))
        painter.setPen(QColor("#f8fafc"))
        painter.drawText(QRectF(leg_rect.left() + 40, leg_rect.top(), 82, 28), Qt.AlignmentFlag.AlignVCenter, "Max Hold")
        painter.setPen(QPen(QColor("#22d3ee"), 2.4))
        painter.drawLine(QPointF(leg_rect.left() + 132, leg_rect.center().y()), QPointF(leg_rect.left() + 154, leg_rect.center().y()))
        painter.setPen(QColor("#f8fafc"))
        painter.drawText(QRectF(leg_rect.left() + 160, leg_rect.top(), 74, 28), Qt.AlignmentFlag.AlignVCenter, "Average")
    finally:
        painter.end()

    return QPixmap.fromImage(img)


def _render_fallback_waterfall_pixmap(
    sweeps: Sequence[Sweep],
    *,
    width: int = 1600,
    height: int = 620,
) -> QPixmap:
    """Simple dark Inferno waterfall fallback when no live widget grab is provided."""
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    img.fill(QColor("#0b1120"))
    if not sweeps:
        return QPixmap.fromImage(img)

    ref_f = np.asarray(sweeps[-1].frequencies_hz, dtype=np.float64)
    rows = []
    for sw in sweeps[-180:]:
        f = np.asarray(sw.frequencies_hz, dtype=np.float64)
        a = np.asarray(sw.amplitudes_dbm, dtype=np.float64)
        if f.shape == ref_f.shape and np.allclose(f, ref_f, rtol=0.0, atol=1.0):
            rows.append(a)
        else:
            rows.append(np.interp(ref_f, f, a))
    mat = np.vstack(rows)
    lo = float(np.percentile(mat, 10))
    hi = max(lo + 20.0, float(np.max(mat)))
    norm = np.clip((mat - lo) / (hi - lo), 0.0, 1.0)
    rgb = np.zeros((norm.shape[0], norm.shape[1], 3), dtype=np.uint8)
    rgb[..., 0] = np.clip(norm * 2.2 * 255.0, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip((norm - 0.35) * 1.9 * 255.0, 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip(np.sin(norm * np.pi) * 165.0 + norm * 80.0, 0, 255).astype(np.uint8)
    qimg = QImage(
        rgb.tobytes(),
        rgb.shape[1],
        rgb.shape[0],
        rgb.shape[1] * 3,
        QImage.Format.Format_RGB888,
    ).scaled(width, height, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    return QPixmap.fromImage(qimg)


def _draw_footer(
    painter: QPainter,
    page_w: float,
    page_h: float,
    *,
    app_version: str,
    filename: str,
    page_num: int,
    total_pages: int,
    exported_at: datetime | None = None,
) -> None:
    painter.setPen(QPen(QColor("#cbd5e1"), 0.8))
    y = page_h - 28.0
    painter.drawLine(QPointF(0, y - 6), QPointF(page_w, y - 6))
    painter.setFont(_pdf_font(8))
    painter.setPen(QColor("#475569"))
    exp_part = f" | Exported {exported_at.strftime('%Y-%m-%d %H:%M')}" if exported_at else ""
    left = f"{APP_NAME} v{app_version}{exp_part} | {filename}"
    right = f"Page {page_num} of {total_pages}"
    painter.drawText(QRectF(0, y, page_w * 0.82, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, left)
    painter.drawText(QRectF(page_w * 0.82, y, page_w * 0.18, 20), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, right)


def export_survey_report_pdf(
    output_path: str | Path,
    sweeps: Sequence[Sweep],
    *,
    preset: ScanPreset | None = None,
    device_info: DeviceInfo | None = None,
    sanity_report: SanityCheckReport | None = None,
    signal_threshold_db: float = 10.0,
    session_label: str = "",
    antenna: str = "",
    location: str = "",
    plot_pixmap: QPixmap | None = None,
    waterfall_pixmap: QPixmap | None = None,
    include_waterfall: bool = False,
    app_version: str = __version__,
    internal_spurs: Sequence[InternalSpur] = (),
    tv_stations: Sequence[TvStation] = (),
    is_simulated: bool | None = None,
    total_sweeps_captured: int | None = None,
    recording_path: str | Path | None = None,
) -> SurveyReportExportResult:
    """Write a compact 1-page (or 2-page with waterfall) Survey Report PDF."""
    if not sweeps:
        raise ValueError("Cannot export an empty list of sweeps.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() != ".pdf":
        out_path = Path(str(out_path) + ".pdf")

    report = (
        sanity_report
        if sanity_report is not None
        else run_pre_export_sanity_checks(sweeps, aggregation=AggregationMode.MAX_HOLD, preset=preset)
    )
    signals, _noise_floor = detect_signals(
        sweeps,
        aggregation=AggregationMode.MAX_HOLD,
        threshold_db=signal_threshold_db,
        preset=preset,
        internal_spurs=internal_spurs,
        tv_stations=tv_stations,
    )
    top_signals = signals[:15]
    omitted_silent = [
        sig.channel_label
        for sig in signals[15:]
        if "licensed, silent" in sig.channel_label
    ]

    latest = sweeps[-1]
    freqs = np.asarray(latest.frequencies_hz, dtype=np.float64)
    start_mhz = float(np.min(freqs)) / 1e6
    stop_mhz = float(np.max(freqs)) / 1e6
    step_khz = latest.settings.step_khz
    rbw_text = "Auto" if latest.settings.rbw_khz is None else f"{latest.settings.rbw_khz:g} kHz"
    atten_text = (
        "LNA On"
        if latest.settings.lna
        else (
            "Auto"
            if latest.settings.attenuation_db is None
            else f"{latest.settings.attenuation_db} dB fixed (LNA Off)"
        )
    )
    duration_s = (
        max(0.0, float(sweeps[-1].timestamp - sweeps[0].timestamp))
        if len(sweeps) >= 2
        else float(latest.sweep_time_s)
    )
    sim = is_simulated_scan(sweeps, device_info) if is_simulated is None else bool(is_simulated)
    dev_model = device_info.model if device_info else "tinySA Ultra+ ZS406"
    if sim and "SIMULATED" not in dev_model.upper():
        dev_model = f"{dev_model} [SIMULATED]"
    dev_fw = device_info.firmware_version if device_info else latest.firmware_version
    dev_fw_display = dev_model if sim else f"{dev_model} ({dev_fw})"
    preset_text = preset.name if preset is not None else "Custom scan"
    base_title = session_label.strip() or (preset.name if preset is not None else "RF Spectrum Survey")
    title_text = f"[SIMULATED] {base_title}" if (sim and "SIMULATED" not in base_title.upper()) else base_title
    scan_dt = scan_datetime_local(sweeps)
    export_dt = datetime.now().astimezone()
    date_text = scan_dt.strftime("%Y-%m-%d %H:%M:%S")

    spec_pix = (
        plot_pixmap
        if (plot_pixmap is not None and not plot_pixmap.isNull())
        else render_survey_plot_pixmap(sweeps, preset=preset)
    )
    wf_pix: QPixmap | None = None
    if include_waterfall:
        wf_pix = (
            waterfall_pixmap
            if (waterfall_pixmap is not None and not waterfall_pixmap.isNull())
            else _render_fallback_waterfall_pixmap(sweeps)
        )
    total_pages = 2 if wf_pix is not None else 1

    writer = QPdfWriter(str(out_path))
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.Letter))
    writer.setResolution(150)
    writer.setPageLayout(
        QPageLayout(
            QPageSize(QPageSize.PageSizeId.Letter),
            QPageLayout.Orientation.Portrait,
            QMarginsF(0.45, 0.45, 0.45, 0.40),
            QPageLayout.Unit.Inch,
        )
    )
    writer.setTitle(title_text)
    writer.setCreator(f"{APP_NAME} v{app_version}")

    painter = QPainter(writer)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        page_rect = writer.pageLayout().paintRectPixels(writer.resolution())
        page_w = float(page_rect.width())
        page_h = float(page_rect.height())
        footer_reserve = 38.0
        y = 0.0

        # Title header bar with Pedestal RF light/print stacked wordmark PNG (untouched)
        from pedestal_rf.gui.brand import load_light_wordmark_pixmap

        logo_size = 104.0
        header_h = 92.0
        painter.setFont(_pdf_font(18, QFont.Weight.Bold))
        painter.setPen(QColor("#475569"))
        painter.drawText(
            QRectF(0, y + 10.0, page_w - logo_size - 24.0, 36.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            title_text,
        )
        painter.setFont(_pdf_font(9))
        painter.setPen(QColor("#64748B"))
        painter.drawText(
            QRectF(0, y + 50.0, page_w - logo_size - 24.0, 20.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            APP_TAGLINE,
        )
        wordmark = load_light_wordmark_pixmap()
        if not wordmark.isNull():
            painter.drawPixmap(
                QRectF(page_w - logo_size, y - 6.0, logo_size, logo_size),
                wordmark,
                QRectF(wordmark.rect()),
            )
        if sim:
            badge_w = 128.0
            badge_rect = QRectF(page_w - logo_size - badge_w - 20.0, y + 16.0, badge_w, 24.0)
            painter.setBrush(QColor("#FEF3C7"))
            painter.setPen(QPen(QColor("#B45309"), 1.4))
            painter.drawRoundedRect(badge_rect, 4.0, 4.0)
            painter.setPen(QColor("#92400E"))
            painter.setFont(_pdf_font(10, QFont.Weight.Bold))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, "SIMULATED")
        y += header_h + 10.0
        painter.setPen(QPen(QColor("#1D4ED8"), 2.2))
        painter.drawLine(QPointF(0, y), QPointF(page_w, y))
        y += 10.0

        truncated_sweeps = (
            total_sweeps_captured is not None and int(total_sweeps_captured) > len(sweeps)
        )
        sweeps_display = (
            f"Last {len(sweeps):,} of {int(total_sweeps_captured):,}"
            if truncated_sweeps
            else f"{len(sweeps)}"
        )

        # 2-column Metadata Header Block
        meta_rows_left = [
            ("Scan Date", date_text),
            ("Location", location.strip() or "(not set)"),
            ("Antenna", antenna.strip() or "(not set)"),
            ("Device / FW", dev_fw_display),
            ("Preset", preset_text),
        ]
        meta_rows_right = [
            ("Range", f"{start_mhz:.3f} to {stop_mhz:.3f} MHz"),
            ("Step / RBW", f"{step_khz:.1f} kHz / {rbw_text}"),
            ("Attenuation", atten_text),
            ("Sweeps", sweeps_display),
            ("Duration", _format_duration_text(duration_s)),
        ]
        box_h = 122.0
        meta_box = QRectF(0, y, page_w, box_h)
        painter.setBrush(QColor("#f1f5f9"))
        painter.setPen(QPen(QColor("#cbd5e1"), 1.0))
        painter.drawRoundedRect(meta_box, 6, 6)

        col_w = page_w / 2.0 - 16.0
        label_w = 122.0
        row_h = 21.0
        val_font = _pdf_font(9)
        fm_meta = QFontMetricsF(val_font)
        for idx, (k, v) in enumerate(meta_rows_left):
            ry = y + 9.0 + idx * row_h
            painter.setFont(_pdf_font(9, QFont.Weight.Bold))
            painter.setPen(QColor("#334155"))
            painter.drawText(QRectF(12, ry, label_w, row_h), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{k}:")
            painter.setFont(val_font)
            painter.setPen(QColor("#0f172a"))
            elided_v = fm_meta.elidedText(v, Qt.TextElideMode.ElideRight, col_w - label_w - 6.0)
            painter.drawText(QRectF(12 + label_w, ry, col_w - label_w - 6.0, row_h), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided_v)
        for idx, (k, v) in enumerate(meta_rows_right):
            ry = y + 9.0 + idx * row_h
            rx = page_w / 2.0 + 8.0
            painter.setFont(_pdf_font(9, QFont.Weight.Bold))
            painter.setPen(QColor("#334155"))
            painter.drawText(QRectF(rx, ry, label_w, row_h), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{k}:")
            painter.setFont(val_font)
            painter.setPen(QColor("#0f172a"))
            elided_v = fm_meta.elidedText(v, Qt.TextElideMode.ElideRight, col_w - label_w - 6.0)
            painter.drawText(QRectF(rx + label_w, ry, col_w - label_w - 6.0, row_h), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided_v)
        y += box_h + 10.0

        if truncated_sweeps:
            rec_note = (
                f" Recording ({Path(recording_path).name}) has every sweep."
                if recording_path is not None
                else ""
            )
            trunc_msg = (
                f"Note: Uses the last {len(sweeps):,} of {int(total_sweeps_captured):,} sweeps.{rec_note}"
            )
            note_h = 22.0
            note_rect = QRectF(0, y, page_w, note_h)
            painter.setBrush(QColor("#fef3c7"))
            painter.setPen(QPen(QColor("#b45309"), 0.8))
            painter.drawRoundedRect(note_rect, 4, 4)
            painter.setFont(_pdf_font(8, QFont.Weight.Bold))
            painter.setPen(QColor("#92400e"))
            painter.drawText(
                QRectF(10, y, page_w - 20, note_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                trunc_msg,
            )
            y += note_h + 8.0
        else:
            y += 6.0

        # Spectrum plot section
        painter.setFont(_pdf_font(11, QFont.Weight.Bold))
        painter.setPen(QColor("#0f172a"))
        painter.drawText(QRectF(0, y, page_w, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "Spectrum Trace (Max Hold and Average)")
        y += 25.0

        max_plot_h = 356.0 if truncated_sweeps else 380.0
        target_plot_h = min(max_plot_h, page_w * (spec_pix.height() / max(1.0, float(spec_pix.width()))))
        plot_rect = QRectF(0, y, page_w, target_plot_h)
        painter.drawPixmap(plot_rect, spec_pix, QRectF(spec_pix.rect()))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#94a3b8"), 0.8))
        painter.drawRect(plot_rect)
        y += target_plot_h + 16.0

        # Check results (one line per check that ran)
        painter.setFont(_pdf_font(11, QFont.Weight.Bold))
        painter.setPen(QColor("#0f172a"))
        painter.drawText(QRectF(0, y, page_w, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "Check Results")
        y += 24.0

        check_font = _pdf_font(9)
        check_bold = _pdf_font(8, QFont.Weight.Bold)
        fm_chk = QFontMetricsF(check_font)
        for line in report.check_lines:
            badge_bg = (
                QColor("#dcfce7")
                if line.status == "pass"
                else (QColor("#fee2e2") if line.status == "block" else QColor("#fef3c7"))
            )
            badge_fg = (
                QColor("#166534")
                if line.status == "pass"
                else (QColor("#991b1b") if line.status == "block" else QColor("#92400e"))
            )
            badge_txt = "PASS" if line.status == "pass" else ("BLOCK" if line.status == "block" else "WARN")
            badge_rect = QRectF(0, y + 2, 54, 18)
            painter.setBrush(badge_bg)
            painter.setPen(QPen(badge_fg, 0.8))
            painter.drawRoundedRect(badge_rect, 3, 3)
            painter.setFont(check_bold)
            painter.setPen(badge_fg)
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_txt)

            painter.setFont(check_font)
            painter.setPen(QColor("#0f172a"))
            msg = f"{line.label}: {line.summary}"
            elided = fm_chk.elidedText(msg, Qt.TextElideMode.ElideRight, page_w - 66)
            painter.drawText(
                QRectF(64, y, page_w - 64, 22),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                elided,
            )
            y += 23.0
        y += 12.0

        # Signal table (top 15 rows)
        painter.setFont(_pdf_font(11, QFont.Weight.Bold))
        painter.setPen(QColor("#0f172a"))
        sig_hdr = (
            f"Detected Signals (Top {len(top_signals)} of {len(signals)}, threshold +{signal_threshold_db:g} dB)"
            if signals
            else f"Detected Signals (none above +{signal_threshold_db:g} dB threshold)"
        )
        painter.drawText(QRectF(0, y, page_w, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, sig_hdr)
        y += 24.0

        cols = [
            ("Center MHz", 0.16, Qt.AlignmentFlag.AlignRight),
            ("Peak MHz", 0.16, Qt.AlignmentFlag.AlignRight),
            ("Peak dBm", 0.14, Qt.AlignmentFlag.AlignRight),
            ("Width kHz", 0.15, Qt.AlignmentFlag.AlignRight),
            ("Channel", 0.21, Qt.AlignmentFlag.AlignLeft),
            ("Presence", 0.18, Qt.AlignmentFlag.AlignRight),
        ]
        avail_for_table = max(40.0, page_h - footer_reserve - y)
        hdr_h = 24.0
        data_row_h = min(22.0, max(16.0, (avail_for_table - hdr_h) / max(1, len(top_signals))))

        # Table header
        painter.fillRect(QRectF(0, y, page_w, hdr_h), QColor("#1e293b"))
        painter.setFont(_pdf_font(8, QFont.Weight.Bold))
        painter.setPen(QColor("#f8fafc"))
        cx = 0.0
        for col_title, frac, align in cols:
            cw = page_w * frac
            painter.drawText(QRectF(cx + 6, y, cw - 12, hdr_h), align | Qt.AlignmentFlag.AlignVCenter, col_title)
            cx += cw
        y += hdr_h

        painter.setFont(_pdf_font(8))
        for r_idx, sig in enumerate(top_signals):
            if r_idx % 2 == 1:
                painter.fillRect(QRectF(0, y, page_w, data_row_h), QColor("#f8fafc"))
            painter.setPen(QPen(QColor("#e2e8f0"), 0.6))
            painter.drawLine(QPointF(0, y + data_row_h), QPointF(page_w, y + data_row_h))
            painter.setPen(QColor("#0f172a"))
            presence_txt = "--" if sig.presence_pct is None else f"{sig.presence_pct:.0f}%"
            vals = [
                f"{sig.center_mhz:.3f}",
                f"{sig.peak_mhz:.3f}",
                f"{sig.peak_dbm:.1f}",
                f"{sig.width_khz:.1f}",
                sig.channel_label or "--",
                presence_txt,
            ]
            cx = 0.0
            for val, (_ct, frac, align) in zip(vals, cols, strict=True):
                cw = page_w * frac
                painter.drawText(QRectF(cx + 6, y, cw - 12, data_row_h), align | Qt.AlignmentFlag.AlignVCenter, val)
                cx += cw
            y += data_row_h

        if omitted_silent:
            y += 6.0
            painter.setFont(_pdf_font(8))
            painter.setPen(QColor("#475569"))
            note = "Additional silent channels in span: " + "; ".join(omitted_silent[:6])
            painter.drawText(
                QRectF(0, y, page_w, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                note,
            )

        _draw_footer(
            painter,
            page_w,
            page_h,
            app_version=app_version,
            filename=out_path.name,
            page_num=1,
            total_pages=total_pages,
            exported_at=export_dt,
        )

        # Optional Page 2: Waterfall spectrogram
        if wf_pix is not None:
            writer.newPage()
            wy = 0.0
            painter.setFont(_pdf_font(15, QFont.Weight.Bold))
            painter.setPen(QColor("#0f172a"))
            painter.drawText(QRectF(0, wy, page_w, 30), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"{title_text} | Waterfall")
            wy += 34.0
            painter.setPen(QPen(QColor("#2563eb"), 1.8))
            painter.drawLine(QPointF(0, wy), QPointF(page_w, wy))
            wy += 16.0
            wf_h = min(page_h - footer_reserve - wy - 10.0, page_w * (wf_pix.height() / max(1.0, float(wf_pix.width()))))
            wf_rect = QRectF(0, wy, page_w, max(160.0, wf_h))
            painter.drawPixmap(wf_rect, wf_pix, QRectF(wf_pix.rect()))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#94a3b8"), 0.8))
            painter.drawRect(wf_rect)
            _draw_footer(
                painter,
                page_w,
                page_h,
                app_version=app_version,
                filename=out_path.name,
                page_num=2,
                total_pages=total_pages,
                exported_at=export_dt,
            )
    finally:
        painter.end()

    return SurveyReportExportResult(
        output_path=out_path,
        page_count=total_pages,
        signal_count=len(signals),
        sweep_count=len(sweeps),
        start_mhz=start_mhz,
        stop_mhz=stop_mhz,
        include_waterfall=wf_pix is not None,
    )
