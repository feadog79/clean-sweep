"""Offscreen PySide6 GUI smoke tests."""

from __future__ import annotations

import json
import logging
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from pedestal_rf.export_wwb import AggregationMode
from pedestal_rf.gui.main_window import MainWindow
from pedestal_rf.overlays import (
    LocalRfLookupResult,
    TvStation,
    ZipLocation,
    find_tband_warnings,
)
from pedestal_rf.presets import PresetStore


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_main_window_simulated_stream_safety_overlays_and_bands(qapp, tmp_path) -> None:
    win = MainWindow(
        preset_store=PresetStore(tmp_path / "presets.json"),
    )
    try:
        win.show()
        qapp.processEvents()

        # Window title is app name only; initial status is plain "Not connected"; USB tinySA is default source
        assert win.windowTitle() == "Pedestal RF"
        assert win._device_info_label.text() == "Not connected"
        assert win._current_driver_mode() == "tinysa"
        assert "Disconnected" in win._top_conn_badge.text()

        # Left sidebar holds only Device + RF Settings, has no duplicate Connect/Start/Record buttons,
        # and fits cleanly inside its viewport both horizontally and vertically without scrolling
        from PySide6.QtWidgets import QPushButton

        viewport_w = win._controls_scroll.viewport().width()
        min_content_w = win._controls_container.minimumSizeHint().width()
        min_content_h = win._controls_container.minimumSizeHint().height()
        assert min_content_w <= viewport_w, (
            f"Sidebar minimum width ({min_content_w}px) exceeds viewport ({viewport_w}px)"
        )
        assert min_content_h <= 720, (
            f"Sidebar minimum height ({min_content_h}px) too tall for single-screen view"
        )
        sidebar_btn_texts = {b.text() for b in win._controls_container.findChildren(QPushButton)}
        assert "Connect" not in sidebar_btn_texts
        assert "Start Stream" not in sidebar_btn_texts
        assert "Record Session..." not in sidebar_btn_texts

        # Frequency axis starts clamped to default 450–616 MHz; default Y range is -110 to -10 dBm
        x_lo, x_hi = win._spectrum_widget._spec_plot.viewRange()[0]
        y_lo, y_hi = win._spectrum_widget._spec_plot.viewRange()[1]
        assert 450.0 - 1e-3 <= x_lo < x_hi <= 616.0 + 1e-3
        assert abs(y_lo - (-110.0)) < 3.5 and abs(y_hi - (-10.0)) < 3.5
        assert abs(win._spectrum_widget.split_ratio() - 0.70) < 0.08

        win._spectrum_widget._spec_plot.setXRange(-500.0, 2000.0)
        qapp.processEvents()
        x_lo_clamped, x_hi_clamped = win._spectrum_widget._spec_plot.viewRange()[0]
        assert x_lo_clamped >= 450.0 - 1e-3
        assert x_hi_clamped <= 616.0 + 1e-3

        # Default preset: 450–616 MHz, 100 kHz step (1661 pts), explicit 100 kHz RBW, description tooltip on dropdown
        assert win._start_mhz_spin.value() == 450.0
        assert win._stop_mhz_spin.value() == 616.0
        assert win._points_spin.value() == 1661
        assert win._rbw_combo.findData(None) == -1
        assert win._rbw_combo.currentData() == 100.0
        assert win._rbw_warning_label.isHidden()
        assert win._wide_narrow_hint_label.isHidden()
        assert "segs" in win._rf_summary_label.text()
        assert "MHz" in win._rf_summary_label.toolTip()
        assert "450" in win._preset_combo.toolTip()
        assert win._sanity_panel.isHidden()

        # Second built-in preset: UHF Mic Coordination (quality) (450-616 MHz @ 25 kHz, 6641 pts, 100 kHz RBW)
        win._apply_preset(win._preset_store.all_presets()[1])
        assert win._start_mhz_spin.value() == 450.0
        assert win._stop_mhz_spin.value() == 616.0
        assert win._points_spin.value() == 6641
        assert win._rbw_combo.currentData() == 100.0

        # Back to default 450–616 MHz: 25k helper sets 6,641 pts, selects 30 kHz RBW, and shows wide/narrow hint w/ est time
        win._apply_preset(win._preset_store.all_presets()[0])
        win._apply_step_target(25_000.0)
        assert win._points_spin.value() == 6641
        assert win._rbw_combo.currentData() == 30.0
        assert win._rbw_warning_label.isHidden()
        assert not win._wide_narrow_hint_label.isHidden()
        assert "est ~" in win._wide_narrow_hint_label.text()

        # Narrow span (500–540 MHz = 40 MHz) at 25 kHz step clears the wide/narrow hint
        win._start_mhz_spin.setValue(500.0)
        win._stop_mhz_spin.setValue(540.0)
        win._apply_step_target(25_000.0)
        assert win._wide_narrow_hint_label.isHidden()

        # Restore 450–616 MHz @ 25 kHz to test manual RBW < 0.5x step warning, then reset to 100 kHz
        win._apply_preset(win._preset_store.all_presets()[0])
        win._apply_step_target(25_000.0)

        # Manual RBW < 0.5x step (e.g. 3 kHz at 25 kHz step) must warn
        idx_3k = win._rbw_combo.findData(3.0)
        win._rbw_manual_override = True
        win._rbw_combo.setCurrentIndex(idx_3k)
        assert not win._rbw_warning_label.isHidden()
        win._apply_step_target(100_000.0)
        assert win._rbw_combo.currentData() == 100.0
        assert win._rbw_warning_label.isHidden()

        # Verify >900 MHz triggers inline Ultra-mode warning in Normal mode,
        # and switching explicitly to Ultra mode clears it and supports up to 5.4 GHz
        win._stop_mhz_spin.setValue(950.0)
        assert not win._ultra_warning_label.isHidden()

        ultra_idx = win._scan_mode_combo.findData(True)
        win._scan_mode_combo.setCurrentIndex(ultra_idx)
        assert win._ultra_warning_label.isHidden()
        win._start_mhz_spin.setValue(5150.0)
        win._stop_mhz_spin.setValue(5400.0)
        assert win._ultra_warning_label.isHidden()

        # Return to Normal mode 450–700 MHz @ 100 kHz with 450 segs and +6 dB cable offset
        normal_idx = win._scan_mode_combo.findData(False)
        win._scan_mode_combo.setCurrentIndex(normal_idx)
        win._apply_preset(win._preset_store.all_presets()[0])
        win._offset_db_spin.setValue(6.0)

        # Select Simulated driver, connect, and start streaming
        sim_idx = win._driver_combo.findData("simulated")
        win._driver_combo.setCurrentIndex(sim_idx)
        win._on_connect_clicked()
        assert win._driver is not None and win._driver.is_connected

        win._on_start_stream_clicked()
        deadline = time.monotonic() + 5.0
        while win._total_sweep_count < 2 and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)

        assert win._total_sweep_count >= 2
        assert win._captured_sweeps[-1].segment_count == 4
        assert not win._sanity_panel.isHidden()
        assert win._boundary_table.rowCount() == 3
        assert "s" in win._rf_summary_label.text()
        assert "Connected" in win._top_conn_badge.text()
        assert not win._top_stream_badge.isHidden()
        assert win._bar_export_btn.isEnabled()

        # Fit Y button adjusts spectrum scale; Reset Zoom restores -110 to -10 dBm
        fit_lo, fit_hi = win._spectrum_widget.fit_y_range()
        assert fit_hi > fit_lo
        win._spectrum_widget.reset_view_range()
        ry_lo, ry_hi = win._spectrum_widget._spec_plot.viewRange()[1]
        assert abs(ry_lo - (-110.0)) < 3.5 and abs(ry_hi - (-10.0)) < 3.5

        # Start timed recording -> shows red REC badge and locks attenuation & LNA controls
        assert win.start_recording_to_path(
            tmp_path / "timed.jsonl.gz",
            label="Test",
            antenna="Fin A",
            location="Main",
            duration_s=60,
        )
        assert not win._top_rec_badge.isHidden()
        assert not win._atten_combo.isEnabled()
        assert not win._lna_checkbox.isEnabled()
        win._stop_recording()
        assert win._top_rec_badge.isHidden()
        assert win._lna_checkbox.isEnabled()

        # Inject simulated overload (-2 dBm) -> safety banner triggers even with cable offset
        win._sim_overload_chk.setChecked(True)
        deadline = time.monotonic() + 4.0
        while win._safety_banner.isHidden() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert not win._safety_banner.isHidden()
        assert "DANGER" in win._safety_banner.text()

        # Clean disconnect recovery
        win._on_device_disconnected("Simulated USB unplug")
        assert win._driver is None
        assert "Disconnected" in win._status_conn.text()

        # Verify RF Overlays (US bands, Full-Power TV + optional LPTV, T-Band, selectable status)
        win._chk_us_bands.setChecked(True)
        nyc_loc = ZipLocation("10001", "New York City", "NY", 40.7484, -73.9967)
        sample_result = LocalRfLookupResult(
            location=nyc_loc,
            radius_miles=50.0,
            fetched_at_utc="2026-12-15T12:00:00Z",
            stations=(
                TvStation("WMBC-TV", 18, "63", "DTV", True, "NEWTON", "NJ", 3.0, 211.0, 250.0, 494.0, 500.0),
                TvStation("WNYZ-LD", 28, "6", "LPD", False, "NEW YORK", "NY", 3.1, 180.0, 15.0, 554.0, 560.0),
            ),
            tband_matches=tuple(find_tband_warnings(40.7484, -73.9967, radius_miles=50.0)),
            from_cache=True,
        )
        win.apply_overlay_result(sample_result)
        assert len(win._spectrum_widget._tv_visuals) == 1
        assert not win._tband_warning_label.isHidden()
        win._chk_lptv.setChecked(True)
        assert len(win._spectrum_widget._tv_visuals) == 2
        assert win._overlay_status_text.isReadOnly()
    finally:
        win.close()
        qapp.processEvents()


def test_live_stream_stop_and_export_and_completed_session_enum_regression(
    qapp, tmp_path, monkeypatch, caplog
) -> None:
    """Regressions (a) and (b): QComboBox str->Enum coercion, Stop-and-Export snapshot, and diagnostics."""
    from pedestal_rf.gui.export_dialogs import ExportScanDialog

    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        # Confirm ExportScanDialog trace QComboBox returns bare str -> coerced cleanly back to Enum
        dlg = ExportScanDialog(win)
        assert type(dlg._trace_combo.currentData()) is str
        assert isinstance(dlg.selected_trace(), AggregationMode)
        dlg.close()

        # (a) Active simulated stream with sweeps arriving -> Stop and Export snapshot flow
        sim_idx = win._driver_combo.findData("simulated")
        win._driver_combo.setCurrentIndex(sim_idx)
        win._on_connect_clicked()
        assert win._driver is not None and win._driver.is_connected

        win._on_start_stream_clicked()
        deadline = time.monotonic() + 6.0
        while win._total_sweep_count < 3 and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert win._total_sweep_count >= 3
        assert win._is_streaming()

        # Declining stop leaves stream running and cancels export
        cancel_csv = tmp_path / "cancelled.csv"
        assert win.export_wwb_to_path(cancel_csv, stop_if_running=False) is None
        assert win._is_streaming()
        assert not cancel_csv.exists()

        # Confirming "Stop and Export" stops the stream, snapshots sweeps, and writes valid Coordination CSV + meta
        # Default blocks simulated scans; allow_simulated=True tests the snapshot plumbing
        from pedestal_rf.export_wwb import ExportValidationError, SIMULATED_COORDINATION_BLOCK_MSG

        with pytest.raises(ExportValidationError, match=SIMULATED_COORDINATION_BLOCK_MSG):
            win.export_wwb_to_path(tmp_path / "blocked_sim.csv", stop_if_running=True)

        win._on_start_stream_clicked()
        deadline = time.monotonic() + 6.0
        while win._total_sweep_count < 4 and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)

        live_csv = tmp_path / "live_stop_export.csv"
        res_live = win.export_wwb_to_path(live_csv, stop_if_running=True, allow_simulated=True)
        assert res_live is not None
        assert not win._is_streaming()
        assert isinstance(res_live.aggregation, AggregationMode)
        assert res_live.aggregation == AggregationMode.MAX_HOLD
        assert live_csv.exists()
        meta_live = json.loads((tmp_path / "live_stop_export.csv.meta.json").read_text(encoding="utf-8"))
        assert meta_live["aggregation"] == "max_hold"
        assert isinstance(meta_live["sanity_checks"]["boundaries"], list)

        # (b) Completed live in-memory session export with Average mode (with and without explicit str coercion)
        done_csv = tmp_path / "completed_avg.csv"
        res_done = win.export_wwb_to_path(
            done_csv, aggregation=AggregationMode.AVERAGE, allow_simulated=True
        )
        assert res_done is not None
        assert isinstance(res_done.aggregation, AggregationMode)
        assert res_done.aggregation == AggregationMode.AVERAGE
        assert done_csv.exists()

        gen_csv = tmp_path / "completed_generic.csv"
        res_gen = win.export_generic_to_path(gen_csv, aggregation="average")
        assert res_gen is not None
        assert isinstance(res_gen.aggregation, AggregationMode)
        assert res_gen.aggregation == AggregationMode.AVERAGE
        assert res_gen.output_path.exists()
        assert "SIMULATED" in res_gen.output_path.name

        # Diagnostics: _show_error_dialog logs traceback and sets detailedText without crashing
        captured_details: list[str] = []

        def _fake_exec(box_self) -> int:
            captured_details.append(box_self.detailedText())
            return 0

        monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
        with caplog.at_level(logging.ERROR):
            try:
                raise RuntimeError("boom diagnostics check")
            except RuntimeError as exc:
                win._show_error_dialog("Export Error", "Failed to export WWB CSV", exc)
        assert captured_details and "RuntimeError: boom diagnostics check" in captured_details[0]
        assert "Traceback" in captured_details[0]
        assert "boom diagnostics check" in caplog.text
    finally:
        win.close()
        qapp.processEvents()


def test_ui_cleanup_clear_sync_timed_auto_stop_dirty_settings_and_controls(qapp, tmp_path) -> None:
    """Verify all section 1 & 2 UI fixes: Clear Max/Avg sync, timed auto-stop, dirty settings, Replay, peak, WF."""
    from pedestal_rf.presets import ScanPreset

    store = PresetStore(tmp_path / "presets.json")
    store.save_preset(ScanPreset("Custom Band", 470.0, 616.0, points=1461, rbw_khz=100.0, attenuation_db=0))
    win = MainWindow(preset_store=store)
    try:
        win.show()
        qapp.processEvents()

        # Bug 6: Selecting user preset immediately enables Delete without clicking Load
        custom_idx = next(
            (i for i in range(win._preset_combo.count()) if win._preset_combo.itemText(i).strip() == "Custom Band"),
            -1,
        )
        assert custom_idx >= 0
        win._preset_combo.setCurrentIndex(custom_idx)
        assert win._del_preset_btn.isEnabled()
        win._preset_combo.setCurrentIndex(1)  # First built-in preset (row 0 is category header)
        assert not win._del_preset_btn.isEnabled()

        # Bug 4: Replay Loop defaults OFF and Record is disabled in Replay mode
        assert not win._replay_loop_chk.isChecked()
        replay_idx = win._driver_combo.findData("replay")
        win._driver_combo.setCurrentIndex(replay_idx)
        assert not win._bar_record_btn.isEnabled()

        # Switch to Simulated, connect, and test Clear Max/Avg sweep sync + Peak switching + WF Auto + Joins
        sim_idx = win._driver_combo.findData("simulated")
        win._driver_combo.setCurrentIndex(sim_idx)
        win._on_connect_clicked()
        assert win._bar_record_btn.isEnabled()

        # Bug 5: Editing RF params marks Apply dirty and auto-applies on Start Stream
        custom_preset = next(p for p in win._preset_store.all_presets() if p.name == "Custom Band")
        win._apply_preset(custom_preset)  # 470-616 MHz (1461 pts, 4 segs / 3 joins)
        assert win._settings_dirty is True
        assert "*" in win._apply_settings_btn.text()

        win._on_start_stream_clicked()
        assert win._settings_dirty is False
        deadline = time.monotonic() + 5.0
        while win._total_sweep_count < 3 and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert win._total_sweep_count >= 3
        assert win._captured_sweeps[-1].settings.start_hz == 470_000_000

        win._on_stop_stream_clicked()
        # Bug 1: Clear Max/Avg trims _captured_sweeps to match the cleared Max Hold trace (1 latest sweep)
        win._on_clear_max_avg_clicked()
        assert len(win._captured_sweeps) == 1
        assert win._total_sweep_count == 1

        # UI Peak marker tracks Max Hold when Live is unchecked, and hides when all traces are unchecked
        win._chk_live.setChecked(False)
        assert win._spectrum_widget._peak_label.isVisible()
        win._chk_max.setChecked(False)
        win._chk_avg.setChecked(False)
        assert not win._spectrum_widget._peak_label.isVisible()
        win._chk_live.setChecked(True)
        win._chk_max.setChecked(True)
        win._chk_avg.setChecked(True)

        # UI Joins toggle + Waterfall Auto + Collapsible SanityCheckPanel
        win._chk_show_joins.setChecked(True)
        assert len(win._spectrum_widget._join_lines) >= 3
        win._on_waterfall_auto_clicked()
        assert win._spectrum_widget._waterfall_levels[1] > win._spectrum_widget._waterfall_levels[0]
        win._sanity_panel.set_collapsed(True)
        assert win._sanity_panel.is_collapsed()
        assert win._sanity_panel.table.isHidden()

        # Bug 2: Timed recording resets state cleanly and auto-stops stream on expiration
        rec_file = tmp_path / "auto_stop.jsonl.gz"
        assert win.start_recording_to_path(rec_file, duration_s=60)
        assert win._is_streaming()
        # Wait for 1+ sweep to flush before simulating timer completion
        deadline = time.monotonic() + 4.0
        while (win._recorder is None or win._recorder.sweep_count < 1) and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        win._record_started_mono = time.monotonic() - 120.0
        win._on_recording_timer_tick()
        assert not win._is_recording()
        assert not win._is_streaming()
    finally:
        win.close()
        qapp.processEvents()


def test_export_dialogs_friendly_wording_reveal_in_finder_and_no_em_dashes(
    qapp, tmp_path, monkeypatch
) -> None:
    """Verify native macOS headline/body hierarchy, friendly wording, Reveal in Finder, and no em dashes."""
    from PySide6.QtWidgets import QWidget

    from pedestal_rf.export_wwb import (
        GenericCsvExportResult,
        SanityCheckReport,
        SanityIssue,
        SanitySeverity,
        WwbExportResult,
    )
    from pedestal_rf.gui import export_dialogs
    from pedestal_rf.platform_utils import reveal_button_label

    parent = QWidget()
    captured_boxes: list[dict[str, object]] = []
    click_reveal = False

    def _fake_exec(box_self: QMessageBox) -> int:
        buttons = [b.text() for b in box_self.buttons()]
        captured_boxes.append(
            {
                "title": box_self.windowTitle(),
                "text": box_self.text(),
                "info": box_self.informativeText(),
                "buttons": buttons,
                "icon": box_self.icon(),
                "icon_pixmap_null": box_self.iconPixmap().isNull(),
            }
        )
        if click_reveal:
            for btn in box_self.buttons():
                if btn.text() == reveal_button_label():
                    box_self._clicked_override = btn  # type: ignore[attr-defined]
                    break
        return 0

    orig_clicked = QMessageBox.clickedButton

    def _fake_clicked(box_self: QMessageBox):
        return getattr(box_self, "_clicked_override", orig_clicked(box_self))

    revealed_paths: list[object] = []
    monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
    monkeypatch.setattr(QMessageBox, "clickedButton", _fake_clicked)
    monkeypatch.setattr(export_dialogs, "reveal_in_finder", lambda p: revealed_paths.append(p))

    csv_path = tmp_path / "2026-12-18 Main Hall.csv"
    meta_path = tmp_path / "2026-12-18 Main Hall.csv.meta.json"
    wwb_res = WwbExportResult(
        output_path=csv_path,
        metadata_path=meta_path,
        point_count=1661,
        sweep_count=63,
        aggregation=AggregationMode.MAX_HOLD,
        start_mhz=450.0,
        stop_mhz=616.0,
        min_step_khz=100.0,
        resampled_to_25khz=False,
    )

    click_reveal = True
    export_dialogs.show_wwb_export_complete_dialog(parent, wwb_res)
    wwb_box = captured_boxes[-1]
    assert wwb_box["text"] == "Saved Coordination CSV"
    assert "Max Hold" in wwb_box["info"]
    assert "max_hold" not in wwb_box["info"]
    assert "Ready to import into Wireless Workbench or SoundBase." in wwb_box["info"]
    assert "CRLF" not in wwb_box["info"] and "BOM" not in wwb_box["info"]
    assert "sidecar" not in wwb_box["info"].lower()
    assert "Frequency Coordination" not in wwb_box["info"]
    assert reveal_button_label() in wwb_box["buttons"]
    assert revealed_paths == [csv_path]

    click_reveal = False
    gen_path = tmp_path / "analysis.csv"
    gen_res = GenericCsvExportResult(
        output_path=gen_path,
        point_count=1661,
        sweep_count=10,
        aggregation=AggregationMode.AVERAGE,
        start_mhz=450.0,
        stop_mhz=616.0,
    )
    export_dialogs.show_generic_export_complete_dialog(parent, gen_res)
    gen_box = captured_boxes[-1]
    assert gen_box["text"] == "Saved analysis CSV"
    assert reveal_button_label() in gen_box["buttons"]

    export_dialogs.confirm_stop_stream_for_export(parent)
    stop_box = captured_boxes[-1]
    assert stop_box["text"] == "Stop the live scan to export?"
    assert stop_box["icon"] != QMessageBox.Icon.Question
    assert stop_box["icon_pixmap_null"] is False

    warn_report = SanityCheckReport(
        issues=(
            SanityIssue(
                code="top_of_scale_clipping",
                severity=SanitySeverity.WARNING,
                priority=0,
                title="Possible RF overload (clipping)",
                detail="Signal peaked at +1.2 dBm near 542.000 MHz. Levels may be distorted.",
            ),
            SanityIssue(
                code="non_tv_edge_jump",
                severity=SanitySeverity.WARNING,
                priority=2,
                title="Sudden signal step in the scan",
                detail="Baseline level shifted persistently near 503.00 MHz (+12.0 dB).",
            ),
        )
    )
    export_dialogs.confirm_wwb_warnings_dialog(parent, warn_report)
    warn_box = captured_boxes[-1]
    assert warn_box["text"] == "Check this scan before exporting"
    assert "Possible RF overload (clipping)" in warn_box["info"]
    assert "Sudden signal step in the scan" in warn_box["info"]

    block_report = SanityCheckReport(
        issues=(
            SanityIssue(
                code="segment_overlap_mismatch",
                severity=SanitySeverity.BLOCK,
                priority=0,
                title="Scan segments don't line up",
                detail="Adjacent scan segments disagreed by more than 3 dB across passes near 532 MHz (median +4.2 dB).",
            ),
        )
    )
    export_dialogs.show_wwb_blocked_dialog(parent, block_report)
    block_box = captured_boxes[-1]
    assert block_box["text"] == "Can't export coordination scan"
    assert "BLOCKED" not in block_box["info"]

    # Confirm zero em dashes in any shown dialog text or info
    for b in captured_boxes:
        assert "—" not in str(b["title"])
        assert "—" not in str(b["text"])
        assert "—" not in str(b["info"])

    parent.close()


def test_macos_dark_appearance_scoped_stylesheets_and_primary_buttons(
    qapp, tmp_path, monkeypatch
) -> None:
    """Verify Dark ColorScheme declaration, dialog stylesheet isolation, primary buttons, and Stop default."""
    from PySide6.QtCore import Qt

    from pedestal_rf.gui import export_dialogs, styles

    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        # Note: Qt's `offscreen` QPA does not store/report colorScheme() (returns Unknown),
        # while `cocoa` sets Dark. Verify setColorScheme(Qt.ColorScheme.Dark) is called cleanly.
        called_schemes: list[object] = []
        hints = qapp.styleHints()
        if hasattr(hints, "setColorScheme") and hasattr(Qt, "ColorScheme"):
            orig_set_scheme = hints.setColorScheme

            def _spy_set_scheme(scheme):
                called_schemes.append(scheme)
                return orig_set_scheme(scheme)

            monkeypatch.setattr(hints, "setColorScheme", _spy_set_scheme)
            styles.apply_macos_dark_appearance(qapp)
            assert called_schemes == [Qt.ColorScheme.Dark]
            if qapp.platformName() != "offscreen":
                assert hints.colorScheme() == Qt.ColorScheme.Dark

        # MainWindow's own stylesheet must NOT contain unscoped QWidget or QPushButton rules
        shell_qss = win.styleSheet()
        assert "QMainWindow, QWidget" not in shell_qss
        assert "QPushButton" not in shell_qss
        assert "QWidget#mainCentralRoot" in win.centralWidget().styleSheet()

        # Native child dialogs must never inherit any stylesheet rules
        child_dialog = QMessageBox(win)
        assert child_dialog.styleSheet() == ""
        child_dialog.close()

        # Primary accent buttons
        assert win._bar_stream_btn.property("primary") is True
        assert win._apply_settings_btn.property("primary") is True

        # Stop-and-Export prompt defaults to "Stop and Export"
        default_texts: list[str] = []

        def _fake_exec(box_self: QMessageBox) -> int:
            default_btn = box_self.defaultButton()
            default_texts.append(default_btn.text() if default_btn is not None else "")
            return 0

        monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
        export_dialogs.confirm_stop_stream_for_export(win)
        assert default_texts == ["Stop and Export"]
    finally:
        win.close()
        qapp.processEvents()


def test_export_scan_dialog_formats_options_preset_rbw_and_snapshot(
    qapp, tmp_path
) -> None:
    """Verify ExportScanDialog format list, warnings, options, Coordination quality preset RBW, and snapshot PNG."""
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QLabel

    from pedestal_rf.export_wwb import ExportFormat
    from pedestal_rf.gui.export_dialogs import (
        ExportScanDialog,
        RecordSessionDialog,
        render_spectrum_snapshot_pixmap,
    )

    rec_dlg = RecordSessionDialog(
        None,
        initial_label="Show A",
        initial_antenna="Whip",
        initial_location="Stage Left",
        initial_duration_s=300,
    )
    rec_choice = rec_dlg.choice()
    assert rec_choice.label == "Show A"
    assert rec_choice.antenna == "Whip"
    assert rec_choice.location == "Stage Left"
    assert rec_choice.duration_s == 300
    rec_dlg.close()

    dlg = ExportScanDialog(
        None,
        initial_label="Show A",
        initial_antenna="Whip",
        initial_location="Stage Left",
    )
    dlg.show()
    qapp.processEvents()
    try:
        # Prefilled metadata fields
        ex_choice = dlg.choice()
        assert ex_choice.label == "Show A"
        assert ex_choice.antenna == "Whip"
        assert ex_choice.location == "Stage Left"
        # 7 grouped formats with exact labels, no Lectrosonics/Wisycom, no em dashes, no >=25k checkbox
        combo_items = [dlg._format_combo.itemText(i).strip() for i in range(dlg._format_combo.count())]
        assert "Coordination" in combo_items
        assert "Analysis & Reports" in combo_items
        assert "Archive" in combo_items
        assert "Coordination CSV (Wireless Workbench, SoundBase)" in combo_items
        assert "Sennheiser WSM (untested)" in combo_items
        assert "Survey Report (PDF)" in combo_items
        assert "Signal List (CSV)" in combo_items
        assert "Analysis CSV (with headers)" in combo_items
        assert "Spectrum Snapshot (PNG)" in combo_items
        assert "Replayable Session (.jsonl.gz)" in combo_items

        all_text = " ".join(
            [*(lbl.text() for lbl in dlg.findChildren(QLabel)), *combo_items]
        )
        assert "Lectrosonics" not in all_text
        assert "Wisycom" not in all_text
        assert "—" not in all_text
        assert "IAS" in all_text

        # Default: Coordination CSV + Max Hold -> no Max Hold warning, sidecar visible & checked
        assert dlg.selected_format() == ExportFormat.COORDINATION_CSV
        assert dlg.selected_trace() == AggregationMode.MAX_HOLD
        assert dlg._trace_warning_label.isHidden()
        assert dlg._sidecar_chk.isVisible() and dlg._sidecar_chk.isChecked()
        assert dlg._threshold_spin.isHidden()
        assert dlg._waterfall_chk.isHidden()

        # Selecting Average for Coordination CSV shows the Max Hold warning line
        avg_idx = dlg._trace_combo.findData(AggregationMode.AVERAGE)
        dlg._trace_combo.setCurrentIndex(avg_idx)
        assert not dlg._trace_warning_label.isHidden()
        assert "Coordination tools expect Max Hold" in dlg._trace_warning_label.text()

        # Sennheiser WSM also shows warning & sidecar
        dlg.set_selected_format(ExportFormat.SENNHEISER_WSM)
        assert not dlg._trace_warning_label.isHidden()
        assert dlg._sidecar_chk.isVisible()

        # Survey Report PDF shows threshold & waterfall checkbox (off by default)
        dlg.set_selected_format(ExportFormat.SURVEY_REPORT_PDF)
        assert dlg._threshold_spin.isVisible()
        assert dlg._waterfall_chk.isVisible() and not dlg._waterfall_chk.isChecked()
        assert not dlg._trace_combo.isEnabled()

        # Signal List CSV shows threshold and hides waterfall checkbox
        dlg.set_selected_format(ExportFormat.SIGNAL_LIST_CSV)
        assert dlg._threshold_spin.isVisible()
        assert dlg._waterfall_chk.isHidden()
        assert dlg._trace_combo.isEnabled()

        # Analysis CSV hides both Max Hold warning and sidecar checkbox
        dlg.set_selected_format(ExportFormat.ANALYSIS_CSV)
        assert dlg._trace_warning_label.isHidden()
        assert dlg._sidecar_chk.isHidden()

        # Replayable Session disables trace selector & shows note
        dlg.set_selected_format(ExportFormat.SESSION_ARCHIVE)
        assert not dlg._trace_combo.isEnabled()
        assert dlg._session_trace_note.isVisible()
    finally:
        dlg.close()

    # Applying "UHF Mic Coordination (quality)" keeps 6641 pts (25 kHz step) AND 100 kHz RBW,
    # and splitter move persists plot_split_ratio via ExportPrefsStore
    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        coord_preset = next(
            p for p in win._preset_store.all_presets() if p.name == "UHF Mic Coordination (quality)"
        )
        win._apply_preset(coord_preset)
        assert win._points_spin.value() == 6641
        assert win._rbw_combo.currentData() == 100.0
        win._on_plot_split_changed(0.62)
        assert abs(win._export_prefs_store.prefs.plot_split_ratio - 0.62) < 1e-3
    finally:
        win.close()
        qapp.processEvents()

    # Spectrum Snapshot corner overlay renders cleanly
    base = QPixmap(640, 400)
    base.fill()
    out_pix = render_spectrum_snapshot_pixmap(
        base,
        filename="2026-12-18 Venue 450-616 MHz Max Hold.png",
        range_text="450 to 616 MHz",
        trace_text="Max Hold",
        timestamp_text="2026-12-18 14:15",
    )
    assert not out_pix.isNull()
    snap_file = tmp_path / "snapshot.png"
    assert out_pix.save(str(snap_file), "PNG")
    assert snap_file.exists() and snap_file.stat().st_size > 100


def test_spinbox_steppers_wheel_protection_and_step_lock(qapp, tmp_path) -> None:
    """Verify stepper dimensions/clickability, wheel protection, Shift 6 MHz step, and Points lock."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QStyle, QStyleOptionComboBox, QStyleOptionSpinBox

    def make_wheel_event(delta_y: int = 120) -> QWheelEvent:
        return QWheelEvent(
            QPointF(5.0, 5.0),
            QPointF(5.0, 5.0),
            QPoint(0, 0),
            QPoint(0, delta_y),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )

    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win.show()
        win.activateWindow()
        qapp.processEvents()

        # 1. Stepper subcontrol rects: >= 20 px wide and >= 14 px tall per half on every spinbox
        all_spins = [
            win._start_mhz_spin,
            win._stop_mhz_spin,
            win._points_spin,
            win._seg_size_spin,
            win._offset_db_spin,
            win._wf_min_spin,
            win._wf_max_spin,
        ]
        for spin in all_spins:
            opt = QStyleOptionSpinBox()
            spin.initStyleOption(opt)
            up_rect = spin.style().subControlRect(
                QStyle.ComplexControl.CC_SpinBox, opt, QStyle.SubControl.SC_SpinBoxUp, spin
            )
            dn_rect = spin.style().subControlRect(
                QStyle.ComplexControl.CC_SpinBox, opt, QStyle.SubControl.SC_SpinBoxDown, spin
            )
            assert up_rect.width() >= 20, f"{spin} up width={up_rect.width()}"
            assert up_rect.height() >= 14, f"{spin} up height={up_rect.height()}"
            assert dn_rect.width() >= 20, f"{spin} down width={dn_rect.width()}"
            assert dn_rect.height() >= 14, f"{spin} down height={dn_rect.height()}"

        # ComboBox custom drop-down cap matches spinbox width (>= 20 px)
        for combo in (win._driver_combo, win._rbw_combo, win._atten_combo):
            copt = QStyleOptionComboBox()
            combo.initStyleOption(copt)
            arrow_rect = combo.style().subControlRect(
                QStyle.ComplexControl.CC_ComboBox, copt, QStyle.SubControl.SC_ComboBoxArrow, combo
            )
            assert arrow_rect.width() >= 20, f"{combo} arrow width={arrow_rect.width()}"

        # Regression: QComboBox uses standard non-squished list popup (combobox-popup: 0)
        assert (
            win._scan_mode_combo.style().styleHint(
                QStyle.StyleHint.SH_ComboBox_Popup, None, win._scan_mode_combo
            )
            == 0
        )
        win._scan_mode_combo.showPopup()
        qapp.processEvents()
        popup_h = win._scan_mode_combo.view().height()
        win._scan_mode_combo.hidePopup()
        assert popup_h >= 44, f"Mode popup height too small ({popup_h}px)"

        # Clicking near the outer corner of SC_SpinBoxUp (not center chevron) steps value
        opt = QStyleOptionSpinBox()
        win._start_mhz_spin.initStyleOption(opt)
        up_rect = win._start_mhz_spin.style().subControlRect(
            QStyle.ComplexControl.CC_SpinBox,
            opt,
            QStyle.SubControl.SC_SpinBoxUp,
            win._start_mhz_spin,
        )
        corner_pt = QPoint(up_rect.right() - 2, up_rect.top() + 2)
        before_start = win._start_mhz_spin.value()
        QTest.mouseClick(win._start_mhz_spin, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, corner_pt)
        assert win._start_mhz_spin.value() == pytest.approx(before_start + 1.0)

        # Shift+click on up button steps by 6 MHz (one US TV channel)
        before_start = win._start_mhz_spin.value()
        QTest.mouseClick(
            win._start_mhz_spin,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.ShiftModifier,
            up_rect.center(),
        )
        assert win._start_mhz_spin.value() == pytest.approx(before_start + 6.0)

        # Shift+Up and Shift+Down keys on Stop also step by 6 MHz
        win._stop_mhz_spin.setFocus()
        qapp.processEvents()
        before_stop = win._stop_mhz_spin.value()
        QTest.keyClick(win._stop_mhz_spin, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)
        assert win._stop_mhz_spin.value() == pytest.approx(before_stop + 6.0)
        QTest.keyClick(win._stop_mhz_spin, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
        assert win._stop_mhz_spin.value() == pytest.approx(before_stop)

        # Reset to default preset and check meaningful step sizes
        win._apply_preset(win._preset_store.all_presets()[0])
        assert win._start_mhz_spin.singleStep() == pytest.approx(1.0)
        assert win._stop_mhz_spin.singleStep() == pytest.approx(1.0)
        assert win._offset_db_spin.singleStep() == pytest.approx(0.5)
        assert win._wf_min_spin.singleStep() == 5
        assert win._wf_max_spin.singleStep() == 5
        assert win._seg_size_spin.singleStep() == 50

        # 2. Wheel protection: unfocused spinboxes & combos ignore wheelEvent and keep value
        win._apply_settings_btn.setFocus()
        qapp.processEvents()
        unfocused_checks = [
            (win._start_mhz_spin, win._start_mhz_spin.value()),
            (win._offset_db_spin, win._offset_db_spin.value()),
            (win._seg_size_spin, win._seg_size_spin.value()),
            (win._wf_min_spin, win._wf_min_spin.value()),
            (win._atten_combo, win._atten_combo.currentIndex()),
            (win._rbw_combo, win._rbw_combo.currentIndex()),
            (win._preset_combo, win._preset_combo.currentIndex()),
        ]
        for widget, initial_val in unfocused_checks:
            assert not widget.hasFocus()
            ev = make_wheel_event(120)
            qapp.sendEvent(widget, ev)
            assert not ev.isAccepted(), f"Unfocused {widget} unexpectedly accepted wheel event"
            current_val = (
                widget.currentIndex() if hasattr(widget, "currentIndex") else widget.value()
            )
            assert current_val == initial_val

        # Once focused, wheelEvent IS accepted and updates the value
        win._offset_db_spin.setFocus()
        qapp.processEvents()
        if win._offset_db_spin.hasFocus():
            before_off = win._offset_db_spin.value()
            ev = make_wheel_event(120)
            qapp.sendEvent(win._offset_db_spin, ev)
            assert ev.isAccepted()
            assert win._offset_db_spin.value() == pytest.approx(before_off + 0.5)

        # 3. Points step lock: default 450-616 MHz @ 100 kHz starts locked to 100k
        assert win._set_100k_btn.isChecked()
        assert not win._set_25k_btn.isChecked()
        assert not win._points_spin.isEnabled()
        assert win._points_spin.value() == 1661

        # Changing Stop from 616 to 622 MHz keeps Points locked on exact 100 kHz grid (1721 pts)
        win._stop_mhz_spin.setValue(622.0)
        assert win._points_spin.value() == 1721
        assert not win._points_spin.isEnabled()

        # Clicking 25k switches lock to 25 kHz (450-622 MHz -> 6881 pts)
        win._set_25k_btn.click()
        assert win._set_25k_btn.isChecked()
        assert not win._set_100k_btn.isChecked()
        assert not win._points_spin.isEnabled()
        assert win._points_spin.value() == 6881

        # Clicking 25k again unlocks Points for free editing
        win._set_25k_btn.click()
        assert not win._set_25k_btn.isChecked()
        assert not win._set_100k_btn.isChecked()
        assert win._points_spin.isEnabled()
        before_pts = win._points_spin.value()
        win._points_spin.stepBy(1)
        assert win._points_spin.value() == before_pts + 50
    finally:
        win.close()
        qapp.processEvents()


def test_hovering_spectrum_with_long_overlay_context_does_not_widen_window(qapp, tmp_path) -> None:
    """Long overlay text on cursor hover must elide instead of widening QMainWindow."""
    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win.resize(1280, 720)
        win.show()
        qapp.processEvents()
        initial_w = win.width()
        assert initial_w == 1280

        long_ctx = (
            "T-Band Ch 18 (Pittsburgh, 11 mi) | "
            "TV Ch 18: WMBC-TV (3mi) | "
            "UHF TV / Wireless Mic Band (Ch 14-36)"
        )
        win._on_cursor_moved(566.682, -86.8, long_ctx)
        qapp.processEvents()

        assert win.width() == 1280
        assert win.minimumSizeHint().width() <= 1240
        assert "566.682" in win._status_cursor.text()
        assert long_ctx in win._status_cursor.toolTip()
    finally:
        win.close()
        qapp.processEvents()


def test_apply_during_live_scan_preserves_single_worker_and_ignores_stale_signals(
    qapp, tmp_path, monkeypatch
) -> None:
    """Apply during streaming must keep exactly one tracked worker and ignore stale signals."""
    from PySide6.QtWidgets import QMessageBox

    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text, *a, **kw: warnings.append(f"{title}: {text}"),
    )

    def _wait_until(pred, timeout_s: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            qapp.processEvents()
            if pred():
                return True
            time.sleep(0.02)
        return pred()

    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win._driver_combo.setCurrentIndex(win._driver_combo.findData("simulated"))
        win._on_connect_clicked()
        qapp.processEvents()
        win._on_start_stream_clicked()
        assert _wait_until(lambda: len(win._captured_sweeps) >= 1)

        for i in range(12):
            start_mhz = 470.0 + (i % 4) * 10.0
            stop_mhz = start_mhz + 40.0
            win._start_mhz_spin.setValue(start_mhz)
            win._stop_mhz_spin.setValue(stop_mhz)
            win._on_apply_settings_clicked()
            # Drain queued signals from the previous worker right after restart
            time.sleep(0.03)
            qapp.processEvents()
            assert win._is_streaming() is True, f"Iteration {i}: lost track of running worker"
            assert win._worker is not None and win._worker.isRunning()
            assert win._bar_stream_btn.text() == "Stop Stream"

        # Wait briefly and verify no stale sweeps leaked into the final session
        expected_start_hz = int(round(win._start_mhz_spin.value() * 1e6))
        expected_stop_hz = int(round(win._stop_mhz_spin.value() * 1e6))
        assert _wait_until(lambda: len(win._captured_sweeps) >= 1)
        qapp.processEvents()
        assert win._is_streaming() is True
        assert win._bar_stream_btn.text() == "Stop Stream"
        for sw in win._captured_sweeps:
            assert sw.settings.start_hz == expected_start_hz
            assert sw.settings.stop_hz == expected_stop_hz

        # Stuck worker: _stop_worker returns False, keeps reference, warns, blocks 2nd worker
        active_worker = win._worker
        assert active_worker is not None
        with monkeypatch.context() as mp:
            mp.setattr(active_worker, "wait", lambda _ms=0: False)
            assert win._stop_worker(timeout_ms=50) is False
            assert win._worker is active_worker
            assert any("still running" in msg.lower() or "stop" in msg.lower() for msg in warnings)
            assert win._start_worker() is False
            assert win._worker is active_worker
    finally:
        win._stop_worker()
        if win._driver is not None and win._driver.is_connected:
            win._on_disconnect_clicked()
        win.close()
        qapp.processEvents()


def test_record_applies_pending_settings_resets_session_and_rejects_invalid(
    qapp, tmp_path, monkeypatch
) -> None:
    """Record must apply unapplied RF settings, reset session, reject invalid ranges, and keep replay working."""
    from PySide6.QtWidgets import QMessageBox
    from pedestal_rf.recording import load_session

    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text, *a, **kw: warnings.append(f"{title}: {text}"),
    )

    def _wait_until(pred, timeout_s: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            qapp.processEvents()
            if pred():
                return True
            time.sleep(0.02)
        return pred()

    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win._driver_combo.setCurrentIndex(win._driver_combo.findData("simulated"))
        win._on_connect_clicked()
        qapp.processEvents()
        win._on_start_stream_clicked()
        assert _wait_until(lambda: len(win._captured_sweeps) >= 1)
        assert win._captured_sweeps[0].settings.start_hz == 450_000_000

        # Change UI spinboxes to 500-540 MHz WITHOUT clicking Apply
        win._start_mhz_spin.setValue(500.0)
        win._stop_mhz_spin.setValue(540.0)
        assert win._settings_dirty is True

        rec_path = tmp_path / "pending_range.jsonl.gz"
        assert win.start_recording_to_path(rec_path) is True
        assert win._settings_dirty is False
        assert _wait_until(lambda: win._recorder is not None and win._recorder.sweep_count >= 2)
        win._stop_recording()
        win._stop_worker()

        # Every sweep in recording and memory must match 500-540 MHz only (no 450-616 mixed in)
        _meta, sweeps = load_session(rec_path)
        assert len(sweeps) >= 2
        for sw in sweeps:
            assert sw.settings.start_hz == 500_000_000
            assert sw.settings.stop_hz == 540_000_000
        for sw in win._captured_sweeps:
            assert sw.settings.start_hz == 500_000_000
            assert sw.settings.stop_hz == 540_000_000

        # Invalid range (>900 MHz in Normal mode): reject and do not create file
        win._stop_mhz_spin.setValue(1200.0)
        assert win._settings_dirty is True
        bad_path = tmp_path / "should_not_exist.jsonl.gz"
        assert win.start_recording_to_path(bad_path) is False
        assert not bad_path.exists()
        assert len(warnings) >= 1

        # Replay mode keeps working without trying to reconfigure ReplayDriver
        win._on_disconnect_clicked()
        win._replay_path = rec_path
        win._driver_combo.setCurrentIndex(win._driver_combo.findData("replay"))
        win._on_connect_clicked()
        qapp.processEvents()
        # Even if spinboxes differ, replay range comes from the replay driver
        assert win._default_recording_range_mhz() == pytest.approx((500.0, 540.0))
    finally:
        win._stop_recording()
        win._stop_worker()
        if win._driver is not None and win._driver.is_connected:
            win._on_disconnect_clicked()
        win.close()
        qapp.processEvents()


def test_preview_join_plan_matches_driver_before_and_after_scan(qapp, tmp_path: Path) -> None:
    from pathlib import Path as _Path

    from pedestal_rf.devices.segmented import plan_segments, planned_join_ranges_mhz
    from pedestal_rf.overlays.bands import US_TBAND_METROS, TBandMatch
    from pedestal_rf.overlays.fcc_tv import LocalRfLookupResult, ZipLocation

    def _assert_joins_close(actual: list[tuple[float, float]], expected: list[tuple[float, float]]) -> None:
        assert len(actual) == len(expected), f"join count mismatch: {actual} vs {expected}"
        for (a_lo, a_hi), (e_lo, e_hi) in zip(actual, expected, strict=True):
            assert abs(a_lo - e_lo) <= 1e-3, f"join start mismatch: {actual} vs {expected}"
            assert abs(a_hi - e_hi) <= 1e-3, f"join stop mismatch: {actual} vs {expected}"

    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win._driver_combo.setCurrentIndex(win._driver_combo.findData("simulated"))
        win._on_connect_clicked()
        assert win._driver is not None and win._driver.is_connected

        presets_by_name = {p.name: p for p in win._preset_store.all_presets()}
        cases = [
            ("UHF Mic Coordination (fast)", None),
            ("UHF Mic Coordination (quality)", None),
            ("Two-Way Radio (UHF)", None),
            ("custom_470_700", (470.0, 700.0, 2301)),
            ("UHF Mic Coordination (fast)", "with_tband"),
        ]

        for name, extra in cases:
            if name == "custom_470_700":
                assert isinstance(extra, tuple)
                start_mhz, stop_mhz, pts = extra
                win._apply_preset(presets_by_name["UHF Mic Coordination (fast)"])
                win._start_mhz_spin.setValue(start_mhz)
                win._stop_mhz_spin.setValue(stop_mhz)
                win._points_spin.setValue(pts)
            else:
                win._apply_preset(presets_by_name[name])

            if extra == "with_tband":
                nyc = US_TBAND_METROS[0]
                loc = ZipLocation(zip_code="10001", place_name="New York", state="NY", latitude=40.75, longitude=-73.99)
                tband_result = LocalRfLookupResult(
                    location=loc,
                    radius_miles=50.0,
                    stations=(),
                    tband_matches=(TBandMatch(metro=nyc, distance_miles=1.0),),
                    fetched_at_utc="2026-12-24T00:00:00+00:00",
                    from_cache=True,
                )
                win.apply_overlay_result(tband_result)

            win._update_rbw_and_step_display()
            assert win._apply_settings_to_driver(win._driver) is True
            s = win._driver._settings
            driver_segs = plan_segments(
                s.start_hz,
                s.stop_hz,
                s.points,
                max_points_per_segment=s.segment_size,
                overlap_hz=s.overlap_mhz * 1e6,
                avoid_ranges_mhz=s.avoid_ranges_mhz,
            )
            driver_joins = planned_join_ranges_mhz(driver_segs)

            # Before scan
            assert win._last_planned_seg_count == len(driver_segs), f"{name}/{extra}: pre-scan seg count"
            _assert_joins_close(win._last_planned_joins, driver_joins)

            # Generate real sweep and feed it in (populates _last_trace_by_preset with TV pedestals)
            sweep = win._driver.generate_sweep()
            win._on_sweep_received(sweep)
            sweep_joins = [(b.overlap_start_mhz, b.overlap_stop_mhz) for b in sweep.overlap_boundaries]

            assert win._last_planned_seg_count == sweep.segment_count, f"{name}/{extra}: sweep seg count"
            _assert_joins_close(win._last_planned_joins, sweep_joins)

            # After scan, recompute preview and ensure it still matches driver plan
            win._update_rbw_and_step_display()
            assert win._last_planned_seg_count == sweep.segment_count, f"{name}/{extra}: post-scan seg count"
            _assert_joins_close(win._last_planned_joins, sweep_joins)
    finally:
        win._stop_worker()
        if win._driver is not None and win._driver.is_connected:
            win._on_disconnect_clicked()
        win.close()
        qapp.processEvents()

    readme_text = (_Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "placing joins inside occupied TV channels" not in readme_text


def test_compare_reference_apply_offset_adds_to_scan_offset_and_rejects_out_of_range(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    import numpy as np
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from pedestal_rf.models import Sweep, SweepSettings

    freqs = np.linspace(470e6, 550e6, 801, dtype=np.float64)
    tv_bands = [(476e6, 482e6), (506e6, 512e6), (536e6, 542e6)]

    ref_amps = np.full(freqs.shape, -100.0, dtype=np.float64)
    for lo, hi in tv_bands:
        ref_amps[(freqs >= lo) & (freqs <= hi)] = -60.0
    ref_csv = tmp_path / "ref.csv"
    ref_csv.write_text(
        "\n".join(f"{f / 1e6:.3f},{a:.1f}" for f, a in zip(freqs, ref_amps, strict=True)) + "\n",
        encoding="utf-8",
    )

    def _run_compare(cur_dbm: float, scan_offset_db: float, click_apply: bool) -> tuple[list[str], str, float]:
        win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
        captured_buttons: list[str] = []
        captured_info: list[str] = []
        try:
            cur_amps = np.full(freqs.shape, -100.0, dtype=np.float64)
            for lo, hi in tv_bands:
                cur_amps[(freqs >= lo) & (freqs <= hi)] = cur_dbm
            win._captured_sweeps.append(
                Sweep(
                    timestamp=100.0,
                    frequencies_hz=freqs,
                    amplitudes_dbm=cur_amps,
                    device_id="tinySA4-1",
                    firmware_version="v1.4-217",
                    hardware_info="ZS406",
                    settings=SweepSettings(
                        470_000_000, 550_000_000, 801, rbw_khz=100.0, lna=False, attenuation_db=0, cable_offset_db=scan_offset_db
                    ),
                    raw_mode="scanraw",
                )
            )
            win._offset_db_spin.setValue(scan_offset_db)
            monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **kw: (str(ref_csv), "CSV"))

            def _fake_exec(self_box: QMessageBox) -> int:
                captured_info.append(self_box.informativeText())
                for b in self_box.buttons():
                    captured_buttons.append(b.text())
                if click_apply:
                    for b in self_box.buttons():
                        if "Apply Offset" in b.text():
                            self_box._clicked_btn = b  # type: ignore[attr-defined]
                            return 0
                ok_btn = self_box.button(QMessageBox.StandardButton.Ok)
                self_box._clicked_btn = ok_btn  # type: ignore[attr-defined]
                return 0

            monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
            monkeypatch.setattr(
                QMessageBox, "clickedButton", lambda self_box: getattr(self_box, "_clicked_btn", None)
            )
            win._on_compare_reference_clicked()
            return captured_buttons, "\n".join(captured_info), float(win._offset_db_spin.value())
        finally:
            win.close()
            qapp.processEvents()

    # Scenario 1: scan offset +10.0 dB, current -63 vs ref -60 -> delta +3.0 -> resulting +13.0 dB
    btns_1, _info_1, val_1 = _run_compare(cur_dbm=-63.0, scan_offset_db=10.0, click_apply=True)
    apply_btns_1 = [t for t in btns_1 if "Apply Offset" in t]
    assert len(apply_btns_1) == 1
    assert "+13.0 dB" in apply_btns_1[0], f"Expected resulting offset +13.0 dB in button, got {apply_btns_1[0]!r}"
    assert val_1 == pytest.approx(13.0)

    # Scenario 2: scan offset +35.0 dB, current -70 vs ref -60 -> delta +10.0 -> resulting +45.0 dB (out of range)
    btns_2, info_2, val_2 = _run_compare(cur_dbm=-70.0, scan_offset_db=35.0, click_apply=True)
    assert not any("Apply Offset" in t for t in btns_2), f"Should not offer Apply Offset out of range: {btns_2}"
    assert "+45.0 dB" in info_2
    assert "outside" in info_2.lower()
    assert val_2 == pytest.approx(35.0)


def test_connect_with_rejected_settings_stays_connected_marks_pending_and_blocks_scan(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    import time

    from PySide6.QtWidgets import QMessageBox

    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, msg: warnings.append((title, msg)))

    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win._driver_combo.setCurrentIndex(win._driver_combo.findData("simulated"))
        win._scan_mode_combo.setCurrentIndex(win._scan_mode_combo.findData(False))
        win._stop_mhz_spin.setValue(1200.0)
        win._set_settings_dirty(False)  # Ensure connect itself marks settings pending

        win._on_connect_clicked()
        assert win._driver is not None and win._driver.is_connected
        assert win._settings_dirty is True
        assert "*" in win._apply_settings_btn.text()
        assert "not applied" in win._status_conn.text().lower()

        # Cannot scan default range until valid settings are applied
        win._on_start_stream_clicked()
        assert win._worker is None
        assert not win._is_streaming()
        assert win._start_worker() is False
        assert win._worker is None

        # Fix settings, apply, and verify streaming starts on the applied range
        win._stop_mhz_spin.setValue(600.0)
        win._on_apply_settings_clicked()
        assert win._settings_dirty is False
        win._on_start_stream_clicked()
        deadline = time.monotonic() + 5.0
        while len(win._captured_sweeps) < 1 and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert len(win._captured_sweeps) >= 1
        assert win._captured_sweeps[0].settings.start_hz == 450_000_000
        assert win._captured_sweeps[0].settings.stop_hz == 600_000_000
    finally:
        win._stop_worker()
        if win._driver is not None and win._driver.is_connected:
            win._on_disconnect_clicked()
        win.close()
        qapp.processEvents()


def test_loading_or_saving_preset_does_not_relabel_captured_data(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    import json

    from PySide6.QtWidgets import QInputDialog

    from pedestal_rf.presets import CheckProfile

    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        presets_by_name = {p.name: p for p in win._preset_store.all_presets()}
        uhf_fast = presets_by_name["UHF Mic Coordination (fast)"]
        fm_preset = presets_by_name["FM Broadcast"]
        assert uhf_fast.check_profile == CheckProfile.COORDINATION
        assert fm_preset.check_profile == CheckProfile.SURVEY

        win._apply_preset(uhf_fast)
        win._driver_combo.setCurrentIndex(win._driver_combo.findData("simulated"))
        win._on_connect_clicked()
        assert win._driver is not None and win._driver.is_connected

        # Capture a sweep under UHF Mic Coordination (fast)
        sweep = win._driver.generate_sweep()
        win._on_sweep_received(sweep)
        assert len(win._captured_sweeps) == 1

        # Load FM Broadcast for the NEXT scan
        win._apply_preset(fm_preset)
        assert win._active_preset.name == "FM Broadcast"
        assert win._effective_data_preset().name == "UHF Mic Coordination (fast)"

        _, report = win._snapshot_for_export(AggregationMode.MAX_HOLD)
        assert report.check_profile == CheckProfile.COORDINATION

        out_csv = tmp_path / "uhf_after_load.csv"
        res = win.export_wwb_to_path(out_csv, allow_simulated=True)
        assert res is not None and res.metadata_path is not None
        meta = json.loads(res.metadata_path.read_text(encoding="utf-8"))
        assert meta["preset_name"] == "UHF Mic Coordination (fast)"

        # Save a new custom preset while old data is still in memory
        monkeypatch.setattr(QInputDialog, "getText", lambda *a, **kw: ("My New Preset", True))
        win._on_save_preset()
        assert win._active_preset.name == "My New Preset"
        assert win._effective_data_preset().name == "UHF Mic Coordination (fast)"

        out_csv_2 = tmp_path / "uhf_after_save.csv"
        res2 = win.export_wwb_to_path(out_csv_2, allow_simulated=True)
        assert res2 is not None and res2.metadata_path is not None
        meta2 = json.loads(res2.metadata_path.read_text(encoding="utf-8"))
        assert meta2["preset_name"] == "UHF Mic Coordination (fast)"

        # After clearing/resetting session, effective data preset becomes the active preset
        win._reset_session_state()
        assert win._effective_data_preset().name == "My New Preset"
        win._apply_preset(fm_preset)
        assert win._effective_data_preset().name == "FM Broadcast"
    finally:
        win._stop_worker()
        if win._driver is not None and win._driver.is_connected:
            win._on_disconnect_clicked()
        win.close()
        qapp.processEvents()
