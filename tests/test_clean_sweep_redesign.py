"""Tests for Clean Sweep redesign: theme tokens, brand assets, migration, smart TV joins, and GUI."""

from __future__ import annotations

import os
import struct
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from clean_sweep.devices.segmented import (
    detect_occupied_tv_channels,
    plan_segments,
    planned_join_ranges_mhz,
    tv_channels_from_grids,
)
from clean_sweep.gui.brand import BRAND_ASSETS_DIR, get_app_icon, render_brand_icon_pixmap
from clean_sweep.gui.main_window import MainWindow
from clean_sweep.gui.theme import DARK, LIGHT, contrast_ratio
from clean_sweep.gui.widgets import SegmentedPillBar, ToggleSwitch
from clean_sweep.platform_utils import migrate_legacy_app_data
from clean_sweep.presets import DEFAULT_PRESETS, PresetStore
from clean_sweep.reference_compare import load_reference_trace

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_theme_tokens_wcag_contrast_and_non_blue_traces() -> None:
    # Dark UI contrast checks
    assert contrast_ratio(DARK.text_primary, DARK.bg_base) >= 4.5
    assert contrast_ratio(DARK.text_primary, DARK.bg_panel) >= 4.5
    assert contrast_ratio(DARK.text_primary, DARK.bg_input) >= 4.5
    assert contrast_ratio(DARK.text_secondary, DARK.bg_panel) >= 4.5
    assert contrast_ratio(DARK.accent_text, DARK.bg_base) >= 4.5
    assert contrast_ratio(DARK.accent_text, DARK.bg_panel) >= 4.5
    assert contrast_ratio(DARK.on_accent, DARK.accent_fill) >= 4.5
    assert DARK.accent_fill.upper() == "#2563EB"
    assert DARK.accent.upper() == "#3B82F6"
    assert contrast_ratio(DARK.success, DARK.success_bg) >= 4.5
    assert contrast_ratio(DARK.warning, DARK.warning_bg) >= 4.5
    assert contrast_ratio(DARK.danger, DARK.danger_bg) >= 4.5

    # Light / print tokens
    assert LIGHT.bg_base.upper() == "#FFFFFF"
    assert LIGHT.text_primary.upper() == "#475569"
    assert LIGHT.accent.upper() == "#1D4ED8"
    assert contrast_ratio(LIGHT.text_primary, LIGHT.bg_base) >= 4.5
    assert contrast_ratio(LIGHT.accent, LIGHT.bg_base) >= 4.5

    # Plot traces must NOT use brand accent blue
    forbidden_blues = {DARK.accent.upper(), DARK.accent_fill.upper(), DARK.accent_text.upper()}
    for trace_col in (DARK.trace_max, DARK.trace_avg, DARK.trace_live):
        assert trace_col.upper() not in forbidden_blues


def test_brand_assets_outlined_svgs_and_icon_bundles(qapp) -> None:
    expected_svgs = (
        "clean-sweep-dark-wordmark.svg",
        "clean-sweep-light-wordmark.svg",
        "clean-sweep-dark-icon.svg",
        "clean-sweep-icon-small.svg",
        "clean-sweep-header-lockup.svg",
        "clean-sweep-light-lockup.svg",
    )
    for name in expected_svgs:
        svg_path = BRAND_ASSETS_DIR / name
        assert svg_path.exists(), f"Missing {svg_path}"
        content = svg_path.read_text(encoding="utf-8")
        assert "<text" not in content, f"{name} must not depend on <text> elements"
        assert "<path" in content

    icns_path = BRAND_ASSETS_DIR / "clean-sweep.icns"
    assert icns_path.exists()
    assert icns_path.read_bytes()[:4] == b"icns"

    ico_path = BRAND_ASSETS_DIR / "clean-sweep.ico"
    assert ico_path.exists()
    ico_data = ico_path.read_bytes()
    reserved, img_type, count = struct.unpack("<HHH", ico_data[:6])
    assert (reserved, img_type) == (0, 1)
    assert count >= 6

    icon = get_app_icon()
    assert not icon.isNull()
    assert not render_brand_icon_pixmap(32).isNull()


def test_legacy_app_data_migration(tmp_path: Path) -> None:
    legacy = tmp_path / "tinySA-RF-Capture"
    target = tmp_path / "Clean Sweep"
    (legacy / "tv_cache").mkdir(parents=True)
    (legacy / "presets.json").write_text('{"presets": ["legacy"]}', encoding="utf-8")
    (legacy / "export_prefs.json").write_text('{"last_label": "Theatre"}', encoding="utf-8")
    (legacy / "tv_cache" / "15213.json").write_text("{}", encoding="utf-8")

    # First migration copies everything without deleting legacy
    assert migrate_legacy_app_data(target_dir=target, legacy_dir=legacy) is True
    assert (target / "presets.json").read_text(encoding="utf-8") == '{"presets": ["legacy"]}'
    assert (target / "export_prefs.json").exists()
    assert (target / "tv_cache" / "15213.json").exists()
    assert (legacy / "presets.json").exists()

    # Subsequent migration never overwrites existing Clean Sweep files
    (target / "presets.json").write_text('{"presets": ["new"]}', encoding="utf-8")
    migrate_legacy_app_data(target_dir=target, legacy_dir=legacy)
    assert (target / "presets.json").read_text(encoding="utf-8") == '{"presets": ["new"]}'


def test_smart_tv_channel_segment_joins_on_uhf_fixtures() -> None:
    uhf_fast = DEFAULT_PRESETS[0]
    tv_channels = tv_channels_from_grids(uhf_fast.channel_grids)
    assert len(tv_channels) >= 20

    forbidden_open = [
        (476.0, 482.0),
        (488.0, 494.0),
        (500.0, 506.0),
        (572.0, 578.0),
        (584.0, 608.0),
    ]

    for fixture_name in (
        "uhf_scan_A.csv",
        "uhf_scan_B.csv",
    ):
        freqs, amps, _ = load_reference_trace(FIXTURES_DIR / fixture_name)
        occupied = detect_occupied_tv_channels(freqs, amps, tv_channels)
        assert len(occupied) >= 8

        pts = int(round((uhf_fast.stop_mhz - uhf_fast.start_mhz) * 1e3 / uhf_fast.step_khz)) + 1
        segs = plan_segments(
            int(uhf_fast.start_mhz * 1e6),
            int(uhf_fast.stop_mhz * 1e6),
            pts,
            max_points_per_segment=450,
            overlap_hz=2_000_000.0,
            tv_channels_mhz=tv_channels,
            occupied_tv_channels_mhz=occupied,
        )
        assert all(s.points <= 450 for s in segs)
        joins = planned_join_ranges_mhz(segs)
        for lo, hi in joins:
            for fl, fh in forbidden_open:
                assert not (min(hi, fh) > max(lo, fl)), (
                    f"{fixture_name}: join ({lo:.2f}, {hi:.2f}) entered open band {fl}-{fh} MHz"
                )


def test_gui_clean_sweep_widgets_danger_record_caution_and_collapsible_inspector(
    qapp, tmp_path: Path
) -> None:
    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win.show()
        qapp.processEvents()

        assert win.windowTitle() == "Clean Sweep"
        assert not win.windowIcon().isNull()
        assert win._bar_export_btn.property("primary") is True
        assert isinstance(win._lna_checkbox, ToggleSwitch)
        assert isinstance(win._trace_pills, SegmentedPillBar)
        assert isinstance(win._mode_pills, SegmentedPillBar)
        assert isinstance(win._chk_us_bands, ToggleSwitch)

        # Light / print snapshot badge renders cleanly
        from PySide6.QtGui import QPixmap
        from clean_sweep.gui.export_dialogs import render_spectrum_snapshot_pixmap

        light_pix = render_spectrum_snapshot_pixmap(
            QPixmap(640, 320),
            filename="light.png",
            range_text="450.0 to 616.0 MHz",
            trace_text="Max Hold",
            timestamp_text="2026-12-19 09:30",
            light_theme=True,
        )
        assert not light_pix.isNull()

        # Collapsible inspector toggles cleanly
        assert win._controls_scroll.isVisible()
        win._toggle_inspector_btn.setChecked(False)
        qapp.processEvents()
        assert not win._controls_scroll.isVisible()
        win._toggle_inspector_btn.setChecked(True)
        qapp.processEvents()
        assert win._controls_scroll.isVisible()

        # Caution line at 0 dBm with exact label and tooltip
        assert win._spectrum_widget._danger_line.value() == 0.0
        assert "Caution (0 dBm)" in win._spectrum_widget._danger_line.label.toPlainText()
        assert "tinySA max safe input +10 dBm" in win._spectrum_widget._danger_line.toolTip()

        # Cursor readout shows MAX / AVG / LIVE trace badge following selection
        win._spectrum_widget.set_cursor_trace("avg")
        assert "MAX" in win._spectrum_widget._cursor_readout.text()  # idle fallback without sweeps

        # Recording switches Record button to danger-styled "Stop Recording"
        win._driver_combo.setCurrentIndex(win._driver_combo.findData("simulated"))
        win._on_connect_clicked()
        qapp.processEvents()
        rec_path = tmp_path / "rec_test.jsonl.gz"
        assert win.start_recording_to_path(rec_path) is True
        qapp.processEvents()
        assert win._bar_record_btn.text() == "Stop Recording"
        assert win._bar_record_btn.property("danger") is True
        assert win._top_rec_badge.isVisible()
        win._stop_recording()
        qapp.processEvents()
        assert win._bar_record_btn.text() == "Record Session..."
        assert win._bar_record_btn.property("danger") is False

        # Help -> About Clean Sweep exists
        help_menu = win.menuBar().actions()[-1].menu()
        help_texts = [a.text() for a in help_menu.actions()]
        assert "About Clean Sweep..." in help_texts
    finally:
        win._stop_worker()
        if win._driver is not None and win._driver.is_connected:
            win._on_disconnect_clicked()
        win.close()
        qapp.processEvents()
