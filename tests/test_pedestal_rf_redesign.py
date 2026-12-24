"""Tests for Pedestal RF redesign: theme tokens, brand assets, migration, smart TV joins, and GUI."""

from __future__ import annotations

import os
import struct
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from pedestal_rf.devices.segmented import (
    detect_occupied_tv_channels,
    plan_segments,
    planned_join_ranges_mhz,
    tv_channels_from_grids,
)
from pedestal_rf.gui.brand import (
    BRAND_ASSETS_DIR,
    get_app_icon,
    load_light_wordmark_pixmap,
    render_brand_icon_pixmap,
)
from pedestal_rf.gui.main_window import MainWindow
from pedestal_rf.gui.theme import DARK, LIGHT, contrast_ratio
from pedestal_rf.gui.widgets import SegmentedPillBar, ToggleSwitch
from pedestal_rf.platform_utils import (
    APP_SETTINGS_FILENAME,
    configure_app_logging,
    load_app_settings,
    migrate_legacy_app_data,
)
from pedestal_rf.presets import DEFAULT_PRESETS, PresetStore, ScanPreset
from pedestal_rf.reference_compare import load_reference_trace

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
    # Pure-geometry icon SVGs must not contain live <text>
    for name in ("pedestal-rf-dark-icon.svg", "pedestal-rf-icon-small.svg"):
        svg_path = BRAND_ASSETS_DIR / name
        assert svg_path.exists(), f"Missing {svg_path}"
        content = svg_path.read_text(encoding="utf-8")
        assert "<text" not in content, f"{name} must not depend on <text> elements"
        assert "<path" in content

    # User-supplied stacked wordmark SVGs and PNGs are present
    for name in (
        "pedestal-rf-dark-wordmark.svg",
        "pedestal-rf-light-wordmark.svg",
        "pedestal-rf-dark-icon.png",
        "pedestal-rf-dark-wordmark.png",
        "pedestal-rf-light-wordmark.png",
        "pedestal-rf-macos-icon.png",
    ):
        assert (BRAND_ASSETS_DIR / name).exists(), f"Missing {name}"

    icns_path = BRAND_ASSETS_DIR / "pedestal-rf.icns"
    assert icns_path.exists()
    assert icns_path.read_bytes()[:4] == b"icns"

    ico_path = BRAND_ASSETS_DIR / "pedestal-rf.ico"
    assert ico_path.exists()
    ico_data = ico_path.read_bytes()
    reserved, img_type, count = struct.unpack("<HHH", ico_data[:6])
    assert (reserved, img_type) == (0, 1)
    assert count >= 6

    spec_text = (Path(__file__).resolve().parents[1] / "packaging" / "pedestal_rf.spec").read_text(
        encoding="utf-8"
    )
    assert 'bundle_identifier="com.joewilsononline.pedestalrf"' in spec_text
    assert '"CFBundleIdentifier": "com.joewilsononline.pedestalrf"' in spec_text

    icon = get_app_icon()
    assert not icon.isNull()
    assert not render_brand_icon_pixmap(32).isNull()
    assert not load_light_wordmark_pixmap().isNull()


def test_legacy_app_data_migration(tmp_path: Path, monkeypatch) -> None:
    clean_sweep_dir = tmp_path / "Clean Sweep"
    oldest_dir = tmp_path / "tinySA RF Capture"
    target = tmp_path / "Pedestal RF"

    # Legacy "Clean Sweep" has priority over older "tinySA RF Capture"
    (clean_sweep_dir / "tv_cache").mkdir(parents=True)
    (clean_sweep_dir / "logs").mkdir(parents=True)
    (clean_sweep_dir / "logs" / "clean-sweep.log").write_text("old log\n", encoding="utf-8")
    cs_store = PresetStore(clean_sweep_dir / "presets.json")
    cs_store.duplicate_preset(DEFAULT_PRESETS[0], "My Legacy Preset")
    (clean_sweep_dir / "export_prefs.json").write_text('{"last_label": "Theatre"}', encoding="utf-8")
    (clean_sweep_dir / "internal_spurs.json").write_text('{"spurs": []}', encoding="utf-8")
    (clean_sweep_dir / "tv_cache" / "15213.json").write_text("{}", encoding="utf-8")

    (oldest_dir).mkdir(parents=True)
    (oldest_dir / "export_prefs.json").write_text('{"last_label": "Oldest"}', encoding="utf-8")
    (oldest_dir / "unit_verifications.json").write_text('{"units": []}', encoding="utf-8")

    # First launch migrates missing files in priority order, skipping logs/
    res1 = migrate_legacy_app_data(
        target_dir=target,
        legacy_dirs=(clean_sweep_dir, oldest_dir),
    )
    assert res1.already_done is False
    assert res1.migrated_files == 5
    assert str(clean_sweep_dir) in res1.source_dirs
    assert str(oldest_dir) in res1.source_dirs
    assert (target / "export_prefs.json").read_text(encoding="utf-8") == '{"last_label": "Theatre"}'
    assert (target / "unit_verifications.json").exists()
    assert (target / "internal_spurs.json").exists()
    assert (target / "tv_cache" / "15213.json").exists()
    assert not (target / "logs" / "clean-sweep.log").exists()
    assert (clean_sweep_dir / "presets.json").exists()

    settings = load_app_settings(target)
    assert settings["legacy_migration_done"] is True
    assert settings["legacy_migration_date"]
    assert settings["legacy_migration_sources"] == [str(clean_sweep_dir), str(oldest_dir)]

    # Logging records the migration note into pedestal-rf.log
    monkeypatch.setattr(
        "pedestal_rf.platform_utils.get_app_data_dir",
        lambda migrate_legacy=True: target,
    )
    log_path = configure_app_logging(app_version="0.2.0")
    assert log_path.name == "pedestal-rf.log"
    log_text = log_path.read_text(encoding="utf-8")
    assert "Migrated 5 file(s)" in log_text
    assert "legacy_migration_done" in log_text

    # Delete a migrated custom preset and spur map, then simulate relaunch: must stay deleted!
    migrated_store = PresetStore(target / "presets.json")
    assert any(p.name == "My Legacy Preset" for p in migrated_store.all_presets())
    assert migrated_store.delete_preset("My Legacy Preset") is True
    (target / "internal_spurs.json").unlink()

    res2 = migrate_legacy_app_data(
        target_dir=target,
        legacy_dirs=(clean_sweep_dir, oldest_dir),
    )
    assert res2.already_done is True
    assert res2.migrated_files == 0
    reloaded_store = PresetStore(target / "presets.json")
    assert not any(p.name == "My Legacy Preset" for p in reloaded_store.all_presets())
    assert not (target / "internal_spurs.json").exists()

    # Even when no legacy folders exist, migration records legacy_migration_done once
    empty_target = tmp_path / "Fresh Pedestal RF"
    res3 = migrate_legacy_app_data(
        target_dir=empty_target,
        legacy_dirs=(tmp_path / "missing-a", tmp_path / "missing-b"),
    )
    assert res3.already_done is False
    assert res3.migrated_files == 0
    assert (empty_target / APP_SETTINGS_FILENAME).exists()
    fresh_settings = load_app_settings(empty_target)
    assert fresh_settings["legacy_migration_done"] is True
    assert fresh_settings["legacy_migration_sources"] == []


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


def test_gui_pedestal_rf_widgets_danger_record_caution_and_collapsible_inspector(
    qapp, tmp_path: Path
) -> None:
    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win.show()
        qapp.processEvents()

        assert win.windowTitle() == "Pedestal RF"
        assert not win.windowIcon().isNull()
        assert win._bar_export_btn.property("primary") is True
        assert isinstance(win._lna_checkbox, ToggleSwitch)
        assert isinstance(win._trace_pills, SegmentedPillBar)
        assert isinstance(win._mode_pills, SegmentedPillBar)
        assert isinstance(win._chk_us_bands, ToggleSwitch)

        # Light / print snapshot badge renders cleanly
        from PySide6.QtGui import QPixmap
        from pedestal_rf.gui.export_dialogs import render_spectrum_snapshot_pixmap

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

        # Caution line at 0 dBm with model-dependent max safe input tooltip
        assert win._spectrum_widget._danger_line.value() == 0.0
        assert "Caution (0 dBm)" in win._spectrum_widget._danger_line.label.toPlainText()
        assert "+6 dBm" in win._spectrum_widget._danger_line.toolTip()

        # Tooltip updates for tinySA Basic (+10 dBm) and RF Explorer (no invented limit)
        win._spectrum_widget.set_max_safe_input_dbm(10.0, "tinySA Basic")
        assert "+10 dBm" in win._spectrum_widget._danger_line.toolTip()
        assert "+10 dBm" in win._spectrum_widget._danger_line.label.toolTip()
        win._spectrum_widget.set_max_safe_input_dbm(None, "RF Explorer WSUB1G")
        assert "+6 dBm" not in win._spectrum_widget._danger_line.toolTip()
        assert "+10 dBm" not in win._spectrum_widget._danger_line.toolTip()
        win._spectrum_widget.set_max_safe_input_dbm(6.0, "tinySA Ultra+ ZS406")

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

        # Help -> About Pedestal RF exists
        help_menu = win.menuBar().actions()[-1].menu()
        help_texts = [a.text() for a in help_menu.actions()]
        assert "About Pedestal RF..." in help_texts
    finally:
        win._stop_worker()
        if win._driver is not None and win._driver.is_connected:
            win._on_disconnect_clicked()
        win.close()
        qapp.processEvents()
