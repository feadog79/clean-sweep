"""Tests (a-i) for built-in preset library, check profiles, Signal List CSV, and Survey Report PDF."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from pedestal_rf.devices.protocol import points_for_step
from pedestal_rf.export_wwb import (
    AggregationMode,
    ExportFormat,
    ExportPreferences,
    ExportPrefsStore,
    default_export_format_for_profile,
    run_pre_export_sanity_checks,
)
from pedestal_rf.gui.export_dialogs import ExportScanDialog
from pedestal_rf.gui.main_window import MainWindow
from pedestal_rf.models import DeviceInfo, Sweep, SweepSettings
from pedestal_rf.presets import (
    DEFAULT_PRESETS,
    CheckProfile,
    PresetCategory,
    PresetStore,
)
from pedestal_rf.report_pdf import export_survey_report_pdf
from pedestal_rf.signal_list import detect_signals, export_sweeps_to_signal_list_csv

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
UHF_SCAN_A = FIXTURES_DIR / "uhf_scan_A.csv"
UHF_SCAN_B = FIXTURES_DIR / "uhf_scan_B.csv"
EXPECTED_CHECKS_A = FIXTURES_DIR / "expected_checks_A.json"
EXPECTED_CHECKS_B = FIXTURES_DIR / "expected_checks_B.json"


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _load_csv_fixture_sweep(csv_path: Path, *, rbw_khz: float = 100.0) -> Sweep:
    rows = [
        line.strip().split(",")
        for line in csv_path.read_text(encoding="ascii").splitlines()
        if line.strip()
    ]
    freqs_hz = np.array([float(r[0]) * 1e6 for r in rows], dtype=np.float64)
    amps_dbm = np.array([float(r[1]) for r in rows], dtype=np.float64)
    return Sweep(
        timestamp=1797603000.0,
        frequencies_hz=freqs_hz,
        amplitudes_dbm=amps_dbm,
        device_id="tinySA4-0",
        firmware_version="tinySA4_v1.4-217-gc5dd31f",
        settings=SweepSettings(
            start_hz=int(round(freqs_hz[0])),
            stop_hz=int(round(freqs_hz[-1])),
            points=len(rows),
            rbw_khz=rbw_khz,
            lna=False,
            attenuation_db=0,
        ),
        raw_mode="replay",
    )


def _preset_by_name(name: str):
    return next(p for p in DEFAULT_PRESETS if p.name == name)


def test_a_all_builtin_presets_load_cleanly_in_normal_mode(qapp, tmp_path: Path) -> None:
    """(a) Loading each built-in preset sets Start/Stop/step/RBW/Normal mode with exact point math."""
    # Option A: 900 MHz Band is held back for future Requires Ultra mode category
    assert all("900 MHz" not in p.name for p in DEFAULT_PRESETS)
    assert len(DEFAULT_PRESETS) == 14

    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win.show()
        qapp.processEvents()

        # Verify category grouping headers exist and no em dashes in names/descriptions
        combo_texts = [win._preset_combo.itemText(i).strip() for i in range(win._preset_combo.count())]
        assert PresetCategory.WIRELESS_AUDIO.value in combo_texts
        assert PresetCategory.FACILITIES_IT.value in combo_texts
        assert PresetCategory.HOBBY_TEACHING.value in combo_texts
        assert PresetCategory.REQUIRES_ULTRA.value not in combo_texts  # Empty placeholder hidden

        for preset in DEFAULT_PRESETS:
            assert "—" not in preset.name
            assert "—" not in preset.description
            assert not preset.ultra_mode
            assert preset.stop_mhz <= 900.0
            assert preset.rbw_khz is not None and preset.rbw_khz + 1e-9 >= preset.effective_step_khz
            expected_pts = points_for_step(
                int(round(preset.start_mhz * 1e6)),
                int(round(preset.stop_mhz * 1e6)),
                preset.effective_step_khz * 1000.0,
            )
            assert preset.points == expected_pts, f"{preset.name}: {preset.points} != {expected_pts}"

            win._apply_preset(preset)
            qapp.processEvents()
            assert win._start_mhz_spin.value() == pytest.approx(preset.start_mhz)
            assert win._stop_mhz_spin.value() == pytest.approx(preset.stop_mhz)
            assert win._points_spin.value() == expected_pts
            assert win._rbw_combo.currentData() == pytest.approx(preset.rbw_khz)
            assert not win._is_ultra_mode_selected()
            assert win._ultra_warning_label.isHidden()
            assert win._chk_tv_overlay.isChecked() == preset.default_tv_overlay
            assert win._chk_tband.isChecked() == preset.default_tband_overlay
            assert "est ~" in win._rf_summary_label.text()
            if win._last_estimated_sweep_s > 30.0:
                assert not win._sweep_time_warning_label.isHidden()
            else:
                assert win._sweep_time_warning_label.isHidden()
    finally:
        win.close()
        qapp.processEvents()


def test_b_cellular_downlink_known_edges_and_synthetic_800mhz_step() -> None:
    """(b) Steps at Cellular Downlink known edges do not warn; 8 dB held step at 800 MHz fires."""
    cell = _preset_by_name("Cellular Downlink")
    freqs_mhz = np.linspace(cell.start_mhz, cell.stop_mhz, cell.points)
    freqs_hz = freqs_mhz * 1e6

    # Place clean steps aligned to Cellular Downlink band edges
    amps = np.full(cell.points, -102.0, dtype=np.float64)
    amps[(freqs_mhz >= 617.0) & (freqs_mhz < 652.0)] = -86.0
    amps[(freqs_mhz >= 728.0) & (freqs_mhz < 746.0)] = -84.0
    amps[(freqs_mhz >= 869.0) & (freqs_mhz <= 894.0)] = -82.0

    sw_clean = Sweep(
        timestamp=1797603000.0,
        frequencies_hz=freqs_hz,
        amplitudes_dbm=amps,
        device_id="sim-1",
        firmware_version="tinySA4_v1.4-217",
        settings=SweepSettings(
            start_hz=int(round(cell.start_mhz * 1e6)),
            stop_hz=int(round(cell.stop_mhz * 1e6)),
            points=cell.points,
            rbw_khz=cell.rbw_khz,
            lna=False,
            attenuation_db=0,
        ),
        raw_mode="simulated",
    )
    report_clean = run_pre_export_sanity_checks([sw_clean], preset=cell)
    assert all(i.code != "non_tv_edge_jump" for i in report_clean.warnings)

    # Add synthetic 8 dB step held for 5 MHz at 800 MHz -> MUST fire non_tv_edge_jump
    amps_step = amps.copy()
    amps_step[(freqs_mhz >= 800.0) & (freqs_mhz < 805.0)] = -94.0
    sw_step = Sweep(
        timestamp=1797603001.0,
        frequencies_hz=freqs_hz,
        amplitudes_dbm=amps_step,
        device_id="sim-1",
        firmware_version="tinySA4_v1.4-217",
        settings=sw_clean.settings,
        raw_mode="simulated",
    )
    report_step = run_pre_export_sanity_checks([sw_step], preset=cell)
    jump_issues = [i for i in report_step.warnings if i.code == "non_tv_edge_jump"]
    assert len(jump_issues) == 1
    assert "800" in jump_issues[0].detail or "799" in jump_issues[0].detail


def test_c_uhf_mic_presets_match_pre_change_uhf_baselines() -> None:
    """(c) UHF Mic Coordination presets match pre-change check results identically on A and B."""
    uhf_fast = _preset_by_name("UHF Mic Coordination (fast)")
    uhf_quality = _preset_by_name("UHF Mic Coordination (quality)")

    sw_a = _load_csv_fixture_sweep(UHF_SCAN_A)
    sw_b = _load_csv_fixture_sweep(UHF_SCAN_B)
    expected_a = json.loads(EXPECTED_CHECKS_A.read_text(encoding="utf-8"))
    expected_b = json.loads(EXPECTED_CHECKS_B.read_text(encoding="utf-8"))

    for preset in (uhf_fast, uhf_quality):
        assert run_pre_export_sanity_checks([sw_a], preset=preset).to_dict() == expected_a
        assert run_pre_export_sanity_checks([sw_b], preset=preset).to_dict() == expected_b


def test_d_builtin_readonly_and_duplicate_editable(tmp_path: Path) -> None:
    """(d) Built-in presets cannot be edited or deleted; Duplicate creates editable user copy."""
    store = PresetStore(tmp_path / "presets.json")
    uhf_fast = _preset_by_name("UHF Mic Coordination (fast)")

    assert store.delete_preset(uhf_fast.name) is False
    with pytest.raises(ValueError, match="read-only"):
        store.save_preset(uhf_fast)

    copy = store.duplicate_preset(uhf_fast, "My Theatre UHF")
    assert copy.builtin is False
    assert copy.category == PresetCategory.MY_PRESETS.value
    assert store.presets_by_category()[-1][0] == PresetCategory.MY_PRESETS.value

    edited = copy.duplicate("My Theatre UHF")
    store.save_preset(
        type(edited)(
            **{
                **edited.__dict__,
                "start_mhz": 470.0,
                "stop_mhz": 608.0,
                "points": 1381,
            }
        )
    )
    reloaded = PresetStore(tmp_path / "presets.json")
    found = next(p for p in reloaded.all_presets() if p.name == "My Theatre UHF")
    assert found.start_mhz == 470.0
    assert found.stop_mhz == 608.0
    assert reloaded.delete_preset("My Theatre UHF") is True


def test_e_transmitter_spot_check_center_span_mode(qapp, tmp_path: Path) -> None:
    """(e) Transmitter Spot Check switches UI to Center/Span; other presets restore Start/Stop."""
    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win.show()
        qapp.processEvents()

        spot = _preset_by_name("Transmitter Spot Check")
        win._apply_preset(spot)
        qapp.processEvents()
        assert win._center_span_active is True
        assert win._center_mhz_spin.isVisible()
        assert win._span_mhz_label.isVisible()
        assert not win._start_mhz_spin.isVisible()
        assert not win._stop_mhz_spin.isVisible()
        assert win._center_mhz_spin.value() == pytest.approx(500.0)
        assert "2.000 MHz" in win._span_mhz_label.text()
        assert win._start_mhz_spin.value() == pytest.approx(499.0)
        assert win._stop_mhz_spin.value() == pytest.approx(501.0)

        win._center_mhz_spin.setValue(534.5)
        assert win._start_mhz_spin.value() == pytest.approx(533.5)
        assert win._stop_mhz_spin.value() == pytest.approx(535.5)

        uhf = _preset_by_name("UHF Mic Coordination (fast)")
        win._apply_preset(uhf)
        qapp.processEvents()
        assert win._center_span_active is False
        assert not win._center_mhz_spin.isVisible()
        assert win._start_mhz_spin.isVisible()
        assert win._stop_mhz_spin.isVisible()
    finally:
        win.close()
        qapp.processEvents()


def test_f_signal_list_uhf_scan_a_labels_tv_and_480_1_spur(tmp_path: Path) -> None:
    """(f) Signal List on UHF scan A labels TV channels and detects the 480.1 MHz spur."""
    uhf_fast = _preset_by_name("UHF Mic Coordination (fast)")
    sw_a = _load_csv_fixture_sweep(UHF_SCAN_A)
    out_csv = tmp_path / "signals_a.csv"

    res = export_sweeps_to_signal_list_csv(out_csv, [sw_a], threshold_db=10.0, preset=uhf_fast)
    assert res.signal_count > 5

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [
            "center_mhz",
            "peak_mhz",
            "peak_dbm",
            "width_khz",
            "channel_label",
            "presence_pct",
            "first_seen",
            "last_seen",
        ]
        rows = list(reader)

    # Sorted strongest first
    peaks = [float(r["peak_dbm"]) for r in rows]
    assert peaks == sorted(peaks, reverse=True)

    # Single sweep leaves presence_pct, first_seen, last_seen blank
    for r in rows:
        assert r["presence_pct"] == ""
        assert r["first_seen"] == ""
        assert r["last_seen"] == ""

    # TV channels appear with TV <n> labels
    assert any(r["channel_label"].startswith("TV ") for r in rows)

    # 480.1 MHz spur appears as a narrow signal (peak near 480.1 MHz, width < 500 kHz)
    spur_rows = [r for r in rows if abs(float(r["peak_mhz"]) - 480.1) <= 0.15]
    assert len(spur_rows) == 1
    assert float(spur_rows[0]["width_khz"]) < 500.0


def test_g_synthetic_intermittent_carrier_and_clipping_profiles() -> None:
    """(g) Intermittent carrier reports ~25% presence; synthetic clipping flagged in all profiles."""
    freqs_hz = np.linspace(450e6, 470e6, 201, dtype=np.float64)
    sweeps: list[Sweep] = []
    settings = SweepSettings(
        start_hz=450_000_000,
        stop_hz=470_000_000,
        points=201,
        rbw_khz=100.0,
        lna=False,
        attenuation_db=0,
    )
    # 20 sweeps; carrier at 462.5625 MHz (FRS 1) appears in 5 of 20 sweeps (25%)
    for i in range(20):
        amps = np.full(201, -100.0, dtype=np.float64)
        if i % 4 == 0:
            amps[np.argmin(np.abs(freqs_hz - 462.6e6))] = -65.0
        sweeps.append(
            Sweep(
                timestamp=1797603000.0 + i * 2.0,
                frequencies_hz=freqs_hz,
                amplitudes_dbm=amps,
                device_id="sim-1",
                firmware_version="tinySA4_v1.4-217",
                settings=settings,
                raw_mode="simulated",
            )
        )
    signals, _floor = detect_signals(
        sweeps,
        aggregation=AggregationMode.MAX_HOLD,
        threshold_db=10.0,
        preset=_preset_by_name("Two-Way Radio (UHF)"),
    )
    assert len(signals) == 1
    assert signals[0].presence_pct == pytest.approx(25.0)
    assert signals[0].first_seen != "" and signals[0].last_seen != ""
    assert signals[0].channel_label.startswith("FRS ")

    # Synthetic clipping check runs across coordination, survey, and minimal profiles
    clip_amps = np.full(201, -98.0, dtype=np.float64)
    clip_amps[99:103] = -2.0
    clip_sw = Sweep(
        timestamp=1797603100.0,
        frequencies_hz=freqs_hz,
        amplitudes_dbm=clip_amps,
        device_id="sim-1",
        firmware_version="tinySA4_v1.4-217",
        settings=settings,
        raw_peak_dbm=-2.0,
        raw_mode="simulated",
    )
    for prof in (CheckProfile.COORDINATION, CheckProfile.SURVEY, CheckProfile.MINIMAL):
        rep = run_pre_export_sanity_checks([clip_sw], check_profile=prof)
        assert any(i.code == "top_of_scale_clipping" for i in rep.warnings)
        if prof == CheckProfile.MINIMAL:
            assert all(cl.code in ("segment_overlap", "top_of_scale_clipping") for cl in rep.check_lines)


def test_h_survey_report_pdf_one_page_and_matches_onscreen_plot(qapp, tmp_path: Path) -> None:
    """(h) Survey Report fits on 1 page for <= 15 signals and matches the on-screen plot grab."""
    preset = _preset_by_name("Two-Way Radio (UHF)")
    freqs_hz = np.linspace(450e6, 470e6, preset.points, dtype=np.float64)
    amps = np.full(preset.points, -100.0, dtype=np.float64)
    amps[np.argmin(np.abs(freqs_hz - 462.5625e6))] = -60.0
    amps[np.argmin(np.abs(freqs_hz - 467.5625e6))] = -68.0
    sw = Sweep(
        timestamp=1797603200.0,
        frequencies_hz=freqs_hz,
        amplitudes_dbm=amps,
        device_id="sim-1",
        firmware_version="tinySA4_v1.4-217",
        settings=SweepSettings(
            start_hz=450_000_000,
            stop_hz=470_000_000,
            points=preset.points,
            rbw_khz=30.0,
            lna=False,
            attenuation_db=0,
        ),
        raw_mode="simulated",
    )

    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win._apply_preset(preset)
        win._spectrum_widget.update_sweep(sw)
        qapp.processEvents()
        live_pix = win._spectrum_widget.render_report_spectrum_pixmap()
        assert not live_pix.isNull()

        pdf_path = tmp_path / "survey_1page.pdf"
        res = export_survey_report_pdf(
            pdf_path,
            [sw],
            preset=preset,
            device_info=DeviceInfo("tinySA4-0", "tinySA Ultra+ ZS406", "v1.4-217", "", "", "simulated"),
            session_label="UHF Radio Check",
            antenna="Whip",
            location="Main Stage",
            plot_pixmap=live_pix,
            include_waterfall=False,
        )
        assert res.page_count == 1
        assert pdf_path.exists() and pdf_path.stat().st_size > 2000
        pdf_bytes = pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF")
        # Confirm actual PDF page count is 1
        page_markers = re.findall(rb"/Type\s*/Page\b", pdf_bytes)
        assert len(page_markers) == 1

        # Optional waterfall produces 2 pages
        pdf_wf_path = tmp_path / "survey_2page.pdf"
        res_wf = export_survey_report_pdf(
            pdf_wf_path,
            [sw],
            preset=preset,
            plot_pixmap=live_pix,
            waterfall_pixmap=win._spectrum_widget.render_report_waterfall_pixmap(),
            include_waterfall=True,
        )
        assert res_wf.page_count == 2
        assert len(re.findall(rb"/Type\s*/Page\b", pdf_wf_path.read_bytes())) == 2
    finally:
        win.close()
        qapp.processEvents()


def test_i_export_defaults_by_check_profile_and_per_preset_memory(qapp, tmp_path: Path) -> None:
    """(i) Export defaults follow check_profile; manual choices persist per preset."""
    assert default_export_format_for_profile(CheckProfile.COORDINATION) == ExportFormat.COORDINATION_CSV
    assert default_export_format_for_profile(CheckProfile.SURVEY) == ExportFormat.SURVEY_REPORT_PDF
    assert default_export_format_for_profile(CheckProfile.MINIMAL) == ExportFormat.SPECTRUM_SNAPSHOT

    store = ExportPrefsStore(tmp_path / "export_prefs.json")
    assert (
        store.prefs.resolve_format_for_preset("FM Broadcast", CheckProfile.SURVEY)
        == ExportFormat.SURVEY_REPORT_PDF
    )
    updated = ExportPreferences(
        format_by_preset=store.prefs.with_preset_format("FM Broadcast", ExportFormat.SIGNAL_LIST_CSV)
    )
    store.save(updated)

    reloaded = ExportPrefsStore(tmp_path / "export_prefs.json")
    assert (
        reloaded.prefs.resolve_format_for_preset("FM Broadcast", CheckProfile.SURVEY)
        == ExportFormat.SIGNAL_LIST_CSV
    )
    assert (
        reloaded.prefs.resolve_format_for_preset("Noise Hunt", CheckProfile.MINIMAL)
        == ExportFormat.SPECTRUM_SNAPSHOT
    )

    # Choosing Coordination CSV on a survey/minimal preset shows non-blocking warning line
    dlg = ExportScanDialog(
        None,
        initial_format=ExportFormat.SURVEY_REPORT_PDF,
        check_profile=CheckProfile.SURVEY,
    )
    dlg.show()
    qapp.processEvents()
    try:
        assert dlg._preset_mismatch_warning.isHidden()
        dlg.set_selected_format(ExportFormat.COORDINATION_CSV)
        assert not dlg._preset_mismatch_warning.isHidden()
        assert "mic-band scan" in dlg._preset_mismatch_warning.text()
        assert dlg._export_ok_btn.isEnabled()
    finally:
        dlg.close()


def test_old_replayed_session_uses_scan_date_not_export_date(qapp, tmp_path: Path) -> None:
    import json
    import shutil
    import subprocess
    from datetime import datetime, timezone

    from pedestal_rf.export_wwb import (
        build_default_export_filename,
        export_sweeps_to_generic_csv,
        export_sweeps_to_wsm_csv,
        export_sweeps_to_wwb_csv,
        scan_datetime_local,
    )
    from pedestal_rf.recording import SessionRecorder, load_session

    old_utc = datetime(2026, 11, 24, 14, 30, 0, tzinfo=timezone.utc)
    old_local = old_utc.astimezone()
    old_date_str = old_local.strftime("%Y-%m-%d")
    old_ts = old_utc.timestamp()

    freqs_hz = np.linspace(470e6, 512e6, 421, dtype=np.float64)
    settings = SweepSettings(470_000_000, 512_000_000, 421, rbw_khz=100.0, lna=False, attenuation_db=0)
    dev = DeviceInfo("tinySA4-old", "tinySA Ultra+ ZS406", "v1.4-217", "ZS406", "/dev/cu.test", "tinysa")

    session_path = tmp_path / "old_scan.jsonl.gz"
    with SessionRecorder(session_path, dev, notes="Month-old show") as rec:
        for i in range(3):
            rec.write_sweep(
                Sweep(
                    timestamp=old_ts + i * 2.0,
                    frequencies_hz=freqs_hz,
                    amplitudes_dbm=np.full(421, -94.0),
                    device_id=dev.device_id,
                    firmware_version=dev.firmware_version,
                    settings=settings,
                    raw_mode="scanraw",
                )
            )
    _meta, sweeps = load_session(session_path)

    # 1. Helper returns local scan datetime matching 2026-11-24
    assert scan_datetime_local(sweeps).strftime("%Y-%m-%d") == old_date_str
    fname = build_default_export_filename(470.0, 512.0, now=scan_datetime_local(sweeps))
    assert fname.startswith(old_date_str)

    # 2. Survey Report PDF shows Scan Date = 2026-11-24 (and labels export date separately)
    pdf_path = tmp_path / "old_report.pdf"
    export_survey_report_pdf(pdf_path, sweeps, device_info=dev, session_label="Old Scan")
    if shutil.which("pdftotext"):
        proc = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, text=True)
        assert proc.returncode == 0
        pdf_text = proc.stdout
        assert old_date_str in pdf_text
        assert "Scan Date" in pdf_text
        assert "Exported" in pdf_text
    else:
        pytest.fail("pdftotext not available to inspect Survey Report PDF text")

    # 3. WWB CSV .meta.json uses scan timestamp for date_utc / local_date and today for exported_at_utc
    wwb_res = export_sweeps_to_wwb_csv(tmp_path / "old_wwb.csv", sweeps, device_info=dev)
    assert wwb_res.metadata_path is not None
    wwb_meta = json.loads(wwb_res.metadata_path.read_text(encoding="utf-8"))
    assert wwb_meta["date_utc"].startswith("2026-11-24T14:30:00")
    assert wwb_meta["local_date"].startswith(old_date_str)
    assert wwb_meta["exported_at_utc"][:10] != "2026-11-24"

    # 4. WSM CSV header Date/Time uses old local scan timestamp
    wsm_res = export_sweeps_to_wsm_csv(tmp_path / "old_wsm.csv", sweeps, device_info=dev)
    wsm_lines = wsm_res.output_path.read_text(encoding="ascii").splitlines()
    assert f'"{old_date_str} ' in wsm_lines[1]

    # 5. Analysis CSV .meta.json uses scan timestamp
    gen_res = export_sweeps_to_generic_csv(
        tmp_path / "old_gen.csv", sweeps, device_info=dev, write_metadata_sidecar=True
    )
    gen_meta = json.loads(Path(str(gen_res.output_path) + ".meta.json").read_text(encoding="utf-8"))
    assert gen_meta["date_utc"].startswith("2026-11-24T14:30:00")
    assert gen_meta["local_date"].startswith(old_date_str)


def test_preset_store_skips_damaged_entries_backs_up_and_writes_atomically(qapp, tmp_path: Path) -> None:
    import json

    from pedestal_rf.presets import PRESETS_SCHEMA_VERSION, ScanPreset

    # 1. Mixed valid and damaged entries (TypeError, KeyError, non-dict)
    presets_path = tmp_path / "presets.json"
    mixed_payload = {
        "schema_version": PRESETS_SCHEMA_VERSION,
        "presets": [
            {
                "name": "Valid One",
                "start_mhz": 470.0,
                "stop_mhz": 512.0,
                "points": 421,
                "rbw_khz": 100.0,
                "lna": False,
                "attenuation_db": 0,
            },
            {
                "name": "Bad TypeError",
                "start_mhz": None,
                "stop_mhz": 512.0,
                "points": 421,
                "rbw_khz": 100.0,
            },
            {
                "name": "Missing Stop",
                "start_mhz": 470.0,
                "points": 421,
                "rbw_khz": 100.0,
            },
            "not-a-dict",
            {
                "name": "Valid Two",
                "start_mhz": 520.0,
                "stop_mhz": 560.0,
                "points": 401,
                "rbw_khz": 30.0,
                "lna": False,
                "attenuation_db": 5,
            },
        ],
    }
    original_mixed_bytes = (json.dumps(mixed_payload, indent=2) + "\n").encode("utf-8")
    presets_path.write_bytes(original_mixed_bytes)

    store = PresetStore(presets_path)
    loaded_names = {p.name for p in store.all_presets()}
    assert "Valid One" in loaded_names
    assert "Valid Two" in loaded_names
    assert "Bad TypeError" not in loaded_names
    assert "Missing Stop" not in loaded_names
    assert store.skipped_count == 3
    assert store.backup_path is not None and store.backup_path.exists()
    assert store.backup_path.read_bytes() == original_mixed_bytes
    assert ".bak-" in store.backup_path.name
    assert store.load_warning is not None
    assert "3" in store.load_warning
    assert str(store.backup_path) in store.load_warning
    assert "—" not in store.load_warning

    # UI shows visible non-blocking warning banner with skipped count and backup path
    win = MainWindow(preset_store=store)
    try:
        assert not win._preset_warning_banner.isHidden()
        banner_text = win._preset_warning_banner.text()
        assert "3" in banner_text
        assert str(store.backup_path) in banner_text
        assert "—" not in banner_text
    finally:
        win.close()

    # Saving a 3rd valid preset preserves the first 2, leaves no .tmp files, and leaves backup intact
    store.save_preset(
        ScanPreset(
            name="Valid Three",
            start_mhz=600.0,
            stop_mhz=614.0,
            points=141,
            rbw_khz=100.0,
            lna=False,
            attenuation_db=0,
        )
    )
    assert list(tmp_path.glob("*.tmp*")) == []
    assert store.backup_path.read_bytes() == original_mixed_bytes

    reloaded = PresetStore(presets_path)
    reloaded_names = {p.name for p in reloaded.all_presets()}
    assert {"Valid One", "Valid Two", "Valid Three"}.issubset(reloaded_names)
    assert reloaded.skipped_count == 0
    assert reloaded.load_warning is None

    # 2. Whole file corrupt JSON
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    corrupt_path = corrupt_dir / "presets.json"
    corrupt_bytes = b"{broken json"
    corrupt_path.write_bytes(corrupt_bytes)

    corrupt_store = PresetStore(corrupt_path)
    assert len(corrupt_store.all_presets()) >= 1  # built-ins loaded
    assert corrupt_store.backup_path is not None and corrupt_store.backup_path.exists()
    assert corrupt_store.backup_path.read_bytes() == corrupt_bytes
    assert corrupt_store.load_warning is not None
    assert "unreadable" in corrupt_store.load_warning.lower()
    assert str(corrupt_store.backup_path) in corrupt_store.load_warning
    assert "—" not in corrupt_store.load_warning

    corrupt_store.save_preset(
        ScanPreset(
            name="Fresh Custom",
            start_mhz=470.0,
            stop_mhz=490.0,
            points=201,
            rbw_khz=100.0,
            lna=False,
            attenuation_db=0,
        )
    )
    assert list(corrupt_dir.glob("*.tmp*")) == []
    assert corrupt_store.backup_path.read_bytes() == corrupt_bytes
    assert "Fresh Custom" in {p.name for p in PresetStore(corrupt_path).all_presets()}


def test_export_truncation_notice_pdf_and_metadata_when_sweeps_dropped(qapp, tmp_path: Path) -> None:
    import json
    import shutil
    import subprocess

    from pedestal_rf.export_wwb import (
        export_sweeps_to_generic_csv,
        export_sweeps_to_wsm_csv,
        export_sweeps_to_wwb_csv,
    )

    freqs_hz = np.linspace(470e6, 512e6, 421, dtype=np.float64)
    settings = SweepSettings(470_000_000, 512_000_000, 421, rbw_khz=100.0, lna=False, attenuation_db=0)
    dev = DeviceInfo("tinySA4-1", "tinySA Ultra+ ZS406", "v1.4-217", "ZS406", "/dev/cu.test", "tinysa")
    sweeps = [
        Sweep(
            timestamp=1797603000.0 + i * 2.0,
            frequencies_hz=freqs_hz,
            amplitudes_dbm=np.full(421, -94.0),
            device_id=dev.device_id,
            firmware_version=dev.firmware_version,
            settings=settings,
            raw_mode="scanraw",
        )
        for i in range(20)
    ]

    # 1. MainWindow helper formats truncation notice with and without recording path
    rec_path = tmp_path / "show.jsonl.gz"
    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win._total_sweep_count = 3450
        notice_unrec = win._memory_truncation_notice(2000)
        assert notice_unrec is not None
        assert "Uses the last 2,000 of 3,450 sweeps" in notice_unrec
        assert "—" not in notice_unrec

        win._session_recording_path = rec_path
        notice_rec = win._memory_truncation_notice(2000)
        assert notice_rec is not None
        assert "Uses the last 2,000 of 3,450 sweeps" in notice_rec
        assert "show.jsonl.gz" in notice_rec
        assert "every sweep" in notice_rec
        assert "—" not in notice_rec

        win._total_sweep_count = 2000
        assert win._memory_truncation_notice(2000) is None
    finally:
        win.close()

    # 2. ExportScanDialog displays truncation notice when provided, hides when None
    dlg_trunc = ExportScanDialog(None, truncation_notice=notice_rec)
    dlg_trunc.show()
    qapp.processEvents()
    try:
        assert not dlg_trunc._truncation_notice_label.isHidden()
        assert "Uses the last 2,000 of 3,450 sweeps" in dlg_trunc._truncation_notice_label.text()
        assert "show.jsonl.gz" in dlg_trunc._truncation_notice_label.text()
        assert "every sweep" in dlg_trunc._truncation_notice_label.text()
        assert "kept in memory" in dlg_trunc._session_trace_note.text()
    finally:
        dlg_trunc.close()

    dlg_full = ExportScanDialog(None, truncation_notice=None)
    dlg_full.show()
    qapp.processEvents()
    try:
        assert dlg_full._truncation_notice_label.isHidden()
        assert "all captured sweeps" in dlg_full._session_trace_note.text().lower()
    finally:
        dlg_full.close()

    # 3. Survey Report PDF includes truncation note and stays 1 page
    pdf_path = tmp_path / "truncated_report.pdf"
    pdf_res = export_survey_report_pdf(
        pdf_path,
        sweeps,
        device_info=dev,
        session_label="Long Show",
        total_sweeps_captured=3450,
        recording_path=rec_path,
    )
    assert pdf_res.page_count == 1
    if shutil.which("pdftotext"):
        proc = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, text=True)
        assert proc.returncode == 0
        assert "of 3,450" in proc.stdout
        assert "show.jsonl.gz" in proc.stdout
        assert "every sweep" in proc.stdout
        assert "—" not in proc.stdout
    else:
        pytest.fail("pdftotext not available to inspect Survey Report PDF text")

    # 4. Metadata sidecars record truncation fields across WWB, WSM, and Analysis CSV
    wwb_res = export_sweeps_to_wwb_csv(
        tmp_path / "trunc_wwb.csv",
        sweeps,
        device_info=dev,
        total_sweeps_captured=3450,
        recording_file="show.jsonl.gz",
    )
    wsm_res = export_sweeps_to_wsm_csv(
        tmp_path / "trunc_wsm.csv",
        sweeps,
        device_info=dev,
        total_sweeps_captured=3450,
        recording_file="show.jsonl.gz",
    )
    gen_res = export_sweeps_to_generic_csv(
        tmp_path / "trunc_gen.csv",
        sweeps,
        device_info=dev,
        write_metadata_sidecar=True,
        total_sweeps_captured=3450,
        recording_file="show.jsonl.gz",
    )
    for mp in (
        wwb_res.metadata_path,
        wsm_res.metadata_path,
        Path(str(gen_res.output_path) + ".meta.json"),
    ):
        assert mp is not None and mp.exists()
        meta = json.loads(mp.read_text(encoding="utf-8"))
        assert meta["sweep_count"] == 20
        assert meta["total_sweeps_captured"] == 3450
        assert meta["sweeps_dropped"] == 3430
        assert meta["truncated_to_memory_limit"] is True
        assert meta["recording_file"] == "show.jsonl.gz"
        assert "20 of 3,450" in meta["sweep_truncation_note"]
        assert "—" not in meta["sweep_truncation_note"]
