"""Tests for Shure Wireless Workbench (WWB) CSV export, strict validation, and sanity checks."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from pedestal_rf.devices.segmented import BoundaryStatus
from pedestal_rf.devices.simulated import SimulatedDriver
from pedestal_rf.export_wwb import (
    AggregationMode,
    ExportFormat,
    ExportPreferences,
    ExportPrefsStore,
    ExportValidationError,
    SanitySeverity,
    build_default_export_filename,
    estimate_expected_noise_floor_dbm,
    export_sweeps_to_generic_csv,
    export_sweeps_to_session_archive,
    export_sweeps_to_wsm_csv,
    export_sweeps_to_wwb_csv,
    resample_for_wwb_min_step,
    run_pre_export_sanity_checks,
    validate_wwb_trace,
)
from pedestal_rf.models import DeviceInfo, OverlapBoundaryRecord, Sweep, SweepSettings
from pedestal_rf.recording import SessionRecorder, load_session


def _make_sweep(
    freqs_hz: np.ndarray,
    amps_dbm: np.ndarray,
    ts: float,
    *,
    rbw_khz: float | None = 100.0,
    lna: bool = False,
    attenuation_db: int | None = 0,
    cable_offset_db: float = 0.0,
    raw_peak_dbm: float | None = None,
    overlap_max_diff_db: float = 0.0,
    overlap_warnings: tuple[str, ...] = (),
    overlap_boundaries: tuple[OverlapBoundaryRecord, ...] = (),
) -> Sweep:
    return Sweep(
        timestamp=ts,
        frequencies_hz=freqs_hz,
        amplitudes_dbm=amps_dbm,
        device_id="tinySA4-test",
        firmware_version="tinySA4_v1.4-217",
        hardware_info="ZS406",
        settings=SweepSettings(
            start_hz=int(freqs_hz[0]),
            stop_hz=int(freqs_hz[-1]),
            points=int(freqs_hz.size),
            rbw_khz=rbw_khz,
            lna=lna,
            attenuation_db=attenuation_db,
            cable_offset_db=cable_offset_db,
        ),
        raw_peak_dbm=raw_peak_dbm,
        overlap_max_diff_db=overlap_max_diff_db,
        overlap_warnings=overlap_warnings,
        overlap_boundaries=overlap_boundaries,
    )


def test_wwb_csv_ascii_no_bom_crlf_no_header_and_metadata_sidecar(tmp_path: Path) -> None:
    freqs = np.linspace(470e6, 616e6, 1461)  # 100 kHz step, covers all 5 default mic bands
    sw1 = _make_sweep(freqs, np.full(1461, -94.4), ts=10.0, cable_offset_db=2.0, raw_peak_dbm=-96.4)
    amps2 = np.full(1461, -96.0)
    amps2[10] = -42.3
    sw2 = _make_sweep(freqs, amps2, ts=15.0, cable_offset_db=2.0, raw_peak_dbm=-44.3)

    out_csv = tmp_path / "theatre_uhf.csv"
    res = export_sweeps_to_wwb_csv(
        out_csv,
        [sw1, sw2],
        aggregation=AggregationMode.MAX_HOLD,
        session_label="Soundcheck",
        antenna="Fin A output",
        location="Main Theatre",
    )

    assert res.point_count == 1461
    assert not res.resampled_to_25khz
    assert res.metadata_path is not None and res.metadata_path.exists()

    raw = out_csv.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("ascii")
    assert "\r\n" in text
    assert raw.endswith(b"\r\n")
    assert raw.count(b"\n") == raw.count(b"\r\n") == 1461

    lines = text.split("\r\n")[:-1]
    assert len(lines) == 1461
    assert lines[0] == "470.000,-94.4"
    assert lines[10] == "471.000,-42.3"

    sidecar = json.loads(res.metadata_path.read_text(encoding="utf-8"))
    assert sidecar["device"] == "tinySA Ultra+ ZS406"
    assert sidecar["firmware_version"] == "tinySA4_v1.4-217"
    assert sidecar["rbw_khz"] == 100.0
    assert sidecar["step_khz"] == 100.0
    assert sidecar["attenuation_db"] == 0
    assert sidecar["lna"] is False
    assert sidecar["cable_offset_db"] == 2.0
    assert sidecar["sweep_count"] == 2
    assert sidecar["duration_s"] == 5.0
    assert sidecar["antenna"] == "Fin A output"
    assert sidecar["location"] == "Main Theatre"
    assert sidecar["session_label"] == "Soundcheck"
    assert "date_utc" in sidecar
    assert sidecar["sanity_checks"]["has_blocks"] is False


def test_export_validation_blocks_nan_inf_and_non_monotonic(tmp_path: Path) -> None:
    freqs = np.linspace(470e6, 480e6, 51)
    amps_nan = np.full(51, -95.0)
    amps_nan[5] = np.nan

    with pytest.raises(ExportValidationError, match="non-numeric"):
        validate_wwb_trace(freqs, amps_nan)

    sw_nan = _make_sweep(freqs, amps_nan, ts=1.0)
    with pytest.raises(ExportValidationError, match="(?i)non-numeric"):
        export_sweeps_to_wwb_csv(tmp_path / "bad.csv", [sw_nan])

    amps_inf = np.full(51, -95.0)
    amps_inf[10] = np.inf
    with pytest.raises(ExportValidationError, match="non-numeric"):
        validate_wwb_trace(freqs, amps_inf)

    bad_freqs = freqs.copy()
    bad_freqs[3] = bad_freqs[1]
    with pytest.raises(ExportValidationError, match="ascending"):
        validate_wwb_trace(bad_freqs, np.full(51, -95.0))


def test_sanity_checks_block_overlap_prioritize_clipping_and_distinguish_tv_edges() -> None:
    freqs = np.linspace(470e6, 616e6, 1461)

    # 1. Segment overlap > 3 dB across >= 3 passes -> HARD BLOCK (grouped once per boundary)
    bad_rec = OverlapBoundaryRecord(
        left_segment_index=0,
        right_segment_index=1,
        overlap_start_mhz=491.0,
        overlap_stop_mhz=493.0,
        overlap_points=21,
        near_floor_points=20,
        signed_diff_db=4.2,
        inconclusive=False,
    )
    bad_sweeps = [
        _make_sweep(
            freqs,
            np.full(1461, -94.0),
            ts=float(i + 1),
            overlap_max_diff_db=4.2,
            overlap_boundaries=(bad_rec,),
        )
        for i in range(3)
    ]
    # < 3 passes is provisional (warning only, NOT hard block)
    rep_prov = run_pre_export_sanity_checks(bad_sweeps[:2])
    assert not rep_prov.has_blocks
    assert any(w.code == "segment_overlap_provisional" for w in rep_prov.warnings)

    rep_block = run_pre_export_sanity_checks(bad_sweeps)
    assert rep_block.has_blocks
    assert len(rep_block.blocks) == 1
    assert rep_block.blocks[0].code == "segment_overlap_mismatch"
    assert rep_block.boundary_summaries[0].status == BoundaryStatus.FAIL

    # 2. Genuine 6 MHz TV channel (Ch 25 = 536–542 MHz) MUST NOT false-flag a non-TV-edge jump,
    # even with realistic ATSC DTV shoulders (-73 dBm edges rising to -59 dBm center)
    amps_tv = np.full(1461, -90.0)
    shoulder_mask = (freqs >= 536e6) & (freqs <= 542e6)
    center_mask = (freqs >= 537.5e6) & (freqs <= 540.5e6)
    amps_tv[shoulder_mask] = -73.0
    amps_tv[center_mask] = -59.0
    sw_tv = _make_sweep(freqs, amps_tv, ts=1.0, raw_peak_dbm=-59.0)
    rep_tv = run_pre_export_sanity_checks([sw_tv])
    assert not any(w.code == "non_tv_edge_jump" for w in rep_tv.warnings)

    # 3. Baseline jump at 503.0 MHz (NOT a TV channel edge) + clipping + high noise floor + atten drift
    amps_weird = np.full(1461, -60.0)  # Implausibly high noise floor (> -82 + 18 = -64 even at 10 dB atten)
    amps_weird[freqs >= 503e6] = -48.0  # 12 dB baseline jump off TV edge (503 != 470 + 6n)
    amps_weird[400:405] = -1.5  # Clipping / top-of-scale plateau
    sw_a = _make_sweep(freqs, amps_weird, ts=1.0, attenuation_db=0, raw_peak_dbm=-1.5)
    sw_b = _make_sweep(freqs, amps_weird, ts=2.0, attenuation_db=10, raw_peak_dbm=-1.5)

    rep_warn = run_pre_export_sanity_checks([sw_a, sw_b])
    assert not rep_warn.has_blocks
    codes = [w.code for w in rep_warn.warnings]
    # Clipping MUST be first (most prominent), and no mic_band_coverage_gap warning
    assert codes[0] == "top_of_scale_clipping"
    assert "attenuation_changed" in codes
    assert "non_tv_edge_jump" in codes
    assert "high_noise_floor" in codes
    assert "mic_band_coverage_gap" not in codes
    assert all(w.severity == SanitySeverity.WARNING for w in rep_warn.warnings)


def test_known_band_edges_617_mhz_step_and_restricted_tv_grid() -> None:
    freqs = np.linspace(450e6, 700e6, 2501)  # 100 kHz step across full default UHF survey

    # 1. Real band edges (617–652 MHz ~30 dB cellular downlink + 663–698 MHz uplink) MUST NOT warn
    amps_real = np.full(2501, -95.0)
    amps_real[(freqs >= 617e6) & (freqs <= 652e6)] = -65.0
    amps_real[(freqs >= 663e6) & (freqs <= 698e6)] = -80.0
    sw_real = _make_sweep(freqs, amps_real, ts=1.0, raw_peak_dbm=-65.0)
    rep_real = run_pre_export_sanity_checks([sw_real])
    assert not rep_real.has_blocks
    assert not any(w.code == "non_tv_edge_jump" for w in rep_real.warnings)

    # 2. A synthetic step at 620.0 MHz (= 470 + 6*25, outside 470–608 MHz TV grid and not a known edge)
    # MUST be flagged rather than silently masked by the UHF TV 6 MHz grid
    amps_620 = np.full(2501, -95.0)
    amps_620[freqs >= 620e6] = -80.0
    sw_620 = _make_sweep(freqs, amps_620, ts=2.0, raw_peak_dbm=-80.0)
    rep_620 = run_pre_export_sanity_checks([sw_620])
    assert any(w.code == "non_tv_edge_jump" for w in rep_620.warnings)


def test_wwb_average_and_latest_aggregation(tmp_path: Path) -> None:
    freqs = np.linspace(500e6, 510e6, 51)
    sw1 = _make_sweep(freqs, np.full(51, -90.0), ts=1.0)
    sw2 = _make_sweep(freqs, np.full(51, -80.0), ts=2.0)

    avg_csv = tmp_path / "avg.csv"
    export_sweeps_to_wwb_csv(avg_csv, [sw1, sw2], aggregation=AggregationMode.AVERAGE, write_metadata_sidecar=False)
    first_avg = float(avg_csv.read_text().splitlines()[0].split(",")[1])
    assert first_avg == -85.0

    latest_csv = tmp_path / "latest.csv"
    export_sweeps_to_wwb_csv(latest_csv, [sw1, sw2], aggregation=AggregationMode.LATEST, write_metadata_sidecar=False)
    first_latest = float(latest_csv.read_text().splitlines()[0].split(",")[1])
    assert first_latest == -80.0


def test_generic_csv_export_with_headers(tmp_path: Path) -> None:
    freqs = np.linspace(470e6, 480e6, 11)
    sw1 = _make_sweep(freqs, np.full(11, -90.0), ts=1.0)
    sw2 = _make_sweep(freqs, np.full(11, -80.0), ts=2.0)

    out = tmp_path / "analysis.csv"
    res = export_sweeps_to_generic_csv(out, [sw1, sw2], aggregation=AggregationMode.MAX_HOLD)
    assert res.point_count == 11

    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "frequency_hz,frequency_mhz,amplitude_dbm,max_hold_dbm,average_dbm"
    assert len(lines) == 12


def test_wwb_min_step_25khz_peak_preserving_resampling() -> None:
    freqs = np.linspace(520_000_000.0, 521_000_000.0, 201)
    amps = np.full(201, -100.0)
    amps[42] = -38.0

    out_f, out_a, resampled = resample_for_wwb_min_step(freqs, amps)
    assert resampled is True
    assert float(np.min(np.diff(out_f))) >= 25_000.0 - 1e-6
    assert float(np.max(out_a)) == -38.0


def test_str_enum_coercion_for_wwb_and_generic_exports(tmp_path: Path) -> None:
    freqs = np.linspace(470e6, 480e6, 51)
    sw = _make_sweep(freqs, np.full(51, -94.0), ts=1.0)

    wwb_out = tmp_path / "str_agg.csv"
    res_wwb = export_sweeps_to_wwb_csv(wwb_out, [sw], aggregation="max_hold")
    assert isinstance(res_wwb.aggregation, AggregationMode)
    assert res_wwb.aggregation == AggregationMode.MAX_HOLD

    gen_out = tmp_path / "str_gen.csv"
    res_gen = export_sweeps_to_generic_csv(gen_out, [sw], aggregation="average")
    assert isinstance(res_gen.aggregation, AggregationMode)
    assert res_gen.aggregation == AggregationMode.AVERAGE


def test_reloaded_jsonl_gz_segmented_export_regression_c(tmp_path: Path) -> None:
    """Regression (c): Export from a segmented session recorded and reloaded from .jsonl.gz."""
    drv = SimulatedDriver(sweep_interval_s=0.01, seed=7, dtv_channels=(), carriers=())
    info = drv.connect()
    drv.configure(450_000_000, 616_000_000, 1661, rbw=100.0, attenuation=0, segment_size=450)
    rec_path = tmp_path / "session_c.jsonl.gz"
    with SessionRecorder(rec_path, info, notes="Test C", antenna="Whip", location="Stage") as rec:
        for idx in range(4):
            rec.write_sweep(drv.generate_sweep(now=1000.0 + idx))

    meta, reloaded = load_session(rec_path)
    assert len(reloaded) == 4
    out_csv = tmp_path / "reloaded_c.csv"
    res = export_sweeps_to_wwb_csv(
        out_csv,
        reloaded,
        aggregation=AggregationMode.MAX_HOLD,
        device_info=meta.device_info,
        antenna=meta.antenna,
        location=meta.location,
        allow_simulated=True,
    )
    assert res.point_count == 1661
    assert isinstance(res.aggregation, AggregationMode)
    sidecar = json.loads((tmp_path / "reloaded_c.csv.meta.json").read_text(encoding="utf-8"))
    assert sidecar["aggregation"] == "max_hold"
    assert len(sidecar["sanity_checks"]["boundaries"]) == 3
    assert all(b["status"] == "pass" for b in sidecar["sanity_checks"]["boundaries"])


def test_legacy_v1_recording_without_boundary_data_regression_d(tmp_path: Path) -> None:
    """Regression (d): Export from an older v1 recording with no overlap_boundaries or avoid_ranges_mhz."""
    legacy_path = tmp_path / "legacy_163935_like.jsonl.gz"
    freqs = np.linspace(470e6, 608e6, 450)
    header = {
        "type": "session_header",
        "schema_version": 1,
        "created_at_utc": "2026-12-17T16:39:35+00:00",
        "device_info": {
            "device_id": "tinySA4-ZS406",
            "model": "tinySA Ultra+ ZS406",
            "firmware_version": "tinySA4_v1.4-217-gc5dd31f",
            "hardware_info": "ZS406",
            "port": "/dev/cu.usbmodem4001",
            "driver_name": "tinysa",
        },
        "notes": "Legacy single-segment scan",
    }
    with gzip.open(legacy_path, mode="wt", encoding="utf-8") as fh:
        fh.write(json.dumps(header) + "\n")
        for idx in range(3):
            row = {
                "type": "sweep",
                "timestamp": 1700000000.0 + idx,
                "sweep_time_s": 1.38,
                "device_id": "tinySA4-ZS406",
                "firmware_version": "tinySA4_v1.4-217-gc5dd31f",
                "settings": {
                    "start_hz": 470_000_000,
                    "stop_hz": 608_000_000,
                    "points": 450,
                    "rbw_khz": 100.0,
                    "lna": False,
                    "attenuation_db": None,
                    "ultra_mode": False,
                },
                "frequencies_hz": [round(float(f), 3) for f in freqs],
                "amplitudes_dbm": [-92.0 for _ in freqs],
            }
            fh.write(json.dumps(row) + "\n")

    meta, sweeps = load_session(legacy_path)
    assert len(sweeps) == 3
    assert sweeps[0].overlap_boundaries == ()

    rep = run_pre_export_sanity_checks(sweeps)
    assert not rep.has_blocks
    assert any(w.code == "attenuation_auto" for w in rep.warnings)

    out_csv = tmp_path / "legacy_out.csv"
    res = export_sweeps_to_wwb_csv(out_csv, sweeps, device_info=meta.device_info, allow_warnings=True)
    assert res.point_count == 450
    assert out_csv.exists()


@pytest.mark.parametrize(
    ("pass_diffs", "expected_status", "should_block"),
    [
        ([4.0, 4.1, 3.9, 4.0], BoundaryStatus.FAIL, True),
        ([4.8, 5.1, -3.9], BoundaryStatus.INCONSISTENT, False),
        ([4.8, 5.1, -3.9, 4.6, 4.2], BoundaryStatus.FAIL, True),
        ([4.2, 4.5], BoundaryStatus.PROVISIONAL, False),
        ([None, None, None], BoundaryStatus.INCONCLUSIVE, False),
    ],
)
def test_reloaded_boundary_statuses_wwb_blocks_and_generic_allows_regression_e(
    tmp_path: Path,
    pass_diffs: list[float | None],
    expected_status: BoundaryStatus,
    should_block: bool,
) -> None:
    """Regression (e): Reload .jsonl.gz with pass/fail/provisional/inconclusive statuses."""
    rec_path = tmp_path / f"status_{expected_status.value}.jsonl.gz"
    dev = DeviceInfo("sim", "tinySA Ultra+ ZS406", "tinySA4_v1.4", "ZS406", "sim://", "simulated")
    freqs = np.linspace(450e6, 616e6, 1661)

    with SessionRecorder(rec_path, dev) as rec:
        for idx, d in enumerate(pass_diffs):
            rec_b = OverlapBoundaryRecord(
                left_segment_index=0,
                right_segment_index=1,
                overlap_start_mhz=490.9,
                overlap_stop_mhz=492.9,
                overlap_points=21,
                near_floor_points=0 if d is None else 20,
                signed_diff_db=0.0 if d is None else float(d),
                inconclusive=(d is None),
            )
            sw = Sweep(
                timestamp=100.0 + idx,
                frequencies_hz=freqs,
                amplitudes_dbm=np.full(1661, -94.0),
                device_id="sim",
                firmware_version="tinySA4_v1.4",
                hardware_info="ZS406",
                settings=SweepSettings(450_000_000, 616_000_000, 1661, rbw_khz=100.0, attenuation_db=0),
                segment_count=2,
                overlap_boundaries=(rec_b,),
            )
            rec.write_sweep(sw)

    meta, reloaded = load_session(rec_path)
    rep = run_pre_export_sanity_checks(reloaded)
    assert rep.boundary_summaries[0].status == expected_status
    assert isinstance(rep.boundary_summaries[0].status, BoundaryStatus)
    assert rep.has_blocks is should_block

    wwb_csv = tmp_path / f"wwb_{expected_status.value}.csv"
    gen_csv = tmp_path / f"gen_{expected_status.value}.csv"

    # Addition #1: Generic CSV ALWAYS succeeds without hard-blocking, even on failed boundaries
    gen_res = export_sweeps_to_generic_csv(gen_csv, reloaded, aggregation=AggregationMode.MAX_HOLD)
    assert gen_csv.exists()
    assert gen_res.point_count == 1661

    if should_block:
        with pytest.raises(ExportValidationError):
            export_sweeps_to_wwb_csv(wwb_csv, reloaded, device_info=meta.device_info)
    else:
        wwb_res = export_sweeps_to_wwb_csv(
            wwb_csv,
            reloaded,
            device_info=meta.device_info,
            allow_warnings=True,
            allow_simulated=True,
        )
        assert wwb_csv.exists()
        assert wwb_res.point_count == 1661
        sidecar = json.loads((wwb_csv.with_suffix(".csv.meta.json")).read_text(encoding="utf-8"))
        assert sidecar["sanity_checks"]["boundaries"][0]["status"] == expected_status.value


def test_narrow_carriers_never_trigger_jump_warning_while_persistent_steps_do() -> None:
    freqs = np.linspace(450e6, 616e6, 1661)  # 100 kHz step
    amps = np.full(1661, -95.0)

    # Narrow 0.3 MHz two-way radio peaks in 450-470 MHz and inside 470-616 MHz (T-band 470.5 + 515.0)
    for center_hz, peak_dbm in (
        (451.15e6, -65.0),
        (452.95e6, -62.0),
        (462.45e6, -58.0),
        (470.50e6, -64.0),
        (515.00e6, -60.0),
    ):
        amps[np.abs(freqs - center_hz) <= 150_000.0] = peak_dbm

    # Even a ~1.0 MHz temporary burst that returns to the noise floor must not trigger
    amps[(freqs >= 525.0e6) & (freqs <= 526.0e6)] = -65.0

    rep_narrow = run_pre_export_sanity_checks([_make_sweep(freqs, amps, ts=1.0, raw_peak_dbm=-58.0)])
    assert not any(w.code == "non_tv_edge_jump" for w in rep_narrow.warnings)

    # A genuine persistent +12 dB step at 503.0 MHz MUST still trigger and localize near 503 MHz
    amps_step = amps.copy()
    amps_step[freqs >= 503.0e6] += 12.0
    rep_step = run_pre_export_sanity_checks([_make_sweep(freqs, amps_step, ts=2.0, raw_peak_dbm=-46.0)])
    jump_warnings = [w for w in rep_step.warnings if w.code == "non_tv_edge_jump"]
    assert len(jump_warnings) == 1
    assert "502.95 MHz" in jump_warnings[0].detail or "503.0" in jump_warnings[0].detail


def test_dynamic_expected_noise_floor_scales_with_rbw_atten_and_lna() -> None:
    floor_100k_0db = estimate_expected_noise_floor_dbm(100.0, lna=False, attenuation_db=0)
    floor_30k_0db = estimate_expected_noise_floor_dbm(30.0, lna=False, attenuation_db=0)
    floor_30k_20db = estimate_expected_noise_floor_dbm(30.0, lna=False, attenuation_db=20)
    floor_100k_lna = estimate_expected_noise_floor_dbm(100.0, lna=True, attenuation_db=0)

    # 10*log10(100/30) ~= 5.23 dB; 20 dB atten shifts +20 dB; LNA drops NF by 16 dB
    assert abs((floor_100k_0db - floor_30k_0db) - (10.0 * np.log10(100.0 / 30.0))) < 1e-6
    assert abs((floor_30k_20db - floor_30k_0db) - 20.0) < 1e-6
    assert abs((floor_100k_0db - floor_100k_lna) - 16.0) < 1e-6

    freqs = np.linspace(470e6, 510e6, 401)
    # 30 kHz RBW + 20 dB atten -> expected floor around -77.2 dBm; -50 dBm triggers high_noise_floor
    sw = _make_sweep(freqs, np.full(401, -50.0), ts=1.0, rbw_khz=30.0, attenuation_db=20, raw_peak_dbm=-50.0)
    rep = run_pre_export_sanity_checks([sw])
    hf = [w for w in rep.warnings if w.code == "high_noise_floor"]
    assert len(hf) == 1
    assert f"{floor_30k_20db:+.1f} dBm" in hf[0].detail
    assert "30 kHz RBW" in hf[0].detail
    assert "20 dB atten" in hf[0].detail


def test_segment_mismatch_wording_and_no_em_dashes_in_sanity_issues() -> None:
    freqs = np.linspace(450e6, 616e6, 1661)
    bad_rec = OverlapBoundaryRecord(
        left_segment_index=1,
        right_segment_index=2,
        overlap_start_mhz=531.0,
        overlap_stop_mhz=533.0,
        overlap_points=21,
        near_floor_points=20,
        signed_diff_db=4.2,
        inconclusive=False,
    )
    amps_bad = np.full(1661, -60.0)
    amps_bad[freqs >= 503e6] = -48.0
    amps_bad[400:405] = -1.5

    sweeps = [
        _make_sweep(
            freqs,
            amps_bad,
            ts=float(i + 1),
            attenuation_db=0 if i < 2 else None,
            raw_peak_dbm=-1.5,
            overlap_max_diff_db=4.2,
            overlap_boundaries=(bad_rec,),
        )
        for i in range(3)
    ]

    rep = run_pre_export_sanity_checks(sweeps)
    assert rep.has_blocks
    block = rep.blocks[0]
    assert block.title == "Scan segments don't line up"
    assert block.detail == (
        "Adjacent scan segments disagreed by more than 3 dB across passes near 532 MHz "
        "(median +4.2 dB), which can skew coordination. Re-scan; if it repeats at the same "
        "frequency, the trace near that point may not be reliable."
    )
    for issue in rep.issues:
        assert "—" not in issue.title
        assert "—" not in issue.detail

    # Also verify provisional & auto attenuation & empty session have zero em dashes
    rep_prov = run_pre_export_sanity_checks([
        _make_sweep(freqs, np.full(1661, -94.0), ts=1.0, attenuation_db=None, overlap_boundaries=(bad_rec,))
    ])
    for issue in (*rep_prov.issues, *run_pre_export_sanity_checks([]).issues):
        assert "—" not in issue.title
        assert "—" not in issue.detail


def test_build_default_export_filename() -> None:
    from datetime import datetime

    dt = datetime(2026, 12, 18, 14, 15, 0)
    assert (
        build_default_export_filename(450.0, 616.0, venue="Main Hall", trace_label="Max Hold", extension=".csv", now=dt)
        == "2026-12-18 Main Hall 450-616 MHz Max Hold.csv"
    )
    assert (
        build_default_export_filename(470.0, 608.5, venue="", trace_label="Average", extension=".csv", now=dt)
        == "2026-12-18 470-608.5 MHz Average.csv"
    )
    assert (
        build_default_export_filename(450.0, 616.0, venue="Room: A/B*?", trace_label="Session", extension=".jsonl.gz", now=dt)
        == "2026-12-18 Room A B 450-616 MHz Session.jsonl.gz"
    )


def test_wsm_csv_format_validation_and_sidecar(tmp_path: Path) -> None:
    freqs = np.linspace(470e6, 512e6, 421)
    sw = _make_sweep(freqs, np.full(421, -93.4), ts=10.0)
    out_csv = tmp_path / "wsm_scan.csv"
    res = export_sweeps_to_wsm_csv(out_csv, [sw], aggregation=AggregationMode.MAX_HOLD)

    raw = out_csv.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert raw.endswith(b"\r\n")
    lines = raw.decode("ascii").split("\r\n")[:-1]
    assert lines[0] == "Receiver;Date/Time;RFUnit;FrequencyRange"
    assert lines[1].startswith('"RF Explorer";"')
    assert ';"tinySA Ultra+ ZS406";"470000000-512000000"' in lines[1]
    assert lines[2] == "Frequency(Hz);Amplitude(dBm)"
    assert lines[3] == "470000000;-93.4"
    assert len(lines) == 424
    assert res.metadata_path is not None and res.metadata_path.exists()
    sidecar = json.loads(res.metadata_path.read_text(encoding="utf-8"))
    assert sidecar["format"] == "sennheiser_wsm_rf_explorer_csv"

    # Blocks consistently failing boundary just like Coordination CSV
    bad_rec = OverlapBoundaryRecord(0, 1, 491.0, 493.0, 21, 20, 4.5, False)
    bad_sweeps = [_make_sweep(freqs, np.full(421, -94.0), ts=float(i + 1), overlap_boundaries=(bad_rec,)) for i in range(3)]
    with pytest.raises(ExportValidationError):
        export_sweeps_to_wsm_csv(tmp_path / "wsm_blocked.csv", bad_sweeps)


def test_export_session_archive_roundtrip_and_export_prefs_store(tmp_path: Path) -> None:
    freqs = np.linspace(450e6, 616e6, 1661)
    bound = OverlapBoundaryRecord(0, 1, 490.9, 492.9, 21, 20, 0.4, False)
    sw1 = _make_sweep(freqs, np.full(1661, -95.0), ts=100.0, overlap_boundaries=(bound,))
    sw2 = _make_sweep(freqs, np.full(1661, -93.0), ts=102.0, overlap_boundaries=(bound,))

    archive_res = export_sweeps_to_session_archive(
        tmp_path / "saved_from_memory",
        [sw1, sw2],
        notes="Unrecorded buffer",
        antenna="Fin A",
        location="Main Stage",
    )
    assert archive_res.output_path.name == "saved_from_memory.jsonl.gz"
    assert archive_res.output_path.exists()
    assert archive_res.sweep_count == 2

    meta, reloaded = load_session(archive_res.output_path)
    assert meta.notes == "Unrecorded buffer"
    assert meta.antenna == "Fin A"
    assert meta.location == "Main Stage"
    assert len(reloaded) == 2
    assert len(reloaded[0].overlap_boundaries) == 1

    prefs_path = tmp_path / "export_prefs.json"
    store = ExportPrefsStore(prefs_path)
    assert store.prefs.last_format == ExportFormat.COORDINATION_CSV
    assert store.prefs.last_trace == AggregationMode.MAX_HOLD
    assert store.prefs.write_sidecar is True

    store.save(
        ExportPreferences(
            ExportFormat.SENNHEISER_WSM,
            AggregationMode.AVERAGE,
            False,
            last_label="Matinee",
            last_antenna="Fin A",
            last_location="Booth",
            last_duration_s=300,
            plot_split_ratio=0.72,
        )
    )
    reloaded_prefs = ExportPrefsStore(prefs_path).prefs
    assert reloaded_prefs.last_format == ExportFormat.SENNHEISER_WSM
    assert reloaded_prefs.last_trace == AggregationMode.AVERAGE
    assert reloaded_prefs.write_sidecar is False
    assert reloaded_prefs.last_label == "Matinee"
    assert reloaded_prefs.last_antenna == "Fin A"
    assert reloaded_prefs.last_location == "Booth"
    assert reloaded_prefs.last_duration_s == 300
    assert abs(reloaded_prefs.plot_split_ratio - 0.72) < 1e-4


def test_overlap_join_inconsistent_and_inconclusive_warnings(tmp_path: Path) -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from pedestal_rf.gui.sanity_panel import SanityCheckPanel

    app = QApplication.instance() or QApplication([])
    assert app is not None

    freqs = np.linspace(450e6, 616e6, 1661)

    def _sweeps_for(boundary_lists: list[list[tuple[int, int, float, float, float | None]]]):
        out = []
        for idx, entries in enumerate(boundary_lists):
            recs = tuple(
                OverlapBoundaryRecord(
                    left_segment_index=li,
                    right_segment_index=ri,
                    overlap_start_mhz=lo,
                    overlap_stop_mhz=hi,
                    overlap_points=21,
                    near_floor_points=0 if d is None else 18,
                    signed_diff_db=0.0 if d is None else d,
                    inconclusive=d is None,
                )
                for li, ri, lo, hi, d in entries
            )
            out.append(_make_sweep(freqs, np.full(1661, -94.0), ts=100.0 + idx * 2.0, overlap_boundaries=recs))
        return out

    # 1. All inconclusive -> warning, never pass, never says "agreed"
    sw_all_inc = _sweeps_for([
        [(0, 1, 491.0, 493.0, None), (1, 2, 535.0, 537.0, None)] for _ in range(3)
    ])
    rep_inc = run_pre_export_sanity_checks(sw_all_inc)
    assert not rep_inc.has_blocks
    chk_inc = next(c for c in rep_inc.check_lines if c.code == "segment_overlap")
    assert chk_inc.status == "warning"
    assert "agreed" not in chk_inc.summary.lower()
    assert "2" in chk_inc.summary
    assert any(w.code == "segment_overlap_inconclusive" and "492" in w.detail and "536" in w.detail for w in rep_inc.warnings)

    # 2. Mix of pass and inconclusive -> warning naming 1 join and its frequency
    sw_mix = _sweeps_for([
        [(0, 1, 491.0, 493.0, 0.2), (1, 2, 535.0, 537.0, None)],
        [(0, 1, 491.0, 493.0, -0.3), (1, 2, 535.0, 537.0, None)],
        [(0, 1, 491.0, 493.0, 0.1), (1, 2, 535.0, 537.0, None)],
    ])
    rep_mix = run_pre_export_sanity_checks(sw_mix)
    assert not rep_mix.has_blocks
    chk_mix = next(c for c in rep_mix.check_lines if c.code == "segment_overlap")
    assert chk_mix.status == "warning"
    assert "agreed" not in chk_mix.summary.lower()
    assert "536" in chk_mix.summary
    assert any(w.code == "segment_overlap_inconclusive" and "1" in w.detail and "536" in w.detail for w in rep_mix.warnings)

    # 3. [8, 8, 0.5] -> INCONSISTENT warning
    sw_88 = _sweeps_for([
        [(0, 1, 491.0, 493.0, d)] for d in (8.0, 8.0, 0.5)
    ])
    rep_88 = run_pre_export_sanity_checks(sw_88)
    assert not rep_88.has_blocks
    assert rep_88.boundary_summaries[0].status == BoundaryStatus.INCONSISTENT
    chk_88 = next(c for c in rep_88.check_lines if c.code == "segment_overlap")
    assert chk_88.status == "warning"
    assert "agreed" not in chk_88.summary.lower()
    assert any(w.code == "segment_overlap_inconsistent" and "492" in w.detail for w in rep_88.warnings)

    # 4. [+8, -8, +8, -8] -> INCONSISTENT warning
    sw_alt = _sweeps_for([
        [(0, 1, 535.0, 537.0, d)] for d in (8.0, -8.0, 8.0, -8.0)
    ])
    rep_alt = run_pre_export_sanity_checks(sw_alt)
    assert not rep_alt.has_blocks
    assert rep_alt.boundary_summaries[0].status == BoundaryStatus.INCONSISTENT
    chk_alt = next(c for c in rep_alt.check_lines if c.code == "segment_overlap")
    assert chk_alt.status == "warning"
    assert "agreed" not in chk_alt.summary.lower()
    assert any(w.code == "segment_overlap_inconsistent" and "536" in w.detail for w in rep_alt.warnings)

    # 5. Clean pass -> PASS, zero overlap warnings, says median difference within 3 dB
    sw_pass = _sweeps_for([
        [(0, 1, 491.0, 493.0, d)] for d in (0.3, -0.4, 0.2, 0.1)
    ])
    rep_pass = run_pre_export_sanity_checks(sw_pass)
    assert not rep_pass.has_blocks
    assert not rep_pass.warnings
    chk_pass = next(c for c in rep_pass.check_lines if c.code == "segment_overlap")
    assert chk_pass.status == "pass"
    assert "median" in chk_pass.summary.lower() and "3 dB" in chk_pass.summary

    # SanityCheckPanel displays INCONSISTENT count and label
    panel = SanityCheckPanel()
    panel.update_summaries(rep_alt.boundary_summaries)
    assert "INCONSISTENT: 1" in panel._summary_label.text()
    assert panel.table.item(0, 3).text() == "INCONSISTENT"

    # Metadata sidecar records inconsistent status
    meta_dict = rep_alt.to_dict()
    assert meta_dict["boundaries"][0]["status"] == "inconsistent"
    assert any(w["code"] == "segment_overlap_inconsistent" for w in meta_dict["warnings"])
    assert "—" not in chk_inc.summary and "—" not in chk_alt.summary


def test_wwb_resampling_nearest_grid_point_no_downward_bias() -> None:
    from pedestal_rf.export_wwb import resample_for_wwb_min_step

    # 1. 5 kHz scan from 470.000 to 471.000 MHz
    freqs = np.arange(470_000_000.0, 471_000_001.0, 5_000.0, dtype=np.float64)
    amps = np.full(freqs.shape, -100.0, dtype=np.float64)
    amps[np.argmin(np.abs(freqs - 470_520_000.0))] = -52.0
    amps[np.argmin(np.abs(freqs - 470_505_000.0))] = -55.0

    out_f, out_a, resampled = resample_for_wwb_min_step(freqs, amps, min_step_hz=25_000.0)
    assert resampled is True
    assert np.all(np.diff(out_f) > 0)
    assert np.allclose(np.diff(out_f), 25_000.0)
    assert out_f[0] >= freqs[0] and out_f[-1] <= freqs[-1]

    # Peak at 470.520 MHz snaps up to 470.525 MHz (NOT down to 470.500 MHz)
    idx_520 = int(np.argmin(np.abs(out_a - (-52.0))))
    assert out_f[idx_520] == pytest.approx(470_525_000.0)
    assert abs(out_f[idx_520] - 470_520_000.0) <= 12_500.0

    # Peak at 470.505 MHz snaps down to 470.500 MHz (shift = 5 kHz <= 12.5 kHz)
    idx_505 = int(np.argmin(np.abs(out_a - (-55.0))))
    assert out_f[idx_505] == pytest.approx(470_500_000.0)
    assert abs(out_f[idx_505] - 470_505_000.0) <= 12_500.0

    # 2. Exact midpoint 470.5125 MHz moves by no more than 12.5 kHz
    mid_freqs = np.arange(470_000_000.0, 471_000_001.0, 2_500.0, dtype=np.float64)
    mid_amps = np.full(mid_freqs.shape, -100.0, dtype=np.float64)
    mid_amps[np.argmin(np.abs(mid_freqs - 470_512_500.0))] = -48.0
    mid_out_f, mid_out_a, mid_resampled = resample_for_wwb_min_step(mid_freqs, mid_amps, min_step_hz=25_000.0)
    assert mid_resampled is True
    mid_peak_f = mid_out_f[int(np.argmax(mid_out_a))]
    assert abs(mid_peak_f - 470_512_500.0) <= 12_500.0
    assert mid_out_f[0] >= mid_freqs[0] and mid_out_f[-1] <= mid_freqs[-1]

    # 3. Non-25-kHz-multiple stop (470.000 to 470.990 MHz): peak near stop stays <= stop_hz
    non_mult_f = np.arange(470_000_000.0, 470_990_001.0, 5_000.0, dtype=np.float64)
    non_mult_a = np.full(non_mult_f.shape, -100.0, dtype=np.float64)
    non_mult_a[-1] = -40.0  # 470.990 MHz would round to 471.000 MHz without clipping
    nm_out_f, nm_out_a, nm_resampled = resample_for_wwb_min_step(non_mult_f, non_mult_a, min_step_hz=25_000.0)
    assert nm_resampled is True
    assert nm_out_f[0] >= non_mult_f[0]
    assert nm_out_f[-1] <= non_mult_f[-1]
    assert np.all(np.diff(nm_out_f) > 0)
    assert np.allclose(np.diff(nm_out_f), 25_000.0)
    assert float(np.max(nm_out_a)) == pytest.approx(-40.0)
    assert nm_out_f[int(np.argmax(nm_out_a))] == pytest.approx(470_975_000.0)

    # 4. Already 25 kHz or 100 kHz scan -> untouched (resampled is False)
    for step in (25_000.0, 100_000.0):
        wide_f = np.arange(470_000_000.0, 471_000_001.0, step, dtype=np.float64)
        wide_a = np.linspace(-100.0, -60.0, wide_f.size, dtype=np.float64)
        wf_out, wa_out, w_resampled = resample_for_wwb_min_step(wide_f, wide_a, min_step_hz=25_000.0)
        assert w_resampled is False
        assert np.array_equal(wf_out, wide_f)
        assert np.array_equal(wa_out, wide_a)


def test_cable_offset_does_not_cause_false_or_hidden_overload() -> None:
    freqs = np.linspace(470e6, 510e6, 401, dtype=np.float64)

    def _sw(amps: np.ndarray, *, offset_db: float, raw_peak_dbm: float | None, ts: float = 1.0) -> Sweep:
        return Sweep(
            timestamp=ts,
            frequencies_hz=freqs,
            amplitudes_dbm=amps,
            device_id="tinySA4-1",
            firmware_version="v1.4-217",
            hardware_info="ZS406",
            settings=SweepSettings(
                470_000_000,
                510_000_000,
                401,
                rbw_khz=100.0,
                lna=False,
                attenuation_db=0,
                cable_offset_db=offset_db,
            ),
            raw_mode="scanraw",
            raw_peak_dbm=raw_peak_dbm,
        )

    # 1. Positive +20 dB offset with -15 dBm raw (including 5 identical flat points -> +5 dBm displayed): NO warning
    pos_amps = np.full(401, -95.0, dtype=np.float64) + 20.0
    pos_amps[100:105] = -15.0 + 20.0  # +5.0 dBm displayed, -15.0 dBm raw
    for raw_pk in (-15.0, None):
        rep = run_pre_export_sanity_checks([_sw(pos_amps, offset_db=20.0, raw_peak_dbm=raw_pk)])
        assert not any(w.code == "top_of_scale_clipping" for w in rep.warnings), f"raw_pk={raw_pk}: {rep.warnings}"
        chk = next(c for c in rep.check_lines if c.code == "top_of_scale_clipping")
        assert chk.status == "pass"

    # 2. Negative -10 dB offset with -2 dBm raw overload (-12 dBm displayed): MUST warn
    neg_amps = np.full(401, -95.0, dtype=np.float64) - 10.0
    neg_amps[150] = -2.0 - 10.0  # -12.0 dBm displayed, -2.0 dBm raw
    for raw_pk in (-2.0, None):
        rep = run_pre_export_sanity_checks([_sw(neg_amps, offset_db=-10.0, raw_peak_dbm=raw_pk)])
        assert any(w.code == "top_of_scale_clipping" for w in rep.warnings), f"raw_pk={raw_pk}: {rep.check_lines}"

    # 3. Negative -10 dB offset with flat-top clipping at -6 dBm raw (-16 dBm displayed): MUST warn with flat-top note
    neg_flat = np.full(401, -95.0, dtype=np.float64) - 10.0
    neg_flat[200:204] = -6.0 - 10.0  # -16.0 dBm displayed, -6.0 dBm raw
    rep_flat = run_pre_export_sanity_checks([_sw(neg_flat, offset_db=-10.0, raw_peak_dbm=None)])
    clip_warns = [w for w in rep_flat.warnings if w.code == "top_of_scale_clipping"]
    assert len(clip_warns) == 1
    assert "flat-top" in clip_warns[0].detail.lower()

    # 4. Zero offset: -15 dBm passes, -2 dBm warns
    zero_ok = np.full(401, -95.0, dtype=np.float64)
    zero_ok[50] = -15.0
    assert not any(
        w.code == "top_of_scale_clipping"
        for w in run_pre_export_sanity_checks([_sw(zero_ok, offset_db=0.0, raw_peak_dbm=None)]).warnings
    )
    zero_bad = np.full(401, -95.0, dtype=np.float64)
    zero_bad[50] = -2.0
    assert any(
        w.code == "top_of_scale_clipping"
        for w in run_pre_export_sanity_checks([_sw(zero_bad, offset_db=0.0, raw_peak_dbm=None)]).warnings
    )

    # 5. Mixed offsets across sweeps (+20 dB safe + -10 dB overloaded, raw_peak_dbm=None)
    rep_mix = run_pre_export_sanity_checks([
        _sw(pos_amps, offset_db=20.0, raw_peak_dbm=None, ts=1.0),
        _sw(neg_amps, offset_db=-10.0, raw_peak_dbm=None, ts=2.0),
    ])
    assert any(w.code == "top_of_scale_clipping" for w in rep_mix.warnings)
