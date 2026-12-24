"""Tests for smart segmented sweep planning, near-floor overlap consistency, and RBW matching."""

from __future__ import annotations

import numpy as np
import pytest

from pedestal_rf.devices.protocol import (
    check_rbw_step_ratio,
    points_for_step,
    rbw_for_step,
)
from pedestal_rf.devices.segmented import (
    BoundaryStatus,
    compute_overlap_baseline_diff_db,
    evaluate_boundary_passes,
    evaluate_segment_size_agreement,
    evaluate_session_overlaps,
    plan_segments,
    planned_join_ranges_mhz,
    stitch_segments,
)
from pedestal_rf.devices.simulated import SimulatedDriver
from pedestal_rf.export_wwb import run_pre_export_sanity_checks


def test_plan_segments_single_and_overlapping_grid_alignment() -> None:
    # Single segment when points <= max_points_per_segment
    single = plan_segments(470_000_000, 608_000_000, 450, max_points_per_segment=450)
    assert len(single) == 1
    assert single[0].points == 450
    assert (single[0].start_hz, single[0].stop_hz) == (470_000_000, 608_000_000)

    # Default 450-616 MHz @ 100 kHz (1661 pts, ~2 MHz overlap)
    segs = plan_segments(
        450_000_000,
        616_000_000,
        1661,
        max_points_per_segment=450,
        avoid_ranges_mhz=((470.0, 476.0), (494.0, 500.0)),  # Pittsburgh T-Band Ch 14, 18
    )
    assert len(segs) == 4
    global_freqs = np.linspace(450e6, 616e6, 1661)

    for i in range(len(segs) - 1):
        left, right = segs[i], segs[i + 1]
        assert left.points <= 450 and right.points <= 450
        ov_pts = left.global_end_idx - right.global_start_idx + 1
        assert ov_pts >= 20
        ov_mhz = (global_freqs[left.global_end_idx] - global_freqs[right.global_start_idx]) / 1e6
        assert ov_mhz >= 1.8
        assert left.start_hz == int(round(global_freqs[left.global_start_idx]))
        assert right.stop_hz == int(round(global_freqs[right.global_end_idx]))

    # Confirm 450-616 MHz avoids Pittsburgh T-Band Ch 14 (470-476) and Ch 18 (494-500)
    joins = planned_join_ranges_mhz(segs)
    for lo, hi in joins:
        assert not (min(hi, 476.0) > max(lo, 470.0))
        assert not (min(hi, 500.0) > max(lo, 494.0))


def test_plan_segments_avoids_cellular_and_tband_channels() -> None:
    # Wide 450-700 MHz (2501 pts, 100 kHz step, 2 MHz overlap): joins must NEVER land inside
    # cellular downlink (617-652 MHz) or uplink (663-698 MHz)
    wide_segs = plan_segments(450_000_000, 700_000_000, 2501, max_points_per_segment=450)
    assert all(51 <= s.points <= 450 for s in wide_segs)
    for lo, hi in planned_join_ranges_mhz(wide_segs):
        assert not (min(hi, 652.0) > max(lo, 617.0)), f"Join {lo}-{hi} entered 617-652 cellular DL"
        assert not (min(hi, 698.0) > max(lo, 663.0)), f"Join {lo}-{hi} entered 663-698 cellular UL"

    # Explicit T-Band avoidance test where naive split (~510..512) vs avoiding an active channel shifts cleanly
    tb_segs = plan_segments(
        470_000_000,
        616_000_000,
        1461,
        max_points_per_segment=450,
        avoid_ranges_mhz=((506.0, 512.0), (494.0, 500.0)),
    )
    for lo, hi in planned_join_ranges_mhz(tb_segs):
        assert not (min(hi, 512.0) > max(lo, 506.0))
        assert not (min(hi, 500.0) > max(lo, 494.0))


def test_overlap_baseline_near_floor_signed_and_inconclusive() -> None:
    rng = np.random.default_rng(12)
    left = -95.0 + rng.normal(0.0, 0.8, size=21)
    right = -95.0 + rng.normal(0.0, 0.8, size=21)

    # Inject a strong intermittent wireless mic burst ONLY in segment 2
    right[8:11] = -42.0
    signed_burst, used, inc_burst = compute_overlap_baseline_diff_db(
        left, right, sweep_floor_dbm=-95.0
    )
    assert not inc_burst
    assert abs(signed_burst) < 1.5
    assert used >= 12

    # Inject a genuine -5.0 dB segment gain/offset mismatch (left - right = -5.0)
    signed_step, _, inc_step = compute_overlap_baseline_diff_db(
        left, right + 5.0, sweep_floor_dbm=-95.0
    )
    assert not inc_step
    assert signed_step < -3.0

    # Wideband occupied overlap (-60 dBm vs -95 dBm floor -> 0 near-floor points -> inconclusive)
    occ = np.full(21, -60.0)
    _, n_floor, inc_occ = compute_overlap_baseline_diff_db(occ, occ + 1.2, sweep_floor_dbm=-95.0)
    assert inc_occ is True
    assert n_floor == 0


def test_evaluate_boundary_passes_consistency_rules() -> None:
    # 1. Consistent +4 dB offset every pass -> FAIL
    st1, med1, same1 = evaluate_boundary_passes([4.0, 4.1, 3.9, 4.0])
    assert st1 == BoundaryStatus.FAIL
    assert med1 == pytest.approx(4.0, abs=0.05)
    assert same1 == 4

    # 2. 2/3 same direction (66.7% < 80%) with median > 3 dB -> INCONSISTENT (not FAIL, not PASS)
    st2, med2, same2 = evaluate_boundary_passes([4.8, 5.1, -3.9])
    assert st2 == BoundaryStatus.INCONSISTENT
    assert med2 == pytest.approx(4.8, abs=0.05)
    assert same2 == 2

    # 3. 4/5 same direction (80% >= 80%) -> FAIL
    st3, med3, same3 = evaluate_boundary_passes([4.8, 5.1, -3.9, 4.6, 4.2])
    assert st3 == BoundaryStatus.FAIL
    assert med3 == pytest.approx(4.6, abs=0.05)
    assert same3 == 4

    # 4. Fewer than 3 conclusive passes -> PROVISIONAL
    st4, med4, _ = evaluate_boundary_passes([4.2, 4.5])
    assert st4 == BoundaryStatus.PROVISIONAL
    assert med4 == pytest.approx(4.35, abs=0.05)

    # 5. All passes inconclusive -> INCONCLUSIVE
    st5, med5, _ = evaluate_boundary_passes([None, None, None])
    assert st5 == BoundaryStatus.INCONCLUSIVE
    assert med5 is None


def test_simulated_multipass_fail_pass_and_inconclusive() -> None:
    # (a) Consistent +4.0 dB offset every pass across 4 passes -> hard block
    drv_fail = SimulatedDriver(sweep_interval_s=0.01, seed=101, dtv_channels=(), carriers=())
    drv_fail.connect()
    drv_fail.configure(450_000_000, 616_000_000, 1661, rbw=100.0, attenuation=0, segment_size=450)
    drv_fail.set_segment_step_injection(-4.0)  # left - right = +4.0 dB
    fail_sweeps = [drv_fail.generate_sweep(now=100.0 + i) for i in range(4)]

    # First verify < 3 passes is provisional (not blocked)
    rep_prov = run_pre_export_sanity_checks(fail_sweeps[:2])
    assert not rep_prov.has_blocks
    assert any(w.code == "segment_overlap_provisional" for w in rep_prov.warnings)

    rep_fail = run_pre_export_sanity_checks(fail_sweeps)
    assert rep_fail.has_blocks
    assert rep_fail.blocks[0].code == "segment_overlap_mismatch"
    assert rep_fail.boundary_summaries[0].status == BoundaryStatus.FAIL

    # (b) Large alternating variation (4/5 > 3 dB) -> INCONSISTENT (warning, not hard block)
    drv_var = SimulatedDriver(sweep_interval_s=0.01, seed=102, dtv_channels=(), carriers=())
    drv_var.connect()
    drv_var.configure(450_000_000, 616_000_000, 1661, rbw=100.0, attenuation=0, segment_size=450)
    drv_var.set_segment_step_sequence([-4.8, 5.0, -4.4, 4.7, -0.3])
    var_sweeps = [drv_var.generate_sweep(now=200.0 + i) for i in range(5)]
    rep_var = run_pre_export_sanity_checks(var_sweeps)
    assert not rep_var.has_blocks
    assert rep_var.boundary_summaries[0].status == BoundaryStatus.INCONSISTENT
    assert all(b.status == BoundaryStatus.PASS for b in rep_var.boundary_summaries[1:])
    assert any(w.code == "segment_overlap_inconsistent" for w in rep_var.warnings)

    # (c) Wideband signal completely covering the first join (e.g. 488..496 MHz at -60 dBm) -> inconclusive
    drv_inc = SimulatedDriver(sweep_interval_s=0.01, seed=103, dtv_channels=(), carriers=())
    drv_inc.connect()
    drv_inc.configure(450_000_000, 616_000_000, 1661, rbw=100.0, attenuation=0, segment_size=450)
    segs = plan_segments(450_000_000, 616_000_000, 1661, max_points_per_segment=450)
    j0_lo, j0_hi = planned_join_ranges_mhz(segs)[0]
    drv_inc.set_wideband_occupancy_mhz(((j0_lo - 1.0, j0_hi + 1.0, -60.0),))
    drv_inc.set_segment_step_injection(-6.0)  # Even with offset on wideband carrier, 0 near-floor pts
    inc_sweeps = [drv_inc.generate_sweep(now=300.0 + i) for i in range(4)]
    summaries = evaluate_session_overlaps(inc_sweeps)
    assert summaries[0].status == BoundaryStatus.INCONCLUSIVE
    assert summaries[0].conclusive_passes == 0
    rep_inc = run_pre_export_sanity_checks(inc_sweeps)
    assert not rep_inc.has_blocks


def test_stitch_segments_single_pass_diagnostics() -> None:
    segs = plan_segments(450_000_000, 616_000_000, 900, max_points_per_segment=450)
    amps_ok = [np.full(s.points, -96.0) for s in segs]
    res_ok = stitch_segments(450_000_000, 616_000_000, 900, segs, amps_ok)
    assert res_ok.warnings == ()
    assert res_ok.overlap_max_diff_db == 0.0
    assert res_ok.frequencies_hz.size == 900

    amps_bad = [np.full(s.points, -96.0 if i == 0 else -91.5) for i, s in enumerate(segs)]
    res_bad = stitch_segments(450_000_000, 616_000_000, 900, segs, amps_bad)
    assert len(res_bad.warnings) >= 1
    assert res_bad.boundaries[0].signed_diff_db == pytest.approx(-4.5, abs=0.05)


def test_evaluate_segment_size_agreement() -> None:
    freqs = np.linspace(470e6, 490e6, 900)
    amps_single = np.full(900, -94.0)
    amps_seg_ok = np.full(900, -93.6)
    comp_ok = evaluate_segment_size_agreement(freqs, amps_single, freqs, amps_seg_ok)
    assert comp_ok.within_1db is True

    amps_seg_bad = np.full(900, -91.0)
    comp_bad = evaluate_segment_size_agreement(freqs, amps_single, freqs, amps_seg_bad)
    assert comp_bad.within_1db is False


def test_rbw_for_step_and_ratio_warnings() -> None:
    assert rbw_for_step(25.0) == 30.0
    assert rbw_for_step(100.0) == 100.0
    assert rbw_for_step(0.1) == 0.2


def test_overlap_join_inconsistent_and_inconclusive_rules() -> None:
    # 1. [8, 8, 0.5] -> 2/3 same side (< 80%), median 8.0 > 3 -> INCONSISTENT
    st_a, med_a, same_a = evaluate_boundary_passes([8.0, 8.0, 0.5])
    assert st_a == BoundaryStatus.INCONSISTENT
    assert med_a == pytest.approx(8.0)
    assert same_a == 2

    # 2. [+8, -8, +8, -8] -> median 0.0 <= 3, but 4/4 (>= 50%) exceed 3 -> INCONSISTENT
    st_b, med_b, same_b = evaluate_boundary_passes([8.0, -8.0, 8.0, -8.0])
    assert st_b == BoundaryStatus.INCONSISTENT
    assert med_b == pytest.approx(0.0)
    assert same_b == 2

    # 3. Clean pass -> PASS
    st_c, med_c, _ = evaluate_boundary_passes([0.3, -0.4, 0.2, 0.1])
    assert st_c == BoundaryStatus.PASS
    assert med_c == pytest.approx(0.15)

    # 4. All inconclusive -> INCONCLUSIVE
    st_d, med_d, _ = evaluate_boundary_passes([None, None, None])
    assert st_d == BoundaryStatus.INCONCLUSIVE
    assert med_d is None
    assert rbw_for_step(1000.0) == 850.0
    assert points_for_step(450_000_000, 616_000_000, 100_000.0) == 1661

    assert check_rbw_step_ratio(30.0, 25.0) is None
    assert check_rbw_step_ratio(100.0, 100.0) is None
    assert "0.5×" in (check_rbw_step_ratio(10.0, 100.0) or "")
    assert "3×" in (check_rbw_step_ratio(300.0, 25.0) or "")
    assert "Auto" in (check_rbw_step_ratio(None, 100.0) or "")
