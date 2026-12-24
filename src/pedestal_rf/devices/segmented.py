"""Segmented sweep planning, near-floor overlap comparison, and multi-pass consistency checks.

When requested points exceed a single sweep's segment cap (default 450 points on
tinySA Ultra+), the span is split into overlapping sub-ranges (~2 MHz overlap)
aligned strictly onto the exact global frequency grid with zero interpolation drift.

Boundary placement steers segment joins away from fluctuating cellular blocks
(617–652, 663–698 MHz) and location-flagged Public Safety T-Band channels, preferring
quiet spectrum such as Ch 37 RAS (608–614 MHz) and the 600 MHz duplex gap (652–663 MHz).

Overlap validation computes signed baseline differences (`left - right`) using only
near-floor points (`<= full_sweep_floor + 10 dB`, requiring >= 3 points and >= 25% of
the overlap) and judges each boundary across multiple passes:
- Fail (hard block): >= 3 conclusive passes AND >= 80% exceed 3.0 dB in the same direction
- Pass: >= 3 conclusive passes and fail criterion is not met
- Provisional (warning, not blocked): 1–2 conclusive passes
- Inconclusive (info only): 0 conclusive passes
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from pedestal_rf.devices.base import ProtocolError
from pedestal_rf.models import OverlapBoundaryRecord, Sweep

DEFAULT_SEGMENT_SIZE = 450
DEFAULT_OVERLAP_HZ = 2_000_000.0
DEFAULT_OVERLAP_MAX_DIFF_DB = 3.0
DEFAULT_NEAR_FLOOR_MARGIN_DB = 10.0
DEFAULT_MIN_NEAR_FLOOR_POINTS = 3
DEFAULT_MIN_NEAR_FLOOR_FRACTION = 0.25
DEFAULT_MIN_CONCLUSIVE_PASSES = 3
DEFAULT_FAIL_CONSISTENCY_RATIO = 0.80

DEFAULT_AVOID_CELLULAR_RANGES_MHZ: tuple[tuple[float, float], ...] = (
    (617.0, 652.0),
    (663.0, 698.0),
)
DEFAULT_PREFER_QUIET_RANGES_MHZ: tuple[tuple[float, float], ...] = (
    (608.0, 614.0),
    (652.0, 663.0),
)
DEFAULT_SECONDARY_QUIET_RANGES_MHZ: tuple[tuple[float, float], ...] = (
    (614.0, 616.0),
)


class BoundaryStatus(str, Enum):
    """Multi-pass overlap consistency status for one segment boundary."""

    PASS = "pass"
    FAIL = "fail"
    INCONSISTENT = "inconsistent"
    PROVISIONAL = "provisional"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class SegmentSpec:
    """One sub-range sweep aligned strictly to indices `[global_start_idx..global_end_idx]`."""

    index: int
    start_hz: int
    stop_hz: int
    points: int
    global_start_idx: int
    global_end_idx: int


@dataclass(frozen=True)
class BoundaryComparison:
    """Single-pass overlap level comparison between adjacent segments."""

    left_segment_index: int
    right_segment_index: int
    overlap_start_mhz: float
    overlap_stop_mhz: float
    overlap_points: int
    baseline_points_used: int
    signed_diff_db: float
    median_diff_db: float
    exceeded_threshold: bool
    inconclusive: bool = False

    def to_record(self) -> OverlapBoundaryRecord:
        return OverlapBoundaryRecord(
            left_segment_index=self.left_segment_index,
            right_segment_index=self.right_segment_index,
            overlap_start_mhz=self.overlap_start_mhz,
            overlap_stop_mhz=self.overlap_stop_mhz,
            overlap_points=self.overlap_points,
            near_floor_points=self.baseline_points_used,
            signed_diff_db=self.signed_diff_db,
            inconclusive=self.inconclusive,
        )


@dataclass(frozen=True)
class SessionBoundarySummary:
    """Aggregated multi-pass verdict for one segment join across a captured session."""

    left_segment_index: int
    right_segment_index: int
    overlap_start_mhz: float
    overlap_stop_mhz: float
    total_passes: int
    conclusive_passes: int
    inconclusive_passes: int
    pass_diffs_db: tuple[float | None, ...]
    median_signed_diff_db: float | None
    same_direction_exceed_count: int
    status: BoundaryStatus
    summary: str


@dataclass(frozen=True)
class StitchResult:
    """Stitched full-span sweep and single-pass overlap diagnostics."""

    frequencies_hz: np.ndarray
    amplitudes_dbm: np.ndarray
    segment_count: int
    overlap_max_diff_db: float
    boundaries: tuple[BoundaryComparison, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class SegmentSizeComparison:
    """Result of empirically comparing a 900-point single sweep vs. two 450-point segments."""

    span_start_mhz: float
    span_stop_mhz: float
    single_points: int
    segment_size: int
    median_diff_db: float
    peak_diff_db: float
    rms_diff_db: float
    within_1db: bool
    summary: str


def _overlap_fraction(
    lo: float,
    hi: float,
    ranges: Sequence[tuple[float, float]],
) -> float:
    """Return fraction of `[lo, hi]` that intersects any `(r_lo, r_hi)` interval."""
    width = hi - lo
    if width <= 0.0 or not ranges:
        return 0.0
    covered = 0.0
    for r_lo, r_hi in ranges:
        inter = min(hi, float(r_hi)) - max(lo, float(r_lo))
        if inter > 0.0:
            covered += inter
    return min(1.0, covered / width)


def tv_channels_from_grids(
    grids: Sequence[object],
) -> tuple[tuple[float, float], ...]:
    """Expand ChannelGrid objects into explicit 6 MHz `(start_mhz, stop_mhz)` tuples."""
    channels: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()
    for grid in grids:
        start = float(getattr(grid, "start_mhz", 0.0))
        stop = float(getattr(grid, "stop_mhz", 0.0))
        step = float(getattr(grid, "width_mhz", getattr(grid, "step_mhz", 6.0)))
        if step <= 0.0 or stop <= start:
            continue
        cur = start
        while cur + step <= stop + 1e-6:
            pair = (round(cur, 3), round(cur + step, 3))
            if pair not in seen:
                seen.add(pair)
                channels.append(pair)
            cur += step
    channels.sort()
    return tuple(channels)


def detect_occupied_tv_channels(
    freqs_hz: np.ndarray,
    amps_dbm: np.ndarray,
    tv_channels_mhz: Sequence[tuple[float, float]],
    *,
    margin_db: float = 15.0,
    min_fraction: float = 0.50,
) -> tuple[tuple[float, float], ...]:
    """Identify TV channels occupied above `noise_floor + margin_db` across most of the channel."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    amps = np.asarray(amps_dbm, dtype=np.float64)
    if freqs.size < 10 or amps.size != freqs.size or not tv_channels_mhz:
        return ()

    noise_floor = float(np.percentile(amps, 20))
    threshold = noise_floor + float(margin_db)
    occupied: list[tuple[float, float]] = []
    for ch_lo, ch_hi in tv_channels_mhz:
        mask = (freqs >= float(ch_lo) * 1e6) & (freqs <= float(ch_hi) * 1e6)
        if int(np.sum(mask)) < 5:
            continue
        frac = float(np.mean(amps[mask] >= threshold))
        if frac >= float(min_fraction):
            occupied.append((float(ch_lo), float(ch_hi)))
    return tuple(occupied)


def _solve_segment_endpoints_dp(
    global_freqs_mhz: np.ndarray,
    points: int,
    cap: int,
    overlap_pts: int,
    k: int,
    min_seg_pts: int,
    *,
    avoid_cellular: bool,
    avoid_ranges_mhz: Sequence[tuple[float, float]],
    prefer_ranges_mhz: Sequence[tuple[float, float]],
    secondary_prefer_mhz: Sequence[tuple[float, float]],
    tv_channels_mhz: Sequence[tuple[float, float]] = (),
    occupied_tv_channels_mhz: Sequence[tuple[float, float]] = (),
) -> tuple[list[int], float] | None:
    """Solve optimal segment end indices `[e_0..e_{k-2}]` for fixed segment count `k`."""
    if k < 2:
        return [], 0.0
    last_idx = points - 1
    max_stride = max(1, cap - overlap_pts - 1)
    min_stride = max(1, min_seg_pts - overlap_pts - 1)
    ideal_seg_len = (points + (k - 1) * (overlap_pts + 1)) / float(k)

    # Feasible bounds on each intermediate end index e_j
    bounds: list[tuple[int, int]] = []
    for j in range(k - 1):
        lo_from_left = (min_seg_pts - 1) + j * min_stride
        lo_from_right = last_idx - (k - 1 - j) * max_stride
        hi_from_left = (cap - 1) + j * max_stride
        hi_from_right = last_idx - (k - 1 - j) * min_stride
        lo_j = max(lo_from_left, lo_from_right)
        hi_j = min(hi_from_left, hi_from_right)
        if lo_j > hi_j:
            return None
        bounds.append((lo_j, hi_j))

    occupied_set = {(round(float(lo), 3), round(float(hi), 3)) for lo, hi in occupied_tv_channels_mhz}
    open_tv_ranges = [
        (float(lo), float(hi))
        for lo, hi in tv_channels_mhz
        if (round(float(lo), 3), round(float(hi), 3)) not in occupied_set
    ]
    occ_tv_ranges = [
        (float(lo), float(hi))
        for lo, hi in tv_channels_mhz
        if (round(float(lo), 3), round(float(hi), 3)) in occupied_set
    ]

    special_ranges = (
        list(avoid_ranges_mhz)
        + list(prefer_ranges_mhz)
        + list(secondary_prefer_mhz)
        + list(tv_channels_mhz)
    )
    if avoid_cellular:
        special_ranges.extend(DEFAULT_AVOID_CELLULAR_RANGES_MHZ)

    def _candidates_for_layer(lo_j: int, hi_j: int) -> list[int]:
        span_i = hi_j - lo_j
        if span_i <= 120:
            return list(range(lo_j, hi_j + 1))
        step_i = max(1, span_i // 80)
        cand = set(range(lo_j, hi_j + 1, step_i))
        cand.add(lo_j)
        cand.add(hi_j)
        # Include exact grid indices aligned with boundaries AND centers of special/TV intervals
        for r_lo, r_hi in special_ranges:
            mid_mhz = 0.5 * (float(r_lo) + float(r_hi))
            mid_idx = int(np.searchsorted(global_freqs_mhz, mid_mhz))
            for c in (mid_idx + overlap_pts // 2, mid_idx + overlap_pts // 2 - 1, mid_idx + overlap_pts // 2 + 1):
                if lo_j <= c <= hi_j:
                    cand.add(c)
            for target_mhz in (r_lo, r_hi):
                idx = int(np.searchsorted(global_freqs_mhz, target_mhz))
                for offset in (0, overlap_pts, -overlap_pts):
                    for delta in (-2, 0, 2):
                        c = idx + offset + delta
                        if lo_j <= c <= hi_j:
                            cand.add(c)
        return sorted(cand)

    def _join_penalty(end_idx: int) -> tuple[float, float]:
        ov_start_idx = max(0, end_idx - overlap_pts)
        ov_lo = float(global_freqs_mhz[ov_start_idx])
        ov_hi = float(global_freqs_mhz[end_idx])
        ov_mid = 0.5 * (ov_lo + ov_hi)
        avoid_penalty = 0.0
        if avoid_cellular:
            cf = _overlap_fraction(ov_lo, ov_hi, DEFAULT_AVOID_CELLULAR_RANGES_MHZ)
            if cf > 0.0:
                avoid_penalty += 200.0 + 1000.0 * cf
        af = _overlap_fraction(ov_lo, ov_hi, avoid_ranges_mhz)
        if af > 0.0:
            avoid_penalty += 25.0 + 120.0 * af

        pref_bonus = 0.0
        if tv_channels_mhz:
            # Smart TV-channel join placement:
            # 1) Strongly prefer overlaps fully inside occupied TV channels (centered).
            # 2) Avoid open (unoccupied) TV channels used for wireless mic coordination.
            # 3) If forced into an open TV channel, prefer the channel center.
            best_occ_score = 0.0
            for ch_lo, ch_hi in occ_tv_ranges:
                frac = _overlap_fraction(ov_lo, ov_hi, ((ch_lo, ch_hi),))
                if frac > 0.0:
                    ch_mid = 0.5 * (ch_lo + ch_hi)
                    ch_half = max(0.5, 0.5 * (ch_hi - ch_lo))
                    center_prox = max(0.0, 1.0 - abs(ov_mid - ch_mid) / ch_half)
                    full_bonus = 18.0 if (ov_lo >= ch_lo and ov_hi <= ch_hi) else 0.0
                    score = 35.0 * frac + full_bonus + 8.0 * center_prox
                    if score > best_occ_score:
                        best_occ_score = score
            if best_occ_score > 0.0:
                pref_bonus -= best_occ_score

            open_frac = _overlap_fraction(ov_lo, ov_hi, open_tv_ranges)
            if open_frac > 0.0:
                # If no occupied channel was used, avoid open coordination spectrum strongly
                avoid_penalty += 45.0 + 160.0 * open_frac
                # Tie-break toward channel center if forced inside an open TV channel
                for ch_lo, ch_hi in open_tv_ranges:
                    if ov_lo >= ch_lo and ov_hi <= ch_hi:
                        ch_mid = 0.5 * (ch_lo + ch_hi)
                        ch_half = max(0.5, 0.5 * (ch_hi - ch_lo))
                        center_prox = max(0.0, 1.0 - abs(ov_mid - ch_mid) / ch_half)
                        pref_bonus -= 6.0 * center_prox
                        break
            elif best_occ_score == 0.0 and not prefer_ranges_mhz:
                # No TV channel overlap at all
                pref_bonus += 5.0

        pf = _overlap_fraction(ov_lo, ov_hi, prefer_ranges_mhz)
        if pf > 0.0:
            pref_bonus -= 15.0 * pf
        elif secondary_prefer_mhz:
            sf = _overlap_fraction(ov_lo, ov_hi, secondary_prefer_mhz)
            if sf > 0.0:
                pref_bonus -= 4.0 * sf
        return avoid_penalty, pref_bonus

    layers_cand = [_candidates_for_layer(lo_j, hi_j) for lo_j, hi_j in bounds]

    # Forward DP: dp[j] maps end_idx -> (total_cost, hard_avoid_cost, prev_end_idx)
    dp: list[dict[int, tuple[float, float, int | None]]] = []

    layer0: dict[int, tuple[float, float, int | None]] = {}
    for e0 in layers_cand[0]:
        seg_len = e0 + 1
        avoid_c, bonus_c = _join_penalty(e0)
        balance_c = 0.05 * ((seg_len - ideal_seg_len) / cap) ** 2
        layer0[e0] = (avoid_c + bonus_c + balance_c, avoid_c, None)
    dp.append(layer0)

    for j in range(1, k - 1):
        prev_layer = dp[j - 1]
        cur_layer: dict[int, tuple[float, float, int | None]] = {}
        for ej in layers_cand[j]:
            avoid_c, bonus_c = _join_penalty(ej)
            best_cost = math.inf
            best_avoid = math.inf
            best_prev: int | None = None
            for prev_e, (prev_cost, prev_avoid, _) in prev_layer.items():
                stride = ej - prev_e
                if stride < min_stride or stride > max_stride:
                    continue
                seg_len = stride + overlap_pts + 1
                balance_c = 0.05 * ((seg_len - ideal_seg_len) / cap) ** 2
                total_c = prev_cost + avoid_c + bonus_c + balance_c
                if total_c < best_cost:
                    best_cost = total_c
                    best_avoid = prev_avoid + avoid_c
                    best_prev = prev_e
            if best_prev is not None:
                cur_layer[ej] = (best_cost, best_avoid, best_prev)
        if not cur_layer:
            return None
        dp.append(cur_layer)

    # Connect final segment (end index = last_idx)
    best_final_cost = math.inf
    best_final_avoid = math.inf
    best_last_e: int | None = None
    for prev_e, (prev_cost, prev_avoid, _) in dp[-1].items():
        stride = last_idx - prev_e
        if stride < min_stride or stride > max_stride:
            continue
        seg_len = stride + overlap_pts
        balance_c = 0.05 * ((seg_len - ideal_seg_len) / cap) ** 2
        total_c = prev_cost + balance_c
        if total_c < best_final_cost:
            best_final_cost = total_c
            best_final_avoid = prev_avoid
            best_last_e = prev_e

    if best_last_e is None:
        return None

    endpoints: list[int] = []
    cur: int | None = best_last_e
    for j in range(k - 2, -1, -1):
        assert cur is not None
        endpoints.append(cur)
        cur = dp[j][cur][2]
    endpoints.reverse()
    return endpoints, best_final_avoid


def plan_segments(
    start_hz: int,
    stop_hz: int,
    points: int,
    *,
    max_points_per_segment: int = DEFAULT_SEGMENT_SIZE,
    overlap_hz: float = DEFAULT_OVERLAP_HZ,
    avoid_ranges_mhz: Sequence[tuple[float, float]] = (),
    prefer_ranges_mhz: Sequence[tuple[float, float]] = DEFAULT_PREFER_QUIET_RANGES_MHZ,
    avoid_cellular: bool = True,
    tv_channels_mhz: Sequence[tuple[float, float]] = (),
    occupied_tv_channels_mhz: Sequence[tuple[float, float]] = (),
) -> list[SegmentSpec]:
    """Split `[start_hz, stop_hz]` (`points`) into grid-aligned overlapping segments.

    Allows shorter segments (`<= max_points_per_segment`) so adjacent joins steer away
    from `617–652` / `663–698` MHz cellular blocks and any `avoid_ranges_mhz` (such as
    local Public Safety T-Band channels), preferring quiet windows (`608–614`,
    `652–663` MHz). Every endpoint lands strictly on `global_freqs[idx]`.
    """
    if points <= 1:
        raise ValueError(f"points must be >= 2, got {points}")
    cap = max(51, int(max_points_per_segment))
    global_freqs = np.linspace(float(start_hz), float(stop_hz), int(points), dtype=np.float64)

    if points <= cap:
        return [
            SegmentSpec(
                index=0,
                start_hz=int(round(global_freqs[0])),
                stop_hz=int(round(global_freqs[-1])),
                points=int(points),
                global_start_idx=0,
                global_end_idx=int(points) - 1,
            )
        ]

    global_freqs_mhz = global_freqs / 1e6
    step_hz = (float(stop_hz) - float(start_hz)) / float(points - 1)
    # Overlap ~2 MHz, bounded to at least 4 points and at most 1/3 of a segment
    overlap_pts = int(round(max(0.0, float(overlap_hz)) / max(1.0, step_hz)))
    overlap_pts = max(4, min(cap // 3, overlap_pts))
    max_stride = max(1, cap - overlap_pts - 1)
    min_seg_pts = min(cap, max(51, overlap_pts + 10))

    min_k = 1 + math.ceil((points - cap) / max_stride)
    sec_prefer = (
        DEFAULT_SECONDARY_QUIET_RANGES_MHZ
        if prefer_ranges_mhz == DEFAULT_PREFER_QUIET_RANGES_MHZ
        else ()
    )

    best_sol = _solve_segment_endpoints_dp(
        global_freqs_mhz,
        points,
        cap,
        overlap_pts,
        min_k,
        min_seg_pts,
        avoid_cellular=avoid_cellular,
        avoid_ranges_mhz=avoid_ranges_mhz,
        prefer_ranges_mhz=prefer_ranges_mhz,
        secondary_prefer_mhz=sec_prefer,
        tv_channels_mhz=tv_channels_mhz,
        occupied_tv_channels_mhz=occupied_tv_channels_mhz,
    )

    # Only add 1 extra segment if min_k could not avoid cellular/T-Band/open TV and min_k+1 removes it
    if best_sol is not None and best_sol[1] > 0.0:
        alt_sol = _solve_segment_endpoints_dp(
            global_freqs_mhz,
            points,
            cap,
            overlap_pts,
            min_k + 1,
            min_seg_pts,
            avoid_cellular=avoid_cellular,
            avoid_ranges_mhz=avoid_ranges_mhz,
            prefer_ranges_mhz=prefer_ranges_mhz,
            secondary_prefer_mhz=sec_prefer,
            tv_channels_mhz=tv_channels_mhz,
            occupied_tv_channels_mhz=occupied_tv_channels_mhz,
        )
        if alt_sol is not None and alt_sol[1] + 15.0 < best_sol[1]:
            best_sol = alt_sol

    if best_sol is not None:
        endpoints = best_sol[0]
        segments: list[SegmentSpec] = []
        all_ends = [*endpoints, points - 1]
        cur_start = 0
        for seg_idx, end_idx in enumerate(all_ends):
            segments.append(
                SegmentSpec(
                    index=seg_idx,
                    start_hz=int(round(global_freqs[cur_start])),
                    stop_hz=int(round(global_freqs[end_idx])),
                    points=end_idx - cur_start + 1,
                    global_start_idx=cur_start,
                    global_end_idx=end_idx,
                )
            )
            cur_start = end_idx - overlap_pts
        return segments

    # Defensive greedy fallback if point count falls into an unusual edge case
    segments = []
    start_idx = 0
    seg_idx = 0
    last_global_idx = points - 1
    while start_idx <= last_global_idx:
        end_idx = min(last_global_idx, start_idx + cap - 1)
        if (end_idx - start_idx + 1) < 51 and last_global_idx >= 50:
            start_idx = max(0, end_idx - 50)
        segments.append(
            SegmentSpec(
                index=seg_idx,
                start_hz=int(round(global_freqs[start_idx])),
                stop_hz=int(round(global_freqs[end_idx])),
                points=end_idx - start_idx + 1,
                global_start_idx=start_idx,
                global_end_idx=end_idx,
            )
        )
        if end_idx >= last_global_idx:
            break
        start_idx = end_idx - overlap_pts
        seg_idx += 1
    return segments


def planned_join_ranges_mhz(segments: Sequence[SegmentSpec]) -> list[tuple[float, float]]:
    """Return `(overlap_start_mhz, overlap_stop_mhz)` for each planned segment join."""
    joins: list[tuple[float, float]] = []
    for i in range(len(segments) - 1):
        left = segments[i]
        right = segments[i + 1]
        joins.append((round(right.start_hz / 1e6, 3), round(left.stop_hz / 1e6, 3)))
    return joins


def compute_overlap_baseline_diff_db(
    amps_left: np.ndarray,
    amps_right: np.ndarray,
    *,
    sweep_floor_dbm: float | None = None,
    near_floor_margin_db: float = DEFAULT_NEAR_FLOOR_MARGIN_DB,
    min_near_floor_points: int = DEFAULT_MIN_NEAR_FLOOR_POINTS,
    min_near_floor_fraction: float = DEFAULT_MIN_NEAR_FLOOR_FRACTION,
    carrier_margin_db: float = 6.0,
) -> tuple[float, int, bool]:
    """Compare signed median levels (`left - right`) across an overlap, using near-floor points.

    When `sweep_floor_dbm` is provided, only overlap points where at least one side lies within
    `sweep_floor_dbm + near_floor_margin_db` (+10 dB by default) qualify as near-floor points.
    If fewer than `min_near_floor_points` (3) OR fewer than `min_near_floor_fraction` (25%)
    of overlap points qualify (e.g., overlap is inside a wideband occupied signal), the boundary
    sample is marked `inconclusive=True`.

    Returns `(signed_diff_db, near_floor_points_used, inconclusive)`.
    """
    a = np.asarray(amps_left, dtype=np.float64)
    b = np.asarray(amps_right, dtype=np.float64)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0, 0, True

    finite_mask = np.isfinite(a) & np.isfinite(b)
    a = a[finite_mask]
    b = b[finite_mask]
    if a.size == 0:
        raise ProtocolError("Segment overlap contains no finite amplitude readings.")

    if sweep_floor_dbm is not None:
        floor_cutoff = float(sweep_floor_dbm) + float(near_floor_margin_db)
        near_floor = np.minimum(a, b) <= floor_cutoff
        n_floor = int(np.count_nonzero(near_floor))
        if n_floor < min_near_floor_points or (n_floor / float(a.size)) < min_near_floor_fraction:
            return 0.0, n_floor, True
        a_pool = a[near_floor]
        b_pool = b[near_floor]
    else:
        a_pool = a
        b_pool = b

    # Also filter narrowband bursts sitting atop near-floor pools
    base_a = float(np.percentile(a_pool, 40))
    base_b = float(np.percentile(b_pool, 40))
    non_carrier = (a_pool <= base_a + carrier_margin_db) & (b_pool <= base_b + carrier_margin_db)

    if int(np.count_nonzero(non_carrier)) >= max(3, a_pool.size // 4):
        a_use = a_pool[non_carrier]
        b_use = b_pool[non_carrier]
    else:
        a_use = a_pool
        b_use = b_pool

    signed_diff = float(np.median(a_use) - np.median(b_use))
    return round(signed_diff, 3), int(a_use.size), False


def stitch_segments(
    start_hz: int,
    stop_hz: int,
    total_points: int,
    segments: list[SegmentSpec],
    segment_amplitudes: list[np.ndarray],
    *,
    max_diff_db: float = DEFAULT_OVERLAP_MAX_DIFF_DB,
) -> StitchResult:
    """Stitch single-pass segment amplitudes onto the exact global grid and measure overlaps."""
    if len(segments) != len(segment_amplitudes) or not segments:
        raise ValueError("segments and segment_amplitudes must be non-empty and equal length.")

    global_freqs = np.linspace(float(start_hz), float(stop_hz), int(total_points), dtype=np.float64)
    stitched = np.full(int(total_points), np.nan, dtype=np.float64)

    for spec, amps in zip(segments, segment_amplitudes, strict=True):
        arr = np.asarray(amps, dtype=np.float64)
        if arr.size != spec.points:
            raise ProtocolError(
                f"Segment {spec.index} expected {spec.points} points, got {arr.size}."
            )
        if not np.all(np.isfinite(arr)):
            raise ProtocolError(f"Segment {spec.index} contains non-numeric (NaN/Inf) readings.")

    # Assemble full trace first so overlap near-floor check can use the full-sweep noise floor
    stitched[segments[0].global_start_idx : segments[0].global_end_idx + 1] = segment_amplitudes[0]
    for i in range(len(segments) - 1):
        left_spec = segments[i]
        right_spec = segments[i + 1]
        right_amps = np.asarray(segment_amplitudes[i + 1], dtype=np.float64)
        ov_start = max(left_spec.global_start_idx, right_spec.global_start_idx)
        ov_end = min(left_spec.global_end_idx, right_spec.global_end_idx)
        if ov_end >= ov_start:
            mid = (ov_start + ov_end) // 2 + 1
            r_offset = mid - right_spec.global_start_idx
            stitched[mid : right_spec.global_end_idx + 1] = right_amps[r_offset:]
        else:
            stitched[right_spec.global_start_idx : right_spec.global_end_idx + 1] = right_amps

    if not np.all(np.isfinite(stitched)):
        raise ProtocolError("Stitched sweep contains missing/NaN points.")

    sweep_floor_dbm = float(np.percentile(stitched, 15))
    boundaries: list[BoundaryComparison] = []
    warnings: list[str] = []
    worst_diff = 0.0

    for i in range(len(segments) - 1):
        left_spec = segments[i]
        right_spec = segments[i + 1]
        left_amps = np.asarray(segment_amplitudes[i], dtype=np.float64)
        right_amps = np.asarray(segment_amplitudes[i + 1], dtype=np.float64)

        ov_start = max(left_spec.global_start_idx, right_spec.global_start_idx)
        ov_end = min(left_spec.global_end_idx, right_spec.global_end_idx)

        if ov_end >= ov_start:
            l_slice = left_amps[ov_start - left_spec.global_start_idx : ov_end - left_spec.global_start_idx + 1]
            r_slice = right_amps[ov_start - right_spec.global_start_idx : ov_end - right_spec.global_start_idx + 1]
            signed_diff_db, n_used, inconclusive = compute_overlap_baseline_diff_db(
                l_slice,
                r_slice,
                sweep_floor_dbm=sweep_floor_dbm,
            )
            abs_diff = abs(signed_diff_db)
            if not inconclusive:
                worst_diff = max(worst_diff, abs_diff)
            exceeded = (not inconclusive) and (abs_diff > max_diff_db)

            ov_lo_mhz = float(global_freqs[ov_start]) / 1e6
            ov_hi_mhz = float(global_freqs[ov_end]) / 1e6
            boundaries.append(
                BoundaryComparison(
                    left_segment_index=left_spec.index,
                    right_segment_index=right_spec.index,
                    overlap_start_mhz=ov_lo_mhz,
                    overlap_stop_mhz=ov_hi_mhz,
                    overlap_points=ov_end - ov_start + 1,
                    baseline_points_used=n_used,
                    signed_diff_db=signed_diff_db,
                    median_diff_db=round(abs_diff, 3),
                    exceeded_threshold=exceeded,
                    inconclusive=inconclusive,
                )
            )
            if exceeded:
                warnings.append(
                    f"Segment {left_spec.index + 1}→{right_spec.index + 1} "
                    f"({ov_lo_mhz:.2f}–{ov_hi_mhz:.2f} MHz) single-pass Δ={signed_diff_db:+.1f} dB"
                )

    return StitchResult(
        frequencies_hz=global_freqs,
        amplitudes_dbm=stitched,
        segment_count=len(segments),
        overlap_max_diff_db=round(worst_diff, 3),
        boundaries=tuple(boundaries),
        warnings=tuple(warnings),
    )


def evaluate_boundary_passes(
    diffs_db: Sequence[float | None],
    *,
    threshold_db: float = DEFAULT_OVERLAP_MAX_DIFF_DB,
    min_conclusive_passes: int = DEFAULT_MIN_CONCLUSIVE_PASSES,
    consistency_ratio: float = DEFAULT_FAIL_CONSISTENCY_RATIO,
) -> tuple[BoundaryStatus, float | None, int]:
    """Judge one segment boundary across passes using the directional consistency rule.

    - `INCONCLUSIVE`: 0 conclusive passes (all passes had insufficient near-floor points).
    - `PROVISIONAL`: 1 or 2 conclusive passes (need >= 3 passes).
    - `FAIL`: >= 3 conclusive passes AND >= 80% exceed `threshold_db` in the same direction
      (either all `> +threshold_db` or all `< -threshold_db`).
    - `INCONSISTENT`: >= 3 conclusive passes, not FAIL, and either `abs(median) > threshold_db`
      or at least half the passes exceed `threshold_db` in either direction.
    - `PASS`: >= 3 conclusive passes and none of the fail/inconsistent criteria are met.

    Returns `(status, median_signed_diff_db, same_direction_exceed_count)`.
    """
    conclusive = [float(d) for d in diffs_db if d is not None]
    n = len(conclusive)
    if n == 0:
        return BoundaryStatus.INCONCLUSIVE, None, 0

    med_signed = round(float(np.median(conclusive)), 3)
    pos_exceed = sum(1 for d in conclusive if d > threshold_db)
    neg_exceed = sum(1 for d in conclusive if d < -threshold_db)
    same_dir = max(pos_exceed, neg_exceed)
    any_dir = pos_exceed + neg_exceed

    if n < min_conclusive_passes:
        return BoundaryStatus.PROVISIONAL, med_signed, same_dir
    if (same_dir / float(n)) >= (consistency_ratio - 1e-12):
        return BoundaryStatus.FAIL, med_signed, same_dir
    if abs(med_signed) > threshold_db or (any_dir * 2 >= n):
        return BoundaryStatus.INCONSISTENT, med_signed, same_dir
    return BoundaryStatus.PASS, med_signed, same_dir


def evaluate_session_overlaps(
    sweeps: Sequence[Sweep],
    *,
    threshold_db: float = DEFAULT_OVERLAP_MAX_DIFF_DB,
    min_conclusive_passes: int = DEFAULT_MIN_CONCLUSIVE_PASSES,
    consistency_ratio: float = DEFAULT_FAIL_CONSISTENCY_RATIO,
) -> list[SessionBoundarySummary]:
    """Aggregate structured overlap boundary measurements across all passes in a session."""
    grouped: dict[tuple[int, int], list[OverlapBoundaryRecord]] = defaultdict(list)
    for sw in sweeps:
        for b in sw.overlap_boundaries:
            grouped[(b.left_segment_index, b.right_segment_index)].append(b)

    summaries: list[SessionBoundarySummary] = []
    for (left_idx, right_idx) in sorted(grouped):
        recs = grouped[(left_idx, right_idx)]
        pass_diffs = tuple(None if r.inconclusive else r.signed_diff_db for r in recs)
        conclusive_count = sum(1 for d in pass_diffs if d is not None)
        inconclusive_count = len(pass_diffs) - conclusive_count
        status, med_signed, same_dir = evaluate_boundary_passes(
            pass_diffs,
            threshold_db=threshold_db,
            min_conclusive_passes=min_conclusive_passes,
            consistency_ratio=consistency_ratio,
        )

        ov_lo = recs[-1].overlap_start_mhz
        ov_hi = recs[-1].overlap_stop_mhz
        diff_parts = ["inc" if d is None else f"{d:+.1f}" for d in pass_diffs]
        diffs_str = ", ".join(diff_parts)
        med_str = "--" if med_signed is None else f"{med_signed:+.1f} dB"

        if status == BoundaryStatus.FAIL:
            status_text = (
                f"FAIL ({same_dir}/{conclusive_count} passes exceeded {threshold_db:.1f} dB same side)"
            )
        elif status == BoundaryStatus.INCONSISTENT:
            any_exceed = sum(1 for d in pass_diffs if d is not None and abs(d) > threshold_db)
            status_text = (
                f"INCONSISTENT ({any_exceed}/{conclusive_count} passes exceeded {threshold_db:.1f} dB, median {med_str})"
            )
        elif status == BoundaryStatus.PROVISIONAL:
            status_text = (
                f"PROVISIONAL ({conclusive_count}/{min_conclusive_passes} conclusive passes; record longer)"
            )
        elif status == BoundaryStatus.INCONCLUSIVE:
            status_text = "INCONCLUSIVE (no near-floor points; occupied by wideband signal)"
        else:
            status_text = "PASS"

        summary = (
            f"Seg {left_idx + 1}→{right_idx + 1} ({ov_lo:.2f}–{ov_hi:.2f} MHz): "
            f"[{diffs_str}] | median {med_str} | {status_text}"
        )
        summaries.append(
            SessionBoundarySummary(
                left_segment_index=left_idx,
                right_segment_index=right_idx,
                overlap_start_mhz=ov_lo,
                overlap_stop_mhz=ov_hi,
                total_passes=len(recs),
                conclusive_passes=conclusive_count,
                inconclusive_passes=inconclusive_count,
                pass_diffs_db=pass_diffs,
                median_signed_diff_db=med_signed,
                same_direction_exceed_count=same_dir,
                status=status,
                summary=summary,
            )
        )
    return summaries


def evaluate_segment_size_agreement(
    freqs_single_hz: np.ndarray,
    amps_single_dbm: np.ndarray,
    freqs_seg_hz: np.ndarray,
    amps_seg_dbm: np.ndarray,
    *,
    segment_size: int = 450,
    tolerance_db: float = 1.0,
) -> SegmentSizeComparison:
    """Compare one large sweep (e.g. 900 pts) vs. segmented sweeps (e.g. 2x450 pts) over the same span."""
    if freqs_single_hz.shape == freqs_seg_hz.shape and np.allclose(
        freqs_single_hz, freqs_seg_hz, rtol=0.0, atol=5.0
    ):
        aligned_seg = amps_seg_dbm
    else:
        aligned_seg = np.interp(freqs_single_hz, freqs_seg_hz, amps_seg_dbm)

    signed_diff, _, _ = compute_overlap_baseline_diff_db(amps_single_dbm, aligned_seg)
    median_diff = abs(signed_diff)
    peak_diff = abs(float(np.max(amps_single_dbm) - np.max(aligned_seg)))
    rms_diff = float(np.sqrt(np.mean(np.square(amps_single_dbm - aligned_seg))))
    ok = median_diff <= tolerance_db and peak_diff <= (tolerance_db + 1.5)

    verdict = (
        f"PASS (within ~{tolerance_db:.1f} dB). Safe to use {amps_single_dbm.size}-pt segments for faster scans."
        if ok
        else f"DIFFERENCE > {tolerance_db:.1f} dB. Keep segment size at {segment_size}."
    )
    return SegmentSizeComparison(
        span_start_mhz=float(freqs_single_hz[0]) / 1e6,
        span_stop_mhz=float(freqs_single_hz[-1]) / 1e6,
        single_points=int(amps_single_dbm.size),
        segment_size=int(segment_size),
        median_diff_db=round(median_diff, 2),
        peak_diff_db=round(peak_diff, 2),
        rms_diff_db=round(rms_diff, 2),
        within_1db=ok,
        summary=(
            f"Empirical {amps_single_dbm.size}-pt vs {segment_size}-pt segmented test "
            f"({freqs_single_hz[0]/1e6:.1f}–{freqs_single_hz[-1]/1e6:.1f} MHz):\n"
            f"• Baseline median diff: {median_diff:.2f} dB\n"
            f"• Peak diff: {peak_diff:.2f} dB\n"
            f"• RMS diff: {rms_diff:.2f} dB\n"
            f"→ {verdict}"
        ),
    )
