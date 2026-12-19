"""RF Explorer hardware-fault and signal-integrity checks (pure functions).

Detects three characteristic RF Explorer failure modes:
1. Pinned rails at 0.0 dBm (overload) or -127.5 dBm (underflow).
2. 8-bit unsigned/signed wraparound when signals exceed 0 dBm.
3. Repeating fixed-grid baseline block offsets (e.g. every 16.38 MHz).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from clean_sweep.channel_plans import ChannelGrid

PINNED_HIGH_DBM = 0.0
PINNED_LOW_DBM = -127.5
RAIL_TOLERANCE_DB = 0.05


@dataclass(frozen=True)
class IntegrityFinding:
    """One pure-function integrity finding (converted to SanityIssue by export_wwb)."""

    code: str
    priority: int
    title: str
    detail: str
    label: str
    summary: str


def check_rfe_pinned_rails(
    freqs_hz: np.ndarray,
    raw_amps_dbm: np.ndarray,
) -> IntegrityFinding | None:
    """Flag readings pinned at exactly 0.0 dBm (overload) or -127.5 dBm (underflow)."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    amps = np.asarray(raw_amps_dbm, dtype=np.float64)
    if freqs.size == 0 or amps.size == 0:
        return None

    high_mask = np.abs(amps - PINNED_HIGH_DBM) <= RAIL_TOLERANCE_DB
    low_mask = amps <= (PINNED_LOW_DBM + RAIL_TOLERANCE_DB)
    high_count = int(np.sum(high_mask))
    low_count = int(np.sum(low_mask))
    if high_count == 0 and low_count == 0:
        return None

    parts: list[str] = []
    if high_count > 0:
        first_mhz = float(freqs[np.flatnonzero(high_mask)[0]]) / 1e6
        parts.append(f"{high_count} point(s) pinned at 0.0 dBm overload rail (e.g. {first_mhz:.2f} MHz)")
    if low_count > 0:
        first_mhz = float(freqs[np.flatnonzero(low_mask)[0]]) / 1e6
        parts.append(f"{low_count} point(s) pinned at -127.5 dBm underflow rail (e.g. {first_mhz:.2f} MHz)")

    summary = "; ".join(parts) + "."
    return IntegrityFinding(
        code="rfe_pinned_rails",
        priority=0,
        title="Readings pinned at rail (overload or underflow)",
        detail=(
            f"{summary} Readings at 0.0 or -127.5 dBm indicate saturation or underflow "
            "at the analyzer front end. Add attenuation or check hardware before trusting levels."
        ),
        label="Rail limits",
        summary=summary,
    )


def check_rfe_wraparound(
    freqs_hz: np.ndarray,
    raw_amps_dbm: np.ndarray,
    *,
    window_size: int = 21,
) -> IntegrityFinding | None:
    """Detect 8-bit wraparound above 0 dBm by comparing unsigned vs. signed variability.

    In RF Explorer's `-raw_u8 / 2.0` dBm format, a real signal slightly above 0 dBm
    (e.g. +1.5 dBm) wraps around to byte values near 253 (-126.5 dBm). Over a sliding
    window spanning that seam, re-interpreting bytes as signed two's-complement makes
    the trace dramatically smoother than unsigned decoding.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    amps = np.asarray(raw_amps_dbm, dtype=np.float64)
    n = amps.size
    if n < 5 or freqs.size != n:
        return None

    win = max(5, min(int(window_size), n))
    raw_u8 = np.clip(np.round(-2.0 * amps), 0, 255).astype(np.int16)
    unsigned_dbm = -0.5 * raw_u8.astype(np.float64)
    signed_raw = np.where(raw_u8 >= 128, raw_u8 - 256, raw_u8).astype(np.float64)
    signed_dbm = -0.5 * signed_raw

    # Sliding-window total variation: sum of |delta| across adjacent samples in each window
    u_diff = np.abs(np.diff(unsigned_dbm))
    s_diff = np.abs(np.diff(signed_dbm))
    diff_win = win - 1
    u_csum = np.concatenate(([0.0], np.cumsum(u_diff)))
    s_csum = np.concatenate(([0.0], np.cumsum(s_diff)))
    u_tv = u_csum[diff_win:] - u_csum[:-diff_win]
    s_tv = s_csum[diff_win:] - s_csum[:-diff_win]

    # Fast check for points on both sides of the 0 / -127.5 seam
    near_zero = (raw_u8 <= 20).astype(np.int32)
    near_wrap = (raw_u8 >= 235).astype(np.int32)
    nz_csum = np.concatenate(([0], np.cumsum(near_zero)))
    nw_csum = np.concatenate(([0], np.cumsum(near_wrap)))
    nz_cnt = nz_csum[win:] - nz_csum[:-win]
    nw_cnt = nw_csum[win:] - nw_csum[:-win]

    flagged = (
        (nz_cnt >= 1)
        & (nw_cnt >= 1)
        & ((u_tv - s_tv) >= 60.0)
        & (s_tv <= 0.55 * u_tv)
    )
    if not np.any(flagged):
        return None

    hits = np.flatnonzero(flagged)
    improvement = u_tv[hits] - s_tv[hits]
    best_win = int(hits[int(np.argmax(improvement))])
    center_idx = min(n - 1, best_win + win // 2)
    center_mhz = float(freqs[center_idx]) / 1e6
    return IntegrityFinding(
        code="rfe_wraparound",
        priority=0,
        title="Levels above 0 dBm likely wrapped around.",
        detail=(
            f"Levels above 0 dBm likely wrapped around. Near {center_mhz:.2f} MHz, "
            f"the trace jumped repeatedly between 0 dBm and -127.5 dBm (signed total variation "
            f"{s_tv[best_win]:.1f} dB vs. unsigned {u_tv[best_win]:.1f} dB). "
            "Add external attenuation or check the RF Explorer front end."
        ),
        label="Wraparound",
        summary=f"Levels above 0 dBm likely wrapped around (near {center_mhz:.2f} MHz).",
    )


def _find_repeating_step_period(
    step_freqs_mhz: Sequence[float],
    *,
    min_period_mhz: float = 4.0,
    max_period_mhz: float = 40.0,
    tolerance_mhz: float = 0.65,
) -> tuple[float, list[float], float] | None:
    """Search for a fixed grid period where >= 3 step frequencies align on distinct multiples."""
    pts = sorted(float(f) for f in step_freqs_mhz)
    if len(pts) < 3:
        return None

    best_score: tuple[int, float, float, float] | None = None
    best_result: tuple[float, list[float], float] | None = None

    periods = np.arange(min_period_mhz, max_period_mhz + 0.001, 0.02)
    pts_arr = np.asarray(pts, dtype=np.float64)

    for p in periods:
        period = float(p)
        for anchor in pts:
            offsets = (pts_arr - anchor) / period
            multiples = np.round(offsets).astype(np.int64)
            residuals = np.abs(pts_arr - (anchor + multiples * period))
            mask = residuals <= tolerance_mhz
            matched_mults = multiples[mask]
            unique_mults = np.unique(matched_mults)
            if unique_mults.size < 3:
                continue
            mult_span = int(unique_mults[-1] - unique_mults[0]) + 1
            density = float(unique_mults.size) / float(max(1, mult_span))
            if density < 0.5:
                continue
            avg_res = float(np.mean(residuals[mask]))
            # Prefer more matched steps, higher density (fundamental over subharmonics),
            # tighter alignment residual, and larger period when residuals tie.
            score = (int(unique_mults.size), round(density, 2), -round(avg_res, 2), round(period, 2))
            if best_score is None or score > best_score:
                best_score = score
                matched_freqs = [float(pts_arr[i]) for i in np.flatnonzero(mask)]
                best_result = (period, matched_freqs, avg_res)

    return best_result


def check_rfe_block_offsets(
    freqs_hz: np.ndarray,
    amps_dbm: np.ndarray,
    *,
    known_edges_mhz: Sequence[float] | None = None,
    channel_grids: Sequence[ChannelGrid] | None = None,
    step_detector: Callable[..., list[tuple[float, float]]] | None = None,
) -> IntegrityFinding | None:
    """Detect repeating baseline level steps on a fixed grid (e.g. every 16.38 MHz)."""
    if freqs_hz.size < 24 or amps_dbm.size != freqs_hz.size:
        return None
    if step_detector is None:
        return None

    steps = step_detector(
        freqs_hz,
        amps_dbm,
        jump_threshold_db=3.0,
        known_edges_mhz=known_edges_mhz,
        channel_grids=channel_grids,
    )
    if len(steps) < 3:
        return None

    match = _find_repeating_step_period([f for f, _ in steps])
    if match is None:
        return None

    period_mhz, matched_freqs, avg_res = match
    freq_list = ", ".join(f"{f:.2f}" for f in matched_freqs[:5])
    more = f" (+{len(matched_freqs) - 5} more)" if len(matched_freqs) > 5 else ""
    summary = (
        f"Repeating block offsets near every {period_mhz:.2f} MHz "
        f"({len(matched_freqs)} steps: {freq_list}{more} MHz)."
    )
    return IntegrityFinding(
        code="rfe_block_offsets",
        priority=1,
        title="Repeating block offsets, possible hardware fault.",
        detail=(
            f"Repeating block offsets, possible hardware fault. Detected {len(matched_freqs)} "
            f"persistent baseline steps spaced about every {period_mhz:.2f} MHz "
            f"(avg alignment error {avg_res:.2f} MHz) at {freq_list}{more} MHz, "
            "not aligned to known band edges."
        ),
        label="Block offsets",
        summary=summary,
    )


def run_rfe_integrity_checks(
    freqs_hz: np.ndarray,
    amps_dbm: np.ndarray,
    *,
    cable_offset_db: float = 0.0,
    known_edges_mhz: Sequence[float] | None = None,
    channel_grids: Sequence[ChannelGrid] | None = None,
    step_detector: Callable[..., list[tuple[float, float]]] | None = None,
) -> list[IntegrityFinding]:
    """Run all three RF Explorer integrity checks and return any findings."""
    raw_amps = np.asarray(amps_dbm, dtype=np.float64) - float(cable_offset_db)
    findings: list[IntegrityFinding] = []
    for finding in (
        check_rfe_pinned_rails(freqs_hz, raw_amps),
        check_rfe_wraparound(freqs_hz, raw_amps),
        check_rfe_block_offsets(
            freqs_hz,
            amps_dbm,
            known_edges_mhz=known_edges_mhz,
            channel_grids=channel_grids,
            step_detector=step_detector,
        ),
    ):
        if finding is not None:
            findings.append(finding)
    return findings
