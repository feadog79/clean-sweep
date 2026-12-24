"""Compare an active scan against a known-good reference scan of the same antenna feed.

Serves as the verification path for analyzers without a built-in CAL output
(such as RF Explorer). Detects US TV channels present in both scans, computes
per-channel level offsets, median offset, spread, and frequency misalignment
via normalized cross-correlation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pedestal_rf.export_wwb import AggregationMode, aggregate_sweeps
from pedestal_rf.overlays.bands import tv_channel_to_mhz
from pedestal_rf.recording import iter_session_sweeps

# US TV channels: VHF-Low 2-6, VHF-High 7-13, UHF 14-36
_US_TV_CHANNELS: tuple[int, ...] = tuple(range(2, 37))


@dataclass(frozen=True)
class TVChannelComparison:
    """Level comparison for one active US TV channel present in both scans."""

    channel: int
    start_mhz: float
    stop_mhz: float
    current_dbm: float
    reference_dbm: float
    offset_db: float  # current_dbm - reference_dbm


@dataclass(frozen=True)
class ReferenceComparisonResult:
    """Result of comparing the current trace against a known-good reference scan."""

    matched_channels: tuple[TVChannelComparison, ...]
    median_offset_db: float
    suggested_offset_db: float  # Value to add to current readings to match reference (-median_offset_db)
    spread_db: float
    freq_misalignment_khz: float
    passed: bool
    summary: str


def load_reference_trace(path: str | Path) -> tuple[np.ndarray, np.ndarray, str]:
    """Load a reference scan from `.jsonl`, `.jsonl.gz`, or `.csv`.

    Supports both 2-column headerless Coordination/WWB CSV (`freq_mhz,dBm`) and
    Analysis CSV with header columns (`frequency_hz`/`frequency_mhz` and
    `max_hold_dbm`/`amplitude_dbm`). Returns `(freqs_hz, amps_dbm, source_label)`.
    """
    file_path = Path(path)
    lower = file_path.name.lower()
    if lower.endswith(".jsonl.gz") or lower.endswith(".jsonl"):
        sweeps = list(iter_session_sweeps(file_path))
        if not sweeps:
            raise ValueError(f"Session file {file_path.name} contains no sweeps.")
        freqs, amps = aggregate_sweeps(sweeps, mode=AggregationMode.MAX_HOLD)
        return freqs, amps, f"{file_path.name} (Max Hold, {len(sweeps)} sweeps)"

    text = file_path.read_text(encoding="utf-8", errors="replace")
    rows = [row for row in csv.reader(text.splitlines()) if any(c.strip() for c in row)]
    if not rows:
        raise ValueError(f"CSV file {file_path.name} is empty.")

    first = [c.strip().lower() for c in rows[0]]
    has_header = False
    try:
        float(first[0])
    except ValueError:
        has_header = True

    freqs_hz: list[float] = []
    amps_dbm: list[float] = []
    if has_header:
        header = first
        data_rows = rows[1:]
        freq_hz_idx = header.index("frequency_hz") if "frequency_hz" in header else None
        freq_mhz_idx = header.index("frequency_mhz") if "frequency_mhz" in header else None
        if "max_hold_dbm" in header:
            amp_idx = header.index("max_hold_dbm")
        elif "amplitude_dbm" in header:
            amp_idx = header.index("amplitude_dbm")
        else:
            amp_idx = 1 if len(header) > 1 else 0
        for row in data_rows:
            if len(row) <= amp_idx:
                continue
            try:
                if freq_hz_idx is not None:
                    f_hz = float(row[freq_hz_idx])
                elif freq_mhz_idx is not None:
                    f_hz = float(row[freq_mhz_idx]) * 1e6
                else:
                    f_hz = float(row[0]) * 1e6
                amp = float(row[amp_idx])
            except (ValueError, IndexError):
                continue
            if np.isfinite(f_hz) and np.isfinite(amp):
                freqs_hz.append(f_hz)
                amps_dbm.append(amp)
    else:
        for row in rows:
            if len(row) < 2:
                continue
            try:
                f_mhz = float(row[0])
                amp = float(row[1])
            except ValueError:
                continue
            if np.isfinite(f_mhz) and np.isfinite(amp):
                freqs_hz.append(f_mhz * 1e6)
                amps_dbm.append(amp)

    if len(freqs_hz) < 10:
        raise ValueError(f"CSV file {file_path.name} did not contain enough valid frequency/level rows.")

    f_arr = np.asarray(freqs_hz, dtype=np.float64)
    a_arr = np.asarray(amps_dbm, dtype=np.float64)
    order = np.argsort(f_arr)
    return f_arr[order], a_arr[order], f"{file_path.name} ({a_arr.size} pts)"


def _estimate_freq_misalignment_khz(
    cur_f: np.ndarray,
    cur_a: np.ndarray,
    ref_f: np.ndarray,
    ref_a: np.ndarray,
    *,
    grid_step_hz: float = 25_000.0,
    max_lag_hz: float = 1_500_000.0,
) -> float:
    """Estimate frequency shift (`current - reference`) in kHz via normalized cross-correlation."""
    lo = max(float(cur_f[0]), float(ref_f[0]))
    hi = min(float(cur_f[-1]), float(ref_f[-1]))
    if hi - lo < 6_000_000.0:
        return 0.0

    grid = np.arange(lo, hi + 1.0, grid_step_hz, dtype=np.float64)
    if grid.size < 200:
        return 0.0

    c_interp = np.interp(grid, cur_f, cur_a)
    r_interp = np.interp(grid, ref_f, ref_a)
    c_zero = c_interp - float(np.median(c_interp))
    r_zero = r_interp - float(np.median(r_interp))
    c_std = float(np.std(c_zero))
    r_std = float(np.std(r_zero))
    if c_std < 1e-6 or r_std < 1e-6:
        return 0.0

    max_lag_bins = min(int(round(max_lag_hz / grid_step_hz)), grid.size // 4)
    lags = np.arange(-max_lag_bins, max_lag_bins + 1, dtype=np.int64)
    corrs = np.empty(lags.size, dtype=np.float64)
    n = grid.size
    for idx, lag in enumerate(lags):
        if lag == 0:
            a, b = c_zero, r_zero
        elif lag > 0:
            a, b = c_zero[lag:], r_zero[: n - lag]
        else:
            k = -lag
            a, b = c_zero[: n - k], r_zero[k:]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        corrs[idx] = float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0

    best_i = int(np.argmax(corrs))
    lag_f = float(lags[best_i])
    if 0 < best_i < corrs.size - 1:
        y0, y1, y2 = float(corrs[best_i - 1]), float(corrs[best_i]), float(corrs[best_i + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
            lag_f += delta
    return round(lag_f * grid_step_hz / 1e3, 1)


def compare_with_reference_scan(
    current_freqs_hz: np.ndarray,
    current_amps_dbm: np.ndarray,
    ref_freqs_hz: np.ndarray,
    ref_amps_dbm: np.ndarray,
    *,
    spread_tolerance_db: float = 2.0,
    min_above_floor_db: float = 8.0,
) -> ReferenceComparisonResult:
    """Compare active TV channel levels between the current trace and a reference trace."""
    cf = np.asarray(current_freqs_hz, dtype=np.float64)
    ca = np.asarray(current_amps_dbm, dtype=np.float64)
    rf = np.asarray(ref_freqs_hz, dtype=np.float64)
    ra = np.asarray(ref_amps_dbm, dtype=np.float64)
    if cf.size < 2 or rf.size < 2:
        return ReferenceComparisonResult(
            matched_channels=(),
            median_offset_db=0.0,
            suggested_offset_db=0.0,
            spread_db=0.0,
            freq_misalignment_khz=0.0,
            passed=False,
            summary="Not enough frequency points to compare scans.",
        )

    c_order = np.argsort(cf)
    r_order = np.argsort(rf)
    cf, ca = cf[c_order], ca[c_order]
    rf, ra = rf[r_order], ra[r_order]

    overlap_lo_mhz = max(float(cf[0]), float(rf[0])) / 1e6
    overlap_hi_mhz = min(float(cf[-1]), float(rf[-1])) / 1e6
    if overlap_hi_mhz <= overlap_lo_mhz:
        return ReferenceComparisonResult(
            matched_channels=(),
            median_offset_db=0.0,
            suggested_offset_db=0.0,
            spread_db=0.0,
            freq_misalignment_khz=0.0,
            passed=False,
            summary="The two scans do not overlap in frequency.",
        )

    cur_floor = float(np.percentile(ca, 20))
    ref_floor = float(np.percentile(ra, 20))
    matched: list[TVChannelComparison] = []

    for ch in _US_TV_CHANNELS:
        bounds = tv_channel_to_mhz(ch)
        if bounds is None:
            continue
        ch_lo, ch_hi = bounds
        inner_lo = ch_lo + 0.8
        inner_hi = ch_hi - 0.8
        if inner_lo < overlap_lo_mhz or inner_hi > overlap_hi_mhz:
            continue
        c_mask = (cf >= inner_lo * 1e6) & (cf <= inner_hi * 1e6)
        r_mask = (rf >= inner_lo * 1e6) & (rf <= inner_hi * 1e6)
        if int(np.sum(c_mask)) < 5 or int(np.sum(r_mask)) < 5:
            continue
        c_med = float(np.median(ca[c_mask]))
        r_med = float(np.median(ra[r_mask]))
        if c_med >= cur_floor + min_above_floor_db and r_med >= ref_floor + min_above_floor_db:
            matched.append(
                TVChannelComparison(
                    channel=ch,
                    start_mhz=ch_lo,
                    stop_mhz=ch_hi,
                    current_dbm=round(c_med, 2),
                    reference_dbm=round(r_med, 2),
                    offset_db=round(c_med - r_med, 2),
                )
            )

    freq_shift_khz = _estimate_freq_misalignment_khz(cf, ca, rf, ra)
    if not matched:
        return ReferenceComparisonResult(
            matched_channels=(),
            median_offset_db=0.0,
            suggested_offset_db=0.0,
            spread_db=0.0,
            freq_misalignment_khz=freq_shift_khz,
            passed=False,
            summary=(
                "No active TV channels were detected in both scans "
                f"(estimated frequency shift: {freq_shift_khz:+.1f} kHz)."
            ),
        )

    offsets = np.asarray([m.offset_db for m in matched], dtype=np.float64)
    med_offset = float(np.median(offsets))
    spread = float(np.max(offsets) - np.min(offsets)) if offsets.size >= 2 else 0.0
    passed = spread <= float(spread_tolerance_db)
    verdict = "PASS" if passed else "FAIL"
    ch_note = " (only 1 TV channel matched)" if len(matched) == 1 else ""
    summary = (
        f"{verdict}: Matched {len(matched)} TV channel(s){ch_note}. "
        f"Median offset: {med_offset:+.2f} dB (suggested Offset: {-med_offset:+.2f} dB), "
        f"spread: {spread:.2f} dB (limit {spread_tolerance_db:.1f} dB), "
        f"frequency shift: {freq_shift_khz:+.1f} kHz."
    )
    return ReferenceComparisonResult(
        matched_channels=tuple(matched),
        median_offset_db=round(med_offset, 2),
        suggested_offset_db=round(-med_offset, 2),
        spread_db=round(spread, 2),
        freq_misalignment_khz=freq_shift_khz,
        passed=passed,
        summary=summary,
    )
