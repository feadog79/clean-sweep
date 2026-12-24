"""Signal detection and Signal List CSV exporter."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pedestal_rf.devices.spurs import InternalSpur, match_internal_spur
from pedestal_rf.export_wwb import AggregationMode, aggregate_sweeps
from pedestal_rf.models import Sweep, coerce_enum
from pedestal_rf.overlays.fcc_tv import TvStation
from pedestal_rf.presets import ScanPreset


@dataclass(frozen=True)
class DetectedSignal:
    """Single detected RF signal merged from contiguous above-threshold bins."""

    center_mhz: float
    peak_mhz: float
    peak_dbm: float
    width_khz: float
    channel_label: str
    presence_pct: float | None
    first_seen: str
    last_seen: str
    start_mhz: float
    stop_mhz: float


@dataclass(frozen=True)
class SignalListExportResult:
    """Summary of a completed Signal List CSV export."""

    output_path: Path
    signal_count: int
    sweep_count: int
    aggregation: AggregationMode
    threshold_db: float
    noise_floor_dbm: float
    start_mhz: float
    stop_mhz: float


def _iso_utc(timestamp: float) -> str:
    return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compute_width_10db_khz(
    freqs_hz: np.ndarray,
    amps_dbm: np.ndarray,
    start_idx: int,
    end_idx: int,
    peak_dbm: float,
) -> float:
    """Compute signal width (kHz) at 10 dB below peak with linear skirt interpolation."""
    target = peak_dbm - 10.0
    n = freqs_hz.size
    if n < 2:
        return 0.0

    step_hz = float(np.median(np.diff(freqs_hz))) if n >= 2 else 0.0
    inside = np.where(amps_dbm[start_idx : end_idx + 1] >= target)[0]
    if inside.size == 0:
        return max(0.0, (float(freqs_hz[end_idx]) - float(freqs_hz[start_idx])) / 1e3)

    left_idx = start_idx + int(inside[0])
    right_idx = start_idx + int(inside[-1])

    # Interpolate left skirt outward one bin when it crosses below `target`
    if left_idx > 0 and float(amps_dbm[left_idx - 1]) < target < float(amps_dbm[left_idx]):
        frac = (target - float(amps_dbm[left_idx - 1])) / (
            float(amps_dbm[left_idx]) - float(amps_dbm[left_idx - 1])
        )
        left_hz = float(freqs_hz[left_idx - 1]) + frac * (
            float(freqs_hz[left_idx]) - float(freqs_hz[left_idx - 1])
        )
    else:
        left_hz = float(freqs_hz[left_idx])

    # Interpolate right skirt outward one bin when it crosses below `target`
    if right_idx + 1 < n and float(amps_dbm[right_idx + 1]) < target < float(amps_dbm[right_idx]):
        frac = (float(amps_dbm[right_idx]) - target) / (
            float(amps_dbm[right_idx]) - float(amps_dbm[right_idx + 1])
        )
        right_hz = float(freqs_hz[right_idx]) + frac * (
            float(freqs_hz[right_idx + 1]) - float(freqs_hz[right_idx])
        )
    else:
        right_hz = float(freqs_hz[right_idx])

    width_hz = right_hz - left_hz
    if width_hz <= 0.0:
        width_hz = max(0.0, step_hz)
    return width_hz / 1e3


def detect_signals(
    sweeps: Sequence[Sweep],
    *,
    aggregation: AggregationMode | str = AggregationMode.MAX_HOLD,
    threshold_db: float = 10.0,
    preset: ScanPreset | None = None,
    internal_spurs: Sequence[InternalSpur] = (),
    tv_stations: Sequence[TvStation] = (),
) -> tuple[list[DetectedSignal], float]:
    """Detect signals above `(estimated_noise_floor + threshold_db)` and sort strongest first.

    Returns `(signals, noise_floor_dbm)`. Adjacent runs separated by one bin or less merge
    into one signal. When only one sweep is available, `presence_pct`, `first_seen`, and
    `last_seen` are left blank (`None` / `""`).
    """
    if not sweeps:
        return [], float("-inf")
    agg = coerce_enum(aggregation, AggregationMode)
    freqs_hz, amps_dbm = aggregate_sweeps(sweeps, mode=agg)
    if freqs_hz.size == 0 or amps_dbm.size == 0:
        return [], float("-inf")

    order = np.argsort(freqs_hz)
    freqs_hz = freqs_hz[order]
    amps_dbm = amps_dbm[order]

    noise_floor_dbm = float(np.percentile(amps_dbm, 20))
    cutoff_dbm = noise_floor_dbm + float(threshold_db)
    step_khz = float(np.median(np.diff(freqs_hz))) / 1e3 if freqs_hz.size >= 2 else 100.0

    above_idx = np.where(amps_dbm > cutoff_dbm)[0]
    # Group contiguous above-threshold bins, merging gaps of <= 1 bin
    runs: list[tuple[int, int]] = []
    if above_idx.size > 0:
        run_start = int(above_idx[0])
        run_end = int(above_idx[0])
        for raw_i in above_idx[1:]:
            idx = int(raw_i)
            if idx - run_end <= 2:  # Gap of 0 or 1 bin merges
                run_end = idx
            else:
                runs.append((run_start, run_end))
                run_start = idx
                run_end = idx
        runs.append((run_start, run_end))

    multi_sweep = len(sweeps) > 1
    aligned_sweeps: list[tuple[float, np.ndarray]] = []
    if multi_sweep:
        for sw in sweeps:
            sw_f = np.asarray(sw.frequencies_hz, dtype=np.float64)
            sw_a = np.asarray(sw.amplitudes_dbm, dtype=np.float64)
            if sw_f.shape == freqs_hz.shape and np.allclose(sw_f, freqs_hz, rtol=0.0, atol=1.0):
                aligned_sweeps.append((float(sw.timestamp), sw_a))
            else:
                aligned_sweeps.append((float(sw.timestamp), np.interp(freqs_hz, sw_f, sw_a)))

    signals: list[DetectedSignal] = []
    silent_channels: dict[int, list[TvStation]] = {}
    if tv_stations:
        by_ch: dict[int, list[TvStation]] = {}
        for st in tv_stations:
            by_ch.setdefault(st.rf_channel, []).append(st)
        for ch, group in by_ch.items():
            if all(st.is_silent for st in group):
                silent_channels[ch] = group

    matched_silent_channels: set[int] = set()
    for s_idx, e_idx in runs:
        seg_amps = amps_dbm[s_idx : e_idx + 1]
        local_peak = int(np.argmax(seg_amps))
        peak_idx = s_idx + local_peak
        peak_dbm = float(amps_dbm[peak_idx])
        peak_mhz = float(freqs_hz[peak_idx]) / 1e6
        start_mhz = float(freqs_hz[s_idx]) / 1e6
        stop_mhz = float(freqs_hz[e_idx]) / 1e6
        center_mhz = 0.5 * (start_mhz + stop_mhz)
        width_khz = _compute_width_10db_khz(freqs_hz, amps_dbm, s_idx, e_idx, peak_dbm)

        channel_label = ""
        if internal_spurs and match_internal_spur(peak_mhz, width_khz, step_khz, internal_spurs) is not None:
            channel_label = "likely internal"
        elif preset is not None:
            channel_label = preset.label_for_signal(
                center_mhz=center_mhz,
                peak_mhz=peak_mhz,
                start_mhz=start_mhz,
                stop_mhz=stop_mhz,
                step_khz=step_khz,
            )

        if silent_channels:
            for ch, group in silent_channels.items():
                lo_mhz = group[0].start_mhz
                hi_mhz = group[0].stop_mhz
                if lo_mhz <= peak_mhz <= hi_mhz:
                    matched_silent_channels.add(ch)
                    if "licensed, silent" not in channel_label:
                        if channel_label:
                            channel_label = f"{channel_label} (licensed, silent)"
                        else:
                            channel_label = f"TV {ch} (licensed, silent)"
                    break

        presence_pct: float | None = None
        first_seen = ""
        last_seen = ""
        if multi_sweep and aligned_sweeps:
            hit_times = [
                ts
                for ts, sw_a in aligned_sweeps
                if float(np.max(sw_a[s_idx : e_idx + 1])) > cutoff_dbm
            ]
            presence_pct = (100.0 * len(hit_times)) / float(len(aligned_sweeps))
            if hit_times:
                first_seen = _iso_utc(min(hit_times))
                last_seen = _iso_utc(max(hit_times))

        signals.append(
            DetectedSignal(
                center_mhz=center_mhz,
                peak_mhz=peak_mhz,
                peak_dbm=peak_dbm,
                width_khz=width_khz,
                channel_label=channel_label,
                presence_pct=presence_pct,
                first_seen=first_seen,
                last_seen=last_seen,
                start_mhz=start_mhz,
                stop_mhz=stop_mhz,
            )
        )

    # Include quiet licensed-silent channels inside the scan span so missing carriers are explained
    if silent_channels and freqs_hz.size > 0:
        span_lo_mhz = float(freqs_hz[0]) / 1e6
        span_hi_mhz = float(freqs_hz[-1]) / 1e6
        for ch, group in sorted(silent_channels.items()):
            if ch in matched_silent_channels:
                continue
            ch_lo = group[0].start_mhz
            ch_hi = group[0].stop_mhz
            overlap = min(span_hi_mhz, ch_hi) - max(span_lo_mhz, ch_lo)
            if overlap < 0.5 * (ch_hi - ch_lo):
                continue
            mask = (freqs_hz >= ch_lo * 1e6) & (freqs_hz <= ch_hi * 1e6)
            if not np.any(mask):
                continue
            ch_freqs = freqs_hz[mask]
            ch_amps = amps_dbm[mask]
            pk_i = int(np.argmax(ch_amps))
            calls = ", ".join(sorted({s.call_sign for s in group}))
            signals.append(
                DetectedSignal(
                    center_mhz=0.5 * (ch_lo + ch_hi),
                    peak_mhz=float(ch_freqs[pk_i]) / 1e6,
                    peak_dbm=float(ch_amps[pk_i]),
                    width_khz=0.0,
                    channel_label=f"TV {ch} {calls} (licensed, silent)",
                    presence_pct=0.0 if multi_sweep else None,
                    first_seen="",
                    last_seen="",
                    start_mhz=ch_lo,
                    stop_mhz=ch_hi,
                )
            )

    signals.sort(key=lambda sig: sig.peak_dbm, reverse=True)
    return signals, noise_floor_dbm


def export_sweeps_to_signal_list_csv(
    output_path: str | Path,
    sweeps: Sequence[Sweep],
    *,
    aggregation: AggregationMode | str = AggregationMode.MAX_HOLD,
    threshold_db: float = 10.0,
    preset: ScanPreset | None = None,
    internal_spurs: Sequence[InternalSpur] = (),
    tv_stations: Sequence[TvStation] = (),
) -> SignalListExportResult:
    """Detect signals and write them to a Signal List CSV sorted strongest first."""
    if not sweeps:
        raise ValueError("Cannot export an empty list of sweeps.")
    agg = coerce_enum(aggregation, AggregationMode)
    signals, noise_floor = detect_signals(
        sweeps,
        aggregation=agg,
        threshold_db=threshold_db,
        preset=preset,
        internal_spurs=internal_spurs,
        tv_stations=tv_stations,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "center_mhz",
                "peak_mhz",
                "peak_dbm",
                "width_khz",
                "channel_label",
                "presence_pct",
                "first_seen",
                "last_seen",
            ]
        )
        for sig in signals:
            writer.writerow(
                [
                    f"{sig.center_mhz:.3f}",
                    f"{sig.peak_mhz:.3f}",
                    f"{sig.peak_dbm:.1f}",
                    f"{sig.width_khz:.1f}",
                    sig.channel_label,
                    "" if sig.presence_pct is None else f"{sig.presence_pct:.1f}",
                    sig.first_seen,
                    sig.last_seen,
                ]
            )

    latest = sweeps[-1]
    freqs = np.asarray(latest.frequencies_hz, dtype=np.float64)
    return SignalListExportResult(
        output_path=out_path,
        signal_count=len(signals),
        sweep_count=len(sweeps),
        aggregation=agg,
        threshold_db=float(threshold_db),
        noise_floor_dbm=noise_floor,
        start_mhz=float(np.min(freqs)) / 1e6,
        stop_mhz=float(np.max(freqs)) / 1e6,
    )
