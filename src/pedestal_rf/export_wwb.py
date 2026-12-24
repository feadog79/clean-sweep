"""Shure Wireless Workbench (WWB) and generic CSV scan exporters with pre-export validation.

Shure Wireless Workbench custom scan CSV requirements:
- Plain ASCII `.csv`, NO BOM, CRLF (`\\r\\n`) line endings.
- NO header row, NO metadata/comment lines, NO trailing blank lines.
- Exactly two comma-separated columns: frequency in MHz (`470.000`), comma, amplitude
  in dBm with one decimal (`-102.4`).
- Minimum supported frequency step size is 25 kHz (0.025 MHz). If a captured scan
  has finer frequency spacing, peak-preserving resampling bins points to >= 25 kHz
  using max-hold per bin so narrowband RF carriers are not attenuated.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from pedestal_rf import __version__
from pedestal_rf.platform_utils import APP_NAME
from pedestal_rf.channel_plans import ChannelGrid
from pedestal_rf.devices.segmented import (
    BoundaryStatus,
    SessionBoundarySummary,
    evaluate_session_overlaps,
)
from pedestal_rf.models import (
    INPUT_DANGER_DBM,
    DeviceInfo,
    Sweep,
    UnsupportedSchemaVersionError,
    coerce_enum,
    dumps_json,
    enum_or_str_value,
    validate_schema_version,
)
from pedestal_rf.presets import CheckProfile, ScanPreset

WWB_MIN_STEP_HZ = 25_000.0  # 25 kHz minimum step supported by Shure WWB
META_SCHEMA_VERSION = 1
EXPORT_PREFS_SCHEMA_VERSION = 1
SIMULATED_COORDINATION_BLOCK_MSG = "Simulated scans can't be exported for coordination."
BASIC_HIGH_INPUT_WARNING = (
    "tinySA Basic HIGH input has no spur removal; scans may show image signals."
)
_WWB_LINE_RE = re.compile(r"^\d+\.\d{3},-?\d+\.\d$")


def _hardware_export_warnings(
    device_info: DeviceInfo | None,
    stop_mhz: float,
) -> tuple[str, ...]:
    if (
        device_info is not None
        and device_info.model_id == "tinysa_basic"
        and stop_mhz > 350.0
    ):
        return (BASIC_HIGH_INPUT_WARNING,)
    return ()


class ExportValidationError(ValueError):
    """Raised when trace data contains non-numeric/NaN values or fails WWB CSV validation."""


class AggregationMode(str, Enum):
    """How multiple captured sweeps are reduced to a single exported trace."""

    MAX_HOLD = "max_hold"
    AVERAGE = "average"
    LATEST = "latest"


class ExportFormat(str, Enum):
    """Supported scan export output formats."""

    COORDINATION_CSV = "coordination_csv"
    SENNHEISER_WSM = "sennheiser_wsm"
    SURVEY_REPORT_PDF = "survey_report_pdf"
    SIGNAL_LIST_CSV = "signal_list_csv"
    ANALYSIS_CSV = "analysis_csv"
    SPECTRUM_SNAPSHOT = "spectrum_snapshot"
    SESSION_ARCHIVE = "session_archive"


def default_export_format_for_profile(profile: CheckProfile | str) -> ExportFormat:
    """Return the default export format for a preset's check profile."""
    prof = coerce_enum(profile, CheckProfile)
    if prof == CheckProfile.COORDINATION:
        return ExportFormat.COORDINATION_CSV
    if prof == CheckProfile.SURVEY:
        return ExportFormat.SURVEY_REPORT_PDF
    return ExportFormat.SPECTRUM_SNAPSHOT


def clamp_split_ratio(ratio: float) -> float:
    """Clamp spectrum/waterfall split fraction to a safe range."""
    try:
        val = float(ratio)
    except (TypeError, ValueError):
        return 0.70
    if not math.isfinite(val):
        return 0.70
    return max(0.35, min(0.88, val))


@dataclass(frozen=True)
class ExportPreferences:
    """Persisted user export, session metadata, and layout preferences."""

    last_format: ExportFormat = ExportFormat.COORDINATION_CSV
    last_trace: AggregationMode = AggregationMode.MAX_HOLD
    write_sidecar: bool = True
    last_label: str = ""
    last_antenna: str = ""
    last_location: str = ""
    last_duration_s: int | None = None
    plot_split_ratio: float = 0.70
    format_by_preset: tuple[tuple[str, str], ...] = ()
    signal_threshold_db: float = 10.0
    include_waterfall_in_pdf: bool = False

    def resolve_format_for_preset(
        self,
        preset_name: str | None,
        profile: CheckProfile | str,
    ) -> ExportFormat:
        """Return remembered format for `preset_name`, or the default for `profile`."""
        if preset_name:
            mapping = dict(self.format_by_preset)
            raw_fmt = mapping.get(preset_name)
            if raw_fmt:
                try:
                    return coerce_enum(raw_fmt, ExportFormat)
                except ValueError:
                    pass
        return default_export_format_for_profile(profile)

    def with_preset_format(self, preset_name: str, fmt: ExportFormat | str) -> tuple[tuple[str, str], ...]:
        """Return updated `format_by_preset` entries recording `fmt` for `preset_name`."""
        mapping = dict(self.format_by_preset)
        mapping[str(preset_name)] = enum_or_str_value(coerce_enum(fmt, ExportFormat))
        return tuple(sorted(mapping.items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": EXPORT_PREFS_SCHEMA_VERSION,
            "last_format": enum_or_str_value(self.last_format),
            "last_trace": enum_or_str_value(self.last_trace),
            "write_sidecar": bool(self.write_sidecar),
            "last_label": str(self.last_label),
            "last_antenna": str(self.last_antenna),
            "last_location": str(self.last_location),
            "last_duration_s": None if self.last_duration_s is None else int(self.last_duration_s),
            "plot_split_ratio": round(clamp_split_ratio(self.plot_split_ratio), 4),
            "format_by_preset": dict(self.format_by_preset),
            "signal_threshold_db": round(float(self.signal_threshold_db), 2),
            "include_waterfall_in_pdf": bool(self.include_waterfall_in_pdf),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExportPreferences:
        fmt = coerce_enum(data.get("last_format", ExportFormat.COORDINATION_CSV), ExportFormat)
        trace = coerce_enum(data.get("last_trace", AggregationMode.MAX_HOLD), AggregationMode)
        sidecar = bool(data.get("write_sidecar", True))
        raw_dur = data.get("last_duration_s")
        duration_s: int | None
        try:
            duration_s = None if raw_dur is None else int(raw_dur)
        except (TypeError, ValueError):
            duration_s = None
        raw_map = data.get("format_by_preset")
        fmt_map: tuple[tuple[str, str], ...] = ()
        if isinstance(raw_map, dict):
            valid_entries: dict[str, str] = {}
            for k, v in raw_map.items():
                try:
                    valid_entries[str(k)] = enum_or_str_value(coerce_enum(str(v), ExportFormat))
                except ValueError:
                    continue
            fmt_map = tuple(sorted(valid_entries.items()))
        raw_thresh = data.get("signal_threshold_db", 10.0)
        try:
            thresh_db = max(1.0, min(40.0, float(raw_thresh)))
        except (TypeError, ValueError):
            thresh_db = 10.0
        return cls(
            last_format=fmt,
            last_trace=trace,
            write_sidecar=sidecar,
            last_label=str(data.get("last_label") or ""),
            last_antenna=str(data.get("last_antenna") or ""),
            last_location=str(data.get("last_location") or ""),
            last_duration_s=duration_s,
            plot_split_ratio=clamp_split_ratio(data.get("plot_split_ratio", 0.70)),
            format_by_preset=fmt_map,
            signal_threshold_db=thresh_db,
            include_waterfall_in_pdf=bool(data.get("include_waterfall_in_pdf", False)),
        )


class ExportPrefsStore:
    """Loads and saves export format/trace, session metadata, and layout preferences to JSON."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._prefs = ExportPreferences()
        self.load()

    @property
    def prefs(self) -> ExportPreferences:
        return self._prefs

    def load(self) -> ExportPreferences:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    validate_schema_version(
                        raw,
                        current_version=EXPORT_PREFS_SCHEMA_VERSION,
                        format_label="Export preferences file",
                    )
                    self._prefs = ExportPreferences.from_dict(raw)
                    return self._prefs
            except UnsupportedSchemaVersionError:
                raise
            except (OSError, ValueError, TypeError):
                pass
        self._prefs = ExportPreferences()
        return self._prefs

    def save(self, prefs: ExportPreferences) -> ExportPreferences:
        normalized = ExportPreferences(
            last_format=coerce_enum(prefs.last_format, ExportFormat),
            last_trace=coerce_enum(prefs.last_trace, AggregationMode),
            write_sidecar=bool(prefs.write_sidecar),
            last_label=str(prefs.last_label),
            last_antenna=str(prefs.last_antenna),
            last_location=str(prefs.last_location),
            last_duration_s=None if prefs.last_duration_s is None else int(prefs.last_duration_s),
            plot_split_ratio=clamp_split_ratio(prefs.plot_split_ratio),
            format_by_preset=tuple(sorted(dict(prefs.format_by_preset).items())),
            signal_threshold_db=max(1.0, min(40.0, float(prefs.signal_threshold_db))),
            include_waterfall_in_pdf=bool(prefs.include_waterfall_in_pdf),
        )
        self._prefs = normalized
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(dumps_json(normalized.to_dict(), indent=2) + "\n", encoding="utf-8")
        return normalized


class SanitySeverity(str, Enum):
    """Severity of a pre-export sanity check finding."""

    BLOCK = "block"
    WARNING = "warning"


@dataclass(frozen=True)
class SanityIssue:
    """Single pre-export validation or RF sanity check finding."""

    code: str
    severity: SanitySeverity
    priority: int
    title: str
    detail: str


@dataclass(frozen=True)
class CheckResultLine:
    """One compact pass/warning/block status line describing a check that ran."""

    code: str
    label: str
    status: str  # "pass", "warning", or "block"
    summary: str


@dataclass(frozen=True)
class SanityCheckReport:
    """Aggregated pre-export sanity check findings ordered by severity and priority."""

    issues: tuple[SanityIssue, ...]
    boundary_summaries: tuple[SessionBoundarySummary, ...] = ()
    check_lines: tuple[CheckResultLine, ...] = ()
    check_profile: CheckProfile = CheckProfile.COORDINATION

    @property
    def has_blocks(self) -> bool:
        return any(i.severity == SanitySeverity.BLOCK for i in self.issues)

    @property
    def blocks(self) -> tuple[SanityIssue, ...]:
        return tuple(i for i in self.issues if i.severity == SanitySeverity.BLOCK)

    @property
    def warnings(self) -> tuple[SanityIssue, ...]:
        return tuple(i for i in self.issues if i.severity == SanitySeverity.WARNING)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_blocks": self.has_blocks,
            "blocks": [
                {
                    "code": i.code,
                    "severity": enum_or_str_value(i.severity),
                    "title": i.title,
                    "detail": i.detail,
                }
                for i in self.blocks
            ],
            "warnings": [
                {
                    "code": i.code,
                    "severity": enum_or_str_value(i.severity),
                    "title": i.title,
                    "detail": i.detail,
                }
                for i in self.warnings
            ],
            "boundaries": [
                {
                    "left_segment_index": b.left_segment_index,
                    "right_segment_index": b.right_segment_index,
                    "overlap_start_mhz": b.overlap_start_mhz,
                    "overlap_stop_mhz": b.overlap_stop_mhz,
                    "total_passes": b.total_passes,
                    "conclusive_passes": b.conclusive_passes,
                    "inconclusive_passes": b.inconclusive_passes,
                    "pass_diffs_db": list(b.pass_diffs_db),
                    "median_signed_diff_db": b.median_signed_diff_db,
                    "same_direction_exceed_count": b.same_direction_exceed_count,
                    "status": enum_or_str_value(b.status),
                    "summary": b.summary,
                }
                for b in self.boundary_summaries
            ],
        }


@dataclass(frozen=True)
class WwbExportResult:
    """Summary of a completed Shure WWB CSV export."""

    output_path: Path
    metadata_path: Path | None
    point_count: int
    sweep_count: int
    aggregation: AggregationMode
    start_mhz: float
    stop_mhz: float
    min_step_khz: float
    resampled_to_25khz: bool
    hardware_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class GenericCsvExportResult:
    """Summary of a completed generic CSV (with headers) export."""

    output_path: Path
    point_count: int
    sweep_count: int
    aggregation: AggregationMode
    start_mhz: float
    stop_mhz: float


@dataclass(frozen=True)
class WsmExportResult:
    """Summary of a completed Sennheiser WSM (RF Explorer CSV) export."""

    output_path: Path
    metadata_path: Path | None
    point_count: int
    sweep_count: int
    aggregation: AggregationMode
    start_mhz: float
    stop_mhz: float
    min_step_khz: float
    hardware_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SessionArchiveExportResult:
    """Summary of a completed replayable session (.jsonl.gz) export."""

    output_path: Path
    sweep_count: int
    start_mhz: float
    stop_mhz: float
    point_count: int


def aggregate_sweeps(
    sweeps: Sequence[Sweep],
    mode: AggregationMode | str = AggregationMode.MAX_HOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate one or more sweeps into a single (frequencies_hz, amplitudes_dbm) trace."""
    if not sweeps:
        raise ValueError("Cannot aggregate an empty list of sweeps.")
    mode = coerce_enum(mode, AggregationMode)

    ref_sweep = sweeps[-1]
    ref_freqs = np.asarray(ref_sweep.frequencies_hz, dtype=np.float64)

    if mode == AggregationMode.LATEST or len(sweeps) == 1:
        return ref_freqs.copy(), np.asarray(ref_sweep.amplitudes_dbm, dtype=np.float64).copy()

    aligned: list[np.ndarray] = []
    for sweep in sweeps:
        freqs = np.asarray(sweep.frequencies_hz, dtype=np.float64)
        amps = np.asarray(sweep.amplitudes_dbm, dtype=np.float64)
        if freqs.shape == ref_freqs.shape and np.allclose(freqs, ref_freqs, rtol=0.0, atol=1.0):
            aligned.append(amps)
        else:
            aligned.append(np.interp(ref_freqs, freqs, amps))

    stacked = np.vstack(aligned)
    if mode == AggregationMode.MAX_HOLD:
        return ref_freqs.copy(), np.max(stacked, axis=0)
    if mode == AggregationMode.AVERAGE:
        return ref_freqs.copy(), np.mean(stacked, axis=0)
    raise ValueError(f"Unsupported aggregation mode: {mode}")


def resample_for_wwb_min_step(
    frequencies_hz: np.ndarray,
    amplitudes_dbm: np.ndarray,
    min_step_hz: float = WWB_MIN_STEP_HZ,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Ensure frequency spacing is at least `min_step_hz` (25 kHz) using peak-hold binning."""
    freqs = np.asarray(frequencies_hz, dtype=np.float64)
    amps = np.asarray(amplitudes_dbm, dtype=np.float64)
    if freqs.size != amps.size or freqs.size == 0:
        raise ValueError("frequencies_hz and amplitudes_dbm must be non-empty arrays of equal length.")

    order = np.argsort(freqs)
    freqs = freqs[order]
    amps = amps[order]

    if freqs.size < 2:
        return freqs, amps, False

    diffs = np.diff(freqs)
    positive_diffs = diffs[diffs > 0]
    if positive_diffs.size > 0 and float(np.min(positive_diffs)) >= (min_step_hz - 1e-6):
        return freqs, amps, False

    start_hz = float(freqs[0])
    stop_hz = float(freqs[-1])
    if stop_hz <= start_hz:
        return (
            np.array([start_hz], dtype=np.float64),
            np.array([float(np.max(amps))], dtype=np.float64),
            True,
        )

    max_k = int(math.floor((stop_hz - start_hz) / min_step_hz + 1e-9))
    bin_indices = np.floor((freqs - start_hz) / min_step_hz + 0.5 + 1e-12).astype(np.int64)
    bin_indices = np.clip(bin_indices, 0, max_k)
    unique_bins = np.unique(bin_indices)

    out_freqs = np.empty(unique_bins.size, dtype=np.float64)
    out_amps = np.empty(unique_bins.size, dtype=np.float64)
    for idx, b in enumerate(unique_bins):
        mask = bin_indices == b
        out_freqs[idx] = start_hz + float(b) * min_step_hz
        out_amps[idx] = float(np.max(amps[mask]))

    return out_freqs, out_amps, True


def validate_wwb_trace(frequencies_hz: np.ndarray, amplitudes_dbm: np.ndarray) -> None:
    """Validate frequencies and amplitudes before formatting/writing WWB CSV."""
    freqs = np.asarray(frequencies_hz, dtype=np.float64)
    amps = np.asarray(amplitudes_dbm, dtype=np.float64)
    if freqs.size == 0 or amps.size == 0 or freqs.size != amps.size:
        raise ExportValidationError("Trace must contain equal, non-empty frequency and amplitude arrays.")
    if not np.all(np.isfinite(freqs)):
        bad = int(np.count_nonzero(~np.isfinite(freqs)))
        raise ExportValidationError(f"Export blocked: {bad} non-numeric (NaN/Inf) frequency value(s).")
    if not np.all(np.isfinite(amps)):
        bad = int(np.count_nonzero(~np.isfinite(amps)))
        raise ExportValidationError(f"Export blocked: {bad} non-numeric (NaN/Inf) amplitude value(s).")
    if np.any(freqs <= 0.0):
        raise ExportValidationError("Export blocked: frequencies must be strictly positive.")
    if freqs.size >= 2 and np.any(np.diff(freqs) <= 0.0):
        raise ExportValidationError("Export blocked: frequencies must be strictly ascending.")


def format_wwb_csv_lines(
    frequencies_hz: np.ndarray,
    amplitudes_dbm: np.ndarray,
) -> list[str]:
    """Validate and format (frequencies_hz, amplitudes_dbm) into `470.000,-102.4` WWB lines."""
    validate_wwb_trace(frequencies_hz, amplitudes_dbm)
    lines: list[str] = []
    for idx, (freq_hz, amp_dbm) in enumerate(zip(frequencies_hz, amplitudes_dbm, strict=True)):
        freq_mhz = float(freq_hz) / 1e6
        amp_val = float(amp_dbm)
        # Normalize -0.0 -> 0.0
        if abs(amp_val) < 0.05:
            amp_val = 0.0
        line = f"{freq_mhz:.3f},{amp_val:.1f}"
        if not _WWB_LINE_RE.fullmatch(line):
            raise ExportValidationError(
                f"Export blocked: row {idx + 1} formatted invalidly ({line!r})."
            )
        lines.append(line)
    return lines


KNOWN_BAND_EDGES_MHZ: tuple[float, ...] = (
    450.0,
    470.0,
    608.0,
    614.0,
    617.0,
    652.0,
    663.0,
    698.0,
)


def _is_near_known_band_or_tv_edge(freq_mhz: float, tolerance_mhz: float = 0.75) -> bool:
    """Return True if `freq_mhz` lies near a known spectrum band boundary or US 6 MHz TV edge."""
    if any(abs(freq_mhz - edge) <= tolerance_mhz for edge in KNOWN_BAND_EDGES_MHZ):
        return True
    # UHF TV channels 14–36: 470 + 6n MHz strictly within 470–608 MHz
    if 470.0 - tolerance_mhz <= freq_mhz <= 608.0 + tolerance_mhz:
        nearest = 470.0 + 6.0 * round((freq_mhz - 470.0) / 6.0)
        if 470.0 <= nearest <= 608.0 and abs(freq_mhz - nearest) <= tolerance_mhz:
            return True
    # VHF-Low Ch 2-4 (54..72 MHz, 6 MHz steps) and Ch 5-6 (76..88 MHz)
    if 53.0 <= freq_mhz <= 73.0:
        nearest = 54.0 + 6.0 * round((freq_mhz - 54.0) / 6.0)
        if abs(freq_mhz - nearest) <= tolerance_mhz:
            return True
    if 75.0 <= freq_mhz <= 89.0:
        nearest = 76.0 + 6.0 * round((freq_mhz - 76.0) / 6.0)
        if abs(freq_mhz - nearest) <= tolerance_mhz:
            return True
    # VHF-High Ch 7-13 (174..216 MHz, 6 MHz steps)
    if 173.0 <= freq_mhz <= 217.0:
        nearest = 174.0 + 6.0 * round((freq_mhz - 174.0) / 6.0)
        if abs(freq_mhz - nearest) <= tolerance_mhz:
            return True
    return False


def _fmt_mhz(value: float) -> str:
    """Format frequency in MHz cleanly without trailing zeros (e.g. 532, 491.9)."""
    return f"{value:.1f}".rstrip("0").rstrip(".")


def estimate_expected_noise_floor_dbm(
    rbw_khz: float,
    *,
    lna: bool = False,
    attenuation_db: int | None = 0,
) -> float:
    """Estimate tinySA Ultra+ ZS406 Normal-mode noise floor from kTB, RBW, LNA, and attenuation."""
    rbw_hz = max(200.0, float(rbw_khz) * 1000.0)
    ktb_dbm = -174.0 + 10.0 * math.log10(rbw_hz)
    noise_figure_db = 16.0 if lna else 32.0
    atten_shift_db = float(attenuation_db) if (not lna and attenuation_db) else 0.0
    return ktb_dbm + noise_figure_db + atten_shift_db


def _detect_non_tv_edge_jumps(
    freqs_hz: np.ndarray,
    amps_dbm: np.ndarray,
    *,
    jump_threshold_db: float = 6.0,
    known_edges_mhz: Sequence[float] | None = None,
    channel_grids: Sequence[ChannelGrid] | None = None,
) -> list[tuple[float, float]]:
    """Detect persistent baseline steps > 6 dB not aligned to known edges or channel grids.

    When `known_edges_mhz` or `channel_grids` are provided (preset-scoped), only those
    edges and grids are treated as expected. When both are None (legacy callers without
    a preset), falls back to the default UHF/VHF band edges and TV grids.
    """
    n = freqs_hz.size
    if n < 12:
        return []

    use_legacy_defaults = known_edges_mhz is None and channel_grids is None
    eff_edges = tuple(float(e) for e in (known_edges_mhz or ()))
    eff_grids = tuple(channel_grids or ())

    noise_floor = float(np.percentile(amps_dbm, 20))
    step_hz = max(1.0, float(np.median(np.diff(freqs_hz))))
    win = max(3, min(n // 4, int(round(1_000_000.0 / step_hz))))
    if 4 * win > n:
        return []

    views = np.lib.stride_tricks.sliding_window_view(np.asarray(amps_dbm, dtype=np.float64), win)
    win_med = np.median(views, axis=1)
    win_mean = np.mean(views, axis=1)

    candidates: list[tuple[float, float, float]] = []
    for i in range(2 * win, n - 2 * win + 1):
        l2 = float(win_med[i - 2 * win])
        l1 = float(win_med[i - win])
        r1 = float(win_med[i])
        r2 = float(win_med[i + win])
        diff_near = r1 - l1
        abs_near = abs(diff_near)
        if abs_near <= jump_threshold_db:
            continue

        sign = 1.0 if diff_near > 0 else -1.0
        # Require the shift to persist across outer ~1 MHz windows on both sides
        if (
            sign * (r2 - l2) <= jump_threshold_db
            or sign * (r2 - l1) <= jump_threshold_db
            or sign * (r1 - l2) <= jump_threshold_db
        ):
            continue
        plateau_tol = max(2.0, 0.25 * abs_near)
        if abs(l1 - l2) > plateau_tol or abs(r2 - r1) > plateau_tol:
            continue

        boundary_mhz = 0.5 * (float(freqs_hz[i - 1]) + float(freqs_hz[i])) / 1e6
        if use_legacy_defaults:
            if _is_near_known_band_or_tv_edge(boundary_mhz, tolerance_mhz=1.0):
                continue
            if (
                470.0 <= boundary_mhz <= 608.0
                and l1 > noise_floor + 8.0
                and r1 > noise_floor + 8.0
            ):
                continue
        else:
            near_edge = any(abs(boundary_mhz - edge) <= 1.0 for edge in eff_edges)
            near_grid = any(g.is_near_edge(boundary_mhz, tolerance_mhz=1.0) for g in eff_grids)
            if near_edge or near_grid:
                continue
            in_tv_shoulder = any(
                g.label_prefix == "TV"
                and g.start_mhz <= boundary_mhz <= g.stop_mhz
                and l1 > noise_floor + 8.0
                and r1 > noise_floor + 8.0
                for g in eff_grids
            )
            if in_tv_shoulder:
                continue
        mean_diff = abs(float(win_mean[i] - win_mean[i - win]))
        candidates.append((boundary_mhz, diff_near, mean_diff))

    # Coalesce adjacent detections within 1.5 MHz, preferring sharper localization
    clustered: list[tuple[float, float, float]] = []
    for freq_mhz, diff_near, mean_diff in candidates:
        if clustered and abs(freq_mhz - clustered[-1][0]) <= 1.5:
            prev_key = (round(abs(clustered[-1][1]), 3), clustered[-1][2])
            cur_key = (round(abs(diff_near), 3), mean_diff)
            if cur_key > prev_key:
                clustered[-1] = (freq_mhz, diff_near, mean_diff)
        else:
            clustered.append((freq_mhz, diff_near, mean_diff))
    return [(freq_mhz, diff_near) for freq_mhz, diff_near, _ in clustered]


def run_pre_export_sanity_checks(
    sweeps: Sequence[Sweep],
    *,
    aggregation: AggregationMode | str = AggregationMode.MAX_HOLD,
    preset: ScanPreset | None = None,
    check_profile: CheckProfile | str | None = None,
    run_rfe_integrity: bool | None = None,
) -> SanityCheckReport:
    """Run preset-aware RF sanity checks according to the active CheckProfile."""
    aggregation = coerce_enum(aggregation, AggregationMode)
    if check_profile is not None:
        profile = coerce_enum(check_profile, CheckProfile)
    elif preset is not None:
        profile = coerce_enum(preset.check_profile, CheckProfile)
    else:
        profile = CheckProfile.COORDINATION

    issues: list[SanityIssue] = []
    check_lines: list[CheckResultLine] = []
    if not sweeps:
        issues.append(
            SanityIssue(
                code="empty_session",
                severity=SanitySeverity.BLOCK,
                priority=0,
                title="No sweep data",
                detail="Capture at least one sweep before exporting.",
            )
        )
        check_lines.append(
            CheckResultLine("empty_session", "Sweep data", "block", "No sweep data captured.")
        )
        return SanityCheckReport(tuple(issues), check_lines=tuple(check_lines), check_profile=profile)

    # 1. Multi-pass Segment Overlap Verification (consistency rule across passes, >= 3 passes)
    boundary_summaries = tuple(evaluate_session_overlaps(sweeps))
    overlap_status = "pass"
    overlap_summary = "Single segment (no joins)."
    if boundary_summaries:
        failed_bounds = [b for b in boundary_summaries if b.status == BoundaryStatus.FAIL]
        inconsistent_bounds = [b for b in boundary_summaries if b.status == BoundaryStatus.INCONSISTENT]
        prov_bounds = [b for b in boundary_summaries if b.status == BoundaryStatus.PROVISIONAL]
        inconclusive_bounds = [b for b in boundary_summaries if b.status == BoundaryStatus.INCONCLUSIVE]

        def _join_locs(bounds: Sequence[SessionBoundarySummary]) -> str:
            return ", ".join(
                f"{_fmt_mhz(0.5 * (b.overlap_start_mhz + b.overlap_stop_mhz))} MHz"
                for b in bounds
            )

        if failed_bounds:
            overlap_status = "block"
            if len(failed_bounds) == 1:
                b = failed_bounds[0]
                mid_mhz = 0.5 * (b.overlap_start_mhz + b.overlap_stop_mhz)
                med_str = "--" if b.median_signed_diff_db is None else f"{b.median_signed_diff_db:+.1f} dB"
                mismatch_detail = (
                    f"Adjacent scan segments disagreed by more than 3 dB across passes near "
                    f"{_fmt_mhz(mid_mhz)} MHz (median {med_str}), which can skew coordination. "
                    "Re-scan; if it repeats at the same frequency, the trace near that point may not be reliable."
                )
                overlap_summary = f"Segments disagreed near {_fmt_mhz(mid_mhz)} MHz (median {med_str})."
            else:
                lines = []
                for b in failed_bounds:
                    mid_mhz = 0.5 * (b.overlap_start_mhz + b.overlap_stop_mhz)
                    med_str = "--" if b.median_signed_diff_db is None else f"{b.median_signed_diff_db:+.1f} dB"
                    lines.append(
                        f"Adjacent scan segments disagreed by more than 3 dB across passes near "
                        f"{_fmt_mhz(mid_mhz)} MHz (median {med_str})."
                    )
                lines.append(
                    "This can skew coordination. Re-scan; if it repeats at the same frequency, "
                    "the trace near those points may not be reliable."
                )
                mismatch_detail = "\n".join(lines)
                overlap_summary = f"{len(failed_bounds)} segment joins disagreed by more than 3 dB."
            issues.append(
                SanityIssue(
                    code="segment_overlap_mismatch",
                    severity=SanitySeverity.BLOCK,
                    priority=0,
                    title="Scan segments don't line up",
                    detail=mismatch_detail,
                )
            )
        if inconsistent_bounds:
            locs = _join_locs(inconsistent_bounds)
            n_inc_b = len(inconsistent_bounds)
            word = "join was" if n_inc_b == 1 else "joins were"
            issues.append(
                SanityIssue(
                    code="segment_overlap_inconsistent",
                    severity=SanitySeverity.WARNING,
                    priority=2,
                    title="Inconsistent segment overlaps",
                    detail=(
                        f"{n_inc_b} segment {word} inconsistent across passes (near {locs}). "
                        "Median difference exceeded 3 dB or at least half of passes exceeded 3 dB. "
                        "Review the join region before using this scan for coordination."
                    ),
                )
            )
        if prov_bounds:
            min_passes = min(b.conclusive_passes for b in prov_bounds)
            pass_word = "pass" if min_passes == 1 else "passes"
            issues.append(
                SanityIssue(
                    code="segment_overlap_provisional",
                    severity=SanitySeverity.WARNING,
                    priority=3,
                    title="Short scan (segment joins not fully verified)",
                    detail=(
                        f"Only {min_passes} {pass_word} completed so far. "
                        "Record at least 3 passes for reliable segment verification, "
                        "or export anyway if the trace looks clean."
                    ),
                )
            )
        if inconclusive_bounds:
            locs = _join_locs(inconclusive_bounds)
            n_unver = len(inconclusive_bounds)
            word = "join was" if n_unver == 1 else "joins were"
            issues.append(
                SanityIssue(
                    code="segment_overlap_inconclusive",
                    severity=SanitySeverity.WARNING,
                    priority=3,
                    title="Unverified segment overlaps",
                    detail=(
                        f"{n_unver} segment {word} inconclusive (no quiet near-floor points, near {locs}). "
                        "These joins could not be checked against the 3 dB threshold."
                    ),
                )
            )

        if not failed_bounds:
            warn_parts: list[str] = []
            if inconsistent_bounds:
                n_b = len(inconsistent_bounds)
                warn_parts.append(f"{n_b} inconsistent ({_join_locs(inconsistent_bounds)})")
            if inconclusive_bounds:
                n_b = len(inconclusive_bounds)
                warn_parts.append(f"{n_b} inconclusive ({_join_locs(inconclusive_bounds)})")
            if prov_bounds:
                min_passes = min(b.conclusive_passes for b in prov_bounds)
                warn_parts.append(f"{len(prov_bounds)} provisional ({min_passes}/3 passes)")
            if warn_parts:
                overlap_status = "warning"
                overlap_summary = "Segment joins need review: " + "; ".join(warn_parts) + "."
            else:
                overlap_status = "pass"
                overlap_summary = (
                    f"All {len(boundary_summaries)} segment join(s) had median difference within 3 dB."
                )
    else:
        # Backward compatibility fallback for legacy recordings without `overlap_boundaries`
        legacy_msgs: list[str] = []
        for sw in sweeps:
            if sw.overlap_warnings:
                legacy_msgs.extend(sw.overlap_warnings)
            elif sw.overlap_max_diff_db > 3.0:
                legacy_msgs.append(
                    f"Segment overlap differed by {sw.overlap_max_diff_db:.1f} dB (limit 3.0 dB)."
                )
        if legacy_msgs:
            if len(sweeps) >= 3:
                overlap_status = "block"
                overlap_summary = "Segment overlap differed by more than 3 dB."
                issues.append(
                    SanityIssue(
                        code="segment_overlap_mismatch",
                        severity=SanitySeverity.BLOCK,
                        priority=0,
                        title="Scan segments don't line up",
                        detail=(
                            "Adjacent scan segments disagreed by more than 3 dB across passes, "
                            "which can skew coordination. Re-scan; if it repeats at the same frequency, "
                            "the trace near that point may not be reliable."
                        ),
                    )
                )
            else:
                pass_word = "pass" if len(sweeps) == 1 else "passes"
                overlap_status = "warning"
                overlap_summary = f"Provisional ({len(sweeps)}/3 passes verified)."
                issues.append(
                    SanityIssue(
                        code="segment_overlap_provisional",
                        severity=SanitySeverity.WARNING,
                        priority=3,
                        title="Short scan (segment joins not fully verified)",
                        detail=(
                            f"Only {len(sweeps)} {pass_word} completed so far. "
                            "Record at least 3 passes for reliable segment verification, "
                            "or export anyway if the trace looks clean."
                        ),
                    )
                )
    check_lines.append(CheckResultLine("segment_overlap", "Segment overlap", overlap_status, overlap_summary))

    # 2. Hard Block: Non-numeric (NaN / Inf) readings
    freqs_hz, amps_dbm = aggregate_sweeps(sweeps, mode=aggregation)
    if not (np.all(np.isfinite(freqs_hz)) and np.all(np.isfinite(amps_dbm))):
        issues.append(
            SanityIssue(
                code="non_numeric_values",
                severity=SanitySeverity.BLOCK,
                priority=1,
                title="Non-numeric values in scan",
                detail="Some readings are missing or invalid (NaN or Inf). Re-capture the scan before exporting.",
            )
        )
        check_lines.append(
            CheckResultLine("non_numeric_values", "Numeric values", "block", "Found NaN or Inf values.")
        )
        return SanityCheckReport(
            tuple(issues),
            boundary_summaries=boundary_summaries,
            check_lines=tuple(check_lines),
            check_profile=profile,
        )

    latest = sweeps[-1]
    offset_db = float(latest.settings.cable_offset_db)

    # 3. WARNING (Priority 0 - Most Prominent): Top-of-scale / RF Clipping
    # Evaluate strictly on pre-offset levels at the analyzer input.
    raw_aligned: list[np.ndarray] = []
    raw_peaks: list[float] = []
    for sw in sweeps:
        sw_freqs = np.asarray(sw.frequencies_hz, dtype=np.float64)
        sw_raw = np.asarray(sw.amplitudes_dbm, dtype=np.float64) - float(sw.settings.cable_offset_db)
        raw_peaks.append(float(sw.raw_peak_dbm) if sw.raw_peak_dbm is not None else float(np.max(sw_raw)))
        if sw_freqs.shape == freqs_hz.shape and np.allclose(sw_freqs, freqs_hz, rtol=0.0, atol=1.0):
            raw_aligned.append(sw_raw)
        else:
            raw_aligned.append(np.interp(freqs_hz, sw_freqs, sw_raw))

    if aggregation == AggregationMode.LATEST or len(raw_aligned) == 1:
        raw_amps_dbm = raw_aligned[-1]
    elif aggregation == AggregationMode.AVERAGE:
        raw_amps_dbm = np.mean(np.vstack(raw_aligned), axis=0)
    else:
        raw_amps_dbm = np.max(np.vstack(raw_aligned), axis=0)

    worst_raw_peak = max(raw_peaks)
    raw_trace_peak = float(np.max(raw_amps_dbm))
    effective_peak = max(worst_raw_peak, raw_trace_peak)

    # Flat-top saturation check: >= 3 consecutive identical values at high level (>= -10 dBm raw)
    flat_top = False
    if raw_amps_dbm.size >= 3:
        rounded = np.round(raw_amps_dbm, 2)
        run_len = 1
        for i in range(1, rounded.size):
            if rounded[i] == rounded[i - 1] and float(rounded[i]) >= -10.0:
                run_len += 1
                if run_len >= 3:
                    flat_top = True
                    break
            else:
                run_len = 1

    if worst_raw_peak >= INPUT_DANGER_DBM or raw_trace_peak >= INPUT_DANGER_DBM or flat_top:
        peak_idx = int(np.argmax(raw_amps_dbm))
        peak_mhz = float(freqs_hz[peak_idx]) / 1e6
        flat_note = " A flat-top plateau was also detected." if flat_top else ""
        issues.append(
            SanityIssue(
                code="top_of_scale_clipping",
                severity=SanitySeverity.WARNING,
                priority=0,
                title="Possible RF overload (clipping)",
                detail=(
                    f"Signal peaked at {effective_peak:+.1f} dBm near {peak_mhz:.3f} MHz.{flat_note} "
                    "Levels may be distorted. Add attenuation and re-scan."
                ),
            )
        )
        check_lines.append(
            CheckResultLine(
                "top_of_scale_clipping",
                "RF clipping",
                "warning",
                f"Peak {effective_peak:+.1f} dBm near {peak_mhz:.3f} MHz.{flat_note}",
            )
        )
    else:
        check_lines.append(
            CheckResultLine(
                "top_of_scale_clipping",
                "RF clipping",
                "pass",
                f"Peak {effective_peak:+.1f} dBm (safe headroom).",
            )
        )

    # Minimal profile stops after segment overlap, numeric validation, and clipping
    if profile == CheckProfile.MINIMAL:
        issues.sort(key=lambda i: (0 if i.severity == SanitySeverity.BLOCK else 1, i.priority))
        return SanityCheckReport(
            tuple(issues),
            boundary_summaries=boundary_summaries,
            check_lines=tuple(check_lines),
            check_profile=profile,
        )

    # 4. WARNING (Priority 1): Attenuation changed or Auto used during session
    atten_values = [sw.settings.attenuation_db for sw in sweeps]
    lna_values = [sw.settings.lna for sw in sweeps]
    distinct_atten = set(atten_values)
    distinct_lna = set(lna_values)
    if len(distinct_atten) > 1 or len(distinct_lna) > 1:
        change_parts: list[str] = []
        if len(distinct_atten) > 1:
            atten_labels = sorted(
                ("Auto" if a is None else f"{a} dB" for a in distinct_atten),
                key=lambda s: (-1 if s == "Auto" else int(s.split()[0])),
            )
            change_parts.append("attenuation: " + ", ".join(atten_labels))
        if len(distinct_lna) > 1:
            lna_labels = [("LNA On" if v else "LNA Off") for v in sorted(distinct_lna)]
            change_parts.append(", ".join(lna_labels))
        issues.append(
            SanityIssue(
                code="attenuation_changed",
                severity=SanitySeverity.WARNING,
                priority=1,
                title="Attenuation or LNA changed mid-scan",
                detail=(
                    f"Settings changed during capture ({'; '.join(change_parts)}). "
                    "Peak levels may not be consistent across the scan."
                ),
            )
        )
        check_lines.append(
            CheckResultLine(
                "attenuation",
                "Attenuation / LNA",
                "warning",
                f"Changed mid-scan ({'; '.join(change_parts)}).",
            )
        )
    elif None in distinct_atten and not any(lna_values):
        issues.append(
            SanityIssue(
                code="attenuation_auto",
                severity=SanitySeverity.WARNING,
                priority=3,
                title="Auto attenuation was used",
                detail="Locking a fixed attenuation value (such as 0 dB) gives more consistent scans for Wireless Workbench.",
            )
        )
        check_lines.append(
            CheckResultLine("attenuation", "Attenuation / LNA", "warning", "Auto attenuation was used.")
        )
    else:
        fixed_desc = (
            "LNA On"
            if any(lna_values)
            else f"{latest.settings.attenuation_db} dB fixed, LNA Off"
        )
        check_lines.append(
            CheckResultLine("attenuation", "Attenuation / LNA", "pass", f"Consistent ({fixed_desc}).")
        )

    # 5. WARNING (Priority 2): Persistent baseline level jumps (> 6 dB) outside preset known edges
    known_edges = preset.known_edges_mhz if preset is not None else None
    channel_grids = preset.channel_grids if preset is not None else None
    jumps = _detect_non_tv_edge_jumps(
        freqs_hz,
        amps_dbm,
        known_edges_mhz=known_edges,
        channel_grids=channel_grids,
    )
    if jumps:
        jump_str = ", ".join(f"{f:.2f} MHz ({d:+.1f} dB)" for f, d in jumps[:3])
        more = f" (+{len(jumps) - 3} more)" if len(jumps) > 3 else ""
        issues.append(
            SanityIssue(
                code="non_tv_edge_jump",
                severity=SanitySeverity.WARNING,
                priority=2,
                title="Sudden signal step in the scan",
                detail=(
                    f"Baseline level shifted persistently near {jump_str}{more}. "
                    "Glance at the trace before importing to make sure it is a real signal and not a scan glitch."
                ),
            )
        )
        check_lines.append(
            CheckResultLine(
                "non_tv_edge_jump",
                "Baseline steps",
                "warning",
                f"Persistent step near {jump_str}{more}.",
            )
        )
    else:
        check_lines.append(
            CheckResultLine(
                "non_tv_edge_jump",
                "Baseline steps",
                "pass",
                "No unexpected baseline steps detected.",
            )
        )

    # 6. WARNING (Priority 4): Implausibly high noise floor (computed from RBW, LNA, attenuation)
    p20_raw_dbm = float(np.percentile(amps_dbm, 20)) - offset_db
    if latest.settings.rbw_khz is not None:
        rbw_khz = float(latest.settings.rbw_khz)
    elif freqs_hz.size >= 2:
        step_khz = float(np.median(np.diff(freqs_hz))) / 1e3
        rbw_khz = min(850.0, max(0.2, step_khz))
    else:
        rbw_khz = 100.0
    expected_floor = estimate_expected_noise_floor_dbm(
        rbw_khz,
        lna=latest.settings.lna,
        attenuation_db=latest.settings.attenuation_db,
    )
    if p20_raw_dbm > expected_floor + 18.0:
        rbw_label = f"{rbw_khz:g} kHz RBW"
        atten_label = (
            "LNA handles gain"
            if latest.settings.lna
            else ("Auto atten" if latest.settings.attenuation_db is None else f"{latest.settings.attenuation_db} dB atten")
        )
        lna_label = "LNA On" if latest.settings.lna else "LNA Off"
        issues.append(
            SanityIssue(
                code="high_noise_floor",
                severity=SanitySeverity.WARNING,
                priority=4,
                title="Noise floor looks unusually high",
                detail=(
                    f"Baseline is around {p20_raw_dbm:+.1f} dBm "
                    f"(expected near {expected_floor:+.1f} dBm at {rbw_label}, {atten_label}, {lna_label}). "
                    "Check for a strong nearby signal, active antenna distribution gain, or RF overload."
                ),
            )
        )
        check_lines.append(
            CheckResultLine(
                "high_noise_floor",
                "Noise floor",
                "warning",
                f"Baseline {p20_raw_dbm:+.1f} dBm (expected near {expected_floor:+.1f} dBm).",
            )
        )
    else:
        check_lines.append(
            CheckResultLine(
                "high_noise_floor",
                "Noise floor",
                "pass",
                f"Baseline {p20_raw_dbm:+.1f} dBm (expected near {expected_floor:+.1f} dBm).",
            )
        )

    # 7. Optional/automatic RF Explorer integrity checks (rails, wraparound, block offsets)
    should_run_rfe = run_rfe_integrity
    if should_run_rfe is None:
        should_run_rfe = any(
            str(sw.raw_mode).lower().startswith("rfe")
            or "rfe" in str(sw.device_id).lower()
            or "rf explorer" in str(sw.hardware_info).lower()
            for sw in sweeps
        )
    if should_run_rfe:
        from pedestal_rf.integrity import run_rfe_integrity_checks

        rfe_findings = run_rfe_integrity_checks(
            freqs_hz,
            amps_dbm,
            cable_offset_db=offset_db,
            known_edges_mhz=known_edges,
            channel_grids=channel_grids,
            step_detector=_detect_non_tv_edge_jumps,
        )
        for finding in rfe_findings:
            issues.append(
                SanityIssue(
                    code=finding.code,
                    severity=SanitySeverity.WARNING,
                    priority=finding.priority,
                    title=finding.title,
                    detail=finding.detail,
                )
            )
            check_lines.append(
                CheckResultLine(finding.code, finding.label, "warning", finding.summary)
            )
        if not rfe_findings:
            check_lines.append(
                CheckResultLine(
                    "rfe_integrity",
                    "RF Explorer integrity",
                    "pass",
                    "No rail limits, wraparound, or repeating block offsets detected.",
                )
            )

    # Sort: BLOCKs first, then WARNINGs by priority (CLIPPING = 0 always on top)
    issues.sort(key=lambda i: (0 if i.severity == SanitySeverity.BLOCK else 1, i.priority))
    return SanityCheckReport(
        tuple(issues),
        boundary_summaries=boundary_summaries,
        check_lines=tuple(check_lines),
        check_profile=profile,
    )


def is_simulated_scan(
    sweeps: Sequence[Sweep],
    device_info: DeviceInfo | None = None,
) -> bool:
    """Return True if the device metadata or any sweep originates from the simulator."""
    if device_info is not None:
        if device_info.driver_name == "simulated":
            return True
        if device_info.device_id.startswith("SIM-"):
            return True
        if "(Simulated)" in device_info.model:
            return True
    for sw in sweeps:
        if sw.raw_mode in ("simulated", "rfe_simulated"):
            return True
        if sw.device_id.startswith("SIM-"):
            return True
    return False


def ensure_simulated_filename(path: str | Path, *, is_simulated: bool) -> Path:
    """Ensure `SIMULATED` appears in the filename when exporting simulated data."""
    p = Path(path)
    if not is_simulated or "simulated" in p.name.lower():
        return p
    lower = p.name.lower()
    if lower.endswith(".jsonl.gz"):
        base = p.name[: -len(".jsonl.gz")]
        return p.with_name(f"{base}_SIMULATED.jsonl.gz")
    return p.with_name(f"{p.stem}_SIMULATED{p.suffix}")


def read_export_metadata(path: str | Path) -> dict[str, Any]:
    """Load an export `.meta.json` sidecar and reject newer unsupported schema versions."""
    meta_path = Path(path)
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Export metadata file {meta_path} must contain a JSON object.")
    validate_schema_version(
        raw,
        current_version=META_SCHEMA_VERSION,
        format_label="Export metadata file",
    )
    return raw


def build_default_export_filename(
    start_mhz: float,
    stop_mhz: float,
    *,
    venue: str = "",
    trace_label: str = "Max Hold",
    extension: str = ".csv",
    is_simulated: bool = False,
    now: datetime | None = None,
) -> str:
    """Build default export filename `YYYY-MM-DD [SIMULATED] <venue> <range> <trace><ext>`."""
    dt = now or datetime.now()
    date_part = dt.strftime("%Y-%m-%d")
    clean_venue = re.sub(r'[/\\:*?"<>|]+', " ", venue or "")
    clean_venue = re.sub(r"\s+", " ", clean_venue).strip()
    range_part = f"{_fmt_mhz(start_mhz)}-{_fmt_mhz(stop_mhz)} MHz"
    clean_trace = re.sub(r'[/\\:*?"<>|]+', " ", trace_label or "")
    clean_trace = re.sub(r"\s+", " ", clean_trace).strip()
    parts = [date_part]
    if is_simulated:
        parts.append("SIMULATED")
    if clean_venue:
        parts.append(clean_venue)
    parts.append(range_part)
    if clean_trace:
        parts.append(clean_trace)
    ext = extension if (not extension or extension.startswith(".")) else f".{extension}"
    return " ".join(parts) + ext


def scan_timestamp_epoch(sweeps: Sequence[Sweep]) -> float | None:
    """Return the earliest finite positive sweep timestamp from `sweeps`, or None."""
    valid = [
        float(sw.timestamp)
        for sw in sweeps
        if sw.timestamp is not None and math.isfinite(float(sw.timestamp)) and float(sw.timestamp) > 0.0
    ]
    return min(valid) if valid else None


def scan_datetime_utc(sweeps: Sequence[Sweep]) -> datetime:
    """Return scan capture datetime in UTC (falls back to current time only if unavailable)."""
    ts = scan_timestamp_epoch(sweeps)
    if ts is not None:
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    return datetime.now(timezone.utc)


def scan_datetime_local(sweeps: Sequence[Sweep]) -> datetime:
    """Return scan capture datetime in local time (falls back to current time only if unavailable)."""
    ts = scan_timestamp_epoch(sweeps)
    if ts is not None:
        return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone()
    return datetime.now().astimezone()


def write_export_metadata_sidecar(
    out_path: Path,
    *,
    format_id: str,
    freqs_hz: np.ndarray,
    min_step_khz: float,
    resampled_to_25khz: bool,
    aggregation: AggregationMode,
    sweep_count: int,
    duration_s: float,
    device_info: DeviceInfo | None,
    settings_dict: dict[str, Any] | None,
    session_label: str,
    antenna: str,
    location: str,
    sanity_report: SanityCheckReport | None,
    preset_name: str = "",
    unit_verification: dict[str, Any] | None = None,
    hardware_warnings: tuple[str, ...] = (),
    is_simulated: bool = False,
    scan_timestamp: float | None = None,
    total_sweeps_captured: int | None = None,
    recording_file: str | None = None,
) -> Path:
    """Write `<file>.meta.json` scan metadata sidecar with scan date and export date."""
    now_utc = datetime.now(timezone.utc)
    now_local = now_utc.astimezone()
    if scan_timestamp is not None and math.isfinite(float(scan_timestamp)) and float(scan_timestamp) > 0.0:
        scan_utc = datetime.fromtimestamp(float(scan_timestamp), tz=timezone.utc)
        scan_local = scan_utc.astimezone()
    else:
        scan_utc = now_utc
        scan_local = now_local
    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    s_dict = dict(settings_dict or {})
    sidecar = {
        "schema_version": META_SCHEMA_VERSION,
        "app_name": APP_NAME,
        "app_version": __version__,
        "simulated": bool(is_simulated),
        "source_label": "SIMULATED" if is_simulated else "HARDWARE",
        "date_utc": scan_utc.isoformat(),
        "local_date": scan_local.isoformat(),
        "exported_at_utc": now_utc.isoformat(),
        "exported_at_local": now_local.isoformat(),
        "format": format_id,
        "csv_file": out_path.name,
        "device": device_info.model if device_info else "tinySA Ultra+ ZS406",
        "device_id": device_info.device_id if device_info else "unknown",
        "firmware_version": device_info.firmware_version if device_info else "unknown",
        "device_info": device_info.to_dict() if device_info else None,
        "rbw_khz": s_dict.get("rbw_khz"),
        "step_khz": round(min_step_khz, 3),
        "attenuation_db": s_dict.get("attenuation_db"),
        "lna": s_dict.get("lna"),
        "ultra_mode": s_dict.get("ultra_mode", False),
        "cable_offset_db": s_dict.get("cable_offset_db", 0.0),
        "segment_size": s_dict.get("segment_size", 450),
        "sweep_count": sweep_count,
        "duration_s": round(float(duration_s), 2),
        "antenna": antenna,
        "location": location,
        "session_label": session_label,
        "preset_name": preset_name,
        "aggregation": enum_or_str_value(aggregation),
        "point_count": int(freqs_hz.size),
        "start_mhz": round(float(freqs_hz[0]) / 1e6, 6),
        "stop_mhz": round(float(freqs_hz[-1]) / 1e6, 6),
        "min_step_khz": round(min_step_khz, 3),
        "resampled_to_25khz": resampled_to_25khz,
        "settings": s_dict or None,
        "sanity_checks": sanity_report.to_dict() if sanity_report else None,
        "unit_verification": unit_verification,
        "hardware_warnings": list(hardware_warnings),
    }
    if total_sweeps_captured is not None and int(total_sweeps_captured) > int(sweep_count):
        total_cap = int(total_sweeps_captured)
        dropped = total_cap - int(sweep_count)
        rec_note = (
            f" Recording ({recording_file}) has every sweep."
            if recording_file
            else ""
        )
        sidecar["total_sweeps_captured"] = total_cap
        sidecar["sweeps_dropped"] = dropped
        sidecar["truncated_to_memory_limit"] = True
        sidecar["sweep_truncation_note"] = (
            f"Uses the last {int(sweep_count):,} of {total_cap:,} sweeps.{rec_note}"
        )
        if recording_file:
            sidecar["recording_file"] = recording_file
    meta_path.write_text(dumps_json(sidecar, indent=2) + "\n", encoding="utf-8")
    return meta_path


_write_metadata_sidecar = write_export_metadata_sidecar


def _prepare_checked_sweep_export(
    sweeps: Sequence[Sweep],
    *,
    aggregation: AggregationMode | str,
    device_info: DeviceInfo | None,
    allow_warnings: bool,
    sanity_report: SanityCheckReport | None,
    preset: ScanPreset | None = None,
) -> tuple[
    AggregationMode,
    SanityCheckReport,
    np.ndarray,
    np.ndarray,
    float,
    DeviceInfo,
    dict[str, Any],
]:
    """Run sanity checks and aggregate sweep trace/device metadata for coordination exports."""
    agg = coerce_enum(aggregation, AggregationMode)
    report = (
        sanity_report
        if sanity_report is not None
        else run_pre_export_sanity_checks(sweeps, aggregation=agg, preset=preset)
    )
    if report.has_blocks:
        msg = "; ".join(f"{b.title}: {b.detail}" for b in report.blocks)
        raise ExportValidationError(msg)
    if report.warnings and not allow_warnings:
        msg = "; ".join(f"{w.title}: {w.detail}" for w in report.warnings)
        raise ExportValidationError(msg)

    freqs, amps = aggregate_sweeps(sweeps, mode=agg)
    latest = sweeps[-1]
    duration_s = (
        max(0.0, float(sweeps[-1].timestamp - sweeps[0].timestamp))
        if len(sweeps) >= 2
        else float(latest.sweep_time_s)
    )
    effective_device = device_info or DeviceInfo(
        device_id=latest.device_id,
        model="tinySA Ultra+ ZS406",
        firmware_version=latest.firmware_version,
        hardware_info=latest.hardware_info,
        port="",
        driver_name=latest.raw_mode,
    )
    return agg, report, freqs, amps, duration_s, effective_device, latest.settings.to_dict()


def export_trace_to_wwb_csv(
    output_path: str | Path,
    frequencies_hz: np.ndarray,
    amplitudes_dbm: np.ndarray,
    *,
    enforce_min_step: bool = True,
    aggregation: AggregationMode | str = AggregationMode.MAX_HOLD,
    sweep_count: int = 1,
    duration_s: float = 0.0,
    device_info: DeviceInfo | None = None,
    settings_dict: dict[str, Any] | None = None,
    session_label: str = "",
    antenna: str = "",
    location: str = "",
    sanity_report: SanityCheckReport | None = None,
    write_metadata_sidecar: bool = True,
    preset_name: str = "",
    unit_verification: dict[str, Any] | None = None,
    scan_timestamp: float | None = None,
    total_sweeps_captured: int | None = None,
    recording_file: str | None = None,
) -> WwbExportResult:
    """Write a single aggregated RF trace to a Coordination `.csv` file (WWB / SoundBase / IAS).

    Output is strictly plain ASCII, no BOM, no header row, CRLF (`\\r\\n`) line endings,
    with one decimal place on dBm and no trailing blank lines.
    """
    aggregation = coerce_enum(aggregation, AggregationMode)
    validate_wwb_trace(frequencies_hz, amplitudes_dbm)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if enforce_min_step:
        freqs, amps, resampled = resample_for_wwb_min_step(frequencies_hz, amplitudes_dbm)
    else:
        order = np.argsort(frequencies_hz)
        freqs = np.asarray(frequencies_hz, dtype=np.float64)[order]
        amps = np.asarray(amplitudes_dbm, dtype=np.float64)[order]
        resampled = False

    lines = format_wwb_csv_lines(freqs, amps)
    payload = ("\r\n".join(lines) + "\r\n").encode("ascii")
    out_path.write_bytes(payload)

    diffs = np.diff(freqs) if freqs.size >= 2 else np.array([0.0])
    min_step_khz = float(np.min(diffs)) / 1e3 if diffs.size > 0 else 0.0

    hw_warnings = _hardware_export_warnings(device_info, float(freqs[-1]) / 1e6)
    meta_path: Path | None = None
    if write_metadata_sidecar:
        meta_path = _write_metadata_sidecar(
            out_path,
            format_id="shure_wireless_workbench_csv",
            freqs_hz=freqs,
            min_step_khz=min_step_khz,
            resampled_to_25khz=resampled,
            aggregation=aggregation,
            sweep_count=sweep_count,
            duration_s=duration_s,
            device_info=device_info,
            settings_dict=settings_dict,
            session_label=session_label,
            antenna=antenna,
            location=location,
            sanity_report=sanity_report,
            preset_name=preset_name,
            unit_verification=unit_verification,
            hardware_warnings=hw_warnings,
            scan_timestamp=scan_timestamp,
            total_sweeps_captured=total_sweeps_captured,
            recording_file=recording_file,
        )

    return WwbExportResult(
        output_path=out_path,
        metadata_path=meta_path,
        point_count=int(freqs.size),
        sweep_count=sweep_count,
        aggregation=aggregation,
        start_mhz=float(freqs[0]) / 1e6,
        stop_mhz=float(freqs[-1]) / 1e6,
        min_step_khz=min_step_khz,
        resampled_to_25khz=resampled,
        hardware_warnings=hw_warnings,
    )


def export_sweeps_to_wwb_csv(
    output_path: str | Path,
    sweeps: Sequence[Sweep],
    *,
    aggregation: AggregationMode | str = AggregationMode.MAX_HOLD,
    enforce_min_step: bool = True,
    device_info: DeviceInfo | None = None,
    session_label: str = "",
    antenna: str = "",
    location: str = "",
    allow_warnings: bool = True,
    write_metadata_sidecar: bool = True,
    sanity_report: SanityCheckReport | None = None,
    preset: ScanPreset | None = None,
    unit_verification: dict[str, Any] | None = None,
    allow_simulated: bool = False,
    total_sweeps_captured: int | None = None,
    recording_file: str | None = None,
) -> WwbExportResult:
    """Validate, aggregate, and export captured sweeps to a Coordination CSV file."""
    if not allow_simulated and is_simulated_scan(sweeps, device_info):
        raise ExportValidationError(SIMULATED_COORDINATION_BLOCK_MSG)
    agg, report, freqs, amps, duration_s, effective_device, settings_dict = (
        _prepare_checked_sweep_export(
            sweeps,
            aggregation=aggregation,
            device_info=device_info,
            allow_warnings=allow_warnings,
            sanity_report=sanity_report,
            preset=preset,
        )
    )
    return export_trace_to_wwb_csv(
        output_path=output_path,
        frequencies_hz=freqs,
        amplitudes_dbm=amps,
        enforce_min_step=enforce_min_step,
        aggregation=agg,
        sweep_count=len(sweeps),
        duration_s=duration_s,
        device_info=effective_device,
        settings_dict=settings_dict,
        session_label=session_label,
        antenna=antenna,
        location=location,
        sanity_report=report,
        write_metadata_sidecar=write_metadata_sidecar,
        preset_name=preset.name if preset is not None else "",
        unit_verification=unit_verification,
        scan_timestamp=scan_timestamp_epoch(sweeps),
        total_sweeps_captured=total_sweeps_captured,
        recording_file=recording_file,
    )


def format_wsm_csv_lines(
    frequencies_hz: np.ndarray,
    amplitudes_dbm: np.ndarray,
    *,
    captured_at: datetime | None = None,
) -> list[str]:
    """Format `(frequencies_hz, amplitudes_dbm)` as RF Explorer WSM-compatible semicolon CSV lines."""
    validate_wwb_trace(frequencies_hz, amplitudes_dbm)
    order = np.argsort(frequencies_hz)
    freqs = np.asarray(frequencies_hz, dtype=np.float64)[order]
    amps = np.asarray(amplitudes_dbm, dtype=np.float64)[order]

    dt = captured_at or datetime.now()
    start_hz = int(round(float(freqs[0])))
    stop_hz = int(round(float(freqs[-1])))
    lines = [
        "Receiver;Date/Time;RFUnit;FrequencyRange",
        f'"RF Explorer";"{dt.strftime("%Y-%m-%d %H:%M:%S")}";"tinySA Ultra+ ZS406";"{start_hz}-{stop_hz}"',
        "Frequency(Hz);Amplitude(dBm)",
    ]
    for freq_hz, amp_dbm in zip(freqs, amps, strict=True):
        amp_val = float(amp_dbm)
        if abs(amp_val) < 0.05:
            amp_val = 0.0
        lines.append(f"{int(round(float(freq_hz)))};{amp_val:.1f}")
    return lines


def export_sweeps_to_wsm_csv(
    output_path: str | Path,
    sweeps: Sequence[Sweep],
    *,
    aggregation: AggregationMode | str = AggregationMode.MAX_HOLD,
    device_info: DeviceInfo | None = None,
    session_label: str = "",
    antenna: str = "",
    location: str = "",
    allow_warnings: bool = True,
    write_metadata_sidecar: bool = True,
    sanity_report: SanityCheckReport | None = None,
    preset: ScanPreset | None = None,
    unit_verification: dict[str, Any] | None = None,
    allow_simulated: bool = False,
    total_sweeps_captured: int | None = None,
    recording_file: str | None = None,
) -> WsmExportResult:
    """Validate, aggregate, and export sweeps to a Sennheiser WSM (RF Explorer-compatible) CSV."""
    if not allow_simulated and is_simulated_scan(sweeps, device_info):
        raise ExportValidationError(SIMULATED_COORDINATION_BLOCK_MSG)
    agg, report, freqs, amps, duration_s, effective_device, settings_dict = (
        _prepare_checked_sweep_export(
            sweeps,
            aggregation=aggregation,
            device_info=device_info,
            allow_warnings=allow_warnings,
            sanity_report=sanity_report,
            preset=preset,
        )
    )
    order = np.argsort(freqs)
    freqs = freqs[order]
    amps = amps[order]

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = format_wsm_csv_lines(freqs, amps, captured_at=scan_datetime_local(sweeps))
    out_path.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))

    diffs = np.diff(freqs) if freqs.size >= 2 else np.array([0.0])
    min_step_khz = float(np.min(diffs)) / 1e3 if diffs.size > 0 else 0.0

    hw_warnings = _hardware_export_warnings(effective_device, float(freqs[-1]) / 1e6)
    meta_path: Path | None = None
    if write_metadata_sidecar:
        meta_path = _write_metadata_sidecar(
            out_path,
            format_id="sennheiser_wsm_rf_explorer_csv",
            freqs_hz=freqs,
            min_step_khz=min_step_khz,
            resampled_to_25khz=False,
            aggregation=agg,
            sweep_count=len(sweeps),
            duration_s=duration_s,
            device_info=effective_device,
            settings_dict=settings_dict,
            session_label=session_label,
            antenna=antenna,
            location=location,
            sanity_report=report,
            preset_name=preset.name if preset is not None else "",
            unit_verification=unit_verification,
            hardware_warnings=hw_warnings,
            scan_timestamp=scan_timestamp_epoch(sweeps),
            total_sweeps_captured=total_sweeps_captured,
            recording_file=recording_file,
        )

    return WsmExportResult(
        output_path=out_path,
        metadata_path=meta_path,
        point_count=int(freqs.size),
        sweep_count=len(sweeps),
        aggregation=agg,
        start_mhz=float(freqs[0]) / 1e6,
        stop_mhz=float(freqs[-1]) / 1e6,
        min_step_khz=min_step_khz,
        hardware_warnings=hw_warnings,
    )


def export_sweeps_to_session_archive(
    output_path: str | Path,
    sweeps: Sequence[Sweep],
    *,
    device_info: DeviceInfo | None = None,
    notes: str = "",
    antenna: str = "",
    location: str = "",
    extra: dict[str, Any] | None = None,
) -> SessionArchiveExportResult:
    """Save all sweeps currently in memory to a replayable `.jsonl.gz` (or `.jsonl`) session file."""
    if not sweeps:
        raise ValueError("Cannot archive an empty list of sweeps.")
    from pedestal_rf.recording import SessionRecorder

    out_path = Path(output_path)
    lower_name = out_path.name.lower()
    if not (lower_name.endswith(".jsonl.gz") or lower_name.endswith(".jsonl")):
        out_path = Path(str(out_path) + ".jsonl.gz")

    latest = sweeps[-1]
    is_sim = is_simulated_scan(sweeps, device_info)
    if is_sim:
        out_path = ensure_simulated_filename(out_path, is_simulated=True)
    effective_device = device_info or DeviceInfo(
        device_id=latest.device_id,
        model="tinySA Ultra+ ZS406",
        firmware_version=latest.firmware_version,
        hardware_info=latest.hardware_info,
        port="",
        driver_name=latest.raw_mode,
    )
    merged_extra = dict(extra or {})
    merged_extra["app_name"] = APP_NAME
    merged_extra["app_version"] = __version__
    merged_extra["simulated"] = is_sim
    merged_extra["source_label"] = "SIMULATED" if is_sim else "HARDWARE"
    with SessionRecorder(
        out_path,
        effective_device,
        notes=notes,
        antenna=antenna,
        location=location,
        extra=merged_extra,
    ) as recorder:
        for sweep in sweeps:
            recorder.write_sweep(sweep)

    freqs = np.asarray(latest.frequencies_hz, dtype=np.float64)
    return SessionArchiveExportResult(
        output_path=out_path,
        sweep_count=len(sweeps),
        start_mhz=float(np.min(freqs)) / 1e6,
        stop_mhz=float(np.max(freqs)) / 1e6,
        point_count=int(freqs.size),
    )


def export_sweeps_to_generic_csv(
    output_path: str | Path,
    sweeps: Sequence[Sweep],
    *,
    aggregation: AggregationMode | str = AggregationMode.MAX_HOLD,
    session_label: str = "",
    device_info: DeviceInfo | None = None,
    antenna: str = "",
    location: str = "",
    write_metadata_sidecar: bool = False,
    total_sweeps_captured: int | None = None,
    recording_file: str | None = None,
) -> GenericCsvExportResult:
    """Export an aggregated trace as a standard CSV with headers for general analysis."""
    if not sweeps:
        raise ValueError("Cannot export an empty list of sweeps.")
    aggregation = coerce_enum(aggregation, AggregationMode)
    is_sim = is_simulated_scan(sweeps, device_info)

    freqs, selected_amps = aggregate_sweeps(sweeps, mode=aggregation)
    _, max_amps = aggregate_sweeps(sweeps, mode=AggregationMode.MAX_HOLD)
    _, avg_amps = aggregate_sweeps(sweeps, mode=AggregationMode.AVERAGE)
    validate_wwb_trace(freqs, selected_amps)

    order = np.argsort(freqs)
    freqs = freqs[order]
    selected_amps = selected_amps[order]
    max_amps = max_amps[order]
    avg_amps = avg_amps[order]

    out_path = ensure_simulated_filename(Path(output_path), is_simulated=is_sim)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header = "frequency_hz,frequency_mhz,amplitude_dbm,max_hold_dbm,average_dbm"
    lines = [header]
    for f_hz, amp, m_amp, a_amp in zip(freqs, selected_amps, max_amps, avg_amps, strict=True):
        lines.append(
            f"{float(f_hz):.1f},{float(f_hz) / 1e6:.6f},"
            f"{float(amp):.3f},{float(m_amp):.3f},{float(a_amp):.3f}"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if write_metadata_sidecar or is_sim:
        latest = sweeps[-1]
        diffs = np.diff(freqs) if freqs.size >= 2 else np.array([0.0])
        min_step_khz = float(np.min(diffs)) / 1e3 if diffs.size > 0 else 0.0
        duration_s = (
            max(0.0, float(sweeps[-1].timestamp - sweeps[0].timestamp))
            if len(sweeps) >= 2
            else float(latest.sweep_time_s)
        )
        write_export_metadata_sidecar(
            out_path,
            format_id="analysis_csv",
            freqs_hz=freqs,
            min_step_khz=min_step_khz,
            resampled_to_25khz=False,
            aggregation=aggregation,
            sweep_count=len(sweeps),
            duration_s=duration_s,
            device_info=device_info,
            settings_dict=latest.settings.to_dict(),
            session_label=session_label,
            antenna=antenna,
            location=location,
            sanity_report=None,
            is_simulated=is_sim,
            scan_timestamp=scan_timestamp_epoch(sweeps),
            total_sweeps_captured=total_sweeps_captured,
            recording_file=recording_file,
        )

    return GenericCsvExportResult(
        output_path=out_path,
        point_count=int(freqs.size),
        sweep_count=len(sweeps),
        aggregation=aggregation,
        start_mhz=float(freqs[0]) / 1e6,
        stop_mhz=float(freqs[-1]) / 1e6,
    )
