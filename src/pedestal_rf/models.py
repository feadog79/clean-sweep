"""Core domain models for RF sweep capture, device metadata, and safety checks."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

E = TypeVar("E", bound=Enum)


class UnsupportedSchemaVersionError(ValueError):
    """Raised when a file uses a schema_version newer than this Pedestal RF build supports."""


def validate_schema_version(
    data: Mapping[str, Any],
    *,
    current_version: int,
    format_label: str,
    default_legacy_version: int = 1,
) -> int:
    """Validate `schema_version` on loaded JSON data; accept older versions, reject newer ones."""
    raw = data.get("schema_version")
    if raw is None:
        return int(default_legacy_version)
    if isinstance(raw, bool):
        raise UnsupportedSchemaVersionError(
            f"{format_label} has an invalid schema_version ({raw!r})."
        )
    try:
        version = int(raw)
    except (TypeError, ValueError) as exc:
        raise UnsupportedSchemaVersionError(
            f"{format_label} has an invalid schema_version ({raw!r})."
        ) from exc
    if version > int(current_version):
        raise UnsupportedSchemaVersionError(
            f"{format_label} uses schema version {version}, which is newer than supported "
            f"version {int(current_version)}. Update Pedestal RF to open this file."
        )
    return version


def coerce_enum(value: E | str, enum_cls: type[E]) -> E:
    """Convert `value` (an Enum member or its raw value string) to an `enum_cls` member."""
    if isinstance(value, enum_cls):
        return value
    return enum_cls(value)


def enum_or_str_value(value: Enum | str) -> str:
    """Return raw value string from either an Enum member or a plain string."""
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)


def json_default(obj: Any) -> Any:
    """Shared JSON serializer default supporting Enum, Path, and NumPy scalars."""
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dumps_json(
    data: Any,
    *,
    indent: int | None = None,
    separators: tuple[str, str] | None = None,
) -> str:
    """Serialize `data` using the unified Enum-aware JSON helper."""
    return json.dumps(data, indent=indent, separators=separators, default=json_default)


# tinySA Ultra+ ZS406 hardware limits
NORMAL_MODE_MIN_HZ = 100_000            # 100 kHz (0.1 MHz)
NORMAL_MODE_MAX_HZ = 900_000_000        # 900 MHz (Normal / fundamental mode)
ULTRA_MODE_MAX_HZ = 5_400_000_000       # 5.4 GHz (Ultra harmonic mode on ZS406)
MAX_SAFE_INPUT_DBM = 6.0                # Ultra family max safe RF input at 0 dB atten (+6 dBm)
TINYSA_BASIC_MAX_SAFE_INPUT_DBM = 10.0  # Original tinySA Basic max safe RF input (+10 dBm)
INPUT_WARNING_DBM = -10.0               # Amber warning: approaching 0 dBm
INPUT_DANGER_DBM = -3.0                 # Red danger: near/at/above 0 dBm


class SafetyLevel(str, Enum):
    """Input RF power safety status relative to the active analyzer limit (+6 dBm Ultra, +10 dBm Basic)."""

    OK = "ok"
    WARNING = "warning"
    DANGER = "danger"


@dataclass(frozen=True)
class SafetyAssessment:
    """Result of checking a sweep's peak power against safe input thresholds."""

    level: SafetyLevel
    peak_dbm: float
    peak_freq_hz: float
    message: str


def evaluate_input_safety(
    frequencies_hz: np.ndarray,
    amplitudes_dbm: np.ndarray,
    warning_dbm: float = INPUT_WARNING_DBM,
    danger_dbm: float = INPUT_DANGER_DBM,
    *,
    raw_peak_dbm: float | None = None,
    max_safe_input_dbm: float | None = MAX_SAFE_INPUT_DBM,
) -> SafetyAssessment:
    """Evaluate peak SMA input power against analyzer RF input safety thresholds.

    If `raw_peak_dbm` is supplied (pre-cable-offset hardware reading), it is used
    for the safety check so a software cable/antenna offset never hides hardware overload.
    """
    if amplitudes_dbm.size == 0 or frequencies_hz.size == 0:
        return SafetyAssessment(
            level=SafetyLevel.OK,
            peak_dbm=float("-inf"),
            peak_freq_hz=0.0,
            message="No sweep data.",
        )

    peak_idx = int(np.argmax(amplitudes_dbm))
    peak_dbm = float(raw_peak_dbm) if raw_peak_dbm is not None else float(amplitudes_dbm[peak_idx])
    peak_freq_hz = float(frequencies_hz[peak_idx])
    peak_mhz = peak_freq_hz / 1e6

    if max_safe_input_dbm is not None:
        limit_danger = f"max safe input is +{max_safe_input_dbm:.0f} dBm"
        limit_warn = f"max safe input +{max_safe_input_dbm:.0f} dBm"
    else:
        limit_danger = "check analyzer max safe input specification"
        limit_warn = "check analyzer max safe input specification"

    if peak_dbm >= danger_dbm:
        return SafetyAssessment(
            level=SafetyLevel.DANGER,
            peak_dbm=peak_dbm,
            peak_freq_hz=peak_freq_hz,
            message=(
                f"DANGER: Input {peak_dbm:+.1f} dBm at {peak_mhz:.3f} MHz! "
                f"Approaching/exceeding 0 dBm ({limit_danger}). "
                "Disconnect or add external RF attenuation immediately!"
            ),
        )
    if peak_dbm >= warning_dbm:
        return SafetyAssessment(
            level=SafetyLevel.WARNING,
            peak_dbm=peak_dbm,
            peak_freq_hz=peak_freq_hz,
            message=(
                f"WARNING: High input level {peak_dbm:+.1f} dBm at {peak_mhz:.3f} MHz "
                f"(approaching 0 dBm; {limit_warn}). "
                "Increase attenuation, turn LNA OFF, and verify antenna distribution output."
            ),
        )
    return SafetyAssessment(
        level=SafetyLevel.OK,
        peak_dbm=peak_dbm,
        peak_freq_hz=peak_freq_hz,
        message=f"Input level safe (peak {peak_dbm:+.1f} dBm at {peak_mhz:.3f} MHz).",
    )


@dataclass(frozen=True)
class OverlapBoundaryRecord:
    """Single-pass overlap measurement for one adjacent segment boundary."""

    left_segment_index: int
    right_segment_index: int
    overlap_start_mhz: float
    overlap_stop_mhz: float
    overlap_points: int
    near_floor_points: int
    signed_diff_db: float  # median(left_baseline) - median(right_baseline)
    inconclusive: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "left_segment_index": self.left_segment_index,
            "right_segment_index": self.right_segment_index,
            "overlap_start_mhz": round(self.overlap_start_mhz, 6),
            "overlap_stop_mhz": round(self.overlap_stop_mhz, 6),
            "overlap_points": self.overlap_points,
            "near_floor_points": self.near_floor_points,
            "signed_diff_db": round(self.signed_diff_db, 4),
            "inconclusive": self.inconclusive,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OverlapBoundaryRecord:
        return cls(
            left_segment_index=int(data["left_segment_index"]),
            right_segment_index=int(data["right_segment_index"]),
            overlap_start_mhz=float(data["overlap_start_mhz"]),
            overlap_stop_mhz=float(data["overlap_stop_mhz"]),
            overlap_points=int(data.get("overlap_points", 0)),
            near_floor_points=int(data.get("near_floor_points", 0)),
            signed_diff_db=float(data["signed_diff_db"]),
            inconclusive=bool(data.get("inconclusive", False)),
        )


@dataclass(frozen=True)
class SweepSettings:
    """Analyzer RF configuration used to capture a sweep."""

    start_hz: int
    stop_hz: int
    points: int = 450
    rbw_khz: float | None = None          # Explicit discrete RBW in kHz (None only for legacy replays)
    lna: bool = False                     # Default OFF
    attenuation_db: int | None = 0        # Fixed integer 0..31 dB (None = auto; locked during recording)
    ultra_mode: bool = False              # Default OFF (Normal <= 900 MHz; Ultra <= 5.4 GHz)
    cable_offset_db: float = 0.0          # Software offset added to readings (+ for loss/pad, - for amp)
    segment_size: int = 450               # Max points per single tinySA sweep before segmenting
    overlap_mhz: float = 2.0              # Overlap between adjacent segments (~2 MHz)
    avoid_ranges_mhz: tuple[tuple[float, float], ...] = ()  # Additional intervals to avoid placing joins

    @property
    def step_hz(self) -> float:
        return float(self.stop_hz - self.start_hz) / max(1, self.points - 1)

    @property
    def step_khz(self) -> float:
        return self.step_hz / 1e3

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "start_hz": self.start_hz,
            "stop_hz": self.stop_hz,
            "points": self.points,
            "rbw_khz": self.rbw_khz,
            "lna": self.lna,
            "attenuation_db": self.attenuation_db,
            "ultra_mode": self.ultra_mode,
            "cable_offset_db": self.cable_offset_db,
            "segment_size": self.segment_size,
            "overlap_mhz": self.overlap_mhz,
        }
        if self.avoid_ranges_mhz:
            out["avoid_ranges_mhz"] = [[float(lo), float(hi)] for lo, hi in self.avoid_ranges_mhz]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SweepSettings:
        raw_avoid = data.get("avoid_ranges_mhz") or ()
        avoid = tuple((float(r[0]), float(r[1])) for r in raw_avoid if len(r) == 2)
        return cls(
            start_hz=int(data["start_hz"]),
            stop_hz=int(data["stop_hz"]),
            points=int(data["points"]),
            rbw_khz=None if data.get("rbw_khz") is None else float(data["rbw_khz"]),
            lna=bool(data.get("lna", False)),
            attenuation_db=(
                None if data.get("attenuation_db") is None else int(data["attenuation_db"])
            ),
            ultra_mode=bool(data.get("ultra_mode", False)),
            cable_offset_db=float(data.get("cable_offset_db", 0.0)),
            segment_size=int(data.get("segment_size", 450)),
            overlap_mhz=float(data.get("overlap_mhz", 2.0)),
            avoid_ranges_mhz=avoid,
        )


@dataclass(frozen=True)
class DeviceCapabilities:
    """Static capabilities reported by a spectrum analyzer driver."""

    model_name: str
    min_freq_hz: int
    max_freq_hz: int
    normal_max_freq_hz: int
    min_points: int
    max_points: int
    default_points: int
    rbw_options_khz: tuple[float, ...]
    supports_lna: bool
    attenuation_min_db: int
    attenuation_max_db: int
    lna_attenuation_mutually_exclusive: bool = True
    max_safe_input_dbm: float | None = MAX_SAFE_INPUT_DBM
    warning_threshold_dbm: float = INPUT_WARNING_DBM
    danger_threshold_dbm: float = INPUT_DANGER_DBM
    model_id: str = "tinysa_ultra_plus_zs406"
    supports_ultra: bool = True
    supports_high_input: bool = False
    high_input_min_hz: int | None = None
    high_input_max_hz: int | None = None
    attenuator_on_high_input: bool = True
    high_input_has_no_spur_removal: bool = False
    tested: bool = True
    cal_freq_hz: int = 30_000_000
    cal_expected_dbm: float = -35.6
    device_family: str = "tinysa"
    rbw_auto_only: bool = False
    attenuation_options_db: tuple[int, ...] | None = None
    supports_cal_verification: bool = True
    dc_block_notice: str = ""
    max_points_per_sweep: int = 450
    dual_port_main_label: str = "Low Input"
    dual_port_high_label: str = "High Input"


@dataclass(frozen=True)
class DeviceInfo:
    """Identifying metadata read from a connected spectrum analyzer."""

    device_id: str
    model: str
    firmware_version: str
    hardware_info: str
    port: str
    driver_name: str
    model_id: str = "tinysa_ultra_plus_zs406"
    tested: bool = True
    model_override: bool = False
    device_family: str = "tinysa"

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "model": self.model,
            "firmware_version": self.firmware_version,
            "hardware_info": self.hardware_info,
            "port": self.port,
            "driver_name": self.driver_name,
            "model_id": self.model_id,
            "tested": self.tested,
            "model_override": self.model_override,
            "device_family": self.device_family,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeviceInfo:
        return cls(
            device_id=str(data.get("device_id", "unknown")),
            model=str(data.get("model", "unknown")),
            firmware_version=str(data.get("firmware_version", "unknown")),
            hardware_info=str(data.get("hardware_info", "")),
            port=str(data.get("port", "")),
            driver_name=str(data.get("driver_name", "unknown")),
            model_id=str(data.get("model_id", "tinysa_ultra_plus_zs406")),
            tested=bool(data.get("tested", True)),
            model_override=bool(data.get("model_override", False)),
            device_family=str(data.get("device_family", "tinysa")),
        )


@dataclass(frozen=True)
class Sweep:
    """Single captured RF spectrum sweep (single or stitched segmented sweep)."""

    timestamp: float                       # Unix epoch seconds (UTC)
    frequencies_hz: np.ndarray             # 1D float64 array of frequencies in Hz
    amplitudes_dbm: np.ndarray             # 1D float64 array of levels in dBm (includes cable_offset_db)
    device_id: str
    firmware_version: str
    settings: SweepSettings
    sweep_time_s: float = 0.0              # Measured duration of this sweep in seconds
    hardware_info: str = ""
    raw_mode: str = "scanraw"              # "scanraw", "scan", "simulated", or "replay"
    raw_peak_dbm: float | None = None      # Pre-offset peak at SMA input for hardware safety checks
    segment_count: int = 1                 # Number of segments stitched into this sweep
    overlap_max_diff_db: float = 0.0       # Worst single-pass overlap median delta across boundaries
    overlap_warnings: tuple[str, ...] = () # Legacy single-pass warning strings if any
    overlap_boundaries: tuple[OverlapBoundaryRecord, ...] = ()  # Structured per-boundary overlap measurements

    @property
    def frequencies_mhz(self) -> np.ndarray:
        return self.frequencies_hz / 1e6

    @property
    def iso_timestamp(self) -> str:
        return datetime.fromtimestamp(self.timestamp, tz=timezone.utc).isoformat()


@dataclass(frozen=True)
class SessionMetadata:
    """Top-level header stored at the beginning of every recorded scan session."""

    schema_version: int
    created_at_utc: str
    device_info: DeviceInfo
    notes: str = ""
    antenna: str = ""
    location: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "session_header",
            "schema_version": self.schema_version,
            "created_at_utc": self.created_at_utc,
            "device_info": self.device_info.to_dict(),
            "notes": self.notes,
            "antenna": self.antenna,
            "location": self.location,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionMetadata:
        ver = validate_schema_version(
            data,
            current_version=1,
            format_label="Session file",
            default_legacy_version=1,
        )
        return cls(
            schema_version=ver,
            created_at_utc=str(data.get("created_at_utc", "")),
            device_info=DeviceInfo.from_dict(data.get("device_info", {})),
            notes=str(data.get("notes", "")),
            antenna=str(data.get("antenna", "")),
            location=str(data.get("location", "")),
            extra=dict(data.get("extra", {})),
        )
