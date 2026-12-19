"""Internal spur detection, matching, and persistent per-unit storage."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from clean_sweep.models import (
    UnsupportedSchemaVersionError,
    dumps_json,
    validate_schema_version,
)

SPURS_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class InternalSpur:
    """Single detected internal analyzer spur mapped with no antenna attached."""

    freq_mhz: float
    level_dbm: float
    above_floor_db: float
    is_30mhz_multiple: bool = False
    harmonic_mhz: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "freq_mhz": round(float(self.freq_mhz), 6),
            "level_dbm": round(float(self.level_dbm), 2),
            "above_floor_db": round(float(self.above_floor_db), 2),
            "is_30mhz_multiple": bool(self.is_30mhz_multiple),
            "harmonic_mhz": None if self.harmonic_mhz is None else round(float(self.harmonic_mhz), 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InternalSpur:
        harmonic = data.get("harmonic_mhz")
        return cls(
            freq_mhz=float(data.get("freq_mhz", 0.0)),
            level_dbm=float(data.get("level_dbm", -100.0)),
            above_floor_db=float(data.get("above_floor_db", 0.0)),
            is_30mhz_multiple=bool(data.get("is_30mhz_multiple", False)),
            harmonic_mhz=None if harmonic is None else float(harmonic),
        )


@dataclass(frozen=True)
class SpurMapResult:
    """Completed internal spur mapping snapshot stored per physical unit and firmware."""

    mapped_at_utc: str
    device_id: str
    serial_number: str
    model_id: str
    model_name: str
    firmware_version: str
    termination: str  # "terminator" or "jumper"
    start_mhz: float
    stop_mhz: float
    step_khz: float
    rbw_khz: float | None
    duration_s: float
    sweep_count: int
    spurs: tuple[InternalSpur, ...]

    @property
    def unit_id(self) -> str:
        return self.serial_number or self.device_id

    @property
    def storage_key(self) -> str:
        return spur_storage_key(self.unit_id, self.firmware_version)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mapped_at_utc": self.mapped_at_utc,
            "device_id": self.device_id,
            "serial_number": self.serial_number,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "firmware_version": self.firmware_version,
            "termination": self.termination,
            "start_mhz": round(float(self.start_mhz), 6),
            "stop_mhz": round(float(self.stop_mhz), 6),
            "step_khz": round(float(self.step_khz), 3),
            "rbw_khz": None if self.rbw_khz is None else float(self.rbw_khz),
            "duration_s": round(float(self.duration_s), 2),
            "sweep_count": int(self.sweep_count),
            "spurs": [s.to_dict() for s in self.spurs],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpurMapResult:
        raw_spurs = data.get("spurs") or []
        spurs = tuple(
            InternalSpur.from_dict(item)
            for item in raw_spurs
            if isinstance(item, dict)
        )
        rbw = data.get("rbw_khz")
        return cls(
            mapped_at_utc=str(data.get("mapped_at_utc", "")),
            device_id=str(data.get("device_id", "")),
            serial_number=str(data.get("serial_number", "")),
            model_id=str(data.get("model_id", "")),
            model_name=str(data.get("model_name", "")),
            firmware_version=str(data.get("firmware_version", "")),
            termination=str(data.get("termination", "terminator")),
            start_mhz=float(data.get("start_mhz", 0.0)),
            stop_mhz=float(data.get("stop_mhz", 0.0)),
            step_khz=float(data.get("step_khz", 0.0)),
            rbw_khz=None if rbw is None else float(rbw),
            duration_s=float(data.get("duration_s", 0.0)),
            sweep_count=int(data.get("sweep_count", 0)),
            spurs=spurs,
        )


def spur_storage_key(unit_id: str, firmware_version: str) -> str:
    """Stable storage key combining unit serial/device ID and firmware version."""
    return f"{unit_id}|{firmware_version}"


def detect_internal_spurs(
    freqs_hz: np.ndarray,
    max_hold_dbm: np.ndarray,
    *,
    threshold_db: float = 6.0,
    local_window_mhz: float = 2.0,
    harmonic_base_mhz: float = 30.0,
) -> list[InternalSpur]:
    """Detect narrow internal spurs rising more than `threshold_db` above local median floor."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    amps = np.asarray(max_hold_dbm, dtype=np.float64)
    if freqs.size < 3 or amps.size != freqs.size:
        return []
    if not np.any(np.isfinite(amps)):
        return []

    order = np.argsort(freqs)
    freqs = freqs[order]
    amps = amps[order]
    if not np.all(np.isfinite(amps)):
        finite_med = float(np.median(amps[np.isfinite(amps)]))
        amps = np.where(np.isfinite(amps), amps, finite_med)

    diffs_mhz = np.abs(np.diff(freqs)) / 1e6
    step_mhz = float(np.median(diffs_mhz[diffs_mhz > 0])) if np.any(diffs_mhz > 0) else 0.1

    target_win = int(round(max(0.1, float(local_window_mhz)) / max(1e-6, step_mhz)))
    win = max(9, min(101, target_win))
    if win % 2 == 0:
        win += 1
    if win > freqs.size:
        win = freqs.size if freqs.size % 2 == 1 else max(3, freqs.size - 1)

    if freqs.size >= win and win >= 3:
        pad = win // 2
        padded = np.pad(amps, pad_width=pad, mode="edge")
        local_floor = np.median(sliding_window_view(padded, win), axis=1)
    else:
        local_floor = np.full(amps.shape, float(np.median(amps)), dtype=np.float64)

    excess = amps - local_floor
    above_idx = np.where(excess > float(threshold_db))[0]
    if above_idx.size == 0:
        return []

    # Group contiguous above-threshold bins (allowing 1-bin dip merge) into spur peaks
    runs: list[tuple[int, int]] = []
    run_start = int(above_idx[0])
    run_end = int(above_idx[0])
    for raw_i in above_idx[1:]:
        idx = int(raw_i)
        if idx - run_end <= 2:
            run_end = idx
        else:
            runs.append((run_start, run_end))
            run_start = idx
            run_end = idx
    runs.append((run_start, run_end))

    harmonic_tol_mhz = max(0.2, 1.5 * step_mhz)
    spurs: list[InternalSpur] = []
    for s_idx, e_idx in runs:
        peak_offset = int(np.argmax(excess[s_idx : e_idx + 1]))
        peak_idx = s_idx + peak_offset
        freq_mhz = float(freqs[peak_idx]) / 1e6
        level_dbm = float(amps[peak_idx])
        above_db = float(excess[peak_idx])

        nearest_mult = round(freq_mhz / harmonic_base_mhz) * harmonic_base_mhz
        is_mult = nearest_mult > 0 and abs(freq_mhz - nearest_mult) <= harmonic_tol_mhz
        spurs.append(
            InternalSpur(
                freq_mhz=freq_mhz,
                level_dbm=level_dbm,
                above_floor_db=above_db,
                is_30mhz_multiple=is_mult,
                harmonic_mhz=float(nearest_mult) if is_mult else None,
            )
        )

    spurs.sort(key=lambda sp: sp.freq_mhz)
    return spurs


def match_internal_spur(
    peak_mhz: float,
    width_khz: float,
    step_khz: float,
    spurs: Sequence[InternalSpur],
) -> InternalSpur | None:
    """Return a matching mapped spur if a signal is narrow and aligned with a known spur."""
    if not spurs:
        return None
    max_narrow_width_khz = max(600.0, 6.0 * max(1.0, float(step_khz)))
    if float(width_khz) > max_narrow_width_khz:
        return None
    tol_mhz = max(0.15, 1.5 * (max(1.0, float(step_khz)) / 1000.0))
    best: InternalSpur | None = None
    best_dist = tol_mhz + 1.0
    for spur in spurs:
        dist = abs(float(peak_mhz) - float(spur.freq_mhz))
        if dist <= tol_mhz and dist < best_dist:
            best = spur
            best_dist = dist
    return best


def default_spurs_path() -> Path:
    """Default per-user config path storing per-unit internal spur maps."""
    from clean_sweep.platform_utils import get_app_data_dir

    return get_app_data_dir() / "internal_spurs.json"


class SpurMapStore:
    """Persists mapped internal spur lists keyed by unit serial/device ID and firmware."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_spurs_path()
        self._records: dict[str, SpurMapResult] = {}
        self.load()

    def load(self) -> None:
        self._records = {}
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                validate_schema_version(
                    raw,
                    current_version=SPURS_SCHEMA_VERSION,
                    format_label="Internal spur map file",
                )
                recs = raw.get("spur_maps")
                if isinstance(recs, dict):
                    for key, payload in recs.items():
                        if isinstance(payload, dict):
                            self._records[str(key)] = SpurMapResult.from_dict(payload)
        except UnsupportedSchemaVersionError:
            raise
        except (OSError, ValueError, TypeError):
            pass

    def get(self, unit_id: str, firmware_version: str) -> SpurMapResult | None:
        return self._records.get(spur_storage_key(unit_id, firmware_version))

    def save_result(self, result: SpurMapResult) -> None:
        self._records[result.storage_key] = result
        self._persist()

    def _persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SPURS_SCHEMA_VERSION,
            "spur_maps": {k: v.to_dict() for k, v in sorted(self._records.items())},
        }
        self.path.write_text(dumps_json(payload, indent=2) + "\n", encoding="utf-8")


def now_utc_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()
