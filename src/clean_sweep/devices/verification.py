"""CAL-output unit verification evaluator and persistent settings store."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from clean_sweep.devices.profiles import TinySAProfile
from clean_sweep.models import (
    UnsupportedSchemaVersionError,
    dumps_json,
    validate_schema_version,
)

VERIFICATIONS_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class UnitVerificationResult:
    """Result of running the built-in 30 MHz CAL output verification sweep."""

    verified_at_utc: str
    device_id: str
    model_id: str
    model_name: str
    firmware_version: str
    expected_freq_mhz: float
    measured_freq_mhz: float
    freq_error_khz: float
    step_khz: float
    expected_level_dbm: float
    measured_level_dbm: float
    level_error_db: float
    level_tolerance_db: float
    passed: bool
    summary: str
    sweep_frequencies_hz: tuple[float, ...] | None = None
    sweep_amplitudes_dbm: tuple[float, ...] | None = None

    @property
    def storage_key(self) -> str:
        return verification_storage_key(self.device_id, self.model_id, self.firmware_version)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified_at_utc": self.verified_at_utc,
            "device_id": self.device_id,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "firmware_version": self.firmware_version,
            "expected_freq_mhz": round(self.expected_freq_mhz, 6),
            "measured_freq_mhz": round(self.measured_freq_mhz, 6),
            "freq_error_khz": round(self.freq_error_khz, 3),
            "step_khz": round(self.step_khz, 3),
            "expected_level_dbm": round(self.expected_level_dbm, 2),
            "measured_level_dbm": round(self.measured_level_dbm, 2),
            "level_error_db": round(self.level_error_db, 2),
            "level_tolerance_db": round(self.level_tolerance_db, 2),
            "passed": bool(self.passed),
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UnitVerificationResult:
        return cls(
            verified_at_utc=str(data.get("verified_at_utc", "")),
            device_id=str(data.get("device_id", "")),
            model_id=str(data.get("model_id", "")),
            model_name=str(data.get("model_name", "")),
            firmware_version=str(data.get("firmware_version", "")),
            expected_freq_mhz=float(data.get("expected_freq_mhz", 30.0)),
            measured_freq_mhz=float(data.get("measured_freq_mhz", 0.0)),
            freq_error_khz=float(data.get("freq_error_khz", 0.0)),
            step_khz=float(data.get("step_khz", 0.0)),
            expected_level_dbm=float(data.get("expected_level_dbm", -35.6)),
            measured_level_dbm=float(data.get("measured_level_dbm", -100.0)),
            level_error_db=float(data.get("level_error_db", 0.0)),
            level_tolerance_db=float(data.get("level_tolerance_db", 3.0)),
            passed=bool(data.get("passed", False)),
            summary=str(data.get("summary", "")),
        )


def verification_storage_key(device_id: str, model_id: str, firmware_version: str) -> str:
    """Stable key identifying a physical unit, model profile, and firmware revision."""
    return f"{device_id}|{model_id}|{firmware_version}"


def evaluate_cal_sweep(
    freqs_hz: np.ndarray,
    amps_dbm: np.ndarray,
    *,
    profile: TinySAProfile,
    device_id: str,
    firmware_version: str,
    verified_at_utc: str | None = None,
) -> UnitVerificationResult:
    """Compare measured peak of a narrow CAL sweep against `profile`'s expected CAL output.

    Passes when level is within `+/- profile.cal_level_tolerance_db` (3.0 dB) AND
    frequency error is within one sweep step.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    amps = np.asarray(amps_dbm, dtype=np.float64)
    ts = verified_at_utc or datetime.now(timezone.utc).isoformat()
    expected_freq_mhz = float(profile.cal_freq_hz) / 1e6
    expected_level_dbm = float(profile.cal_expected_dbm)
    tol_db = float(profile.cal_level_tolerance_db)

    if freqs.size < 2 or amps.size != freqs.size or not np.all(np.isfinite(amps)):
        return UnitVerificationResult(
            verified_at_utc=ts,
            device_id=device_id,
            model_id=profile.model.value,
            model_name=profile.display_name,
            firmware_version=firmware_version,
            expected_freq_mhz=expected_freq_mhz,
            measured_freq_mhz=0.0,
            freq_error_khz=9999.0,
            step_khz=0.0,
            expected_level_dbm=expected_level_dbm,
            measured_level_dbm=float("-inf"),
            level_error_db=float("-inf"),
            level_tolerance_db=tol_db,
            passed=False,
            summary="CAL verification failed: sweep did not return valid numeric data.",
        )

    step_khz = float(np.median(np.abs(np.diff(freqs)))) / 1e3
    peak_idx = int(np.argmax(amps))
    measured_freq_mhz = float(freqs[peak_idx]) / 1e6
    measured_level_dbm = float(amps[peak_idx])
    freq_error_khz = abs(measured_freq_mhz - expected_freq_mhz) * 1000.0
    level_error_db = measured_level_dbm - expected_level_dbm

    freq_ok = freq_error_khz <= (step_khz + 1e-6)
    level_ok = abs(level_error_db) <= (tol_db + 1e-6)
    passed = freq_ok and level_ok

    if passed:
        summary = (
            f"Passed: measured {measured_level_dbm:+.1f} dBm at {measured_freq_mhz:.3f} MHz "
            f"(expected {expected_level_dbm:+.1f} dBm at {expected_freq_mhz:.3f} MHz, "
            f"delta {level_error_db:+.1f} dB, {freq_error_khz:.1f} kHz)."
        )
    else:
        reasons: list[str] = []
        if not level_ok:
            reasons.append(f"level off by {level_error_db:+.1f} dB (limit +/-{tol_db:.1f} dB)")
        if not freq_ok:
            reasons.append(f"frequency off by {freq_error_khz:.1f} kHz (limit {step_khz:.1f} kHz)")
        summary = (
            f"Failed ({'; '.join(reasons)}): measured {measured_level_dbm:+.1f} dBm at "
            f"{measured_freq_mhz:.3f} MHz (expected {expected_level_dbm:+.1f} dBm at "
            f"{expected_freq_mhz:.3f} MHz). Check the CAL-to-RF cable and try again."
        )

    return UnitVerificationResult(
        verified_at_utc=ts,
        device_id=device_id,
        model_id=profile.model.value,
        model_name=profile.display_name,
        firmware_version=firmware_version,
        expected_freq_mhz=expected_freq_mhz,
        measured_freq_mhz=measured_freq_mhz,
        freq_error_khz=freq_error_khz,
        step_khz=step_khz,
        expected_level_dbm=expected_level_dbm,
        measured_level_dbm=measured_level_dbm,
        level_error_db=level_error_db,
        level_tolerance_db=tol_db,
        passed=passed,
        summary=summary,
        sweep_frequencies_hz=tuple(float(x) for x in freqs),
        sweep_amplitudes_dbm=tuple(float(y) for y in amps),
    )


def has_signal_above_noise_floor(amps_dbm: np.ndarray, threshold_db: float = 10.0) -> bool:
    """Return True if any bin rises more than `threshold_db` above the estimated noise floor."""
    arr = np.asarray(amps_dbm, dtype=np.float64)
    if arr.size == 0:
        return False
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return False
    noise_floor = float(np.percentile(finite, 20))
    return bool(float(np.max(finite)) > noise_floor + float(threshold_db))


def default_verifications_path() -> Path:
    """Default per-user config path storing per-unit CAL verification records."""
    from clean_sweep.platform_utils import get_app_data_dir

    return get_app_data_dir() / "unit_verifications.json"


class UnitVerificationStore:
    """Persists per-unit CAL verification results and one-time untested-model prompt flags."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_verifications_path()
        self._records: dict[str, UnitVerificationResult] = {}
        self._prompted_keys: set[str] = set()
        self.load()

    def load(self) -> None:
        self._records = {}
        self._prompted_keys = set()
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                validate_schema_version(
                    raw,
                    current_version=VERIFICATIONS_SCHEMA_VERSION,
                    format_label="Unit verifications file",
                )
                recs = raw.get("verifications")
                if isinstance(recs, dict):
                    for key, payload in recs.items():
                        if isinstance(payload, dict):
                            self._records[str(key)] = UnitVerificationResult.from_dict(payload)
                prompted = raw.get("prompted_untested_units")
                if isinstance(prompted, list):
                    self._prompted_keys = {str(k) for k in prompted}
        except UnsupportedSchemaVersionError:
            raise
        except (OSError, ValueError, TypeError):
            pass

    def get(self, device_id: str, model_id: str, firmware_version: str) -> UnitVerificationResult | None:
        return self._records.get(verification_storage_key(device_id, model_id, firmware_version))

    def save_result(self, result: UnitVerificationResult) -> None:
        self._records[result.storage_key] = result
        self._prompted_keys.add(result.storage_key)
        self._persist()

    def has_prompted_untested(self, device_id: str, model_id: str, firmware_version: str) -> bool:
        return verification_storage_key(device_id, model_id, firmware_version) in self._prompted_keys

    def mark_prompted_untested(self, device_id: str, model_id: str, firmware_version: str) -> None:
        self._prompted_keys.add(verification_storage_key(device_id, model_id, firmware_version))
        self._persist()

    def _persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": VERIFICATIONS_SCHEMA_VERSION,
            "verifications": {k: v.to_dict() for k, v in sorted(self._records.items())},
            "prompted_untested_units": sorted(self._prompted_keys),
        }
        self.path.write_text(dumps_json(payload, indent=2) + "\n", encoding="utf-8")
