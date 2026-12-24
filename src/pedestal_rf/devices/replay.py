"""ReplayDriver: plays back a recorded tinySA session file through the standard driver interface."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path

from pedestal_rf.devices.base import (
    DeviceDisconnectedError,
    DeviceError,
    SpectrumAnalyzerDriver,
)
from pedestal_rf.devices.protocol import (
    TINYSA4_ATTENUATION_MAX_DB,
    TINYSA4_ATTENUATION_MIN_DB,
    TINYSA4_MAX_POINTS,
    TINYSA4_MIN_POINTS,
    TINYSA4_RBW_STEPS_KHZ,
)
from pedestal_rf.models import (
    NORMAL_MODE_MAX_HZ,
    NORMAL_MODE_MIN_HZ,
    ULTRA_MODE_MAX_HZ,
    DeviceCapabilities,
    DeviceInfo,
    SessionMetadata,
    Sweep,
    SweepSettings,
    UnsupportedSchemaVersionError,
)
from pedestal_rf.recording import load_session_with_recovery


class ReplayDriver(SpectrumAnalyzerDriver):
    """Replays sweeps from a recorded `.jsonl` or `.jsonl.gz` session file."""

    DRIVER_NAME = "replay"

    def __init__(
        self,
        session_path: str | Path | None = None,
        *,
        speed: float = 1.0,
        loop: bool = False,
        max_gap_s: float = 1.5,
    ) -> None:
        self._session_path = Path(session_path) if session_path is not None else None
        self._speed = max(0.05, float(speed))
        self._loop = bool(loop)
        self._max_gap_s = max(0.01, float(max_gap_s))

        self._connected = False
        self._stop_event = threading.Event()
        self._metadata: SessionMetadata | None = None
        self._sweeps: list[Sweep] = []
        self._device_info: DeviceInfo | None = None
        self._was_truncated = False
        self._recovery_warning: str | None = None
        self._settings = SweepSettings(start_hz=470_000_000, stop_hz=700_000_000, points=450)

    @property
    def was_truncated(self) -> bool:
        return self._was_truncated

    @property
    def recovery_warning(self) -> str | None:
        return self._recovery_warning

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def total_sweeps(self) -> int:
        return len(self._sweeps)

    @property
    def session_metadata(self) -> SessionMetadata | None:
        return self._metadata

    def set_playback_options(self, *, speed: float | None = None, loop: bool | None = None) -> None:
        if speed is not None:
            self._speed = max(0.05, float(speed))
        if loop is not None:
            self._loop = bool(loop)

    def connect(self, port: str | None = None) -> DeviceInfo:
        path = Path(port) if port else self._session_path
        if path is None:
            raise DeviceError("ReplayDriver requires a recorded session file path.")
        if not path.exists():
            raise DeviceError(f"Recording file not found: {path}")

        try:
            res = load_session_with_recovery(path)
        except UnsupportedSchemaVersionError:
            raise
        except (ValueError, OSError) as exc:
            raise DeviceError(str(exc)) from exc

        metadata, sweeps = res.metadata, res.sweeps
        if not sweeps:
            if res.was_truncated:
                raise DeviceError(
                    f"Recording file {path.name} is incomplete or damaged; no complete sweeps could be recovered."
                )
            raise DeviceError(f"Recording file contains no sweeps: {path}")

        self._session_path = path
        self._metadata = metadata
        self._sweeps = sweeps
        self._was_truncated = res.was_truncated
        self._recovery_warning = res.warning
        self._settings = sweeps[0].settings
        orig = metadata.device_info
        self._device_info = DeviceInfo(
            device_id=orig.device_id,
            model=f"{orig.model} (Replay)",
            firmware_version=orig.firmware_version,
            hardware_info=orig.hardware_info,
            port=str(path),
            driver_name=self.DRIVER_NAME,
        )
        self._connected = True
        self._stop_event.clear()
        return self._device_info

    def disconnect(self) -> None:
        self._stop_event.set()
        self._connected = False

    def identify(self) -> DeviceInfo:
        if not self._connected or self._device_info is None:
            raise DeviceDisconnectedError("ReplayDriver is not connected to a recording.")
        return self._device_info

    def get_capabilities(self) -> DeviceCapabilities:
        return DeviceCapabilities(
            model_name="Recorded Session Replay",
            min_freq_hz=NORMAL_MODE_MIN_HZ,
            max_freq_hz=ULTRA_MODE_MAX_HZ,
            normal_max_freq_hz=NORMAL_MODE_MAX_HZ,
            min_points=TINYSA4_MIN_POINTS,
            max_points=TINYSA4_MAX_POINTS,
            default_points=self._settings.points,
            rbw_options_khz=TINYSA4_RBW_STEPS_KHZ,
            supports_lna=True,
            attenuation_min_db=TINYSA4_ATTENUATION_MIN_DB,
            attenuation_max_db=TINYSA4_ATTENUATION_MAX_DB,
            lna_attenuation_mutually_exclusive=True,
        )

    def configure(
        self,
        start_hz: int,
        stop_hz: int,
        points: int,
        rbw: float | None = None,
        lna: bool = False,
        attenuation: int | None = None,
        ultra_mode: bool = False,
        cable_offset_db: float = 0.0,
        segment_size: int = 450,
        overlap_mhz: float = 2.0,
        avoid_ranges_mhz: tuple[tuple[float, float], ...] = (),
    ) -> SweepSettings:
        # Recorded sessions preserve their captured settings; return the recording's settings.
        if not self._connected:
            raise DeviceDisconnectedError("ReplayDriver is not connected.")
        return self._settings

    def stop_stream(self) -> None:
        self._stop_event.set()

    def start_stream(self) -> Iterator[Sweep]:
        if not self._connected or not self._sweeps:
            raise DeviceDisconnectedError("ReplayDriver has no loaded recording.")

        self._stop_event.clear()

        while not self._stop_event.is_set():
            prev_ts: float | None = None
            for sweep in self._sweeps:
                if self._stop_event.is_set():
                    return
                if prev_ts is not None:
                    raw_delta = max(0.01, sweep.timestamp - prev_ts)
                    wait_s = min(raw_delta, self._max_gap_s) / self._speed
                    if wait_s > 0 and self._stop_event.wait(wait_s):
                        return
                prev_ts = sweep.timestamp
                yield sweep
            if not self._loop:
                break
