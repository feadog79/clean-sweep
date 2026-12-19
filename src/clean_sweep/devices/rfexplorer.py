"""Serial driver for RF Explorer classic, Plus, and Slim Spectrum Analyzers (untested).

Uses Silicon Labs CP210x USB-to-UART bridge (VID:PID 10C4:EA60) at 500,000 baud (8N1)
on macOS `/dev/cu.*` serial devices. Does NOT support RF Explorer Pro.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from clean_sweep.devices.base import (
    DeviceDisconnectedError,
    DeviceError,
    DeviceIdentificationError,
    DeviceNotFoundError,
    ProtocolError,
    SpectrumAnalyzerDriver,
)
from clean_sweep.devices.diagnostics import DiagnosticDumpSample
from clean_sweep.devices.rfexplorer_protocol import (
    RFEConfigInfo,
    RFEModelInfo,
    RFExplorerModel,
    RFExplorerProfile,
    build_rfe_config_command,
    build_rfe_hold,
    build_rfe_input_stage_command,
    build_rfe_request_config,
    build_rfe_select_module_command,
    build_rfe_sweep_points_command,
    detect_rfe_profile,
    estimate_rfe_rbw_khz,
    extract_rfe_frames,
    get_rfe_profile,
    parse_rfe_c2f,
    parse_rfe_c2m,
    parse_rfe_sweep_frame,
    validate_rfe_settings,
)
from clean_sweep.devices.segmented import plan_segments, stitch_segments
from clean_sweep.models import DeviceCapabilities, DeviceInfo, Sweep, SweepSettings

logger = logging.getLogger(__name__)

RFE_USB_VID_PIDS: tuple[tuple[int, int], ...] = ((0x10C4, 0xEA60),)
RFE_BAUDRATE = 500_000
SILABS_CP210X_DRIVER_URL = "https://www.silabs.com/developers/usb-to-uart-bridge-vcp-drivers"


def _cp210x_driver_hint() -> str:
    if sys.platform == "darwin":
        return (
            " On macOS, if the port does not appear or fails to open, install or update the "
            f"Silicon Labs CP210x USB-to-UART driver: {SILABS_CP210X_DRIVER_URL}"
        )
    if sys.platform == "win32":
        return (
            " On Windows, if the COM port does not appear, install the "
            f"Silicon Labs CP210x USB-to-UART driver: {SILABS_CP210X_DRIVER_URL}"
        )
    return ""


@dataclass(frozen=True)
class RFECandidatePort:
    """Discovered macOS serial port candidate for RF Explorer."""

    device: str
    description: str
    vid: int | None
    pid: int | None
    vid_pid_match: bool
    serial_number: str = ""


def _default_port_lister() -> list[Any]:
    from serial.tools import list_ports

    return list(list_ports.comports())


def _default_serial_factory(port: str, **kwargs: Any) -> Any:
    import serial

    return serial.Serial(port=port, **kwargs)


def discover_rfe_ports(
    port_lister: Callable[[], Sequence[Any]] | None = None,
    *,
    include_usbserial_fallback: bool = True,
) -> list[RFECandidatePort]:
    """Discover RF Explorer serial port candidates (macOS `/dev/cu.*` only)."""
    lister = port_lister or _default_port_lister
    raw_ports = lister()
    candidates: list[RFECandidatePort] = []

    for info in raw_ports:
        dev = str(getattr(info, "device", "") or "")
        if not dev or dev.startswith("/dev/tty."):
            continue
        vid = getattr(info, "vid", None)
        pid = getattr(info, "pid", None)
        vid_match = (vid, pid) in RFE_USB_VID_PIDS if (vid is not None and pid is not None) else False
        lower_dev = dev.lower()
        is_com = dev.upper().startswith("COM") and dev[3:].isdigit()
        name_match = ("slab_usbtouart" in lower_dev) or ("usbserial" in lower_dev) or is_com
        if not vid_match and not (include_usbserial_fallback and name_match):
            continue
        candidates.append(
            RFECandidatePort(
                device=dev,
                description=str(getattr(info, "description", "") or ""),
                vid=vid,
                pid=pid,
                vid_pid_match=vid_match,
                serial_number=str(getattr(info, "serial_number", "") or ""),
            )
        )

    candidates.sort(key=lambda c: (not c.vid_pid_match, "slab_usbtouart" not in c.device.lower(), c.device))
    return candidates


class RFExplorerDriver(SpectrumAnalyzerDriver):
    """Untested serial driver for RF Explorer classic, Plus, and Slim analyzers."""

    DRIVER_NAME = "rfexplorer_serial"

    def __init__(
        self,
        *,
        serial_factory: Callable[..., Any] | None = None,
        port_lister: Callable[[], Sequence[Any]] | None = None,
        model_override: RFExplorerModel | None = None,
        baudrate: int = RFE_BAUDRATE,
        timeout_s: float = 2.0,
        handshake_timeout_s: float = 3.0,
    ) -> None:
        self._serial_factory = serial_factory or _default_serial_factory
        self._port_lister = port_lister
        self._model_override = model_override
        self._baudrate = int(baudrate)
        self._timeout_s = float(timeout_s)
        self._handshake_timeout_s = float(handshake_timeout_s)

        self._serial: Any | None = None
        self._port: str = ""
        self._connected = False
        self._stop_event = threading.Event()
        self._rx_buf = bytearray()
        self._model_info: RFEModelInfo | None = None
        self._config_info: RFEConfigInfo | None = None
        self._detected_profile: RFExplorerProfile = get_rfe_profile(RFExplorerModel.WSUB1G)
        self._profile: RFExplorerProfile = get_rfe_profile(model_override or RFExplorerModel.WSUB1G)
        self._used_conservative_fallback = False
        self._device_info: DeviceInfo | None = None
        self._last_c0_raw = ""
        self._settings = SweepSettings(
            start_hz=450_000_000,
            stop_hz=616_000_000,
            points=1661,
            rbw_khz=100.0,
            lna=False,
            attenuation_db=None,
            segment_size=112,
            overlap_mhz=2.0,
        )
        self._progress_callback = None

    @property
    def profile(self) -> RFExplorerProfile:
        return self._profile

    @property
    def model_info(self) -> RFEModelInfo | None:
        return self._model_info

    @property
    def config_info(self) -> RFEConfigInfo | None:
        return self._config_info

    @property
    def c0_raw_text(self) -> str:
        return self._last_c0_raw

    @property
    def used_conservative_fallback(self) -> bool:
        return self._used_conservative_fallback

    @property
    def is_connected(self) -> bool:
        return self._connected and self._serial is not None

    def set_progress_callback(self, callback) -> None:
        self._progress_callback = callback

    def set_model_override(self, model: RFExplorerModel | None) -> None:
        self._model_override = model
        if model is not None:
            self._profile = get_rfe_profile(model)
        else:
            self._profile = self._detected_profile
        if self._device_info is not None:
            self._device_info = self._build_device_info()

    def _build_device_info(self) -> DeviceInfo:
        fw = self._model_info.firmware_version if self._model_info else "unknown"
        hw_lines: list[str] = []
        if self._model_info is not None:
            hw_lines.append(
                f"Main: {self._model_info.main_model_name} (code {self._model_info.main_model_code}), "
                f"Exp: {self._model_info.expansion_model_name} (code {self._model_info.expansion_model_code})"
            )
        if self._config_info is not None:
            hw_lines.append(self._config_info.raw_line)
        dev_id = f"RFE-{self._model_info.main_model_code:03d}" if self._model_info else "RFE-unknown"
        return DeviceInfo(
            device_id=dev_id,
            model=self._profile.display_name,
            firmware_version=fw,
            hardware_info="\n".join(hw_lines),
            port=self._port,
            driver_name=self.DRIVER_NAME,
            model_id=self._profile.model.value,
            tested=self._profile.tested,
            model_override=(self._model_override is not None),
            device_family="rfexplorer",
        )

    def _write(self, payload: bytes) -> None:
        if self._serial is None:
            raise DeviceDisconnectedError("RF Explorer serial port is not open.")
        try:
            self._serial.write(payload)
            if hasattr(self._serial, "flush"):
                self._serial.flush()
        except Exception as exc:
            self.disconnect()
            raise DeviceDisconnectedError(f"RF Explorer write failed: {exc}") from exc

    def _read_frames_until(
        self,
        predicate: Callable[[tuple[str, bytes]], bool],
        *,
        timeout_s: float,
    ) -> list[tuple[str, bytes]]:
        deadline = time.monotonic() + timeout_s
        collected: list[tuple[str, bytes]] = []
        while time.monotonic() < deadline:
            # Drain any already-buffered frames first
            for frame in extract_rfe_frames(self._rx_buf):
                collected.append(frame)
                if predicate(frame):
                    return collected
            if self._serial is None:
                raise DeviceDisconnectedError("RF Explorer disconnected during read.")
            try:
                waiting = int(getattr(self._serial, "in_waiting", 0) or 0)
                chunk = self._serial.read(waiting if waiting > 0 else 1)
            except Exception as exc:
                self.disconnect()
                raise DeviceDisconnectedError(f"RF Explorer read failed: {exc}") from exc
            if chunk:
                self._rx_buf.extend(chunk)
                for frame in extract_rfe_frames(self._rx_buf):
                    collected.append(frame)
                    if predicate(frame):
                        return collected
        return collected

    def connect(self, port: str | None = None) -> DeviceInfo:
        if port:
            target_ports = [port]
        else:
            candidates = discover_rfe_ports(self._port_lister)
            if not candidates:
                raise DeviceNotFoundError(
                    "No RF Explorer USB serial port found." + _cp210x_driver_hint()
                )
            target_ports = [c.device for c in candidates]

        last_err: Exception | None = None
        for dev in target_ports:
            try:
                return self._connect_port(dev)
            except DeviceIdentificationError:
                if port:
                    raise
                last_err = DeviceIdentificationError(f"Port {dev} is not a recognized RF Explorer.")
            except Exception as exc:
                last_err = exc
                if port:
                    raise DeviceError(
                        f"Could not open RF Explorer on {dev}: {exc}." + _cp210x_driver_hint()
                    ) from exc

        raise DeviceNotFoundError(
            f"Could not connect to an RF Explorer ({last_err})." + _cp210x_driver_hint()
        )

    def _connect_port(self, port: str) -> DeviceInfo:
        try:
            ser = self._serial_factory(
                port,
                baudrate=self._baudrate,
                timeout=self._timeout_s,
                write_timeout=self._timeout_s,
            )
        except Exception as exc:
            raise DeviceError(
                f"Failed to open serial port {port} at {self._baudrate} baud: {exc}."
                + _cp210x_driver_hint()
            ) from exc

        self._serial = ser
        self._port = port
        self._rx_buf.clear()
        try:
            if hasattr(ser, "reset_input_buffer"):
                ser.reset_input_buffer()
            self._write(build_rfe_request_config())

            got_m: RFEModelInfo | None = None
            got_f: RFEConfigInfo | None = None
            raw_lines: list[str] = []

            def _done(frame: tuple[str, bytes]) -> bool:
                nonlocal got_m, got_f
                kind, data = frame
                if kind == "#C2-M":
                    got_m = parse_rfe_c2m(data)
                    raw_lines.append(got_m.raw_line)
                elif kind == "#C2-F":
                    got_f = parse_rfe_c2f(data)
                    raw_lines.append(got_f.raw_line)
                return got_m is not None and got_f is not None

            self._read_frames_until(_done, timeout_s=self._handshake_timeout_s)
            if got_m is None:
                raise DeviceIdentificationError(
                    f"No #C2-M identity response from {port} at {self._baudrate} baud."
                    + _cp210x_driver_hint()
                )

            detected, fallback = detect_rfe_profile(got_m)
            self._model_info = got_m
            self._config_info = got_f
            self._last_c0_raw = "\n".join(raw_lines)
            self._detected_profile = detected
            self._used_conservative_fallback = fallback
            self._profile = get_rfe_profile(self._model_override) if self._model_override else detected
            self._connected = True
            self._device_info = self._build_device_info()
            return self._device_info
        except Exception:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        self._stop_event.set()
        ser = self._serial
        self._serial = None
        self._connected = False
        if ser is not None:
            try:
                ser.write(build_rfe_hold())
            except Exception:
                pass
            try:
                ser.close()
            except Exception:
                pass

    def identify(self) -> DeviceInfo:
        if not self.is_connected or self._device_info is None:
            raise DeviceDisconnectedError("RF Explorer is not connected.")
        return self._device_info

    def get_capabilities(self) -> DeviceCapabilities:
        return self._profile.to_capabilities(simulated=False)

    def _apply_range_to_hardware(self, start_hz: int, stop_hz: int, seg_points: int) -> None:
        if self._profile.supports_high_input and self._profile.high_input_min_hz is not None:
            use_exp = start_hz >= self._profile.high_input_min_hz
            self._write(build_rfe_select_module_command(expansion=use_exp))
        if self._profile.supports_high_res_z and seg_points > 112:
            self._write(build_rfe_sweep_points_command(seg_points))
        self._write(build_rfe_config_command(start_hz, stop_hz))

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
        segment_size: int = 112,
        overlap_mhz: float = 2.0,
        avoid_ranges_mhz: Sequence[tuple[float, float]] = (),
    ) -> SweepSettings:
        if not self.is_connected:
            raise DeviceDisconnectedError("RF Explorer is not connected.")

        clamped_seg = max(112, min(self._profile.max_points_per_sweep, int(segment_size)))
        est_rbw = estimate_rfe_rbw_khz(
            (stop_hz - start_hz) * (clamped_seg / max(1, points)),
            clamped_seg,
        )
        eff_atten = attenuation if self._profile.attenuation_options_db else None
        settings = SweepSettings(
            start_hz=int(start_hz),
            stop_hz=int(stop_hz),
            points=int(points),
            rbw_khz=est_rbw,
            lna=bool(lna and self._profile.supports_lna),
            attenuation_db=eff_atten,
            ultra_mode=bool(ultra_mode),
            cable_offset_db=float(cable_offset_db),
            segment_size=clamped_seg,
            overlap_mhz=float(overlap_mhz),
            avoid_ranges_mhz=tuple((float(lo), float(hi)) for lo, hi in avoid_ranges_mhz),
        )
        validate_rfe_settings(settings, profile=self._profile)

        if self._profile.supports_lna or self._profile.attenuation_options_db:
            self._write(build_rfe_input_stage_command(lna=settings.lna, attenuation_db=settings.attenuation_db))
        self._apply_range_to_hardware(settings.start_hz, settings.stop_hz, min(settings.points, clamped_seg))
        self._settings = settings
        return settings

    def _capture_single_segment(self, start_hz: int, stop_hz: int, points: int) -> np.ndarray:
        self._apply_range_to_hardware(start_hz, stop_hz, points)
        frames = self._read_frames_until(
            lambda f: f[0] in ("$S", "$z"),
            timeout_s=max(2.0, self._timeout_s * 2.0),
        )
        sweep_frames = [f for f in frames if f[0] in ("$S", "$z")]
        if not sweep_frames:
            raise ProtocolError(
                f"Timed out waiting for RF Explorer $S/$z sweep frame ({start_hz / 1e6:.2f}-{stop_hz / 1e6:.2f} MHz)."
            )
        # Update firmware config if reported alongside the sweep
        for kind, data in frames:
            if kind == "#C2-F":
                try:
                    self._config_info = parse_rfe_c2f(data)
                except ProtocolError:
                    pass
        _, raw_frame = sweep_frames[-1]
        step_hz = float(stop_hz - start_hz) / max(1, points - 1)
        freqs, amps, _ = parse_rfe_sweep_frame(
            raw_frame,
            start_hz=float(start_hz),
            step_hz=step_hz,
            offset_db=0.0,
        )
        if amps.size != points:
            target = np.linspace(float(start_hz), float(stop_hz), points, dtype=np.float64)
            amps = np.interp(target, freqs, amps)
        return amps

    def start_stream(self) -> Iterator[Sweep]:
        if not self.is_connected or self._device_info is None:
            raise DeviceDisconnectedError("RF Explorer is not connected.")
        self._stop_event.clear()

        while not self._stop_event.is_set():
            t0 = time.monotonic()
            settings = self._settings
            segments = plan_segments(
                settings.start_hz,
                settings.stop_hz,
                settings.points,
                max_points_per_segment=settings.segment_size,
                overlap_hz=settings.overlap_mhz * 1e6,
                avoid_ranges_mhz=settings.avoid_ranges_mhz,
            )
            seg_amps: list[np.ndarray] = []
            total_pts = sum(s.points for s in segments)
            done_pts = 0
            for seg in segments:
                if self._stop_event.is_set():
                    return
                amps = self._capture_single_segment(seg.start_hz, seg.stop_hz, seg.points)
                seg_amps.append(amps)
                done_pts += seg.points
                if self._progress_callback is not None:
                    try:
                        self._progress_callback(done_pts, total_pts)
                    except Exception:
                        pass

            stitch = stitch_segments(
                settings.start_hz,
                settings.stop_hz,
                settings.points,
                segments,
                seg_amps,
            )
            raw_amps = stitch.amplitudes_dbm
            raw_peak = float(np.max(raw_amps))
            final_amps = raw_amps + float(settings.cable_offset_db)
            fw_rbw = self._config_info.rbw_khz if self._config_info else settings.rbw_khz
            sweep_settings = SweepSettings(
                start_hz=settings.start_hz,
                stop_hz=settings.stop_hz,
                points=settings.points,
                rbw_khz=fw_rbw,
                lna=settings.lna,
                attenuation_db=settings.attenuation_db,
                ultra_mode=False,
                cable_offset_db=settings.cable_offset_db,
                segment_size=settings.segment_size,
                overlap_mhz=settings.overlap_mhz,
                avoid_ranges_mhz=settings.avoid_ranges_mhz,
            )
            yield Sweep(
                timestamp=time.time(),
                frequencies_hz=stitch.frequencies_hz,
                amplitudes_dbm=final_amps,
                device_id=self._device_info.device_id,
                firmware_version=self._device_info.firmware_version,
                hardware_info=self._device_info.hardware_info,
                settings=sweep_settings,
                sweep_time_s=max(0.0, time.monotonic() - t0),
                raw_mode="rfe_sweep",
                raw_peak_dbm=raw_peak,
                segment_count=stitch.segment_count,
                overlap_max_diff_db=stitch.overlap_max_diff_db,
                overlap_warnings=stitch.warnings,
                overlap_boundaries=tuple(b.to_record() for b in stitch.boundaries),
            )

    def stop_stream(self) -> None:
        self._stop_event.set()

    def collect_diagnostic_dumps(self) -> list[DiagnosticDumpSample]:
        """Capture raw `#C0` identity/config lines and `$S`/`$z` sweep frames for diagnostics."""
        if not self.is_connected:
            raise DeviceDisconnectedError("RF Explorer is not connected.")

        dumps: list[DiagnosticDumpSample] = []
        dumps.append(
            DiagnosticDumpSample(
                label="rfe_c0_config",
                command="#C0",
                start_hz=0,
                stop_hz=0,
                points=0,
                rbw_khz=None,
                lna=False,
                attenuation_db=None,
                raw_bytes=(self._last_c0_raw + "\n").encode("ascii", errors="replace"),
            )
        )

        # Capture one raw 112-point sweep in the UHF mic band (470-482 MHz)
        self._apply_range_to_hardware(470_000_000, 482_000_000, 112)
        frames = self._read_frames_until(
            lambda f: f[0] in ("$S", "$z"),
            timeout_s=max(2.0, self._timeout_s * 2.0),
        )
        for kind, raw in frames:
            if kind in ("$S", "$z"):
                dumps.append(
                    DiagnosticDumpSample(
                        label="rfe_uhf_470_482_raw",
                        command="#C2-F:0470000,0482000,+000,-120",
                        start_hz=470_000_000,
                        stop_hz=482_000_000,
                        points=112,
                        rbw_khz=self._config_info.rbw_khz if self._config_info else None,
                        lna=False,
                        attenuation_db=None,
                        raw_bytes=raw,
                    )
                )
                break
        return dumps
