"""tinySA Ultra+ (ZS406 / tinySA4) hardware driver over USB CDC serial."""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import serial
from serial.tools import list_ports

from pedestal_rf.devices.base import (
    DeviceDisconnectedError,
    DeviceError,
    DeviceIdentificationError,
    DeviceLockoutError,
    DeviceNotFoundError,
    ProtocolError,
    SpectrumAnalyzerDriver,
    UnsupportedDeviceError,
)
from pedestal_rf.devices.diagnostics import DiagnosticDumpSample
from pedestal_rf.devices.profiles import (
    TINYSA_PROFILES,
    TINYSA_ZS406_PROFILE,
    TinySAModel,
    TinySAProfile,
    detect_tinysa_profile,
)
from pedestal_rf.devices.protocol import (
    PROMPT_BYTES,
    SCAN_OUTMASK_FREQ_AND_LEVEL,
    SCANRAW_BYTES_PER_POINT,
    SCANRAW_OPT_SINGLE_UNBUFFERED,
    TINYSA4_RAW_OFFSET_DBM,
    TINYSA_USB_IDS,
    build_abort_command,
    build_abort_enable_command,
    build_attenuate_command,
    build_caloutput_command,
    build_configure_commands,
    build_connect_reset_commands,
    build_pause_command,
    build_resume_command,
    build_scan_command,
    build_scanraw_command,
    build_ui_off_command,
    build_ui_on_command,
    detect_device_lockout,
    extract_scanraw_frames,
    format_command,
    parse_attenuate_query_response,
    parse_deviceid_response,
    parse_info_response,
    parse_scan_text_response,
    parse_scanraw_frame,
    parse_version_response,
    validate_tinysa4_settings,
)
from pedestal_rf.devices.verification import UnitVerificationResult, evaluate_cal_sweep
from pedestal_rf.devices.segmented import (
    SegmentSizeComparison,
    SegmentSpec,
    evaluate_segment_size_agreement,
    plan_segments,
    stitch_segments,
)
from pedestal_rf.models import (
    DeviceCapabilities,
    DeviceInfo,
    Sweep,
    SweepSettings,
)

logger = logging.getLogger(__name__)


class SerialPortLike(Protocol):
    """Minimal subset of pyserial.Serial used by TinySADriver (enables mock testing)."""

    timeout: float | None

    @property
    def is_open(self) -> bool: ...

    @property
    def in_waiting(self) -> int: ...

    def write(self, data: bytes) -> int | None: ...

    def read(self, size: int = 1) -> bytes: ...

    def flush(self) -> None: ...

    def reset_input_buffer(self) -> None: ...

    def reset_output_buffer(self) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class CandidatePort:
    """Discovered USB CDC serial port matching tinySA VID:PID or macOS usbmodem fallback."""

    device: str
    description: str
    serial_number: str | None
    vid: int | None
    pid: int | None
    vid_pid_matched: bool = True


def normalize_macos_serial_port(device_path: str) -> str:
    """Ensure macOS callout device `/dev/cu.*` is used instead of `/dev/tty.*`."""
    if device_path.startswith("/dev/tty."):
        return "/dev/cu." + device_path[len("/dev/tty.") :]
    return device_path


def discover_tinysa_ports(
    port_lister: Callable[[], list[Any]] | None = None,
    *,
    include_usbmodem_fallback: bool = False,
) -> list[CandidatePort]:
    """Enumerate macOS `/dev/cu.*` serial ports matching tinySA Ultra+ VID:PIDs.

    Checks both:
    - 0x1781:0x0A44 (tinySA Ultra firmware >= V1.4273)
    - 0x0483:0x5740 (older firmware, shared with NanoVNA — confirmed via `version`)

    If `include_usbmodem_fallback=True`, also includes other `/dev/cu.usbmodem*`
    devices after exact VID:PID matches so the manual port picker always shows them.
    """
    lister = port_lister or list_ports.comports
    seen: set[str] = set()
    candidates: list[CandidatePort] = []

    for info in lister():
        vid = getattr(info, "vid", None)
        pid = getattr(info, "pid", None)
        raw_device = str(getattr(info, "device", ""))
        if raw_device.upper().startswith("COM") and raw_device[3:].isdigit():
            device = raw_device
            is_fallback_name = True
        else:
            device = normalize_macos_serial_port(raw_device)
            is_fallback_name = "/dev/cu.usbmodem" in device
        if not device or device in seen:
            continue

        matched_ids = (vid, pid) in TINYSA_USB_IDS
        if not matched_ids and not (include_usbmodem_fallback and is_fallback_name):
            continue

        seen.add(device)
        candidates.append(
            CandidatePort(
                device=device,
                description=str(getattr(info, "description", "")),
                serial_number=getattr(info, "serial_number", None),
                vid=vid,
                pid=pid,
                vid_pid_matched=matched_ids,
            )
        )

    # Exact VID:PID matches first, then alphabetical
    candidates.sort(key=lambda c: (not c.vid_pid_matched, c.device))
    return candidates


class TinySADriver(SpectrumAnalyzerDriver):
    """Hardware driver for tinySA Ultra+ ZS406 (tinySA4 firmware)."""

    DRIVER_NAME = "tinysa_ultra_plus"
    DEFAULT_BAUDRATE = 115200

    def __init__(
        self,
        *,
        serial_factory: Callable[..., SerialPortLike] | None = None,
        port_lister: Callable[[], list[Any]] | None = None,
        command_timeout_s: float = 2.5,
        stream_read_timeout_s: float = 0.25,
        stall_timeout_s: float = 12.0,
        raw_offset_dbm: float = TINYSA4_RAW_OFFSET_DBM,
        prefer_scanraw: bool = True,
        model_override: TinySAModel | None = None,
    ) -> None:
        self._serial_factory = serial_factory or serial.Serial
        self._port_lister = port_lister
        self._command_timeout_s = command_timeout_s
        self._stream_read_timeout_s = stream_read_timeout_s
        self._stall_timeout_s = stall_timeout_s
        self._raw_offset_dbm = raw_offset_dbm
        self._prefer_scanraw = prefer_scanraw
        self._model_override: TinySAModel | None = model_override
        self._profile: TinySAProfile = (
            TINYSA_PROFILES[model_override] if model_override is not None else TINYSA_ZS406_PROFILE
        )
        self._used_conservative_fallback: bool = False
        self._version_text: str = ""
        self._info_text: str = ""

        self._serial: SerialPortLike | None = None
        self._io_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._device_info: DeviceInfo | None = None
        self._settings = SweepSettings(
            start_hz=450_000_000,
            stop_hz=616_000_000,
            points=1661,
            rbw_khz=100.0,
            lna=False,
            attenuation_db=0,
            overlap_mhz=2.0,
        )
        self._using_fallback_scan = False
        self._cal_output_active = False
        self._progress_callback: Callable[[int, int], None] | None = None

    @property
    def profile(self) -> TinySAProfile:
        return self._profile

    @property
    def used_conservative_fallback(self) -> bool:
        return self._used_conservative_fallback

    @property
    def version_text(self) -> str:
        return self._version_text

    @property
    def info_text(self) -> str:
        return self._info_text

    def set_model_override(self, model: TinySAModel | None) -> None:
        """Override the detected Ultra model profile (None restores auto-detection)."""
        self._model_override = model
        if model is not None:
            self._profile = TINYSA_PROFILES[model]
            self._raw_offset_dbm = self._profile.raw_offset_dbm
            if self._device_info is not None:
                self._device_info = DeviceInfo(
                    device_id=self._device_info.device_id,
                    model=self._profile.display_name,
                    firmware_version=self._device_info.firmware_version,
                    hardware_info=self._device_info.hardware_info,
                    port=self._device_info.port,
                    driver_name=self._device_info.driver_name,
                    model_id=self._profile.model.value,
                    tested=self._profile.tested,
                    model_override=True,
                )

    @property
    def is_connected(self) -> bool:
        return self._serial is not None and bool(self._serial.is_open)

    @property
    def using_fallback_scan(self) -> bool:
        return self._using_fallback_scan

    def set_progress_callback(self, callback: Callable[[int, int], None] | None) -> None:
        """Register an optional callback `(points_received, total_points)` for live sweep progress."""
        self._progress_callback = callback

    def get_capabilities(self) -> DeviceCapabilities:
        return self._profile.to_capabilities(simulated=False)

    def connect(self, port: str | None = None) -> DeviceInfo:
        """Open the tinySA Ultra+ serial port, verify identity, and reset stale front-end state."""
        self.disconnect()

        ports_to_try: list[CandidatePort]
        if port:
            normalized = normalize_macos_serial_port(port)
            ports_to_try = [
                CandidatePort(
                    device=normalized,
                    description="User-selected port",
                    serial_number=None,
                    vid=None,
                    pid=None,
                )
            ]
        else:
            ports_to_try = discover_tinysa_ports(self._port_lister, include_usbmodem_fallback=False)
            if not ports_to_try:
                port_hint = "COM*" if sys.platform == "win32" else "/dev/cu.usbmodem*"
                raise DeviceNotFoundError(
                    "No tinySA USB serial device found (checked VID:PID 1781:0A44 and "
                    f"0483:5740 on {port_hint}). Check USB cable and power, or select a port manually."
                )

        last_error: Exception | None = None
        for candidate in ports_to_try:
            try:
                info = self._connect_and_verify_port(candidate)
                self._device_info = info
                return info
            except (DeviceIdentificationError, DeviceLockoutError) as exc:
                last_error = exc
                logger.info("Skipping %s: %s", candidate.device, exc)
                self.disconnect()
            except (serial.SerialException, OSError) as exc:
                last_error = DeviceDisconnectedError(f"Failed to open {candidate.device}: {exc}")
                self.disconnect()

        if last_error is not None:
            raise last_error
        raise DeviceNotFoundError("Could not connect to any tinySA Ultra+ device.")

    def _connect_and_verify_port(self, candidate: CandidatePort) -> DeviceInfo:
        ser = self._serial_factory(
            candidate.device,
            baudrate=self.DEFAULT_BAUDRATE,
            timeout=self._stream_read_timeout_s,
            write_timeout=2.0,
        )
        self._serial = ser
        try:
            ser.reset_input_buffer()
            ser.reset_output_buffer()
        except (serial.SerialException, OSError):
            pass

        self._sync_prompt()

        version_raw = self._send_command_wait_prompt(format_command("version"))
        self._raise_if_lockout(version_raw)
        firmware_version = parse_version_response(version_raw)
        self._version_text = firmware_version

        info_raw = self._send_command_wait_prompt(format_command("info"))
        hardware_info = parse_info_response(info_raw)
        self._info_text = hardware_info

        detected, used_fallback = detect_tinysa_profile(firmware_version, hardware_info)
        if detected is None:
            raise DeviceIdentificationError(
                f"Device on {candidate.device} is not a tinySA (tinySA4). "
                f"Received version response: {firmware_version!r}."
            )
        if not detected.supported_for_hardware:
            raise UnsupportedDeviceError(
                "tinySA Basic isn't supported yet. Save a device diagnostic to help add support.",
                detected_model=detected.model.value,
                version_text=firmware_version,
                info_text=hardware_info,
                port=candidate.device,
            )

        override_active = False
        if self._model_override is not None and TINYSA_PROFILES[self._model_override].supported_for_hardware:
            profile = TINYSA_PROFILES[self._model_override]
            override_active = True
            used_fallback = False
        else:
            profile = detected

        self._profile = profile
        self._raw_offset_dbm = profile.raw_offset_dbm
        self._used_conservative_fallback = used_fallback

        # Query optional deviceid without failing if unsupported
        device_id_suffix = ""
        try:
            dev_id_raw = self._send_command_wait_prompt(format_command("deviceid"))
            device_id_suffix = parse_deviceid_response(dev_id_raw)
        except Exception:
            device_id_suffix = ""

        # Reset stale touchscreen front-end settings (mode low input, ultra off, lna off,
        # attenuate auto, ext_gain 0, spur auto) so old device UI settings cannot skew scans.
        for reset_cmd in build_connect_reset_commands():
            try:
                resp = self._send_command_wait_prompt(reset_cmd)
                self._raise_if_lockout(resp)
            except (DeviceLockoutError, DeviceDisconnectedError):
                raise
            except Exception as exc:
                logger.debug("Ignoring optional reset command %r error: %s", reset_cmd, exc)

        serial_tag = device_id_suffix or candidate.serial_number or candidate.device.rsplit("/", 1)[-1]
        return DeviceInfo(
            device_id=f"tinySA4-{serial_tag}",
            model=profile.display_name,
            firmware_version=firmware_version,
            hardware_info=hardware_info,
            port=candidate.device,
            driver_name=self.DRIVER_NAME,
            model_id=profile.model.value,
            tested=profile.tested,
            model_override=override_active,
        )

    def ensure_cal_output_off(self) -> bool:
        """Best-effort send `caloutput off` whenever connected or port is open."""
        cmd = build_caloutput_command(None)
        if not self.is_connected:
            self._cal_output_active = False
            return False
        try:
            self._send_command_wait_prompt(cmd, timeout_s=1.5)
            self._cal_output_active = False
            return True
        except Exception:
            with self._io_lock:
                ser = self._serial
                if ser is not None and getattr(ser, "is_open", False):
                    try:
                        ser.write(cmd)
                        ser.flush()
                        self._cal_output_active = False
                        return True
                    except Exception:
                        pass
        self._cal_output_active = False
        return False

    def disconnect(self) -> None:
        self._stop_event.set()
        self._cal_output_active = False
        with self._io_lock:
            ser = self._serial
            self._serial = None
            if ser is not None:
                try:
                    if ser.is_open:
                        for cleanup_cmd in (
                            build_abort_command(),
                            build_caloutput_command(None),
                            build_ui_on_command(),
                            build_resume_command(),
                        ):
                            try:
                                ser.write(cleanup_cmd)
                                ser.flush()
                            except Exception:
                                break
                        ser.close()
                except Exception:
                    pass

    def identify(self) -> DeviceInfo:
        if not self.is_connected or self._device_info is None:
            raise DeviceDisconnectedError("tinySA Ultra+ is not connected.")
        return self._device_info

    def query_attenuation_db(self) -> int:
        """Query the analyzer's current attenuation in dB (returns 0 if Auto/unparseable)."""
        if not self.is_connected:
            raise DeviceDisconnectedError("tinySA Ultra+ is not connected.")
        try:
            raw = self._send_command_wait_prompt(format_command("attenuate"))
            self._raise_if_lockout(raw)
            parsed = parse_attenuate_query_response(raw)
            return 0 if parsed is None else parsed
        except DeviceLockoutError:
            raise
        except Exception:
            return 0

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
        avoid_ranges_mhz: Sequence[tuple[float, float]] = (),
    ) -> SweepSettings:
        settings = SweepSettings(
            start_hz=int(start_hz),
            stop_hz=int(stop_hz),
            points=int(points),
            rbw_khz=rbw,
            lna=bool(lna),
            attenuation_db=attenuation,
            ultra_mode=bool(ultra_mode),
            cable_offset_db=float(cable_offset_db),
            segment_size=max(51, int(segment_size)),
            overlap_mhz=float(overlap_mhz),
            avoid_ranges_mhz=tuple((float(lo), float(hi)) for lo, hi in avoid_ranges_mhz),
        )
        validate_tinysa4_settings(settings, profile=self._profile)

        if not self.is_connected:
            raise DeviceDisconnectedError("Cannot configure tinySA Ultra+: not connected.")

        commands = build_configure_commands(settings, profile=self._profile)
        for cmd in commands:
            resp = self._send_command_wait_prompt(cmd)
            self._raise_if_lockout(resp)

        self._settings = settings
        return settings

    def stop_stream(self) -> None:
        self._stop_event.set()

    def start_stream(self) -> Iterator[Sweep]:
        """Stream sweeps using unbuffered `scanraw ... 1` with automatic fallback to text `scan`.

        Pauses the device's standalone screen sweep, enables `abort on`, and blanks
        the touchscreen UI during streaming; always restores `ui on` and `resume` on exit.
        """
        if not self.is_connected or self._device_info is None:
            raise DeviceDisconnectedError("Cannot start stream: tinySA Ultra+ is not connected.")

        self._stop_event.clear()
        self._using_fallback_scan = False

        # Prepare device cleanly for PC-controlled scanning
        self._prepare_for_stream()

        try:
            if self._prefer_scanraw:
                try:
                    yield from self._stream_scanraw_unbuffered()
                    return
                except ProtocolError as exc:
                    logger.warning(
                        "scanraw failed (%s); falling back to text `scan` command.", exc
                    )
                    self._using_fallback_scan = True
                    if not self._stop_event.is_set() and self.is_connected:
                        self._abort_and_resync()

            if not self._stop_event.is_set():
                self._using_fallback_scan = True
                yield from self._stream_text_scan()
        finally:
            if self.is_connected:
                self._restore_after_stream()

    def _prepare_for_stream(self) -> None:
        """Pause standalone sweep, enable `abort on`, and blank touchscreen UI."""
        for cmd in (
            build_pause_command(),
            build_abort_enable_command(True),
            build_ui_off_command("WWB Scan"),
        ):
            try:
                resp = self._send_command_wait_prompt(cmd)
                self._raise_if_lockout(resp)
            except (DeviceLockoutError, DeviceDisconnectedError):
                raise
            except Exception as exc:
                logger.debug("Optional stream prep command %r failed: %s", cmd, exc)

    def _restore_after_stream(self) -> None:
        """Abort any in-flight scan and restore touchscreen UI and standalone sweep."""
        try:
            self._abort_and_resync()
            for cmd in (build_ui_on_command(), build_resume_command()):
                try:
                    self._send_command_wait_prompt(cmd, timeout_s=1.5)
                except Exception:
                    pass
        except DeviceDisconnectedError:
            pass

    def _emit_progress(self, received_points: int, total_points: int) -> None:
        cb = self._progress_callback
        if cb is not None:
            try:
                cb(min(received_points, total_points), total_points)
            except Exception:
                pass

    def _ensure_fixed_attenuation_for_segments(self, settings: SweepSettings) -> SweepSettings:
        """Lock attenuation to a fixed integer dB before running segmented sweeps."""
        if settings.lna or settings.attenuation_db is not None:
            return settings
        fixed_db = self.query_attenuation_db()
        resp = self._send_command_wait_prompt(build_attenuate_command(fixed_db))
        self._raise_if_lockout(resp)
        updated = SweepSettings(
            start_hz=settings.start_hz,
            stop_hz=settings.stop_hz,
            points=settings.points,
            rbw_khz=settings.rbw_khz,
            lna=settings.lna,
            attenuation_db=fixed_db,
            ultra_mode=settings.ultra_mode,
            cable_offset_db=settings.cable_offset_db,
            segment_size=settings.segment_size,
            overlap_mhz=settings.overlap_mhz,
            avoid_ranges_mhz=settings.avoid_ranges_mhz,
        )
        self._settings = updated
        return updated

    def _capture_scanraw_segment(
        self,
        seg: SegmentSpec,
        progress_offset: int,
        total_progress_points: int,
    ) -> np.ndarray:
        """Capture one unbuffered `scanraw` segment with automatic 1-time retry on corrupt/NaN output."""
        cmd = build_scanraw_command(
            seg.start_hz,
            seg.stop_hz,
            seg.points,
            options=SCANRAW_OPT_SINGLE_UNBUFFERED,
        )
        last_exc: Exception | None = None

        for attempt in range(2):
            if self._stop_event.is_set():
                raise ProtocolError("Stopped")
            try:
                last_rx_time = time.monotonic()
                self._write_bytes(cmd)
                buffer = b""
                frame_bytes: bytes | None = None
                last_reported_pts = 0

                while not self._stop_event.is_set():
                    chunk = self._read_chunk()
                    if chunk:
                        last_rx_time = time.monotonic()
                        buffer += chunk

                        brace_pos = buffer.find(b"{")
                        header_slice = buffer if brace_pos == -1 else buffer[:brace_pos]
                        self._raise_if_lockout(header_slice)

                        if brace_pos == -1 and PROMPT_BYTES in buffer:
                            raise ProtocolError(
                                f"Device returned shell prompt instead of scanraw stream: {buffer!r}"
                            )

                        if brace_pos != -1:
                            payload_bytes = max(0, len(buffer) - brace_pos - 1)
                            pts_so_far = min(seg.points, payload_bytes // SCANRAW_BYTES_PER_POINT)
                            if pts_so_far > last_reported_pts:
                                last_reported_pts = pts_so_far
                                self._emit_progress(
                                    progress_offset + pts_so_far, total_progress_points
                                )

                        ended_with_prompt = buffer.rstrip().endswith(PROMPT_BYTES)
                        frames, buffer = extract_scanraw_frames(buffer, expected_points=seg.points)
                        if frames:
                            frame_bytes = frames[0]
                            break
                        if ended_with_prompt and not buffer:
                            raise ProtocolError(
                                "scanraw response ended at 'ch>' prompt without a valid binary frame."
                            )
                    else:
                        if time.monotonic() - last_rx_time > self._stall_timeout_s:
                            raise ProtocolError(
                                f"Timed out after {self._stall_timeout_s:.1f}s waiting for scanraw data."
                            )
                        self._check_port_alive()

                if self._stop_event.is_set() or frame_bytes is None:
                    raise ProtocolError("Stopped")

                if PROMPT_BYTES not in buffer:
                    try:
                        self._read_until_prompt(timeout_s=1.0, check_stop=True)
                    except ProtocolError:
                        pass

                amps = parse_scanraw_frame(
                    frame_bytes,
                    expected_points=seg.points,
                    offset_dbm=self._raw_offset_dbm,
                )
                if not np.all(np.isfinite(amps)):
                    raise ProtocolError(
                        f"Segment {seg.index} returned non-numeric (NaN/Inf) amplitudes."
                    )
                self._emit_progress(progress_offset + seg.points, total_progress_points)
                return amps
            except (DeviceLockoutError, DeviceDisconnectedError):
                raise
            except ProtocolError as exc:
                last_exc = exc
                if attempt == 0 and not self._stop_event.is_set() and self.is_connected:
                    logger.warning(
                        "Retrying segment %d after protocol/non-numeric error: %s",
                        seg.index,
                        exc,
                    )
                    self._abort_and_resync()
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def _stream_scanraw_unbuffered(self) -> Iterator[Sweep]:
        """Repeatedly run unbuffered `scanraw ... 1` (single or stitched segmented sweeps)."""
        settings = self._settings
        info = self.identify()
        segments = plan_segments(
            settings.start_hz,
            settings.stop_hz,
            settings.points,
            max_points_per_segment=settings.segment_size,
            overlap_hz=settings.overlap_mhz * 1e6,
            avoid_ranges_mhz=settings.avoid_ranges_mhz,
        )
        if len(segments) > 1:
            settings = self._ensure_fixed_attenuation_for_segments(settings)

        total_seg_points = sum(s.points for s in segments)

        while not self._stop_event.is_set():
            t0 = time.monotonic()
            self._emit_progress(0, total_seg_points)
            seg_amps: list[np.ndarray] = []
            progress_offset = 0

            for seg in segments:
                if self._stop_event.is_set():
                    break
                amps = self._capture_scanraw_segment(seg, progress_offset, total_seg_points)
                seg_amps.append(amps)
                progress_offset += seg.points

            if self._stop_event.is_set() or len(seg_amps) != len(segments):
                break

            stitch = stitch_segments(
                settings.start_hz,
                settings.stop_hz,
                settings.points,
                segments,
                seg_amps,
            )
            raw_amps = stitch.amplitudes_dbm
            raw_peak_dbm = float(np.max(raw_amps))
            final_amps = raw_amps + float(settings.cable_offset_db)
            sweep_time_s = max(0.0, time.monotonic() - t0)

            yield Sweep(
                timestamp=time.time(),
                frequencies_hz=stitch.frequencies_hz,
                amplitudes_dbm=final_amps,
                device_id=info.device_id,
                firmware_version=info.firmware_version,
                hardware_info=info.hardware_info,
                settings=settings,
                sweep_time_s=sweep_time_s,
                raw_mode="scanraw",
                raw_peak_dbm=raw_peak_dbm,
                segment_count=stitch.segment_count,
                overlap_max_diff_db=stitch.overlap_max_diff_db,
                overlap_warnings=stitch.warnings,
                overlap_boundaries=tuple(b.to_record() for b in stitch.boundaries),
            )

    def _stream_text_scan(self) -> Iterator[Sweep]:
        settings = self._settings
        info = self.identify()
        segments = plan_segments(
            settings.start_hz,
            settings.stop_hz,
            settings.points,
            max_points_per_segment=settings.segment_size,
            overlap_hz=settings.overlap_mhz * 1e6,
            avoid_ranges_mhz=settings.avoid_ranges_mhz,
        )
        if len(segments) > 1:
            settings = self._ensure_fixed_attenuation_for_segments(settings)

        while not self._stop_event.is_set():
            t0 = time.monotonic()
            seg_amps: list[np.ndarray] = []
            for seg in segments:
                if self._stop_event.is_set():
                    break
                cmd_text = (
                    f"scan {seg.start_hz} {seg.stop_hz} "
                    f"{seg.points} {SCAN_OUTMASK_FREQ_AND_LEVEL}"
                )
                cmd_bytes = build_scan_command(
                    seg.start_hz,
                    seg.stop_hz,
                    seg.points,
                    outmask=SCAN_OUTMASK_FREQ_AND_LEVEL,
                )
                amps: np.ndarray | None = None
                for attempt in range(2):
                    raw = self._send_command_wait_prompt(
                        cmd_bytes,
                        timeout_s=max(self._command_timeout_s, 20.0),
                        check_stop=True,
                    )
                    if self._stop_event.is_set():
                        break
                    self._raise_if_lockout(raw)
                    _, parsed_amps = parse_scan_text_response(raw, sent_command=cmd_text)
                    if parsed_amps.size == seg.points and np.all(np.isfinite(parsed_amps)):
                        amps = parsed_amps
                        break
                    if attempt == 1:
                        raise ProtocolError(
                            f"Text scan segment {seg.index} failed point/numeric validation."
                        )
                if self._stop_event.is_set() or amps is None:
                    break
                seg_amps.append(amps)

            if self._stop_event.is_set() or len(seg_amps) != len(segments):
                break

            stitch = stitch_segments(
                settings.start_hz,
                settings.stop_hz,
                settings.points,
                segments,
                seg_amps,
            )
            raw_amps = stitch.amplitudes_dbm
            raw_peak_dbm = float(np.max(raw_amps))
            final_amps = raw_amps + float(settings.cable_offset_db)
            sweep_time_s = max(0.0, time.monotonic() - t0)
            yield Sweep(
                timestamp=time.time(),
                frequencies_hz=stitch.frequencies_hz,
                amplitudes_dbm=final_amps,
                device_id=info.device_id,
                firmware_version=info.firmware_version,
                hardware_info=info.hardware_info,
                settings=settings,
                sweep_time_s=sweep_time_s,
                raw_mode="scan",
                raw_peak_dbm=raw_peak_dbm,
                segment_count=stitch.segment_count,
                overlap_max_diff_db=stitch.overlap_max_diff_db,
                overlap_warnings=stitch.warnings,
                overlap_boundaries=tuple(b.to_record() for b in stitch.boundaries),
            )

    def run_empirical_segment_test(
        self,
        *,
        start_hz: int = 470_000_000,
        span_hz: int = 20_000_000,
        large_points: int = 900,
        small_segment_size: int = 450,
    ) -> SegmentSizeComparison:
        """Scan a 20 MHz span as one `large_points` sweep and as `small_segment_size` segments.

        Uses identical fixed RBW, LNA, and attenuation settings and compares agreement.
        """
        if not self.is_connected:
            raise DeviceDisconnectedError("tinySA Ultra+ is not connected.")

        stop_hz = start_hz + span_hz
        saved_settings = self._settings
        self._stop_event.clear()

        try:
            self.configure(
                start_hz=start_hz,
                stop_hz=stop_hz,
                points=large_points,
                rbw=saved_settings.rbw_khz or 30.0,
                lna=saved_settings.lna,
                attenuation=0 if (not saved_settings.lna and saved_settings.attenuation_db is None) else saved_settings.attenuation_db,
                ultra_mode=saved_settings.ultra_mode,
                cable_offset_db=0.0,
                segment_size=large_points,
            )
            single_gen = self.start_stream()
            try:
                single_sweep = next(iter(single_gen))
            finally:
                self.stop_stream()
                close_fn = getattr(single_gen, "close", None)
                if callable(close_fn):
                    close_fn()

            self.configure(
                start_hz=start_hz,
                stop_hz=stop_hz,
                points=large_points,
                rbw=saved_settings.rbw_khz or 30.0,
                lna=saved_settings.lna,
                attenuation=0 if (not saved_settings.lna and saved_settings.attenuation_db is None) else saved_settings.attenuation_db,
                ultra_mode=saved_settings.ultra_mode,
                cable_offset_db=0.0,
                segment_size=small_segment_size,
            )
            seg_gen = self.start_stream()
            try:
                seg_sweep = next(iter(seg_gen))
            finally:
                self.stop_stream()
                close_fn = getattr(seg_gen, "close", None)
                if callable(close_fn):
                    close_fn()

            return evaluate_segment_size_agreement(
                single_sweep.frequencies_hz,
                single_sweep.amplitudes_dbm,
                seg_sweep.frequencies_hz,
                seg_sweep.amplitudes_dbm,
                segment_size=small_segment_size,
                tolerance_db=1.0,
            )
        finally:
            try:
                self.configure(
                    start_hz=saved_settings.start_hz,
                    stop_hz=saved_settings.stop_hz,
                    points=saved_settings.points,
                    rbw=saved_settings.rbw_khz,
                    lna=saved_settings.lna,
                    attenuation=saved_settings.attenuation_db,
                    ultra_mode=saved_settings.ultra_mode,
                    cable_offset_db=saved_settings.cable_offset_db,
                    segment_size=saved_settings.segment_size,
                    overlap_mhz=saved_settings.overlap_mhz,
                    avoid_ranges_mhz=saved_settings.avoid_ranges_mhz,
                )
            except Exception:
                pass

    def run_cal_verification(
        self,
        *,
        progress_callback: Callable[[str], None] | None = None,
    ) -> UnitVerificationResult:
        """Enable CAL output, capture a narrow sweep, evaluate peak, and restore state."""
        if not self.is_connected or self._device_info is None:
            raise DeviceDisconnectedError("tinySA is not connected.")

        def _emit_stage(stage: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(stage)
                except Exception:
                    pass

        saved_settings = self._settings
        ser_ref = self._serial
        self._stop_event.clear()
        cal_hz = self._profile.cal_freq_hz
        cal_mhz = int(round(cal_hz / 1e6))
        start_hz = max(self._profile.min_freq_hz, cal_hz - 500_000)
        stop_hz = cal_hz + 500_000
        points = 201  # 5 kHz step

        try:
            if self._stop_event.is_set():
                raise DeviceError("CAL verification cancelled.")
            _emit_stage("enable_cal")
            self._cal_output_active = True
            resp = self._send_command_wait_prompt(build_caloutput_command(cal_mhz))
            self._raise_if_lockout(resp)
            if self._stop_event.is_set():
                raise DeviceError("CAL verification cancelled.")
            _emit_stage("sweep")
            self.configure(
                start_hz=start_hz,
                stop_hz=stop_hz,
                points=points,
                rbw=10.0,
                lna=False,
                attenuation=0,
                ultra_mode=False,
                cable_offset_db=0.0,
                segment_size=points,
            )
            gen = self.start_stream()
            try:
                sweep = next(iter(gen))
            except StopIteration as exc:
                raise DeviceError("CAL verification cancelled.") from exc
            finally:
                self.stop_stream()
                close_fn = getattr(gen, "close", None)
                if callable(close_fn):
                    close_fn()
            _emit_stage("evaluate")
            return evaluate_cal_sweep(
                sweep.frequencies_hz,
                sweep.amplitudes_dbm,
                profile=self._profile,
                device_id=self._device_info.device_id,
                firmware_version=self._device_info.firmware_version,
            )
        finally:
            _emit_stage("disable_cal")
            sent_off = self.ensure_cal_output_off()
            if not sent_off and ser_ref is not None and getattr(ser_ref, "is_open", False):
                try:
                    ser_ref.write(build_caloutput_command(None))
                    ser_ref.flush()
                except Exception:
                    pass
            if self.is_connected:
                try:
                    self.configure(
                        start_hz=saved_settings.start_hz,
                        stop_hz=saved_settings.stop_hz,
                        points=saved_settings.points,
                        rbw=saved_settings.rbw_khz,
                        lna=saved_settings.lna,
                        attenuation=saved_settings.attenuation_db,
                        ultra_mode=saved_settings.ultra_mode,
                        cable_offset_db=saved_settings.cable_offset_db,
                        segment_size=saved_settings.segment_size,
                        overlap_mhz=saved_settings.overlap_mhz,
                        avoid_ranges_mhz=saved_settings.avoid_ranges_mhz,
                    )
                except Exception:
                    pass

    def collect_diagnostic_dumps(self) -> list[DiagnosticDumpSample]:
        """Capture compact raw `scanraw` dumps at known settings for device diagnostic bundles."""
        if not self.is_connected:
            raise DeviceDisconnectedError("tinySA is not connected.")

        saved_settings = self._settings
        samples: list[DiagnosticDumpSample] = []
        plan = [
            ("cal_30mhz_101pt", 29_500_000, 30_500_000, 101, 10.0, False, 0),
            ("uhf_470_490_101pt", 470_000_000, 490_000_000, 101, 100.0, False, 0),
        ]
        try:
            for label, s_hz, e_hz, pts, rbw_khz, lna, atten in plan:
                if e_hz > self._profile.normal_max_freq_hz:
                    continue
                self.configure(
                    start_hz=s_hz,
                    stop_hz=e_hz,
                    points=pts,
                    rbw=rbw_khz,
                    lna=lna,
                    attenuation=atten,
                    ultra_mode=False,
                    cable_offset_db=0.0,
                    segment_size=pts,
                )
                cmd = build_scanraw_command(s_hz, e_hz, pts, options=SCANRAW_OPT_SINGLE_UNBUFFERED)
                raw = self._send_command_wait_prompt(cmd, timeout_s=max(self._command_timeout_s, 10.0))
                samples.append(
                    DiagnosticDumpSample(
                        label=label,
                        command=cmd.decode("ascii", errors="replace").strip(),
                        start_hz=s_hz,
                        stop_hz=e_hz,
                        points=pts,
                        rbw_khz=rbw_khz,
                        lna=lna,
                        attenuation_db=atten,
                        raw_bytes=raw,
                    )
                )
        finally:
            try:
                self.configure(
                    start_hz=saved_settings.start_hz,
                    stop_hz=saved_settings.stop_hz,
                    points=saved_settings.points,
                    rbw=saved_settings.rbw_khz,
                    lna=saved_settings.lna,
                    attenuation=saved_settings.attenuation_db,
                    ultra_mode=saved_settings.ultra_mode,
                    cable_offset_db=saved_settings.cable_offset_db,
                    segment_size=saved_settings.segment_size,
                    overlap_mhz=saved_settings.overlap_mhz,
                    avoid_ranges_mhz=saved_settings.avoid_ranges_mhz,
                )
            except Exception:
                pass
        return samples

    def _raise_if_lockout(self, raw: bytes) -> None:
        msg = detect_device_lockout(raw)
        if msg is not None:
            raise DeviceLockoutError(msg)

    def _sync_prompt(self) -> None:
        """Synchronize the serial console to a clean `ch>` prompt."""
        try:
            self._send_command_wait_prompt(b"\r", timeout_s=1.0)
        except ProtocolError:
            self._write_bytes(build_abort_command())
            self._read_until_prompt(timeout_s=1.5)

    def _abort_and_resync(self) -> None:
        """Send `abort` and drain serial output until `ch>` prompt returns."""
        try:
            self._write_bytes(build_abort_command())
            self._read_until_prompt(timeout_s=1.5)
        except ProtocolError:
            with self._io_lock:
                if self._serial is not None and self._serial.is_open:
                    try:
                        self._serial.reset_input_buffer()
                    except (serial.SerialException, OSError) as exc:
                        self._handle_disconnect(exc)

    def _send_command_wait_prompt(
        self,
        cmd_bytes: bytes,
        *,
        timeout_s: float | None = None,
        check_stop: bool = False,
    ) -> bytes:
        self._write_bytes(cmd_bytes)
        return self._read_until_prompt(
            timeout_s=timeout_s or self._command_timeout_s,
            check_stop=check_stop,
        )

    def _write_bytes(self, data: bytes) -> None:
        with self._io_lock:
            ser = self._serial
            if ser is None or not ser.is_open:
                raise DeviceDisconnectedError("tinySA Ultra+ serial port is closed.")
            try:
                ser.write(data)
                ser.flush()
            except (serial.SerialException, OSError) as exc:
                self._handle_disconnect(exc)

    def _read_chunk(self) -> bytes:
        with self._io_lock:
            ser = self._serial
            if ser is None or not ser.is_open:
                raise DeviceDisconnectedError("tinySA Ultra+ serial port is closed.")
            try:
                waiting = ser.in_waiting
                n = waiting if waiting > 0 else 1024
                return ser.read(n)
            except (serial.SerialException, OSError) as exc:
                self._handle_disconnect(exc)
                return b""

    def _check_port_alive(self) -> None:
        with self._io_lock:
            ser = self._serial
            if ser is None or not ser.is_open:
                raise DeviceDisconnectedError("tinySA Ultra+ disconnected.")
            try:
                _ = ser.in_waiting
            except (serial.SerialException, OSError) as exc:
                self._handle_disconnect(exc)

    def _read_until_prompt(self, *, timeout_s: float, check_stop: bool = False) -> bytes:
        deadline = time.monotonic() + timeout_s
        buf = bytearray()
        while time.monotonic() < deadline:
            if check_stop and self._stop_event.is_set():
                return bytes(buf)
            chunk = self._read_chunk()
            if chunk:
                buf.extend(chunk)
                if PROMPT_BYTES in buf:
                    return bytes(buf)
            else:
                self._check_port_alive()
        raise ProtocolError(
            f"Timed out after {timeout_s:.1f}s waiting for tinySA 'ch>' prompt "
            f"(received {len(buf)} bytes: {bytes(buf[:80])!r})."
        )

    def _handle_disconnect(self, exc: Exception) -> None:
        ser = self._serial
        self._serial = None
        self._cal_output_active = False
        if ser is not None:
            if getattr(ser, "is_open", False):
                try:
                    ser.write(build_caloutput_command(None))
                    ser.flush()
                except Exception:
                    pass
            try:
                ser.close()
            except Exception:
                pass
        raise DeviceDisconnectedError(f"tinySA Ultra+ disconnected: {exc}") from exc
