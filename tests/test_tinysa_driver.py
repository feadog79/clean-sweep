"""Unit tests for TinySADriver using an in-memory mock serial port (no hardware)."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
import pytest
import serial

from pedestal_rf.devices.base import (
    DeviceDisconnectedError,
    DeviceIdentificationError,
    DeviceLockoutError,
)
from pedestal_rf.devices.protocol import TINYSA4_RAW_OFFSET_DBM, TINYSA4_RAW_SCALE
from pedestal_rf.devices.tinysa import (
    TinySADriver,
    discover_tinysa_ports,
    normalize_macos_serial_port,
)


def _encode_scanraw(dbm_values: list[float]) -> bytes:
    pts = b"".join(
        struct.pack("<cH", b"x", int(round((v + TINYSA4_RAW_OFFSET_DBM) * TINYSA4_RAW_SCALE)))
        for v in dbm_values
    )
    return b"{" + pts + b"}"


@dataclass
class _FakePortInfo:
    device: str
    description: str
    serial_number: str | None
    vid: int | None
    pid: int | None


class FakeTinySASerial:
    """In-memory fake USB CDC serial port simulating tinySA Ultra+ or NanoVNA."""

    def __init__(
        self,
        *,
        version_str: str = "tinySA4_v1.4-197-test",
        info_str: str = "Board: tinySA4 ZS406\r\nBuild: Test",
        scanraw_supported: bool = True,
        disconnect_after_reads: int | None = None,
        lockout_message: str | None = None,
    ) -> None:
        self.version_str = version_str
        self.info_str = info_str
        self.scanraw_supported = scanraw_supported
        self.disconnect_after_reads = disconnect_after_reads
        self.lockout_message = lockout_message

        self.is_open = True
        self.timeout: float | None = 0.25
        self.commands_received: list[str] = []
        self._rx = bytearray()
        self._read_calls = 0

    @property
    def in_waiting(self) -> int:
        if not self.is_open:
            raise serial.SerialException("Port closed")
        return len(self._rx)

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def reset_output_buffer(self) -> None:
        pass

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False

    def write(self, data: bytes) -> int:
        if not self.is_open:
            raise serial.SerialException("Port closed")
        cmd = data.decode("ascii", errors="replace").strip()
        self.commands_received.append(cmd)

        if cmd == "":
            self._rx.extend(b"\r\nch> ")
        elif cmd == "version":
            self._rx.extend(f"version\r\n{self.version_str}\r\nch> ".encode())
        elif cmd == "info":
            self._rx.extend(f"info\r\n{self.info_str}\r\nch> ".encode())
        elif cmd == "deviceid":
            self._rx.extend(b"deviceid\r\ndeviceid 406999\r\nch> ")
        elif cmd.startswith(("ultra", "rbw", "lna", "attenuate", "abort", "mode", "ext_gain", "spur", "pause", "resume", "ui")):
            if cmd == "attenuate":
                self._rx.extend(b"attenuate\r\nattenuate 0\r\nch> ")
            else:
                self._rx.extend(f"{cmd}\r\nch> ".encode())
        elif cmd.startswith("scanraw"):
            if self.lockout_message:
                self._rx.extend(f"{cmd}\r\n{self.lockout_message}\r\nch> ".encode())
                return len(data)
            parts = cmd.split()
            pts = int(parts[3])
            if not self.scanraw_supported:
                self._rx.extend(b"scanraw?\r\nch> ")
            elif getattr(self, "corrupt_first_scanraw", False):
                self.corrupt_first_scanraw = False
                # Emit malformed marker byte on first attempt so retry is exercised
                bad = b"{" + b"z\x00\x00" * pts + b"}"
                self._rx.extend(f"{cmd}\r\n".encode() + bad + b"ch> ")
            elif getattr(self, "always_corrupt_scanraw", False):
                bad = b"{" + b"z\x00\x00" * pts + b"}"
                self._rx.extend(f"{cmd}\r\n".encode() + bad + b"ch> ")
            else:
                vals = [-95.0] * pts
                peak_idx = min(10, pts - 1)
                vals[peak_idx] = -42.5
                frame = _encode_scanraw(vals)
                self._rx.extend(f"{cmd}\r\n".encode() + frame + b"ch> ")
        elif cmd.startswith("scan "):
            parts = cmd.split()
            start_hz, stop_hz, pts = int(parts[1]), int(parts[2]), int(parts[3])
            freqs = np.linspace(start_hz, stop_hz, pts)
            lines = [f"{cmd}"]
            for idx, f in enumerate(freqs):
                lvl = -44.0 if idx == 5 else -96.0
                lines.append(f"{int(f)} {lvl:.2f}")
            lines.append("ch> ")
            self._rx.extend("\r\n".join(lines).encode())
        else:
            self._rx.extend(f"{cmd}?\r\nch> ".encode())
        return len(data)

    def read(self, size: int = 1) -> bytes:
        self._read_calls += 1
        if self.disconnect_after_reads is not None and self._read_calls >= self.disconnect_after_reads:
            self.is_open = False
            raise serial.SerialException("Device not configured (USB unplugged)")
        if not self._rx:
            return b""
        n = min(size, len(self._rx))
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out


def test_macos_port_discovery_prefers_cu_and_matches_both_vid_pids() -> None:
    assert normalize_macos_serial_port("/dev/tty.usbmodem4001") == "/dev/cu.usbmodem4001"
    assert normalize_macos_serial_port("/dev/cu.usbmodem4001") == "/dev/cu.usbmodem4001"

    fake_ports = [
        _FakePortInfo("/dev/tty.usbmodem4001", "STM32 VCP", "123", 0x0483, 0x5740),
        _FakePortInfo("/dev/cu.usbmodem4001", "STM32 VCP", "123", 0x0483, 0x5740),
        _FakePortInfo("/dev/cu.usbmodem5001", "tinySA4 V1.4273+", "456", 0x1781, 0x0A44),
        _FakePortInfo("/dev/cu.usbmodem9999", "Other CDC", "789", 0x1234, 0x5678),
        _FakePortInfo("/dev/cu.Bluetooth-Incoming-Port", "BT", None, None, None),
    ]
    found = discover_tinysa_ports(port_lister=lambda: fake_ports)
    assert [p.device for p in found] == ["/dev/cu.usbmodem4001", "/dev/cu.usbmodem5001"]

    found_with_fallback = discover_tinysa_ports(
        port_lister=lambda: fake_ports, include_usbmodem_fallback=True
    )
    assert [p.device for p in found_with_fallback] == [
        "/dev/cu.usbmodem4001",
        "/dev/cu.usbmodem5001",
        "/dev/cu.usbmodem9999",
    ]


def test_connect_rejects_nanovna_and_accepts_tinysa4() -> None:
    ports = [
        _FakePortInfo("/dev/cu.usbmodem1001", "NanoVNA", "NV1", 0x0483, 0x5740),
        _FakePortInfo("/dev/cu.usbmodem1002", "tinySA4", "TS4", 0x0483, 0x5740),
    ]
    versions = {
        "/dev/cu.usbmodem1001": "NanoVNA-H4 v1.2",
        "/dev/cu.usbmodem1002": "tinySA4_v1.4-197",
    }

    driver = TinySADriver(
        serial_factory=lambda dev, **kw: FakeTinySASerial(version_str=versions[dev]),
        port_lister=lambda: ports,
    )
    info = driver.connect()
    assert info.port == "/dev/cu.usbmodem1002"
    assert info.firmware_version == "tinySA4_v1.4-197"
    assert "ZS406" in info.hardware_info
    assert driver.is_connected
    driver.disconnect()

    # Explicitly targeting the NanoVNA port raises DeviceIdentificationError
    with pytest.raises(DeviceIdentificationError, match="not a tinySA"):
        driver.connect("/dev/cu.usbmodem1001")


def test_configure_and_scanraw_continuous_streaming() -> None:
    fake = FakeTinySASerial()
    driver = TinySADriver(serial_factory=lambda dev, **kw: fake)
    driver.connect("/dev/cu.usbmodem4001")

    settings = driver.configure(
        start_hz=470_000_000,
        stop_hz=700_000_000,
        points=60,
        rbw=30.0,
        lna=False,
        attenuation=10,
    )
    assert settings.points == 60
    assert "mode low input" in fake.commands_received
    assert "ext_gain 0" in fake.commands_received
    assert "spur auto" in fake.commands_received
    assert "rbw 30" in fake.commands_received
    assert "lna off" in fake.commands_received
    assert "attenuate 10" in fake.commands_received

    progress_updates: list[tuple[int, int]] = []
    driver.set_progress_callback(lambda done, total: progress_updates.append((done, total)))

    sweeps = []
    for sweep in driver.start_stream():
        sweeps.append(sweep)
        if len(sweeps) >= 2:
            driver.stop_stream()

    assert len(sweeps) == 2
    assert sweeps[0].raw_mode == "scanraw"
    assert sweeps[0].firmware_version == "tinySA4_v1.4-197-test"
    assert sweeps[0].amplitudes_dbm.shape == (60,)
    assert pytest.approx(sweeps[0].amplitudes_dbm[10], abs=0.05) == -42.5
    assert "pause" in fake.commands_received
    assert "abort on" in fake.commands_received
    assert 'ui off "WWB Scan"' in fake.commands_received
    assert "scanraw 470000000 700000000 60 1" in fake.commands_received
    assert "abort" in fake.commands_received
    assert "ui on" in fake.commands_received
    assert "resume" in fake.commands_received
    assert any(done == 60 and total == 60 for done, total in progress_updates)
    driver.disconnect()


def test_lockout_errors_surface_cleanly_without_fallback() -> None:
    for msg, expected_word in (
        ("keypad active", "keypad"),
        ("usb disk mode active", "USB Disk"),
    ):
        fake = FakeTinySASerial(lockout_message=msg)
        driver = TinySADriver(serial_factory=lambda dev, **kw: fake)
        driver.connect("/dev/cu.usbmodem4001")
        driver.configure(470_000_000, 608_000_000, 60)
        with pytest.raises(DeviceLockoutError, match=expected_word):
            next(iter(driver.start_stream()))
        driver.disconnect()


def test_automatic_fallback_to_text_scan_when_scanraw_fails() -> None:
    fake = FakeTinySASerial(scanraw_supported=False)
    driver = TinySADriver(serial_factory=lambda dev, **kw: fake)
    driver.connect("/dev/cu.usbmodem4001")
    driver.configure(470_000_000, 480_000_000, 51)

    sweeps = []
    for sweep in driver.start_stream():
        sweeps.append(sweep)
        driver.stop_stream()

    assert len(sweeps) == 1
    assert driver.using_fallback_scan
    assert sweeps[0].raw_mode == "scan"
    assert sweeps[0].amplitudes_dbm.shape == (51,)
    assert pytest.approx(sweeps[0].amplitudes_dbm[5], abs=0.05) == -44.0
    driver.disconnect()


def test_clean_mid_stream_disconnect_handling() -> None:
    fake = FakeTinySASerial()
    driver = TinySADriver(serial_factory=lambda dev, **kw: fake)
    driver.connect("/dev/cu.usbmodem4001")
    driver.configure(470_000_000, 700_000_000, 51)
    # Trigger USB disconnect mid-stream (after stream prep commands)
    fake.disconnect_after_reads = fake._read_calls + 4

    with pytest.raises(DeviceDisconnectedError):
        for _ in driver.start_stream():
            pass

    assert not driver.is_connected


def test_segmented_capture_retry_cable_offset_and_empirical_test() -> None:
    fake = FakeTinySASerial()
    fake.corrupt_first_scanraw = True
    driver = TinySADriver(serial_factory=lambda dev, **kw: fake)
    driver.connect("/dev/cu.usbmodem4001")

    # Request 900 points with segment_size=450, 10 dB cable loss offset, fixed 0 dB atten
    settings = driver.configure(
        start_hz=470_000_000,
        stop_hz=560_000_000,
        points=900,
        rbw=100.0,
        lna=False,
        attenuation=0,
        cable_offset_db=10.0,
        segment_size=450,
    )
    assert settings.cable_offset_db == 10.0

    sweep = next(iter(driver.start_stream()))
    driver.stop_stream()
    assert sweep.segment_count >= 2
    assert sweep.frequencies_hz.size == 900
    assert sweep.overlap_warnings == ()
    # Raw peak was -42.5 dBm; with +10 dB cable offset, exported peak is -32.5 dBm
    assert pytest.approx(sweep.raw_peak_dbm, abs=0.05) == -42.5
    assert pytest.approx(float(np.max(sweep.amplitudes_dbm)), abs=0.05) == -32.5

    # If retry also fails, falls back to text scan (or raises if text scan unavailable)
    fake_always_bad = FakeTinySASerial()
    fake_always_bad.always_corrupt_scanraw = True
    d2 = TinySADriver(serial_factory=lambda dev, **kw: fake_always_bad, prefer_scanraw=True)
    d2.connect("/dev/cu.usbmodem4001")
    d2.configure(470_000_000, 480_000_000, 60, rbw=100.0, attenuation=0)
    sw_fallback = next(iter(d2.start_stream()))
    d2.stop_stream()
    assert sw_fallback.raw_mode == "scan"
    d2.disconnect()

    # Empirical 900 vs 2x450 test preserves avoid_ranges_mhz / overlap_mhz and closes streams cleanly
    driver.configure(
        start_hz=450_000_000,
        stop_hz=616_000_000,
        points=1661,
        rbw=100.0,
        attenuation=0,
        overlap_mhz=2.0,
        avoid_ranges_mhz=((494.0, 500.0),),
    )
    ui_on_before = fake.commands_received.count("ui on")
    comp = driver.run_empirical_segment_test()
    assert comp.single_points == 900
    assert comp.segment_size == 450
    assert comp.within_1db is True
    assert fake.commands_received.count("ui on") >= ui_on_before + 2
    assert driver._settings.overlap_mhz == 2.0
    assert driver._settings.avoid_ranges_mhz == ((494.0, 500.0),)
    driver.disconnect()


def test_tinysa_cal_verification_cancel_raises_device_error_turns_cal_off_and_restores_settings() -> None:
    from pedestal_rf.devices.base import DeviceError

    fake = FakeTinySASerial()
    driver = TinySADriver(serial_factory=lambda dev, **kw: fake)
    driver.connect("/dev/cu.usbmodem4001")
    initial = driver.configure(
        start_hz=450_000_000,
        stop_hz=616_000_000,
        points=1661,
        rbw=100.0,
        lna=False,
        attenuation=5,
    )

    # 1. Cancel right after enable_cal (triggers line ~973)
    def _cancel_after_enable(stage: str) -> None:
        if stage == "enable_cal":
            driver.stop_stream()

    with pytest.raises(DeviceError, match="CAL verification cancelled"):
        driver.run_cal_verification(progress_callback=_cancel_after_enable)

    assert driver._cal_output_active is False
    assert "caloutput off" in fake.commands_received
    assert driver._settings.start_hz == initial.start_hz
    assert driver._settings.stop_hz == initial.stop_hz
    assert driver._settings.points == initial.points
    assert driver._settings.attenuation_db == initial.attenuation_db

    # 2. Simulate empty stream (StopIteration) during sweep (triggers line ~990)
    fake.commands_received.clear()
    orig_start_stream = driver.start_stream
    driver.start_stream = lambda: iter(())  # type: ignore[method-assign]
    try:
        with pytest.raises(DeviceError, match="CAL verification cancelled"):
            driver.run_cal_verification()
    finally:
        driver.start_stream = orig_start_stream  # type: ignore[method-assign]

    assert driver._cal_output_active is False
    assert "caloutput off" in fake.commands_received
    assert driver._settings.start_hz == initial.start_hz
    assert driver._settings.stop_hz == initial.stop_hz
    assert driver._settings.points == initial.points
    assert driver._settings.attenuation_db == initial.attenuation_db
    driver.disconnect()
