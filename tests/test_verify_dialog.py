"""Tests for VerifyUnitDialog, CAL output safety, recording guard, antenna banner, and spur mapping."""

from __future__ import annotations

import csv
import os
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import serial
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QPushButton, QTableWidget

from clean_sweep.devices.profiles import TinySAModel, get_tinysa_profile
from clean_sweep.devices.simulated import SimulatedDriver
from clean_sweep.devices.spurs import (
    InternalSpur,
    SpurMapResult,
    SpurMapStore,
    detect_internal_spurs,
    match_internal_spur,
)
from clean_sweep.devices.tinysa import TinySADriver
from clean_sweep.devices.verification import (
    UnitVerificationStore,
    has_signal_above_noise_floor,
)
from clean_sweep.gui.main_window import MainWindow
from clean_sweep.gui.verify_dialog import VerifyUnitDialog, build_troubleshooting_hints
from clean_sweep.models import Sweep, SweepSettings
from clean_sweep.presets import DEFAULT_PRESETS, PresetStore
from clean_sweep.signal_list import export_sweeps_to_signal_list_csv


def _app() -> QApplication:
    inst = QApplication.instance()
    if inst is None:
        inst = QApplication([])
    assert isinstance(inst, QApplication)
    return inst


def _wait_until(pred, *, timeout_s: float = 5.0) -> None:
    app = _app()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if pred():
            return
        time.sleep(0.01)
    app.processEvents()
    assert pred(), f"Timed out after {timeout_s:.1f}s waiting for condition"


class _FaultyCalSerial:
    """Mock serial port that records all commands and can raise SerialException during scanraw."""

    def __init__(self, *, fail_on_scanraw: bool = False) -> None:
        self.is_open = True
        self.commands: list[str] = []
        self._rx = bytearray()
        self._fail_on_scanraw = fail_on_scanraw

    @property
    def in_waiting(self) -> int:
        return len(self._rx)

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def reset_output_buffer(self) -> None:
        pass

    def write(self, data: bytes) -> int:
        cmd = data.decode("ascii", errors="replace").strip()
        if cmd:
            self.commands.append(cmd)
        if cmd == "version":
            self._rx.extend(b"version\r\ntinySA4_v1.4-217\r\nch> ")
        elif cmd == "info":
            self._rx.extend(b"info\r\ntinySA ULTRA+ ZS406\r\nch> ")
        elif cmd == "deviceid":
            self._rx.extend(b"deviceid\r\nTEST-001\r\nch> ")
        elif cmd.startswith("scanraw "):
            if self._fail_on_scanraw:
                raise serial.SerialException("USB cable unplugged mid-sweep")
            import struct

            parts = cmd.split()
            pts = int(parts[3]) if len(parts) >= 4 else 201
            vals = [int(round((-95.0 + 174.0) * 32.0))] * pts
            vals[pts // 2] = int(round((-35.6 + 174.0) * 32.0))
            payload = b"".join(struct.pack("<cH", b"x", v) for v in vals)
            self._rx.extend(cmd.encode("ascii") + b"\r\n{" + payload + b"}ch> ")
        else:
            self._rx.extend(cmd.encode("ascii") + b"\r\nch> ")
        return len(data)

    def flush(self) -> None:
        pass

    def read(self, n: int) -> bytes:
        if not self._rx:
            return b""
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def close(self) -> None:
        self.is_open = False


def _collect_user_text(widget) -> list[str]:
    texts: list[str] = []
    if isinstance(widget, QTableWidget):
        tables = [widget]
    else:
        tables = widget.findChildren(QTableWidget)
    for lbl in widget.findChildren(QLabel):
        texts.append(lbl.text())
    for btn in widget.findChildren(QPushButton):
        texts.append(btn.text())
    for tbl in tables:
        for r in range(tbl.rowCount()):
            for c in range(tbl.columnCount()):
                item = tbl.item(r, c)
                if item is not None:
                    texts.append(item.text())
    return texts


def _default_spur_settings() -> SweepSettings:
    return SweepSettings(
        start_hz=450_000_000,
        stop_hz=616_000_000,
        points=1661,
        rbw_khz=100.0,
        lna=False,
        attenuation_db=0,
        ultra_mode=False,
        cable_offset_db=0.0,
        segment_size=450,
    )


# ------------------------------------------------------------------ Item 1: CAL output safety


def test_tinysa_connect_mid_sweep_error_and_disconnect_send_caloutput_off() -> None:
    ser = _FaultyCalSerial(fail_on_scanraw=True)
    drv = TinySADriver(serial_factory=lambda *a, **kw: ser)
    drv.connect("/dev/cu.usbmodem9001")
    # Connect must turn CAL output off before any scan starts
    assert "caloutput off" in ser.commands
    first_off_idx = ser.commands.index("caloutput off")
    assert all(not c.startswith("scanraw") for c in ser.commands[:first_off_idx])

    # Mid-sweep SerialException during CAL verification must still emit caloutput off
    with pytest.raises(Exception):
        drv.run_cal_verification()
    assert "caloutput 30" in ser.commands
    cal_on_idx = ser.commands.index("caloutput 30")
    assert "caloutput off" in ser.commands[cal_on_idx + 1 :]

    # Disconnect also sends caloutput off when port is open
    ser2 = _FaultyCalSerial(fail_on_scanraw=False)
    drv2 = TinySADriver(serial_factory=lambda *a, **kw: ser2)
    drv2.connect("/dev/cu.usbmodem9002")
    ser2.commands.clear()
    drv2.disconnect()
    assert "caloutput off" in ser2.commands


def test_verify_dialog_cancel_at_every_step_calls_caloutput_off() -> None:
    _app()
    profile = get_tinysa_profile(TinySAModel.ULTRA_PLUS_ZS406)

    # Step 1 (disconnected) -> cancel
    drv1 = SimulatedDriver(model=TinySAModel.ULTRA_PLUS_ZS406)
    dlg1 = VerifyUnitDialog(
        driver=drv1,
        profile=profile,
        device_info=None,
        spur_settings=_default_spur_settings(),
    )
    assert dlg1.current_step == VerifyUnitDialog.STEP_CONNECT
    calls_before = drv1.cal_output_off_calls
    dlg1.reject()
    assert drv1.cal_output_off_calls > calls_before

    # Step 2 (connected, cable setup) -> cancel
    drv2 = SimulatedDriver(model=TinySAModel.ULTRA_PLUS_ZS406)
    info2 = drv2.connect()
    dlg2 = VerifyUnitDialog(
        driver=drv2,
        profile=profile,
        device_info=info2,
        spur_settings=_default_spur_settings(),
    )
    assert dlg2.current_step == VerifyUnitDialog.STEP_CABLE
    calls_before = drv2.cal_output_off_calls
    dlg2.reject()
    assert drv2.cal_output_off_calls > calls_before

    # Step 3 (mid-run) -> cancel
    drv3 = SimulatedDriver(model=TinySAModel.ULTRA_PLUS_ZS406)
    info3 = drv3.connect()
    drv3.set_cal_verification_override(delay_s=0.4)
    dlg3 = VerifyUnitDialog(
        driver=drv3,
        profile=profile,
        device_info=info3,
        spur_settings=_default_spur_settings(),
    )
    calls_before = drv3.cal_output_off_calls
    dlg3._start_verification()
    assert dlg3.current_step == VerifyUnitDialog.STEP_RUNNING
    dlg3.reject()
    assert drv3.cal_output_off_calls > calls_before
    assert drv3.cal_output_active is False

    # Step 4 (results close) -> accept
    drv4 = SimulatedDriver(model=TinySAModel.ULTRA_PLUS_ZS406)
    info4 = drv4.connect()
    dlg4 = VerifyUnitDialog(
        driver=drv4,
        profile=profile,
        device_info=info4,
        spur_settings=_default_spur_settings(),
    )
    dlg4._start_verification()
    _wait_until(lambda: dlg4.current_step == VerifyUnitDialog.STEP_RESULTS)
    assert dlg4.current_result is not None and dlg4.current_result.passed is True
    calls_before = drv4.cal_output_off_calls
    dlg4.accept()
    assert drv4.cal_output_off_calls > calls_before

    # Step 5 (spur mapping running) -> cancel
    drv5 = SimulatedDriver(model=TinySAModel.ULTRA_PLUS_ZS406, sweep_interval_s=0.05)
    info5 = drv5.connect()
    dlg5 = VerifyUnitDialog(
        driver=drv5,
        profile=profile,
        device_info=info5,
        spur_settings=_default_spur_settings(),
        spur_map_duration_s=5.0,
    )
    dlg5._open_spur_mapping_step()
    calls_before = drv5.cal_output_off_calls
    dlg5._start_spur_mapping()
    dlg5.reject()
    assert drv5.cal_output_off_calls > calls_before
    assert drv5.cal_output_active is False


# ------------------------------------------------------------------ Item 2: Active recording guard


def test_verify_blocked_while_recording_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _app()
    store = PresetStore(tmp_path / "presets.json")
    win = MainWindow(preset_store=store)
    try:
        # Simulate connected & actively recording state
        drv = SimulatedDriver(model=TinySAModel.ULTRA_PLUS_ZS406)
        win._driver = drv
        win._device_info = drv.connect()
        monkeypatch.setattr(win, "_is_recording", lambda: True)

        captured_text: list[str] = []
        captured_buttons: list[str] = []

        def _fake_exec(self_box: QMessageBox) -> int:
            captured_text.append(self_box.text())
            captured_buttons.extend(btn.text() for btn in self_box.buttons())
            # Click Cancel so we don't proceed into dialog
            for btn in self_box.buttons():
                if self_box.buttonRole(btn) == QMessageBox.ButtonRole.RejectRole:
                    self_box._clicked_btn = btn  # type: ignore[attr-defined]
                    return 0
            return 0

        monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
        monkeypatch.setattr(
            QMessageBox,
            "clickedButton",
            lambda self_box: getattr(self_box, "_clicked_btn", None),
        )

        win._on_verify_unit_clicked()
        assert "Stop recording before verifying this unit" in captured_text
        assert any("Stop Recording" in b for b in captured_buttons)
        assert win._active_verify_dialog is None
    finally:
        win.close()


# ------------------------------------------------------------------ Item 3: Post-verify antenna banner


def test_post_verify_no_signal_banner_on_tv_grid_preset(tmp_path: Path) -> None:
    _app()
    assert has_signal_above_noise_floor(np.full(500, -100.0)) is False
    arr_with_sig = np.full(500, -100.0)
    arr_with_sig[120] = -70.0
    assert has_signal_above_noise_floor(arr_with_sig) is True

    store = PresetStore(tmp_path / "presets.json")
    win = MainWindow(preset_store=store)
    try:
        # Default preset has a TV grid
        assert bool(win._active_preset.channel_grids) is True
        win._check_antenna_on_next_sweep = True
        empty_freqs = np.linspace(450e6, 616e6, 1661)
        empty_amps = np.full(1661, -102.0)
        settings = _default_spur_settings()
        win._on_sweep_received(
            Sweep(
                timestamp=1.0,
                frequencies_hz=empty_freqs,
                amplitudes_dbm=empty_amps,
                device_id="SIM-1",
                firmware_version="v1",
                hardware_info="sim",
                settings=settings,
            )
        )
        assert win._no_signal_banner.isHidden() is False
        assert "No signals detected. Is the antenna connected?" in win._no_signal_label.text()
        assert win._check_antenna_on_next_sweep is False

        # Dismiss hides banner
        win._no_signal_dismiss_btn.click()
        assert win._no_signal_banner.isHidden() is True

        # Signal > 10 dB above noise floor must NOT trigger the banner
        win._check_antenna_on_next_sweep = True
        sig_amps = np.full(1661, -102.0)
        sig_amps[400] = -72.0
        win._on_sweep_received(
            Sweep(
                timestamp=2.0,
                frequencies_hz=empty_freqs,
                amplitudes_dbm=sig_amps,
                device_id="SIM-1",
                firmware_version="v1",
                hardware_info="sim",
                settings=settings,
            )
        )
        assert win._no_signal_banner.isHidden() is True

        # Non-TV-grid preset must NOT trigger the banner even on flat noise floor
        non_tv = next(p for p in DEFAULT_PRESETS if not p.channel_grids)
        win._active_preset = non_tv
        win._check_antenna_on_next_sweep = True
        win._on_sweep_received(
            Sweep(
                timestamp=3.0,
                frequencies_hz=empty_freqs,
                amplitudes_dbm=empty_amps,
                device_id="SIM-1",
                firmware_version="v1",
                hardware_info="sim",
                settings=settings,
            )
        )
        assert win._no_signal_banner.isHidden() is True
    finally:
        win.close()


# ------------------------------------------------------------------ Item 4: Profile-driven CAL expectations


def test_dialog_uses_profile_cal_values_not_hardcoded() -> None:
    _app()
    base = get_tinysa_profile(TinySAModel.ULTRA_PLUS_ZS406)
    custom_profile = replace(
        base,
        cal_freq_hz=15_000_000,
        cal_expected_dbm=-28.4,
        cal_level_tolerance_db=2.5,
    )
    drv = SimulatedDriver(model=TinySAModel.ULTRA_PLUS_ZS406)
    drv._profile = custom_profile
    info = drv.connect()
    dlg = VerifyUnitDialog(
        driver=drv,
        profile=custom_profile,
        device_info=info,
        spur_settings=_default_spur_settings(),
    )
    cable_text = " ".join(_collect_user_text(dlg))
    assert "15.000 MHz" in cable_text
    assert "-28.4 dBm" in cable_text

    dlg._start_verification()
    _wait_until(lambda: dlg.current_step == VerifyUnitDialog.STEP_RESULTS)
    try:
        table_text = " ".join(_collect_user_text(dlg._result_table))
        assert "15.000 MHz" in table_text
        assert "-28.4 dBm" in table_text
        assert "+/- 2.5 dB" in table_text
        assert "—" not in " ".join(_collect_user_text(dlg))
    finally:
        dlg.accept()


# ------------------------------------------------------------------ Item 5: Spur detection, Step 5, Signal List, persistence


def test_detect_internal_spurs_and_30mhz_harmonics() -> None:
    freqs = np.linspace(450e6, 616e6, 1661)  # 100 kHz step
    amps = np.full(1661, -102.0)
    # 480.0 MHz (16 x 30 MHz) and 523.4 MHz (non-harmonic)
    idx_480 = int(np.argmin(np.abs(freqs - 480.0e6)))
    idx_523 = int(np.argmin(np.abs(freqs - 523.4e6)))
    amps[idx_480] = -86.0
    amps[idx_523] = -90.0

    spurs = detect_internal_spurs(freqs, amps, threshold_db=6.0)
    assert len(spurs) == 2
    assert spurs[0].freq_mhz == pytest.approx(480.0, abs=0.11)
    assert spurs[0].is_30mhz_multiple is True
    assert spurs[0].harmonic_mhz == pytest.approx(480.0)
    assert spurs[1].freq_mhz == pytest.approx(523.4, abs=0.11)
    assert spurs[1].is_30mhz_multiple is False

    # Narrow signal matches, wideband 6 MHz TV signal does not
    assert match_internal_spur(480.05, width_khz=150.0, step_khz=100.0, spurs=spurs) is not None
    assert match_internal_spur(480.05, width_khz=5800.0, step_khz=100.0, spurs=spurs) is None


def test_step5_spur_mapping_store_overlays_and_signal_list(tmp_path: Path) -> None:
    _app()
    profile = get_tinysa_profile(TinySAModel.ULTRA_PLUS_ZS406)
    drv = SimulatedDriver(model=TinySAModel.ULTRA_PLUS_ZS406, sweep_interval_s=0.02)
    drv.set_simulate_empty_spectrum(True)
    drv.set_simulated_internal_spurs([(480.0, -78.0), (523.4, -82.0)])
    info = drv.connect()

    saved_maps: list[SpurMapResult] = []
    dlg = VerifyUnitDialog(
        driver=drv,
        profile=profile,
        device_info=info,
        spur_settings=_default_spur_settings(),
        spur_map_duration_s=0.12,
    )
    dlg.spur_map_completed.connect(saved_maps.append)
    dlg._start_verification()
    _wait_until(lambda: dlg.current_step == VerifyUnitDialog.STEP_RESULTS)
    dlg._open_spur_mapping_step()
    assert dlg.current_step == VerifyUnitDialog.STEP_SPURS
    dlg._radio_terminator.setChecked(True)
    dlg._start_spur_mapping()
    _wait_until(lambda: len(saved_maps) == 1)

    res = saved_maps[0]
    assert res.termination == "terminator"
    assert len(res.spurs) >= 2
    assert any(s.is_30mhz_multiple for s in res.spurs)

    # Persist & reload keyed by serial/device ID + firmware
    store_path = tmp_path / "internal_spurs.json"
    spur_store = SpurMapStore(store_path)
    spur_store.save_result(res)
    reloaded = SpurMapStore(store_path).get(info.device_id, info.firmware_version)
    assert reloaded is not None
    assert reloaded.termination == "terminator"
    assert len(reloaded.spurs) == len(res.spurs)

    # Signal List export labels narrow mapped spur as "likely internal"
    freqs = np.linspace(450e6, 616e6, 1661)
    amps = np.full(1661, -102.0)
    amps[int(np.argmin(np.abs(freqs - 480.0e6)))] = -76.0
    sweep = Sweep(
        timestamp=10.0,
        frequencies_hz=freqs,
        amplitudes_dbm=amps,
        device_id=info.device_id,
        firmware_version=info.firmware_version,
        hardware_info=info.hardware_info,
        settings=_default_spur_settings(),
    )
    csv_path = tmp_path / "signals.csv"
    export_sweeps_to_signal_list_csv(
        csv_path,
        [sweep],
        preset=DEFAULT_PRESETS[0],
        internal_spurs=reloaded.spurs,
    )
    rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines()))
    assert len(rows) >= 1
    assert rows[0]["channel_label"] == "likely internal"

    # Zero em dashes across Step 5 UI
    assert "—" not in " ".join(_collect_user_text(dlg))
    dlg.accept()


# ------------------------------------------------------------------ Failure hints & PASS persistence


def test_fail_troubleshooting_hints_and_no_em_dashes() -> None:
    _app()
    profile = get_tinysa_profile(TinySAModel.ULTRA_PLUS_ZS406)
    drv = SimulatedDriver(model=TinySAModel.ULTRA_PLUS_ZS406)
    info = drv.connect()

    # Missing jumper (-95 dBm)
    drv.set_cal_verification_override(peak_dbm=-95.0)
    dlg = VerifyUnitDialog(
        driver=drv,
        profile=profile,
        device_info=info,
        spur_settings=_default_spur_settings(),
    )
    dlg._start_verification()
    _wait_until(lambda: dlg.current_step == VerifyUnitDialog.STEP_RESULTS)
    assert dlg.current_result is not None and dlg.current_result.passed is False
    hints = " ".join(build_troubleshooting_hints(dlg.current_result))
    assert "jumper" in hints.lower()
    assert "—" not in " ".join(_collect_user_text(dlg))

    # Retry succeeds
    drv.set_cal_verification_override(peak_dbm=profile.cal_expected_dbm)
    dlg._on_retry_clicked()
    assert dlg.current_step == VerifyUnitDialog.STEP_CABLE
    dlg._start_verification()
    _wait_until(lambda: dlg.current_step == VerifyUnitDialog.STEP_RESULTS)
    assert dlg.current_result is not None and dlg.current_result.passed is True

    # Small negative offset (-42 dBm)
    drv.set_cal_verification_override(peak_dbm=-42.0)
    dlg._on_retry_clicked()
    dlg._start_verification()
    _wait_until(lambda: dlg.current_step == VerifyUnitDialog.STEP_RESULTS)
    low_hints = " ".join(build_troubleshooting_hints(dlg.current_result))
    assert "attenuator" in low_hints.lower() or "level calibration" in low_hints.lower()

    # Frequency offset (+25 kHz)
    drv.set_cal_verification_override(peak_dbm=profile.cal_expected_dbm, freq_offset_hz=25_000.0)
    dlg._on_retry_clicked()
    dlg._start_verification()
    _wait_until(lambda: dlg.current_step == VerifyUnitDialog.STEP_RESULTS)
    freq_hints = " ".join(build_troubleshooting_hints(dlg.current_result))
    assert "frequency" in freq_hints.lower()
    assert "—" not in freq_hints

    # Worker error
    err_hints = " ".join(build_troubleshooting_hints(None, "keypad active on device"))
    assert "keypad" in err_hints.lower()
    dlg.accept()
