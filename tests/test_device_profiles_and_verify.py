"""Tests for multi-model tinySA profiles, Basic rejection, CAL verification, and diagnostics."""

from __future__ import annotations

import json
import os
import struct
import zipfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QApplication, QMessageBox

from pedestal_rf.devices import (
    ALL_SIMULATED_MODELS,
    ConfigurationError,
    DeviceIdentificationError,
    DiagnosticDumpSample,
    FrequencyRangeError,
    SimulatedDriver,
    TinySADriver,
    TinySAModel,
    UnitVerificationStore,
    UnsupportedDeviceError,
    detect_tinysa_profile,
    evaluate_cal_sweep,
    get_tinysa_profile,
    write_device_diagnostic_zip,
)
from pedestal_rf.export_wwb import (
    BASIC_HIGH_INPUT_WARNING,
    export_sweeps_to_wwb_csv,
)
from pedestal_rf.gui.main_window import MainWindow
from pedestal_rf.presets import PresetStore


class _MockTinySASerial:
    """Minimal mocked serial port answering version, info, caloutput, and scanraw."""

    def __init__(
        self,
        *,
        version_line: str,
        info_lines: str,
        cal_peak_dbm: float = -35.6,
        cal_peak_offset_pts: int = 0,
        raw_offset_dbm: float = 174.0,
    ) -> None:
        self.is_open = True
        self.timeout = 0.25
        self._rx = bytearray()
        self.commands: list[str] = []
        self._version_line = version_line
        self._info_lines = info_lines
        self._cal_peak_dbm = cal_peak_dbm
        self._cal_peak_offset_pts = cal_peak_offset_pts
        self._raw_offset_dbm = raw_offset_dbm
        self._cal_on = False

    @property
    def in_waiting(self) -> int:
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
        cmd = data.decode("ascii", errors="ignore").strip()
        if cmd:
            self.commands.append(cmd)
        if cmd == "":
            self._rx.extend(b"\r\nch> ")
        elif cmd == "version":
            self._rx.extend(f"version\r\n{self._version_line}\r\nch> ".encode("ascii"))
        elif cmd == "info":
            self._rx.extend(f"info\r\n{self._info_lines}\r\nch> ".encode("ascii"))
        elif cmd == "deviceid":
            self._rx.extend(b"deviceid\r\n4242\r\nch> ")
        elif cmd == "caloutput 30":
            self._cal_on = True
            self._rx.extend(b"caloutput 30\r\nch> ")
        elif cmd == "caloutput off":
            self._cal_on = False
            self._rx.extend(b"caloutput off\r\nch> ")
        elif cmd.startswith("scanraw"):
            pts = int(cmd.split()[3])
            vals = [int(round((-95.0 + self._raw_offset_dbm) * 32.0))] * pts
            if self._cal_on and pts >= 3:
                mid = max(0, min(pts - 1, pts // 2 + self._cal_peak_offset_pts))
                vals[mid] = int(round((self._cal_peak_dbm + self._raw_offset_dbm) * 32.0))
            payload = b"{" + b"".join(struct.pack("<cH", b"x", v) for v in vals) + b"}"
            self._rx.extend(f"{cmd}\r\n".encode("ascii") + payload + b"ch> ")
        else:
            self._rx.extend(f"{cmd}\r\nch> ".encode("ascii"))
        return len(data)

    def read(self, size: int = 1) -> bytes:
        n = min(size, len(self._rx))
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_profile_auto_detection_and_conservative_fallback() -> None:
    p405, fb = detect_tinysa_profile("tinySA4_v1.4-197", "HW Version: V0.4.5.1 ZS405")
    assert p405 is not None and p405.model == TinySAModel.ULTRA_ZS405 and not fb

    p406, fb = detect_tinysa_profile("tinySA4_v1.4-217-gc5dd31f", "tinySA ULTRA+ ZS406")
    assert p406 is not None and p406.model == TinySAModel.ULTRA_PLUS_ZS406 and not fb
    assert p406.tested is True

    p407, fb = detect_tinysa_profile("tinySA4_v1.4-217", "tinySA ULTRA+ ZS407")
    assert p407 is not None and p407.model == TinySAModel.ULTRA_PLUS_ZS407 and not fb
    assert p407.tested is False

    # Unrecognized tinySA4 falls back conservatively to ZS405 (800 MHz Normal limit)
    p_unk, fb = detect_tinysa_profile("tinySA4_v1.5-beta", "Unknown board revision")
    assert p_unk is not None and p_unk.model == TinySAModel.ULTRA_ZS405 and fb is True

    # tinySA Basic detected as BASIC profile
    p_basic, fb = detect_tinysa_profile("tinySA_v1.3-325", "tinySA Basic")
    assert p_basic is not None and p_basic.model == TinySAModel.BASIC and not fb

    # NanoVNA rejected
    p_nano, fb = detect_tinysa_profile("NanoVNA-H4 v1.2", "")
    assert p_nano is None and not fb


def test_tinysa_driver_rejects_basic_and_supports_zs405_zs407_and_override() -> None:
    # Real tinySA Basic is detected and cleanly rejected with exact message
    basic_ser = _MockTinySASerial(
        version_line="tinySA_v1.3-325",
        info_lines="tinySA Basic",
        raw_offset_dbm=128.0,
    )
    drv_basic = TinySADriver(serial_factory=lambda *a, **kw: basic_ser)
    with pytest.raises(UnsupportedDeviceError) as exc_info:
        drv_basic.connect("/dev/cu.usbmodem1001")
    assert str(exc_info.value) == (
        "tinySA Basic isn't supported yet. Save a device diagnostic to help add support."
    )
    assert exc_info.value.detected_model == TinySAModel.BASIC.value

    # ZS405 enforces 800 MHz Normal limit and 5.3 GHz Ultra ceiling
    ser_405 = _MockTinySASerial(
        version_line="tinySA4_v1.4-197",
        info_lines="HW Version: V0.4.5.1 ZS405",
    )
    drv_405 = TinySADriver(serial_factory=lambda *a, **kw: ser_405)
    info_405 = drv_405.connect("/dev/cu.usbmodem2001")
    assert info_405.model_id == TinySAModel.ULTRA_ZS405.value
    assert info_405.tested is False
    with pytest.raises(FrequencyRangeError):
        drv_405.configure(750_000_000, 850_000_000, 201, rbw=100.0, ultra_mode=False)
    with pytest.raises(FrequencyRangeError):
        drv_405.configure(5_000_000_000, 5_500_000_000, 201, rbw=300.0, ultra_mode=True)
    drv_405.configure(5_000_000_000, 5_300_000_000, 201, rbw=300.0, ultra_mode=True)
    drv_405.disconnect()

    # ZS407 supports 900 MHz Normal and 7.3 GHz Ultra
    ser_407 = _MockTinySASerial(
        version_line="tinySA4_v1.4-217",
        info_lines="tinySA ULTRA+ ZS407",
    )
    drv_407 = TinySADriver(serial_factory=lambda *a, **kw: ser_407)
    info_407 = drv_407.connect("/dev/cu.usbmodem3001")
    assert info_407.model_id == TinySAModel.ULTRA_PLUS_ZS407.value
    drv_407.configure(750_000_000, 900_000_000, 201, rbw=100.0, ultra_mode=False)
    drv_407.configure(6_000_000_000, 7_300_000_000, 201, rbw=300.0, ultra_mode=True)
    drv_407.disconnect()

    # Manual model override works on unknown tinySA4
    ser_unk = _MockTinySASerial(version_line="tinySA4_v1.4-999", info_lines="custom board")
    drv_ov = TinySADriver(
        serial_factory=lambda *a, **kw: ser_unk,
        model_override=TinySAModel.ULTRA_PLUS_ZS407,
    )
    info_ov = drv_ov.connect("/dev/cu.usbmodem4001")
    assert info_ov.model_id == TinySAModel.ULTRA_PLUS_ZS407.value
    assert info_ov.model_override is True
    drv_ov.disconnect()


def test_cal_verification_commands_pass_fail_and_persistence(tmp_path: Path) -> None:
    # PASS case: -35.0 dBm at 30.000 MHz (delta +0.6 dB, 0 kHz)
    ser_pass = _MockTinySASerial(
        version_line="tinySA4_v1.4-217",
        info_lines="tinySA ULTRA+ ZS406",
        cal_peak_dbm=-35.0,
        cal_peak_offset_pts=0,
    )
    drv = TinySADriver(serial_factory=lambda *a, **kw: ser_pass)
    drv.connect("/dev/cu.usbmodem5001")
    res_pass = drv.run_cal_verification()
    assert res_pass.passed is True
    assert ser_pass.commands.count("caloutput off") >= 2
    assert "caloutput 30" in ser_pass.commands
    on_idx = ser_pass.commands.index("caloutput 30")
    assert "caloutput off" in ser_pass.commands[on_idx + 1 :]
    assert "—" not in res_pass.summary
    drv.disconnect()

    # FAIL case: level off by > 3 dB (-42.0 vs -35.6)
    ser_fail = _MockTinySASerial(
        version_line="tinySA4_v1.4-217",
        info_lines="tinySA ULTRA+ ZS406",
        cal_peak_dbm=-42.0,
    )
    drv_f = TinySADriver(serial_factory=lambda *a, **kw: ser_fail)
    drv_f.connect("/dev/cu.usbmodem5002")
    res_fail = drv_f.run_cal_verification()
    assert res_fail.passed is False
    assert "caloutput off" in ser_fail.commands
    drv_f.disconnect()

    # FAIL case: frequency off by > 1 step
    freqs = np.linspace(29.5e6, 30.5e6, 201)  # 5 kHz step
    amps = np.full(201, -95.0)
    amps[105] = -35.6  # +25 kHz off
    res_freq = evaluate_cal_sweep(
        freqs,
        amps,
        profile=get_tinysa_profile(TinySAModel.ULTRA_PLUS_ZS406),
        device_id="tinySA4-1",
        firmware_version="v1.4-217",
    )
    assert res_freq.passed is False
    assert res_freq.freq_error_khz == pytest.approx(25.0)

    # Store persistence + once-only untested prompt tracking
    store = UnitVerificationStore(tmp_path / "verifications.json")
    assert store.has_prompted_untested("d1", "m1", "fw1") is False
    store.mark_prompted_untested("d1", "m1", "fw1")
    store.save_result(res_pass)

    reloaded = UnitVerificationStore(tmp_path / "verifications.json")
    assert reloaded.has_prompted_untested("d1", "m1", "fw1") is True
    got = reloaded.get(res_pass.device_id, res_pass.model_id, res_pass.firmware_version)
    assert got is not None and got.passed is True


def test_simulated_all_four_models_and_basic_high_input_export_warning(tmp_path: Path) -> None:
    for mdl in ALL_SIMULATED_MODELS:
        sim = SimulatedDriver(model=mdl, seed=1)
        info = sim.connect()
        assert info.model_id == mdl.value
        if mdl == TinySAModel.BASIC:
            assert sim.get_capabilities().rbw_options_khz == (3.0, 10.0, 30.0, 100.0, 300.0, 600.0)
            with pytest.raises(ConfigurationError):
                sim.configure(100_000_000, 200_000_000, 101, rbw=100.0, lna=True)
            with pytest.raises(FrequencyRangeError):
                sim.configure(54_000_000, 608_000_000, 201, rbw=300.0)
            # Basic HIGH input sweep exports with mandatory spur-removal warning
            sim.configure(470_000_000, 608_000_000, 201, rbw=300.0)
            sw = sim.generate_sweep(now=100.0)
            out_csv = tmp_path / "basic_high.csv"
            res = export_sweeps_to_wwb_csv(
                out_csv,
                [sw],
                device_info=info,
                write_metadata_sidecar=True,
                allow_warnings=True,
                allow_simulated=True,
            )
            assert BASIC_HIGH_INPUT_WARNING in res.hardware_warnings
            assert res.metadata_path is not None
            meta = json.loads(res.metadata_path.read_text(encoding="utf-8"))
            assert BASIC_HIGH_INPUT_WARNING in meta["hardware_warnings"]
        elif mdl == TinySAModel.ULTRA_ZS405:
            with pytest.raises(FrequencyRangeError):
                sim.configure(617_000_000, 894_000_000, 201, rbw=300.0, ultra_mode=False)
        elif mdl == TinySAModel.ULTRA_PLUS_ZS407:
            sim.configure(6_000_000_000, 7_300_000_000, 201, rbw=300.0, ultra_mode=True)
        sim.disconnect()


def test_diagnostic_zip_contains_expected_files_and_no_user_paths(tmp_path: Path) -> None:
    secret_path = tmp_path / "secret_user_scan.csv"
    secret_path.write_text("470.000,-90.0\r\n", encoding="ascii")
    out_zip = tmp_path / "diag.zip"
    saved = write_device_diagnostic_zip(
        out_zip,
        version_text="tinySA4_v1.4-217",
        info_text="tinySA ULTRA+ ZS406",
        detected_profile="tinysa_ultra_plus_zs406",
        firmware_version="tinySA4_v1.4-217",
        raw_dumps=[
            DiagnosticDumpSample(
                label="cal_30mhz_101pt",
                command="scanraw 29500000 30500000 101 1",
                start_hz=29_500_000,
                stop_hz=30_500_000,
                points=101,
                rbw_khz=10.0,
                lna=False,
                attenuation_db=0,
                raw_bytes=b"{x\x00\x00}ch> ",
            )
        ],
    )
    assert saved.exists()
    with zipfile.ZipFile(saved, "r") as zf:
        names = set(zf.namelist())
        assert "summary.json" in names
        assert "version.txt" in names
        assert "info.txt" in names
        assert "scanraw_dumps/manifest.json" in names
        assert "scanraw_dumps/cal_30mhz_101pt.bin" in names
        for name in names:
            if name.endswith((".json", ".txt")):
                content = zf.read(name).decode("utf-8")
                assert str(tmp_path) not in content
                assert "secret_user_scan" not in content


def test_gui_capability_gating_menus_and_basic_high_input_banner(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.No
    )
    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win.show()
        qapp.processEvents()

        # Menus exist (Device -> Verify this unit..., Model Override; Help -> Save device diagnostic...)
        menu_titles = [a.text() for a in win.menuBar().actions()]
        assert "Device" in menu_titles
        assert "Help" in menu_titles

        # Source dropdown uses generic tinySA labels (not Ultra+ only)
        assert win._driver_combo.itemText(0) == "tinySA (USB)"
        assert win._driver_combo.itemText(1) == "RF Explorer (USB) [Untested]"
        assert win._driver_combo.itemText(2) == "Simulated"

        # Switch to Simulated mode and emulate ZS405 -> Cellular Downlink & Noise Hunt disabled in Normal mode
        win._driver_combo.setCurrentIndex(win._driver_combo.findData("simulated"))
        win._model_combo.setCurrentIndex(win._model_combo.findData(TinySAModel.ULTRA_ZS405.value))
        qapp.processEvents()
        assert "800 MHz" in win._scan_mode_combo.itemText(0)
        assert "5300 MHz" in win._scan_mode_combo.itemText(1)
        pmodel = win._preset_combo.model()
        assert isinstance(pmodel, QStandardItemModel)
        by_name = {
            pmodel.item(r).text().strip(): pmodel.item(r)
            for r in range(pmodel.rowCount())
            if pmodel.item(r) is not None
        }
        assert not by_name["Cellular Downlink"].isEnabled()
        assert not by_name["Noise Hunt"].isEnabled()
        assert by_name["UHF Mic Coordination (fast)"].isEnabled()

        # Emulate tinySA Basic (sim) -> no Ultra mode, no LNA, Over-the-Air TV disabled, HIGH banner shown
        win._model_combo.setCurrentIndex(win._model_combo.findData(TinySAModel.BASIC.value))
        qapp.processEvents()
        assert "Low Input" in win._scan_mode_combo.itemText(0)
        assert "High Input" in win._scan_mode_combo.itemText(1)
        assert not win._lna_checkbox.isEnabled()
        assert not by_name["Over-the-Air TV"].isEnabled()
        assert not by_name["Noise Hunt"].isEnabled()
        assert win._rbw_combo.findData(0.2) == -1
        assert win._rbw_combo.findData(3.0) >= 0
        # Default 450-616 MHz sits on Basic HIGH input -> banner visible & attenuator disabled
        assert not win._high_input_banner.isHidden()
        assert not win._atten_combo.isEnabled()
        # Connect to Simulated Basic so device info displays untested & unverified state with inline diagnostic button
        win._on_connect_clicked()
        qapp.processEvents()
        assert win._inline_diag_btn.isVisible()
        info_text = win._device_info_label.text()
        assert "Untested hardware profile" in info_text
        assert "Not verified" in info_text
    finally:
        if win._driver is not None and win._driver.is_connected:
            win._on_connect_clicked()
            qapp.processEvents()
        win.close()
        qapp.processEvents()
