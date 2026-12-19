"""Tests for RF Explorer protocol, driver, integrity checks, reference compare, and GUI."""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from clean_sweep.devices import (
    ALL_SIMULATED_RFE_MODELS,
    RFE_DC_BLOCK_NOTICE,
    SILABS_CP210X_DRIVER_URL,
    DeviceDisconnectedError,
    DeviceIdentificationError,
    DeviceNotFoundError,
    RFExplorerDriver,
    RFExplorerModel,
    SimulatedDriver,
    discover_rfe_ports,
    write_device_diagnostic_zip,
)
from clean_sweep.devices.rfexplorer_protocol import (
    build_rfe_command,
    build_rfe_config_command,
    build_rfe_input_stage_command,
    build_rfe_request_config,
    build_rfe_s_frame,
    build_rfe_select_module_command,
    build_rfe_z_frame,
    decode_rfe_amplitude_bytes,
    detect_rfe_profile,
    extract_rfe_frames,
    parse_rfe_c2f,
    parse_rfe_c2m,
    parse_rfe_sweep_frame,
)
from clean_sweep.export_wwb import run_pre_export_sanity_checks
from clean_sweep.gui.main_window import MainWindow
from clean_sweep.integrity import (
    check_rfe_block_offsets,
    check_rfe_pinned_rails,
    check_rfe_wraparound,
)
from clean_sweep.models import Sweep, SweepSettings
from clean_sweep.presets import PresetStore
from clean_sweep.reference_compare import compare_with_reference_scan, load_reference_trace

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _FakePortInfo:
    def __init__(self, device: str, description: str, vid: int | None, pid: int | None) -> None:
        self.device = device
        self.description = description
        self.vid = vid
        self.pid = pid
        self.serial_number = "0001"


class _FakeRFESerial:
    """In-memory mock CP210x serial port simulating RF Explorer classic / Plus / Combo."""

    def __init__(
        self,
        *,
        c2m_line: str = "#C2-M:010,255,01.33\r\n",
        c2f_line: str = "#C2-F:0470000,108108,+000,-120,0112,0,0,0000050,0960000,0959950,0100\r\n",
        use_z_frame: bool = False,
        fail_after_sweeps: int | None = None,
    ) -> None:
        self.c2m_line = c2m_line
        self.c2f_line = c2f_line
        self.use_z_frame = use_z_frame
        self.fail_after_sweeps = fail_after_sweeps
        self.written: list[bytes] = []
        self._rx = bytearray()
        self._sweeps_emitted = 0
        self.closed = False

    @property
    def in_waiting(self) -> int:
        return len(self._rx)

    def reset_input_buffer(self) -> None:
        self._rx.clear()

    def write(self, data: bytes) -> int:
        self.written.append(bytes(data))
        if data == build_rfe_request_config():
            self._rx.extend(self.c2m_line.encode("ascii"))
            self._rx.extend(self.c2f_line.encode("ascii"))
        elif b"C2-F:" in data:
            if self.fail_after_sweeps is not None and self._sweeps_emitted >= self.fail_after_sweeps:
                raise OSError("Device disconnected")
            self._sweeps_emitted += 1
            amps = np.full(112, -96.0, dtype=np.float64)
            amps[50] = -48.0
            frame = build_rfe_z_frame(amps) if self.use_z_frame else build_rfe_s_frame(amps)
            self._rx.extend(frame)
        return len(data)

    def flush(self) -> None:
        pass

    def read(self, size: int = 1) -> bytes:
        if not self._rx:
            return b""
        n = min(size, len(self._rx))
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def close(self) -> None:
        self.closed = True


def test_rfe_protocol_command_builders_and_parsing() -> None:
    assert build_rfe_request_config() == b"#\x04C0"
    assert build_rfe_command("CH") == b"#\x04CH"
    assert build_rfe_input_stage_command(lna=False, attenuation_db=0) == build_rfe_command("C+a0")
    assert build_rfe_input_stage_command(lna=False, attenuation_db=30) == build_rfe_command("C+a1")
    assert build_rfe_input_stage_command(lna=True, attenuation_db=0) == build_rfe_command("C+a2")
    assert build_rfe_select_module_command(expansion=True) == build_rfe_command("CM1")
    cfg_cmd = build_rfe_config_command(470_000_000, 482_000_000, amp_top_dbm=0, amp_bottom_dbm=-120)
    assert b"C2-F:0470000,0482000,+000,-120" in cfg_cmd

    # Parse #C2-M and detect models
    m_classic = parse_rfe_c2m("#C2-M:003,255,01.12 #QA:0")
    prof_c, fb_c = detect_rfe_profile(m_classic)
    assert prof_c.model == RFExplorerModel.WSUB1G
    assert not fb_c

    m_plus = parse_rfe_c2m("#C2-M:010,255,01.33")
    prof_p, fb_p = detect_rfe_profile(m_plus)
    assert prof_p.model == RFExplorerModel.WSUB1G_PLUS
    assert not fb_p

    m_combo = parse_rfe_c2m("#C2-M:010,011,01.33")
    prof_x, fb_x = detect_rfe_profile(m_combo)
    assert prof_x.model == RFExplorerModel.COMBO_6G_PLUS
    assert not fb_x

    # Reject Signal Generator
    m_gen = parse_rfe_c2m("#C2-M:060,255,01.15")
    with pytest.raises(DeviceIdentificationError, match="Signal Generator"):
        detect_rfe_profile(m_gen)

    # Parse #C2-F
    cfg = parse_rfe_c2f("#C2-F:0470000,108108,+000,-120,0112,0,0,0000050,0960000,0959950,0100")
    assert cfg.start_hz == 470_000_000
    assert cfg.sweep_steps == 112
    assert cfg.rbw_khz == 100.0

    # Framing handles embedded 0x0D (\r) and 0x0A (\n) amplitude bytes without splitting!
    amps = np.array([-6.5, -5.0, -92.0, -45.5], dtype=np.float64)  # -6.5 dBm = 0x0D, -5.0 dBm = 0x0A
    s_frame = build_rfe_s_frame(amps)
    buf = bytearray(s_frame)
    frames = extract_rfe_frames(buf)
    assert len(frames) == 1
    assert frames[0][0] == "$S"
    freqs, decoded, raw = parse_rfe_sweep_frame(frames[0][1], start_hz=470e6, step_hz=100e3)
    assert raw == bytes([13, 10, 184, 91])
    np.testing.assert_allclose(decoded, amps)
    np.testing.assert_allclose(freqs, [470.0e6, 470.1e6, 470.2e6, 470.3e6])

    # $z high-res frame
    z_amps = np.full(300, -95.0, dtype=np.float64)
    z_amps[10] = -6.5  # 0x0D
    z_frame = build_rfe_z_frame(z_amps)
    z_frames = extract_rfe_frames(bytearray(z_frame))
    assert len(z_frames) == 1 and z_frames[0][0] == "$z"
    _, z_dec, _ = parse_rfe_sweep_frame(z_frames[0][1], start_hz=470e6, step_hz=50e3)
    np.testing.assert_allclose(z_dec, z_amps)
    assert decode_rfe_amplitude_bytes(bytes([0, 255]))[0] == 0.0
    assert decode_rfe_amplitude_bytes(bytes([0, 255]))[1] == -127.5


def test_rfe_driver_discovery_streaming_diagnostics_and_cp210x_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ports = [
        _FakePortInfo("/dev/tty.SLAB_USBtoUART", "CP2102", 0x10C4, 0xEA60),  # skipped (/dev/tty.*)
        _FakePortInfo("/dev/cu.usbserial-110", "USB Serial", None, None),
        _FakePortInfo("/dev/cu.SLAB_USBtoUART", "CP2102N USB to UART", 0x10C4, 0xEA60),
    ]
    found = discover_rfe_ports(port_lister=lambda: ports)
    assert [p.device for p in found] == ["/dev/cu.SLAB_USBtoUART", "/dev/cu.usbserial-110"]
    assert found[0].vid_pid_match is True

    # Handshake, LNA/atten commands, segmented streaming, and diagnostic dumps
    fake = _FakeRFESerial(c2m_line="#C2-M:010,011,01.33\r\n")
    driver = RFExplorerDriver(
        serial_factory=lambda port, **kw: fake,
        port_lister=lambda: [ports[2]],
    )
    info = driver.connect()
    assert info.device_family == "rfexplorer"
    assert info.model_id == RFExplorerModel.COMBO_6G_PLUS.value
    assert info.tested is False
    assert driver.get_capabilities().dc_block_notice == RFE_DC_BLOCK_NOTICE

    driver.configure(470_000_000, 490_000_000, 220, lna=False, attenuation=30, segment_size=112)
    assert any(build_rfe_input_stage_command(lna=False, attenuation_db=30) == w for w in fake.written)
    assert any(build_rfe_select_module_command(expansion=False) == w for w in fake.written)

    sweeps = driver.start_stream()
    first = next(sweeps)
    assert first.raw_mode == "rfe_sweep"
    assert first.segment_count >= 2
    driver.stop_stream()

    dumps = driver.collect_diagnostic_dumps()
    assert len(dumps) == 2
    zip_path = write_device_diagnostic_zip(
        tmp_path / "rfe_diag.zip",
        version_text=driver.model_info.raw_line if driver.model_info else "",
        info_text=driver.c0_raw_text,
        detected_profile=driver.profile.model.value,
        firmware_version=info.firmware_version,
        raw_dumps=dumps,
    )
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert "scanraw_dumps/rfe_c0_config.bin" in names
        assert "scanraw_dumps/rfe_uhf_470_482_raw.bin" in names
    driver.disconnect()

    # Mid-stream disconnect raises DeviceDisconnectedError cleanly
    fake_drop = _FakeRFESerial(fail_after_sweeps=0)
    drv_drop = RFExplorerDriver(serial_factory=lambda port, **kw: fake_drop)
    drv_drop.connect("/dev/cu.SLAB_USBtoUART")
    with pytest.raises(DeviceDisconnectedError):
        drv_drop.configure(470_000_000, 482_000_000, 112)

    # Missing macOS CP210x driver hint includes Silicon Labs URL
    monkeypatch.setattr(sys, "platform", "darwin")
    drv_missing = RFExplorerDriver(port_lister=lambda: [])
    with pytest.raises(DeviceNotFoundError, match="silabs.com") as exc_info:
        drv_missing.connect()
    assert SILABS_CP210X_DRIVER_URL in str(exc_info.value)


def test_simulated_rfexplorer_profiles() -> None:
    for mdl in ALL_SIMULATED_RFE_MODELS:
        sim = SimulatedDriver(model=mdl, seed=7)
        info = sim.connect()
        assert info.device_family == "rfexplorer"
        assert info.tested is False
        caps = sim.get_capabilities()
        assert caps.rbw_auto_only is True
        assert caps.supports_cal_verification is False
        atten = 0 if caps.attenuation_options_db else None
        sim.configure(470_000_000, 482_000_000, 112, attenuation=atten, segment_size=112)
        sw = sim.generate_sweep(now=100.0)
        assert sw.raw_mode == "rfe_simulated"
        dumps = sim.collect_diagnostic_dumps()
        assert len(dumps) == 2
        sim.disconnect()


def test_rfe_integrity_checks_synthetic_faults_and_clean_controls() -> None:
    freqs = np.linspace(450e6, 616e6, 1661)

    # 1. Pinned rails
    amps_rail = np.full_like(freqs, -95.0)
    amps_rail[100] = 0.0
    amps_rail[200] = -127.5
    f_rail = check_rfe_pinned_rails(freqs, amps_rail)
    assert f_rail is not None
    assert "0.0 dBm" in f_rail.summary
    assert "-127.5 dBm" in f_rail.summary
    assert check_rfe_pinned_rails(freqs, np.full_like(freqs, -95.0)) is None

    # 2. Wraparound above 0 dBm (raw_u8 wraps from 0 -> 255 -> 250)
    amps_wrap = np.full_like(freqs, -95.0)
    true_peak_dbm = np.array([-8.0, -4.0, -1.0, 0.5, 2.0, 3.0, 2.0, 0.5, -1.0, -4.0, -8.0])
    wrapped_u8 = (np.round(-2.0 * true_peak_dbm).astype(np.int16)) % 256
    amps_wrap[400 : 400 + true_peak_dbm.size] = -0.5 * wrapped_u8
    f_wrap = check_rfe_wraparound(freqs, amps_wrap)
    assert f_wrap is not None
    assert "Levels above 0 dBm likely wrapped around." in f_wrap.title

    # Clean signal crossing -64 dBm (byte 128) must NOT trigger wraparound
    amps_clean = np.full_like(freqs, -95.0)
    amps_clean[400:415] = np.linspace(-80.0, -48.0, 15)
    amps_clean[415:430] = np.linspace(-48.0, -80.0, 15)
    assert check_rfe_wraparound(freqs, amps_clean) is None

    # 3. Repeating 16.38 MHz block offsets
    from clean_sweep.export_wwb import _detect_non_tv_edge_jumps

    amps_blk = np.full_like(freqs, -96.0)
    for k in range(1, 9):
        edge_hz = 450e6 + k * 16.38e6
        if edge_hz < 610e6 and k % 2 == 1:
            end_hz = edge_hz + 16.38e6
            amps_blk[(freqs >= edge_hz) & (freqs < end_hz)] += 7.0
    f_blk = check_rfe_block_offsets(
        freqs,
        amps_blk,
        known_edges_mhz=(450.0, 470.0, 608.0, 614.0, 616.0),
        step_detector=_detect_non_tv_edge_jumps,
    )
    assert f_blk is not None
    assert "Repeating block offsets, possible hardware fault." in f_blk.title
    assert "16.38" in f_blk.summary or "16.4" in f_blk.summary

    # Integrated automatically for RF Explorer sweeps in sanity checks
    rfe_sw = Sweep(
        timestamp=1.0,
        frequencies_hz=freqs,
        amplitudes_dbm=amps_wrap,
        device_id="RFE-010",
        firmware_version="01.33",
        settings=SweepSettings(450_000_000, 616_000_000, 1661, rbw_khz=100.0, attenuation_db=None),
        raw_mode="rfe_sweep",
        hardware_info="RF Explorer WSUB1G+",
    )
    report = run_pre_export_sanity_checks([rfe_sw])
    codes = {i.code for i in report.warnings}
    assert "rfe_pinned_rails" in codes
    assert "rfe_wraparound" in codes


def test_compare_with_reference_scan_real_and_synthetic() -> None:
    scan_a = FIXTURES_DIR / "uhf_scan_A.csv"
    scan_b = FIXTURES_DIR / "uhf_scan_B.csv"
    fa, aa, _ = load_reference_trace(scan_a)
    fb, ab, _ = load_reference_trace(scan_b)

    res_ab = compare_with_reference_scan(fa, aa, fb, ab)
    assert len(res_ab.matched_channels) >= 10
    assert abs(res_ab.freq_misalignment_khz) <= 100.0

    # Realistic same-feed capture with small +/-0.6 dB variation passes (spread <= 2.0 dB)
    rng = np.random.default_rng(12)
    res_same = compare_with_reference_scan(fa, aa + rng.normal(0.0, 0.5, size=aa.size), fa, aa)
    assert res_same.passed is True
    assert res_same.spread_db <= 2.0

    # Constant +4.5 dB offset still passes (spread ~0 dB) and suggests -4.5 dB Offset
    res_shifted = compare_with_reference_scan(fa, aa + 4.5, fa, aa)
    assert res_shifted.passed is True
    assert abs(res_shifted.median_offset_db - 4.5) < 0.2
    assert abs(res_shifted.suggested_offset_db - (-4.5)) < 0.2

    # Per-channel distortion > 2 dB fails spread check
    aa_bad = aa.copy()
    ch1 = res_ab.matched_channels[0]
    aa_bad[(fa >= ch1.start_mhz * 1e6) & (fa <= ch1.stop_mhz * 1e6)] += 6.0
    res_bad = compare_with_reference_scan(fa, aa_bad, fa, aa)
    assert res_bad.passed is False
    assert res_bad.spread_db > 2.0


def test_gui_rfexplorer_controls_menus_and_combo_banner(qapp, tmp_path: Path) -> None:
    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win.show()
        qapp.processEvents()

        # Check Source dropdown & Device menu actions
        assert win._driver_combo.itemText(1) == "RF Explorer (USB) [Untested]"
        dev_actions = [a.text() for a in win.menuBar().actions()[0].menu().actions()]
        assert "Compare with reference scan..." in dev_actions
        assert "Run RF Explorer integrity checks" in dev_actions

        # Switch to Simulated -> RF Explorer 6G Combo+
        win._driver_combo.setCurrentIndex(win._driver_combo.findData("simulated"))
        win._model_combo.setCurrentIndex(
            win._model_combo.findData(RFExplorerModel.COMBO_6G_PLUS.value)
        )
        qapp.processEvents()
        assert win._verify_unit_btn.isHidden()
        assert not win._rbw_combo.isEnabled()
        assert win._atten_combo.count() == 2  # 0 dB (Direct) and -30 dB (fixed)
        assert win._action_verify_unit.isVisible() is False

        # Connect simulated 6G Combo+ and check DC block notice + inline diagnostic button
        win._on_connect_clicked()
        qapp.processEvents()
        info_text = win._device_info_label.text()
        assert RFE_DC_BLOCK_NOTICE in info_text
        assert win._inline_diag_btn.isVisible()

        # Switch range above 960 MHz -> Combo Expansion SMA banner appears
        win._start_mhz_spin.setValue(1000.0)
        win._stop_mhz_spin.setValue(1020.0)
        qapp.processEvents()
        assert not win._high_input_banner.isHidden()
        assert "Expansion SMA" in win._high_input_banner.text()

        # Switch to classic WSUB1G -> no attenuator, max 112 pts/seg
        win._on_disconnect_clicked()
        win._model_combo.setCurrentIndex(win._model_combo.findData(RFExplorerModel.WSUB1G.value))
        qapp.processEvents()
        assert not win._atten_combo.isEnabled()
        assert win._seg_size_spin.maximum() == 112
    finally:
        if win._driver is not None and win._driver.is_connected:
            win._on_disconnect_clicked()
        win.close()
        qapp.processEvents()
