"""Tests for SessionRecorder and ReplayDriver roundtrip fidelity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pedestal_rf.devices.replay import ReplayDriver
from pedestal_rf.devices.simulated import SimulatedDriver
from pedestal_rf.recording import SessionRecorder, load_session


@pytest.mark.parametrize("suffix", [".jsonl", ".jsonl.gz"])
def test_recording_and_replay_roundtrip(tmp_path: Path, suffix: str) -> None:
    sim = SimulatedDriver(sweep_interval_s=0.01, seed=7)
    info = sim.connect()
    sim.configure(470_000_000, 700_000_000, 101, rbw=30.0, lna=False, attenuation=5)

    captured = [sim.generate_sweep(now=1_700_000_000.0 + i * 0.05) for i in range(4)]
    sim.disconnect()

    session_file = tmp_path / f"theatre_scan{suffix}"
    with SessionRecorder(session_file, info, notes="Main Hall UHF check") as rec:
        for sw in captured:
            rec.write_sweep(sw)
        assert rec.sweep_count == 4

    meta, loaded = load_session(session_file)
    assert meta.device_info.firmware_version == info.firmware_version
    assert meta.device_info.hardware_info == info.hardware_info
    assert meta.notes == "Main Hall UHF check"
    assert len(loaded) == 4
    for orig, restored in zip(captured, loaded, strict=True):
        assert restored.settings == orig.settings
        assert restored.firmware_version == orig.firmware_version
        np.testing.assert_allclose(restored.frequencies_hz, orig.frequencies_hz, atol=1e-2)
        np.testing.assert_allclose(restored.amplitudes_dbm, orig.amplitudes_dbm, atol=1e-3)

    # Replay through ReplayDriver
    replay = ReplayDriver(session_file, speed=20.0, loop=False)
    r_info = replay.connect()
    assert r_info.firmware_version == info.firmware_version
    assert replay.total_sweeps == 4

    replayed = list(replay.start_stream())
    assert len(replayed) == 4
    np.testing.assert_allclose(replayed[-1].amplitudes_dbm, captured[-1].amplitudes_dbm, atol=1e-3)
    replay.disconnect()


def test_reader_tolerates_truncated_trailing_line(tmp_path: Path) -> None:
    sim = SimulatedDriver(seed=1)
    info = sim.connect()
    sim.configure(470_000_000, 500_000_000, 51)

    path = tmp_path / "interrupted.jsonl"
    with SessionRecorder(path, info) as rec:
        rec.write_sweep(sim.generate_sweep(now=1000.0))
        rec.write_sweep(sim.generate_sweep(now=1001.0))

    # Simulate abrupt power loss / half-written trailing JSON line
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"type":"sweep","timestamp":1002.0,"amplitudes_dbm":[-95.0')

    _, loaded = load_session(path)
    assert len(loaded) == 2


def test_truncated_jsonl_gz_and_jsonl_recovery_and_unreadable_errors(
    tmp_path: Path, monkeypatch
) -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox
    from pedestal_rf.devices.base import DeviceError
    from pedestal_rf.gui.main_window import MainWindow
    from pedestal_rf.presets import PresetStore
    from pedestal_rf.recording import load_session_with_recovery

    sim = SimulatedDriver(seed=9)
    info = sim.connect()
    sim.configure(470_000_000, 520_000_000, 121)
    good_gz = tmp_path / "good.jsonl.gz"
    with SessionRecorder(good_gz, info, notes="Complete") as rec:
        for i in range(10):
            rec.write_sweep(sim.generate_sweep(now=1_700_000_000.0 + i * 2.0))
    sim.disconnect()

    raw_gz = good_gz.read_bytes()

    # 1. Complete file loads normally with no truncation warning
    full_res = load_session_with_recovery(good_gz)
    assert full_res.was_truncated is False
    assert full_res.warning is None
    assert len(full_res.sweeps) == 10

    # 2. Corrupt 5-byte file -> clean ValueError / DeviceError (no EOFError / zlib.error)
    tiny_gz = tmp_path / "tiny.jsonl.gz"
    tiny_gz.write_bytes(raw_gz[:5])
    with pytest.raises(ValueError, match="header"):
        load_session_with_recovery(tiny_gz)
    with pytest.raises(DeviceError):
        ReplayDriver(tiny_gz).connect()
    assert tiny_gz.read_bytes() == raw_gz[:5]

    # 3. Mid-header cut -> clean ValueError / DeviceError
    mid_hdr_gz = tmp_path / "mid_hdr.jsonl.gz"
    mid_hdr_gz.write_bytes(raw_gz[:40])
    with pytest.raises(ValueError, match="header"):
        load_session_with_recovery(mid_hdr_gz)
    with pytest.raises(DeviceError):
        ReplayDriver(mid_hdr_gz).connect()
    assert mid_hdr_gz.read_bytes() == raw_gz[:40]

    # 4. Multiple mid-recording cut points (45%, 75%, missing 8-byte trailer)
    cut_points = [int(len(raw_gz) * 0.45), int(len(raw_gz) * 0.75), len(raw_gz) - 8]
    last_partial_path: Path | None = None
    for idx, cut in enumerate(cut_points):
        partial_path = tmp_path / f"partial_{idx}.jsonl.gz"
        partial_bytes = raw_gz[:cut]
        partial_path.write_bytes(partial_bytes)

        res = load_session_with_recovery(partial_path)
        assert res.was_truncated is True
        assert res.warning is not None
        assert "incomplete" in res.warning.lower()
        assert str(len(res.sweeps)) in res.warning
        assert len(res.sweeps) >= 1

        _m, loaded = load_session(partial_path)
        assert len(loaded) == len(res.sweeps)

        drv = ReplayDriver(partial_path, speed=50.0)
        drv.connect()
        assert drv.was_truncated is True
        assert drv.recovery_warning is not None
        assert drv.total_sweeps == len(res.sweeps)
        drv.disconnect()

        # Damaged file is never modified
        assert partial_path.read_bytes() == partial_bytes
        last_partial_path = partial_path

    # 5. Plain .jsonl with header only and truncated sweep -> 0 sweeps, DeviceError on replay
    hdr_only = tmp_path / "hdr_only.jsonl"
    hdr_only.write_text(
        '{"type":"session_header","schema_version":1,"created_at_utc":"2026-01-01T00:00:00Z",'
        '"device_info":{"device_id":"x","model":"ZS406","firmware_version":"1","hardware_info":"","port":"","driver_name":"tinysa"}}\n'
        '{"type":"sweep","timestamp":100.0',
        encoding="utf-8",
    )
    hdr_res = load_session_with_recovery(hdr_only)
    assert hdr_res.was_truncated is True
    assert len(hdr_res.sweeps) == 0
    with pytest.raises(DeviceError, match="no complete sweeps"):
        ReplayDriver(hdr_only).connect()

    # 6. MainWindow notifies user cleanly when opening an incomplete replay file
    assert last_partial_path is not None
    app = QApplication.instance() or QApplication([])
    assert app is not None
    infos: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, title, text, *a, **kw: infos.append(f"{title}: {text}"),
    )
    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        win._replay_path = last_partial_path
        win._driver_combo.setCurrentIndex(win._driver_combo.findData("replay"))
        win._on_connect_clicked()
        app.processEvents()
        assert any("incomplete" in msg.lower() and "recovered" in msg.lower() for msg in infos)
    finally:
        if win._driver is not None and win._driver.is_connected:
            win._on_disconnect_clicked()
        win.close()
        app.processEvents()
