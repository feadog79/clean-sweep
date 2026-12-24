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
