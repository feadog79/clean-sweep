"""Tests for saved PresetStore and standalone capture_raw.py utility."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path

from pedestal_rf.presets import PresetStore, ScanPreset


class _MinimalFakeSerial:
    """Minimal mock serial port for testing capture_raw.py without hardware."""

    def __init__(self) -> None:
        self.is_open = True
        self._rx = bytearray()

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
        cmd = data.decode("ascii").strip()
        if cmd == "version":
            self._rx.extend(b"version\r\ntinySA4_v1.4-197\r\nch> ")
        elif cmd == "info":
            self._rx.extend(b"info\r\nBoard: tinySA4 ZS406\r\nch> ")
        elif cmd.startswith("scanraw"):
            pts = int(cmd.split()[3])
            frame = b"{" + b"".join(struct.pack("<cH", b"x", 2500) for _ in range(pts)) + b"}"
            self._rx.extend(f"{cmd}\r\n".encode() + frame + b"ch> ")
        elif cmd.startswith("scan "):
            self._rx.extend(f"{cmd}\r\n470000000 -95.0\r\n608000000 -96.0\r\nch> ".encode())
        else:
            self._rx.extend(f"{cmd}\r\nch> ".encode())
        return len(data)

    def read(self, size: int = 1) -> bytes:
        n = min(size, len(self._rx))
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

# Load standalone capture_raw.py directly from repository root
_CAPTURE_RAW_PATH = Path(__file__).resolve().parent.parent / "capture_raw.py"
_spec = importlib.util.spec_from_file_location("capture_raw", _CAPTURE_RAW_PATH)
assert _spec is not None and _spec.loader is not None
capture_raw = importlib.util.module_from_spec(_spec)
sys.modules["capture_raw"] = capture_raw
_spec.loader.exec_module(capture_raw)


def test_preset_store_default_is_470_to_608_and_persists_user_presets(tmp_path: Path) -> None:
    store_file = tmp_path / "presets.json"
    store = PresetStore(store_file)

    presets = store.all_presets()
    assert presets[0].name == "UHF Mic Coordination (fast)"
    assert presets[0].start_mhz == 450.0
    assert presets[0].stop_mhz == 616.0
    assert presets[0].points == 1661
    assert presets[0].rbw_khz == 100.0
    assert presets[0].attenuation_db == 0
    assert presets[0].builtin is True

    coord_slow = next(p for p in presets if p.name == "UHF Mic Coordination (quality)")
    assert coord_slow.start_mhz == 450.0
    assert coord_slow.stop_mhz == 616.0
    assert coord_slow.points == 6641
    assert coord_slow.rbw_khz == 100.0
    assert coord_slow.attenuation_db == 0
    assert coord_slow.builtin is True
    assert "25 kHz" in coord_slow.description

    custom = ScanPreset("Theatre 800 MHz", 823.0, 832.0, points=450, rbw_khz=30.0, lna=False, attenuation_db=10)
    store.save_preset(custom)

    # Reload from disk
    reloaded = PresetStore(store_file)
    names = [p.name for p in reloaded.all_presets()]
    assert "Theatre 800 MHz" in names

    assert reloaded.delete_preset("Theatre 800 MHz") is True
    assert reloaded.delete_preset(presets[0].name) is False  # Cannot delete built-in


def test_capture_raw_dumps_timestamped_bytes_and_restores_lna_off(tmp_path: Path) -> None:
    fake = _MinimalFakeSerial()
    steps = capture_raw.build_default_sequence(
        start_hz=470_000_000,
        stop_hz=608_000_000,
        points=60,
        rbw="30",
        include_lna_on=True,
        continuous_seconds=0.05,
    )
    out_file = tmp_path / "raw_fixture.json"

    record = capture_raw.run_capture(
        port="/dev/tty.usbmodem4001",
        steps=steps,
        output_path=out_file,
        marker_notes={"marker_freq_mhz": 534.125, "marker_dbm_lna_off": -42.5},
        serial_factory=lambda dev, **kw: fake,
        verbose=False,
    )

    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["port"] == "/dev/cu.usbmodem4001"  # Normalized from /dev/tty.*
    assert loaded["marker_notes"]["marker_freq_mhz"] == 534.125

    labels = [s["label"] for s in loaded["steps"]]
    assert "version" in labels
    assert "info" in labels
    assert "mode_low_input" in labels
    assert "ext_gain_zero" in labels
    assert "spur_auto" in labels
    assert "pause_sweep" in labels
    assert "ui_off" in labels
    assert "text_scan_lna_off" in labels
    assert "scanraw_single_lna_off" in labels
    assert "text_scan_lna_on" in labels
    assert "scanraw_single_lna_on" in labels
    assert "cleanup_lna_off" in labels
    assert "cleanup_ui_on" in labels
    assert labels[-1] == "cleanup_resume"

    # Verify raw hex bytes were recorded with timestamps for scanraw
    scanraw_step = next(s for s in loaded["steps"] if s["label"] == "scanraw_single_lna_off")
    raw_bytes = bytes.fromhex(scanraw_step["rx_hex"])
    assert b"{" in raw_bytes
    assert len(scanraw_step["chunks"]) >= 1
    assert "t_rel_s" in scanraw_step["chunks"][0]
    assert record["steps"][1]["label"] == "version"
