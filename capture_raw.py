#!/usr/bin/env python3
"""Standalone raw serial capture utility for tinySA Ultra+ (ZS406) Phase 1 hardware verification.

Opens the tinySA USB CDC serial port (/dev/cu.usbmodem*, VID:PID 0483:5740),
sends a configurable command sequence (default: version, info, deviceid,
text `scan`, and binary `scanraw` over 470–608 MHz with LNA OFF and then LNA ON),
and dumps EVERY received byte chunk with timestamps into a lossless JSON fixture file.

These captured raw byte dumps are used in Phase 2 to build/verify the byte parser
and validate the raw-to-dBm conversion against your tinySA Ultra+ screen readout.

Usage:
    uv run python capture_raw.py
    uv run python capture_raw.py --port /dev/cu.usbmodem4001 --out captures/zs406_capture.json
    uv run python capture_raw.py --skip-lna-on   # Use if connected to an amplified antenna dist
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import serial
from serial.tools import list_ports

# Firmware >= V1.4273 uses 0x1781:0x0A44; older firmware uses STMicroelectronics 0x0483:0x5740
TINYSA_USB_IDS = frozenset({(0x1781, 0x0A44), (0x0483, 0x5740)})
PROMPT = b"ch>"


@dataclass(frozen=True)
class CaptureStep:
    """Single serial command step in a raw capture sequence."""

    label: str
    command: str
    wait_for_prompt: bool = True
    timeout_s: float = 10.0
    stream_duration_s: float | None = None  # If set, read raw bytes for N seconds instead of stopping at ch>


def normalize_cu_port(device: str) -> str:
    """Ensure macOS callout path `/dev/cu.*` is used instead of `/dev/tty.*`."""
    if device.startswith("/dev/tty."):
        return "/dev/cu." + device[len("/dev/tty.") :]
    return device


def find_tinysa_ports(port_lister: Callable[[], list[Any]] | None = None) -> list[str]:
    """Return sorted `/dev/cu.*` ports matching VID:PID 1781:0A44 or 0483:5740 (or usbmodem fallback)."""
    lister = port_lister or list_ports.comports
    seen: set[str] = set()
    matched: list[str] = []
    fallback: list[str] = []
    for info in lister():
        dev = normalize_cu_port(str(getattr(info, "device", "")))
        if not dev or dev in seen:
            continue
        vid = getattr(info, "vid", None)
        pid = getattr(info, "pid", None)
        if (vid, pid) in TINYSA_USB_IDS:
            seen.add(dev)
            matched.append(dev)
        elif "/dev/cu.usbmodem" in dev:
            seen.add(dev)
            fallback.append(dev)
    matched.sort()
    fallback.sort()
    return matched if matched else fallback


def build_default_sequence(
    *,
    start_hz: int = 470_000_000,
    stop_hz: int = 608_000_000,
    points: int = 450,
    rbw: str = "auto",
    include_lna_on: bool = True,
    continuous_seconds: float = 2.5,
) -> list[CaptureStep]:
    """Build the default Phase 1 hardware characterization sequence."""
    steps: list[CaptureStep] = [
        CaptureStep("prompt_sync", "", wait_for_prompt=True, timeout_s=2.0),
        CaptureStep("version", "version", wait_for_prompt=True, timeout_s=3.0),
        CaptureStep("info", "info", wait_for_prompt=True, timeout_s=3.0),
        CaptureStep("deviceid", "deviceid", wait_for_prompt=True, timeout_s=3.0),
        # Reset stale touchscreen front-end state
        CaptureStep("mode_low_input", "mode low input", wait_for_prompt=True, timeout_s=3.0),
        CaptureStep("ultra_off", "ultra off", wait_for_prompt=True, timeout_s=3.0),
        CaptureStep("ext_gain_zero", "ext_gain 0", wait_for_prompt=True, timeout_s=3.0),
        CaptureStep("spur_auto", "spur auto", wait_for_prompt=True, timeout_s=3.0),
        CaptureStep("rbw_set", f"rbw {rbw}", wait_for_prompt=True, timeout_s=3.0),
        CaptureStep("pause_sweep", "pause", wait_for_prompt=True, timeout_s=3.0),
        CaptureStep("ui_off", 'ui off "WWB Capture"', wait_for_prompt=True, timeout_s=3.0),
        # --- Pass 1: LNA OFF ---
        CaptureStep("lna_off", "lna off", wait_for_prompt=True, timeout_s=3.0),
        CaptureStep("atten_auto", "attenuate auto", wait_for_prompt=True, timeout_s=3.0),
        CaptureStep(
            "text_scan_lna_off",
            f"scan {start_hz} {stop_hz} {points} 3",
            wait_for_prompt=True,
            timeout_s=25.0,
        ),
        CaptureStep(
            "scanraw_single_lna_off",
            f"scanraw {start_hz} {stop_hz} {points} 1",
            wait_for_prompt=True,
            timeout_s=25.0,
        ),
        CaptureStep("abort_enable", "abort on", wait_for_prompt=True, timeout_s=3.0),
        CaptureStep(
            "scanraw_continuous_lna_off",
            f"scanraw {start_hz} {stop_hz} {points} 3",
            wait_for_prompt=False,
            timeout_s=continuous_seconds + 2.0,
            stream_duration_s=continuous_seconds,
        ),
        CaptureStep("abort_stop", "abort", wait_for_prompt=True, timeout_s=5.0),
    ]

    if include_lna_on:
        steps.extend(
            [
                # --- Pass 2: LNA ON ---
                CaptureStep("atten_zero_for_lna", "attenuate 0", wait_for_prompt=True, timeout_s=3.0),
                CaptureStep("lna_on", "lna on", wait_for_prompt=True, timeout_s=3.0),
                CaptureStep(
                    "text_scan_lna_on",
                    f"scan {start_hz} {stop_hz} {points} 3",
                    wait_for_prompt=True,
                    timeout_s=25.0,
                ),
                CaptureStep(
                    "scanraw_single_lna_on",
                    f"scanraw {start_hz} {stop_hz} {points} 1",
                    wait_for_prompt=True,
                    timeout_s=25.0,
                ),
            ]
        )

    # Always restore safe defaults and touchscreen UI before closing
    steps.extend(
        [
            CaptureStep("cleanup_lna_off", "lna off", wait_for_prompt=True, timeout_s=3.0),
            CaptureStep("cleanup_atten_auto", "attenuate auto", wait_for_prompt=True, timeout_s=3.0),
            CaptureStep("cleanup_ui_on", "ui on", wait_for_prompt=True, timeout_s=3.0),
            CaptureStep("cleanup_resume", "resume", wait_for_prompt=True, timeout_s=3.0),
        ]
    )
    return steps


def _ascii_preview(data: bytes, max_chars: int = 240) -> str:
    """Human-readable preview of bytes (never alters stored hex data)."""
    clipped = data[:max_chars]
    out = "".join(chr(b) if (32 <= b < 127 or b in (10, 13, 9)) else f"\\x{b:02x}" for b in clipped)
    if len(data) > max_chars:
        out += f"... (+{len(data) - max_chars} bytes)"
    return out


def run_capture(
    *,
    port: str,
    steps: list[CaptureStep],
    output_path: Path,
    baudrate: int = 115200,
    marker_notes: dict[str, Any] | None = None,
    serial_factory: Callable[..., Any] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute a sequence of commands and write every received byte with timestamps to JSON."""
    factory = serial_factory or serial.Serial
    normalized_port = normalize_cu_port(port)

    capture_record: dict[str, Any] = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "port": normalized_port,
        "baudrate": baudrate,
        "marker_notes": marker_notes or {},
        "steps": [],
    }

    ser = factory(normalized_port, baudrate=baudrate, timeout=0.15, write_timeout=2.0)
    try:
        try:
            ser.reset_input_buffer()
            ser.reset_output_buffer()
        except Exception:
            pass

        for idx, step in enumerate(steps):
            tx_bytes = f"{step.command}\r".encode("ascii")
            tx_utc = datetime.now(timezone.utc).isoformat()
            t0 = time.monotonic()

            if verbose:
                shown = step.command if step.command else "<CR>"
                print(f"[{idx + 1}/{len(steps)}] {step.label}: sending {shown!r} ...", flush=True)

            ser.write(tx_bytes)
            ser.flush()

            chunks: list[dict[str, Any]] = []
            combined = bytearray()
            prompt_seen = False

            if step.stream_duration_s is not None:
                deadline = t0 + step.stream_duration_s
            else:
                deadline = t0 + step.timeout_s

            while time.monotonic() < deadline:
                waiting = getattr(ser, "in_waiting", 0)
                read_size = waiting if waiting > 0 else 4096
                data = ser.read(read_size)
                if data:
                    now_mono = time.monotonic()
                    chunks.append(
                        {
                            "t_rel_s": round(now_mono - t0, 6),
                            "utc": datetime.now(timezone.utc).isoformat(),
                            "size": len(data),
                            "rx_hex": data.hex(),
                        }
                    )
                    combined.extend(data)
                    if step.wait_for_prompt and PROMPT in combined:
                        # Give the device a brief moment to emit trailing space after `ch>`
                        tail = ser.read(64)
                        if tail:
                            now_tail = time.monotonic()
                            chunks.append(
                                {
                                    "t_rel_s": round(now_tail - t0, 6),
                                    "utc": datetime.now(timezone.utc).isoformat(),
                                    "size": len(tail),
                                    "rx_hex": tail.hex(),
                                }
                            )
                            combined.extend(tail)
                        prompt_seen = True
                        break

            elapsed_s = round(time.monotonic() - t0, 6)
            raw_bytes = bytes(combined)

            step_entry = {
                "step_index": idx,
                "label": step.label,
                "tx_command": step.command,
                "tx_hex": tx_bytes.hex(),
                "tx_utc": tx_utc,
                "elapsed_s": elapsed_s,
                "prompt_seen": prompt_seen,
                "rx_total_bytes": len(raw_bytes),
                "rx_hex": raw_bytes.hex(),
                "rx_ascii_preview": _ascii_preview(raw_bytes),
                "chunks": chunks,
            }
            capture_record["steps"].append(step_entry)

            if verbose:
                status = "prompt OK" if prompt_seen else (
                    f"streamed {step.stream_duration_s}s" if step.stream_duration_s else "timeout (no ch>)"
                )
                print(f"    -> received {len(raw_bytes)} bytes in {elapsed_s:.2f}s ({status})", flush=True)
    finally:
        try:
            ser.close()
        except Exception:
            pass

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(capture_record, indent=2) + "\n", encoding="utf-8")
    if verbose:
        print(f"\nSaved raw capture fixture to: {output_path}", flush=True)
    return capture_record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture raw timestamped serial bytes from a tinySA Ultra+ (ZS406)."
    )
    parser.add_argument(
        "--port",
        help="Serial device path (e.g. /dev/cu.usbmodem4001). Auto-detects VID:PID 0483:5740 if omitted.",
    )
    parser.add_argument("--start-hz", type=int, default=470_000_000, help="Start frequency in Hz (default: 470000000)")
    parser.add_argument("--stop-hz", type=int, default=608_000_000, help="Stop frequency in Hz (default: 608000000)")
    parser.add_argument("--points", type=int, default=450, help="Sweep points (default: 450)")
    parser.add_argument("--rbw", default="auto", help="RBW setting in kHz or 'auto' (default: auto)")
    parser.add_argument(
        "--continuous-seconds",
        type=float,
        default=2.5,
        help="Duration in seconds to capture continuous `scanraw ... 3` bytes (default: 2.5)",
    )
    parser.add_argument(
        "--skip-lna-on",
        action="store_true",
        help="Skip the LNA-ON pass (recommended if connected to an amplified antenna distribution system).",
    )
    parser.add_argument(
        "--commands",
        nargs="+",
        help="Optional custom list of commands to send instead of the default characterization sequence.",
    )
    parser.add_argument(
        "--marker-freq-mhz",
        type=float,
        help="Optional marker frequency (MHz) noted from the tinySA Ultra+ LCD screen.",
    )
    parser.add_argument(
        "--marker-dbm-lna-off",
        type=float,
        help="Optional marker level (dBm) shown on the tinySA LCD with LNA OFF.",
    )
    parser.add_argument(
        "--marker-dbm-lna-on",
        type=float,
        help="Optional marker level (dBm) shown on the tinySA LCD with LNA ON.",
    )
    parser.add_argument("--notes", default="", help="Optional free-text notes (antenna, signal source, etc.).")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON file path (default: captures/raw_capture_YYYYMMDD_HHMMSS.json).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    port = args.port
    if not port:
        candidates = find_tinysa_ports()
        if not candidates:
            print(
                "ERROR: No USB CDC serial port found with VID:PID 1781:0A44 or 0483:5740.\n"
                "Check that the tinySA Ultra+ is powered on and connected via USB-C, "
                "or specify --port /dev/cu.usbmodem* manually.",
                file=sys.stderr,
            )
            return 1
        port = candidates[0]
        if len(candidates) > 1:
            print(f"Multiple 0483:5740 devices found: {candidates}. Using {port} (pass --port to override).")

    if args.commands:
        steps = [
            CaptureStep(label=f"cmd_{i}", command=cmd, wait_for_prompt=True, timeout_s=15.0)
            for i, cmd in enumerate(args.commands)
        ]
    else:
        steps = build_default_sequence(
            start_hz=args.start_hz,
            stop_hz=args.stop_hz,
            points=args.points,
            rbw=args.rbw,
            include_lna_on=not args.skip_lna_on,
            continuous_seconds=args.continuous_seconds,
        )

    out_path = args.out or (
        Path("captures") / f"raw_capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    marker_notes = {
        "marker_freq_mhz": args.marker_freq_mhz,
        "marker_dbm_lna_off": args.marker_dbm_lna_off,
        "marker_dbm_lna_on": args.marker_dbm_lna_on,
        "notes": args.notes,
        "start_hz": args.start_hz,
        "stop_hz": args.stop_hz,
        "points": args.points,
        "rbw": args.rbw,
        "lna_on_included": not args.skip_lna_on,
    }

    print("=== tinySA Ultra+ Raw Serial Capture ===")
    print(f"Port:   {normalize_cu_port(port)}")
    print(f"Range:  {args.start_hz / 1e6:.3f} – {args.stop_hz / 1e6:.3f} MHz ({args.points} pts, RBW={args.rbw})")
    if not args.skip_lna_on and not args.commands:
        print("Safety: This run will toggle LNA ON briefly. Ensure RF input is well below 0 dBm (use a whip antenna or attenuated signal).")
    print()

    run_capture(
        port=port,
        steps=steps,
        output_path=out_path,
        marker_notes=marker_notes,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
