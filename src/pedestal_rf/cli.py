"""Headless CLI mode for unattended timed RF capture and optional WWB CSV export."""

from __future__ import annotations

import argparse
import re
import signal
import sys
import time
from collections.abc import Sequence

from pedestal_rf.devices import SimulatedDriver, SpectrumAnalyzerDriver, TinySADriver
from pedestal_rf.devices.protocol import points_for_step, rbw_for_step
from pedestal_rf import __version__
from pedestal_rf.export_wwb import (
    AggregationMode,
    SIMULATED_COORDINATION_BLOCK_MSG,
    export_sweeps_to_wwb_csv,
    run_pre_export_sanity_checks,
)
from pedestal_rf.models import NORMAL_MODE_MAX_HZ, Sweep
from pedestal_rf.recording import SessionRecorder

_FREQ_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([kmgKMG]?)[hHzZ]*\s*$")
_DUR_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhSMH]?)\s*$")


def parse_freq_hz(value: str) -> int:
    """Parse frequency string like `450e6`, `470M`, `616MHz`, `30k` into integer Hz."""
    match = _FREQ_RE.match(value)
    if not match:
        raise ValueError(f"Invalid frequency value: {value!r}")
    num = float(match.group(1))
    suffix = match.group(2).lower()
    scale = {"": 1.0, "k": 1e3, "m": 1e6, "g": 1e9}[suffix]
    hz = int(round(num * scale))
    if hz <= 0:
        raise ValueError(f"Frequency must be positive: {value!r}")
    return hz


def parse_duration_seconds(value: str) -> float:
    """Parse duration string like `30m`, `90s`, `2h`, `0.5s`, or `60` into positive seconds."""
    match = _DUR_RE.match(value)
    if not match:
        raise ValueError(f"Invalid duration value: {value!r}")
    num = float(match.group(1))
    unit = match.group(2).lower() or "s"
    mult = {"s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    secs = num * mult
    if secs <= 0:
        raise ValueError(f"Duration must be positive: {value!r}")
    return secs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pedestal-rf",
        description="Pedestal RF: RF scans you can trust. Run with no arguments to launch the GUI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="Record RF sweeps headlessly to .jsonl.gz / .jsonl")
    rec.add_argument("--start", default="450e6", help="Start frequency (e.g. 450e6, 470M)")
    rec.add_argument("--stop", default="616e6", help="Stop frequency (e.g. 616e6, 616M)")
    rec.add_argument("--step", default="100e3", help="Target step size if --points omitted (default 100k)")
    rec.add_argument("--points", type=int, default=None, help="Explicit total points (overrides --step)")
    rec.add_argument("--rbw", type=float, default=None, help="Explicit RBW in kHz (defaults to >= step)")
    rec.add_argument("--lna", action="store_true", help="Enable built-in LNA (disables attenuator)")
    rec.add_argument("--atten", type=int, default=0, help="Fixed attenuation 0..31 dB (default 0)")
    rec.add_argument("--ultra", action="store_true", help="Enable Ultra mode (> 900 MHz up to 5.4 GHz)")
    rec.add_argument("--offset", type=float, default=0.0, help="Software cable/pad offset in dB")
    rec.add_argument("--seg-size", type=int, default=450, help="Max points per segment (default 450)")
    rec.add_argument("--duration", default="5m", help="Capture duration (e.g. 30s, 5m, 1h; default 5m)")
    rec.add_argument("--port", default=None, help="Optional /dev/cu.usbmodem* serial port")
    rec.add_argument("--simulated", action="store_true", help="Use SimulatedDriver (no hardware)")
    rec.add_argument("--label", default="", help="Session label stored in metadata")
    rec.add_argument("--antenna", default="", help="Antenna description stored in metadata")
    rec.add_argument("--location", default="", help="Venue/location stored in metadata")
    rec.add_argument("--out", required=True, help="Output session path (.jsonl.gz or .jsonl)")
    rec.add_argument("--wwb-out", default=None, help="Optional Shure WWB CSV export path")
    rec.add_argument(
        "--aggregation",
        choices=[m.value for m in AggregationMode],
        default=AggregationMode.MAX_HOLD.value,
        help="Trace aggregation for --wwb-out (default max_hold)",
    )
    return parser


def _run_record(args: argparse.Namespace) -> int:
    start_hz = parse_freq_hz(args.start)
    stop_hz = parse_freq_hz(args.stop)
    duration_s = parse_duration_seconds(args.duration)

    if args.points is not None:
        points = int(args.points)
    else:
        step_hz = float(parse_freq_hz(args.step))
        points = points_for_step(start_hz, stop_hz, step_hz)

    step_khz = (stop_hz - start_hz) / max(1, points - 1) / 1e3
    rbw_khz = float(args.rbw) if args.rbw is not None else rbw_for_step(step_khz)
    atten: int | None = None if args.lna else int(args.atten)
    ultra = bool(args.ultra)
    if not ultra and stop_hz > NORMAL_MODE_MAX_HZ:
        print(
            "Error: stop frequency exceeds 900 MHz Normal mode limit. Pass --ultra explicitly if intended.",
            file=sys.stderr,
        )
        return 2

    if args.simulated and args.wwb_out:
        print(f"Error: {SIMULATED_COORDINATION_BLOCK_MSG}", file=sys.stderr)
        return 2

    driver: SpectrumAnalyzerDriver = (
        SimulatedDriver(sweep_interval_s=0.05) if args.simulated else TinySADriver()
    )

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    stop_flag = False

    def _on_signal(_signum: int, _frame) -> None:
        nonlocal stop_flag
        stop_flag = True
        driver.stop_stream()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    captured: list[Sweep] = []
    try:
        info = driver.connect(args.port)
        driver.configure(
            start_hz=start_hz,
            stop_hz=stop_hz,
            points=points,
            rbw=rbw_khz,
            lna=bool(args.lna),
            attenuation=atten,
            ultra_mode=ultra,
            cable_offset_db=float(args.offset),
            segment_size=int(args.seg_size),
            overlap_mhz=2.0,
        )
        print(
            f"Connected: {info.model} ({info.firmware_version}) | "
            f"{start_hz/1e6:.3f}–{stop_hz/1e6:.3f} MHz, {points} pts, RBW {rbw_khz:g} kHz",
            flush=True,
        )
        deadline = time.monotonic() + duration_s
        with SessionRecorder(
            args.out,
            info,
            notes=args.label,
            antenna=args.antenna,
            location=args.location,
            extra={
                "app_version": __version__,
                "simulated": bool(args.simulated),
                "source_label": "SIMULATED" if args.simulated else "HARDWARE",
            },
        ) as recorder:
            for sweep in driver.start_stream():
                recorder.write_sweep(sweep)
                captured.append(sweep)
                if stop_flag or time.monotonic() >= deadline:
                    driver.stop_stream()
                    break

        print(f"Recorded {len(captured)} sweeps to {args.out}", flush=True)

        if args.wwb_out and captured:
            rep = run_pre_export_sanity_checks(captured, aggregation=args.aggregation)
            if rep.has_blocks:
                for blk in rep.blocks:
                    print(f"BLOCKED ({blk.title}): {blk.detail}", file=sys.stderr)
                return 1
            for warn in rep.warnings:
                print(f"WARNING ({warn.title}): {warn.detail}", file=sys.stderr)
            res = export_sweeps_to_wwb_csv(
                args.wwb_out,
                captured,
                aggregation=args.aggregation,
                device_info=info,
                session_label=args.label,
                antenna=args.antenna,
                location=args.location,
                allow_warnings=True,
                sanity_report=rep,
            )
            print(f"Exported WWB CSV ({res.point_count} pts) to {res.output_path}", flush=True)
        return 0
    finally:
        driver.disconnect()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "record":
        return _run_record(args)
    parser.print_help()
    return 2
