"""Tests for the headless `clean-sweep record` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clean_sweep import cli
from clean_sweep.recording import load_session


def test_cli_parsers() -> None:
    assert cli.parse_freq_hz("450e6") == 450_000_000
    assert cli.parse_freq_hz("616M") == 616_000_000
    assert cli.parse_freq_hz("470MHz") == 470_000_000
    assert cli.parse_freq_hz("100k") == 100_000
    assert cli.parse_duration_seconds("30m") == 1800.0
    assert cli.parse_duration_seconds("2h") == 7200.0
    assert cli.parse_duration_seconds("0.5s") == 0.5
    with pytest.raises(ValueError):
        cli.parse_freq_hz("bad")
    with pytest.raises(ValueError):
        cli.parse_duration_seconds("0s")


def test_cli_headless_simulated_record_and_wwb_block(tmp_path: Path, capsys) -> None:
    rec_path = tmp_path / "headless.jsonl.gz"
    wwb_path = tmp_path / "headless_wwb.csv"
    # Simulated coordination export is blocked in CLI
    rc_blocked = cli.main(
        [
            "record",
            "--simulated",
            "--start",
            "450M",
            "--stop",
            "616M",
            "--step",
            "100k",
            "--duration",
            "0.25s",
            "--out",
            str(rec_path),
            "--wwb-out",
            str(wwb_path),
        ]
    )
    assert rc_blocked == 2
    assert "Simulated scans can't be exported for coordination." in capsys.readouterr().err
    assert not wwb_path.exists()

    # Recording a simulated session without --wwb-out succeeds and records schema/version metadata
    rc = cli.main(
        [
            "record",
            "--simulated",
            "--start",
            "450M",
            "--stop",
            "616M",
            "--step",
            "100k",
            "--duration",
            "0.25s",
            "--label",
            "Stage Test",
            "--antenna",
            "Whip",
            "--location",
            "Main Hall",
            "--out",
            str(rec_path),
        ]
    )
    assert rc == 0
    assert rec_path.exists()

    meta, sweeps = load_session(rec_path)
    assert len(sweeps) >= 1
    assert meta.schema_version == 1
    assert meta.extra["simulated"] is True
    assert meta.extra["source_label"] == "SIMULATED"
    assert meta.notes == "Stage Test"
    assert meta.antenna == "Whip"
    assert meta.location == "Main Hall"
    assert sweeps[0].settings.points == 1661
