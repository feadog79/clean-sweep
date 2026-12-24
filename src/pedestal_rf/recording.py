"""Streaming session recording and reading for tinySA RF sweeps.

Saves every sweep along with full device metadata (device_id, firmware_version,
hardware_info) and per-sweep RF settings in JSON Lines format (`.jsonl` or
gzipped `.jsonl.gz`). Each sweep is flushed incrementally so a mid-session USB
disconnect never loses previously captured sweeps.
"""

from __future__ import annotations

import gzip
import json
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

import numpy as np

from pedestal_rf import __version__
from pedestal_rf.platform_utils import APP_NAME
from pedestal_rf.models import (
    DeviceInfo,
    OverlapBoundaryRecord,
    SessionMetadata,
    Sweep,
    SweepSettings,
    UnsupportedSchemaVersionError,
    dumps_json,
    validate_schema_version,
)

SESSION_SCHEMA_VERSION = 1


def _is_gzip_path(path: Path) -> bool:
    return path.suffix.lower() == ".gz"


def _is_gzip_file(path: Path) -> bool:
    with path.open("rb") as fh:
        magic = fh.read(2)
    return magic == b"\x1f\x8b"


def sweep_to_record(sweep: Sweep) -> dict[str, Any]:
    """Serialize a Sweep into a JSON-compatible dict."""
    return {
        "type": "sweep",
        "timestamp": float(sweep.timestamp),
        "sweep_time_s": float(sweep.sweep_time_s),
        "device_id": sweep.device_id,
        "firmware_version": sweep.firmware_version,
        "hardware_info": sweep.hardware_info,
        "raw_mode": sweep.raw_mode,
        "raw_peak_dbm": sweep.raw_peak_dbm,
        "segment_count": int(sweep.segment_count),
        "overlap_max_diff_db": float(sweep.overlap_max_diff_db),
        "overlap_warnings": list(sweep.overlap_warnings),
        "overlap_boundaries": [b.to_dict() for b in sweep.overlap_boundaries],
        "settings": sweep.settings.to_dict(),
        "frequencies_hz": [round(float(f), 3) for f in sweep.frequencies_hz],
        "amplitudes_dbm": [round(float(a), 4) for a in sweep.amplitudes_dbm],
    }


def record_to_sweep(record: dict[str, Any], default_device: DeviceInfo | None = None) -> Sweep:
    """Deserialize a JSON sweep record back into a Sweep instance."""
    settings = SweepSettings.from_dict(record["settings"])
    freqs = np.asarray(record["frequencies_hz"], dtype=np.float64)
    amps = np.asarray(record["amplitudes_dbm"], dtype=np.float64)
    raw_peak = record.get("raw_peak_dbm")
    return Sweep(
        timestamp=float(record["timestamp"]),
        frequencies_hz=freqs,
        amplitudes_dbm=amps,
        device_id=str(
            record.get("device_id") or (default_device.device_id if default_device else "unknown")
        ),
        firmware_version=str(
            record.get("firmware_version")
            or (default_device.firmware_version if default_device else "unknown")
        ),
        hardware_info=str(
            record.get("hardware_info")
            or (default_device.hardware_info if default_device else "")
        ),
        settings=settings,
        sweep_time_s=float(record.get("sweep_time_s", 0.0)),
        raw_mode=str(record.get("raw_mode", "replay")),
        raw_peak_dbm=None if raw_peak is None else float(raw_peak),
        segment_count=int(record.get("segment_count", 1)),
        overlap_max_diff_db=float(record.get("overlap_max_diff_db", 0.0)),
        overlap_warnings=tuple(str(w) for w in record.get("overlap_warnings", ())),
        overlap_boundaries=tuple(
            OverlapBoundaryRecord.from_dict(b) for b in record.get("overlap_boundaries", ())
        ),
    )


class SessionRecorder:
    """Incremental JSONL / JSONL.GZ writer for live RF sweep recordings."""

    def __init__(
        self,
        path: str | Path,
        device_info: DeviceInfo,
        notes: str = "",
        *,
        antenna: str = "",
        location: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.path = Path(path)
        self.device_info = device_info
        self.notes = notes
        self.antenna = antenna
        self.location = location
        self._fh: IO[str] | None = None
        self._sweep_count = 0
        merged_extra = dict(extra or {})
        merged_extra.setdefault("app_name", APP_NAME)
        merged_extra.setdefault("app_version", __version__)
        self.metadata = SessionMetadata(
            schema_version=SESSION_SCHEMA_VERSION,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            device_info=device_info,
            notes=notes,
            antenna=antenna,
            location=location,
            extra=merged_extra,
        )

    @property
    def sweep_count(self) -> int:
        return self._sweep_count

    @property
    def is_open(self) -> bool:
        return self._fh is not None and not self._fh.closed

    def open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if _is_gzip_path(self.path):
            self._fh = gzip.open(self.path, mode="wt", encoding="utf-8")
        else:
            self._fh = self.path.open(mode="w", encoding="utf-8")
        self._fh.write(dumps_json(self.metadata.to_dict(), separators=(",", ":")) + "\n")
        self._fh.flush()

    def write_sweep(self, sweep: Sweep) -> None:
        if not self.is_open or self._fh is None:
            raise RuntimeError("SessionRecorder is not open.")
        record = sweep_to_record(sweep)
        self._fh.write(dumps_json(record, separators=(",", ":")) + "\n")
        self._fh.flush()
        self._sweep_count += 1

    def close(self) -> None:
        if self._fh is not None and not self._fh.closed:
            self._fh.flush()
            self._fh.close()
        self._fh = None

    def __enter__(self) -> SessionRecorder:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


@dataclass(frozen=True)
class SessionLoadResult:
    """Result of loading a recorded session, including truncation recovery status."""

    metadata: SessionMetadata
    sweeps: list[Sweep]
    was_truncated: bool = False
    warning: str | None = None


def _read_session_lines_with_recovery(file_path: Path) -> tuple[list[str], bool]:
    """Read UTF-8 JSONL lines from a complete or truncated `.jsonl`/`.jsonl.gz` file.

    Opens strictly read-only and never modifies the source file.
    Returns `(lines, was_truncated)`.
    """
    truncated = False
    raw_bytes = bytearray()

    with file_path.open("rb") as fh:
        first_chunk = fh.read(65536)
        if first_chunk[:2] == b"\x1f\x8b":
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            chunk = first_chunk
            while chunk:
                try:
                    raw_bytes.extend(decomp.decompress(chunk))
                    if decomp.eof:
                        break
                except (zlib.error, EOFError, OSError):
                    truncated = True
                    break
                chunk = fh.read(65536)
            if not truncated:
                try:
                    raw_bytes.extend(decomp.flush())
                except (zlib.error, EOFError, OSError):
                    truncated = True
                if not decomp.eof:
                    truncated = True
        else:
            raw_bytes.extend(first_chunk)
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                raw_bytes.extend(chunk)

    text = bytes(raw_bytes).decode("utf-8", errors="replace")
    lines = text.splitlines()
    return lines, truncated


def load_session_with_recovery(path: str | Path) -> SessionLoadResult:
    """Load session metadata and every complete sweep before any truncation or damage."""
    file_path = Path(path)
    lines, truncated = _read_session_lines_with_recovery(file_path)

    header_obj: dict[str, Any] | None = None
    start_idx = 0
    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Recording file {file_path.name} is incomplete or damaged and its session header could not be read."
            ) from exc
        if isinstance(obj, dict) and obj.get("type") == "session_header":
            validate_schema_version(
                obj,
                current_version=SESSION_SCHEMA_VERSION,
                format_label="Session file",
            )
            header_obj = obj
            start_idx = idx + 1
            break
        raise ValueError(
            f"Recording file {file_path.name} is incomplete or damaged and its session header could not be read."
        )

    if header_obj is None:
        raise ValueError(
            f"Recording file {file_path.name} is incomplete or damaged and its session header could not be read."
        )

    metadata = SessionMetadata.from_dict(header_obj)
    default_device = metadata.device_info
    sweeps: list[Sweep] = []

    for raw_line in lines[start_idx:]:
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            truncated = True
            break
        if isinstance(obj, dict) and obj.get("type") == "sweep":
            try:
                sweeps.append(record_to_sweep(obj, default_device=default_device))
            except (KeyError, TypeError, ValueError):
                truncated = True
                break

    warning = (
        f"Recording file {file_path.name} was incomplete (likely interrupted before closing). "
        f"Recovered {len(sweeps)} complete sweep(s)."
        if truncated
        else None
    )
    return SessionLoadResult(
        metadata=metadata,
        sweeps=sweeps,
        was_truncated=truncated,
        warning=warning,
    )


def read_session_metadata(path: str | Path) -> SessionMetadata:
    """Read only the session header metadata from a recorded file."""
    return load_session_with_recovery(path).metadata


def iter_session_sweeps(path: str | Path) -> Iterator[Sweep]:
    """Stream Sweep objects from a recorded session file (recovering truncated files)."""
    yield from load_session_with_recovery(path).sweeps


def load_session(path: str | Path) -> tuple[SessionMetadata, list[Sweep]]:
    """Load session metadata and all complete recorded sweeps into memory."""
    result = load_session_with_recovery(path)
    return result.metadata, result.sweeps
