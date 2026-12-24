"""Privacy-safe device diagnostic ZIP bundle builder (no user files or local paths)."""

from __future__ import annotations

import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pedestal_rf import __version__
from pedestal_rf.platform_utils import APP_NAME
from pedestal_rf.devices.verification import UnitVerificationResult
from pedestal_rf.models import dumps_json


@dataclass(frozen=True)
class DiagnosticDumpSample:
    """Single raw `scanraw` byte capture taken at known analyzer settings."""

    label: str
    command: str
    start_hz: int
    stop_hz: int
    points: int
    rbw_khz: float | None
    lna: bool
    attenuation_db: int | None
    raw_bytes: bytes

    def manifest_entry(self, filename: str) -> dict[str, Any]:
        return {
            "label": self.label,
            "file": filename,
            "command": self.command,
            "start_hz": self.start_hz,
            "stop_hz": self.stop_hz,
            "points": self.points,
            "rbw_khz": self.rbw_khz,
            "lna": self.lna,
            "attenuation_db": self.attenuation_db,
            "byte_length": len(self.raw_bytes),
        }


def write_device_diagnostic_zip(
    output_path: str | Path,
    *,
    version_text: str,
    info_text: str,
    detected_profile: str,
    model_override: str | None = None,
    firmware_version: str = "",
    raw_dumps: Sequence[DiagnosticDumpSample] = (),
    verification_result: UnitVerificationResult | None = None,
    app_version: str = __version__,
) -> Path:
    """Write a sanitized device diagnostic ZIP containing zero user paths or user scan files."""
    out_path = Path(output_path)
    if out_path.suffix.lower() != ".zip":
        out_path = Path(str(out_path) + ".zip")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "app_name": APP_NAME,
        "app_version": app_version,
        "detected_profile": detected_profile,
        "model_override": model_override,
        "firmware_version": firmware_version,
        "dump_count": len(raw_dumps),
        "has_cal_verification": verification_result is not None,
    }

    manifest: list[dict[str, Any]] = []
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.json", dumps_json(summary, indent=2) + "\n")
        zf.writestr("version.txt", (version_text or "").strip() + "\n")
        zf.writestr("info.txt", (info_text or "").strip() + "\n")

        if verification_result is not None:
            zf.writestr(
                "cal_verification.json",
                dumps_json(verification_result.to_dict(), indent=2) + "\n",
            )

        for idx, dump in enumerate(raw_dumps):
            safe_label = "".join(c if (c.isalnum() or c in "-_") else "_" for c in dump.label).strip("_")
            if not safe_label:
                safe_label = f"dump_{idx + 1}"
            arc_name = f"scanraw_dumps/{safe_label}.bin"
            zf.writestr(arc_name, dump.raw_bytes)
            manifest.append(dump.manifest_entry(arc_name))

        zf.writestr("scanraw_dumps/manifest.json", dumps_json(manifest, indent=2) + "\n")

    return out_path
