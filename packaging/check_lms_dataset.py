#!/usr/bin/env python3
"""Release gate: verify the live FCC LMS TV dataset on GitHub Pages is valid and fresh.

Stdlib-only so it runs cleanly on ubuntu-latest without installing app dependencies.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

DEFAULT_LMS_URL = "https://feadog79.github.io/clean-sweep/tv_stations.json.gz"
EXPECTED_SCHEMA_VERSION = 1
DEFAULT_MAX_AGE_DAYS = 14
REQUIRED_FAILURE_MESSAGE = (
    "LMS TV dataset not available. Make the repo public, enable GitHub Pages "
    "(deploy from Actions), and run update-lms-tv once."
)


def validate_lms_dataset_bytes(
    raw_bytes: bytes,
    *,
    expected_schema_version: int = EXPECTED_SCHEMA_VERSION,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
    now_utc: datetime | None = None,
) -> tuple[str, int]:
    """Validate gzipped/plain LMS dataset bytes and return `(source_date, station_count)`."""
    if raw_bytes[:2] == b"\x1f\x8b":
        payload_bytes = gzip.decompress(raw_bytes)
    else:
        payload_bytes = raw_bytes
    data = json.loads(payload_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Dataset root is not a JSON object.")

    schema_version = data.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != expected_schema_version:
        raise ValueError(
            f"Unexpected schema_version {schema_version!r} (expected {expected_schema_version})."
        )

    source_date_str = str(data.get("source_date", "")).strip()
    if not source_date_str:
        raise ValueError("Dataset missing source_date.")
    source_dt = datetime.strptime(source_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    now_dt = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    age_days = (now_dt.date() - source_dt.date()).days
    if age_days > int(max_age_days):
        raise ValueError(
            f"Dataset source_date {source_date_str} is {age_days} days old "
            f"(max allowed {int(max_age_days)} days)."
        )

    stations = data.get("stations")
    if not isinstance(stations, list) or len(stations) == 0:
        raise ValueError("Dataset stations list is missing or empty.")

    return source_date_str, len(stations)


def check_lms_dataset(
    *,
    url: str = DEFAULT_LMS_URL,
    file_path: Path | None = None,
    max_age_days: int = DEFAULT_MAX_AGE_DAYS,
    timeout_s: float = 30.0,
    now_utc: datetime | None = None,
) -> tuple[bool, str]:
    """Return `(ok, message)` for the configured LMS dataset source."""
    try:
        if file_path is not None:
            raw = file_path.read_bytes()
        else:
            req = Request(url, headers={"User-Agent": "CleanSweep-Release-Gate/1.0"})
            with urlopen(req, timeout=timeout_s) as resp:
                status = int(getattr(resp, "status", resp.getcode() or 200))
                if status != 200:
                    raise ValueError(f"HTTP {status}")
                raw = resp.read()
        source_date, count = validate_lms_dataset_bytes(
            raw,
            max_age_days=max_age_days,
            now_utc=now_utc,
        )
        return True, f"LMS TV dataset OK: source_date={source_date}, stations={count:,}."
    except Exception as exc:
        return False, f"{REQUIRED_FAILURE_MESSAGE} (Details: {exc})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify live FCC LMS TV dataset is reachable, valid, and fresh."
    )
    parser.add_argument("--url", default=DEFAULT_LMS_URL)
    parser.add_argument("--file", type=Path, default=None, help="Optional local dataset file")
    parser.add_argument("--max-age-days", type=int, default=DEFAULT_MAX_AGE_DAYS)
    args = parser.parse_args(argv)

    ok, msg = check_lms_dataset(
        url=args.url,
        file_path=args.file,
        max_age_days=args.max_age_days,
    )
    stream = sys.stdout if ok else sys.stderr
    print(msg, file=stream)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
