#!/usr/bin/env python3
"""Download FCC LMS public database tables and build compact tv_stations.json.gz for GitHub Pages.

Stdlib-only: runs directly with `python3 scripts/build_lms_tv_dataset.py` on CI or locally.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import types
from pathlib import Path
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"

# Allow importing stdlib-only overlay modules without requiring numpy or PySide6 in CI.
if "clean_sweep" not in sys.modules:
    pkg = types.ModuleType("clean_sweep")
    pkg.__path__ = [str(SRC_ROOT / "clean_sweep")]
    sys.modules["clean_sweep"] = pkg
if "clean_sweep.overlays" not in sys.modules:
    ov_pkg = types.ModuleType("clean_sweep.overlays")
    ov_pkg.__path__ = [str(SRC_ROOT / "clean_sweep" / "overlays")]
    sys.modules["clean_sweep.overlays"] = ov_pkg

from clean_sweep.overlays.lms_dataset import (  # noqa: E402
    LMS_DATABASE_PAGE_URL,
    LMS_REQUIRED_TABLES,
    build_lms_dataset_from_zip_dir,
    parse_lms_page_links,
    serialize_lms_dataset_gz,
)

_USER_AGENT = "CleanSweep-LMS-Dataset-Builder/1.0 (+https://github.com/feadog79/clean-sweep)"


def _download_bytes(url: str, *, timeout_s: float = 120.0) -> bytes:
    req = Request(url, headers={"User-Agent": _USER_AGENT})
    with urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


def _download_file(url: str, dest: Path, *, timeout_s: float = 300.0) -> None:
    req = Request(url, headers={"User-Agent": _USER_AGENT})
    with urlopen(req, timeout=timeout_s) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def _write_index_html(out_dir: Path, *, source_date: str, station_count: int, gz_size: int) -> None:
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Clean Sweep FCC LMS TV Dataset</title>
</head>
<body style="font-family: -apple-system, BlinkMacSystemFont, sans-serif; max-width: 640px; margin: 40px auto; padding: 0 16px;">
  <h1>Clean Sweep FCC LMS TV Dataset</h1>
  <p>Source date: <strong>{source_date}</strong></p>
  <p>Active TV transmitter records (Licensed, Silent, and granted CP): <strong>{station_count:,}</strong></p>
  <p>Compressed dataset: <a href="tv_stations.json.gz">tv_stations.json.gz</a> ({gz_size / 1024:.1f} KB)</p>
  <p>Metadata: <a href="metadata.json">metadata.json</a></p>
</body>
</html>
"""
    (out_dir / "index.html").write_text(html, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build compact gzipped JSON TV station dataset from FCC LMS public tables."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Optional local folder containing the 7 required LMS .zip table dumps.",
    )
    parser.add_argument(
        "--source-date",
        default=None,
        help="Source dump date in YYYY-MM-DD format (auto-detected when downloading live).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for tv_stations.json.gz, metadata.json, and index.html.",
    )
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.input_dir is not None:
        if not args.source_date:
            raise SystemExit("ERROR: --source-date YYYY-MM-DD is required with --input-dir.")
        source_date = args.source_date
        dataset = build_lms_dataset_from_zip_dir(args.input_dir, source_date=source_date)
    else:
        print(f"Fetching LMS database index from {LMS_DATABASE_PAGE_URL}...", file=sys.stderr)
        page_html = _download_bytes(LMS_DATABASE_PAGE_URL, timeout_s=60.0).decode(
            "utf-8", errors="replace"
        )
        detected_date, links = parse_lms_page_links(page_html)
        source_date = args.source_date or detected_date
        print(f"Detected FCC LMS dump date: {source_date}", file=sys.stderr)
        with tempfile.TemporaryDirectory(prefix="lms_zips_") as tmp_dir:
            zip_dir = Path(tmp_dir)
            for table_name in LMS_REQUIRED_TABLES:
                url = links[table_name]
                dest = zip_dir / f"{table_name}.zip"
                print(f"Downloading {table_name}.zip...", file=sys.stderr)
                _download_file(url, dest)
            dataset = build_lms_dataset_from_zip_dir(zip_dir, source_date=source_date)

    if len(dataset.stations) < 1000:
        raise SystemExit(
            f"ERROR: Unexpectedly low station count ({len(dataset.stations)}); refusing to publish."
        )

    gz_bytes = serialize_lms_dataset_gz(dataset)
    out_gz = args.out_dir / "tv_stations.json.gz"
    out_gz.write_bytes(gz_bytes)

    meta = {
        "schema_version": dataset.schema_version,
        "source": dataset.source,
        "source_date": dataset.source_date,
        "generated_at_utc": dataset.generated_at_utc,
        "count": len(dataset.stations),
        "gzip_bytes": len(gz_bytes),
    }
    (args.out_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    _write_index_html(
        args.out_dir,
        source_date=dataset.source_date,
        station_count=len(dataset.stations),
        gz_size=len(gz_bytes),
    )
    print(
        f"Wrote {out_gz} ({len(dataset.stations):,} stations, {len(gz_bytes) / 1024:.1f} KB gzipped, "
        f"source_date={dataset.source_date})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
