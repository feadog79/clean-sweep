"""FCC LMS public TV station dataset builder, serializer, parser, and local radius query."""

from __future__ import annotations

import gzip
import html as html_lib
import json
import re
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin

from clean_sweep.overlays.bands import (
    haversine_miles,
    initial_bearing_deg,
    tv_channel_to_mhz,
)

if TYPE_CHECKING:
    from clean_sweep.overlays.fcc_tv import TvStation

LMS_DATABASE_PAGE_URL = "https://enterpriseefiling.fcc.gov/dataentry/public/tv/lmsDatabase.html"
LMS_DATASET_URL = "https://feadog79.github.io/clean-sweep/tv_stations.json.gz"
LMS_DATASET_SCHEMA_VERSION = 1
LMS_REFRESH_DAYS = 7
LMS_MAX_AGE_DAYS = 30

# Verified against FCC LMS lkp_service_code and lkp_facility_status tables (2026-12-19)
LMS_FULL_POWER_SERVICES = frozenset({"DTV", "DTS"})
LMS_CLASS_A_SERVICES = frozenset({"DCA", "CADTS", "CA", "DC"})
LMS_LPTV_SERVICES = frozenset({"LPD", "LDTS", "LD"})
LMS_TRANSLATOR_SERVICES = frozenset({"LPT", "DRT", "TDTS", "TX"})
LMS_TV_SERVICES = (
    LMS_FULL_POWER_SERVICES | LMS_CLASS_A_SERVICES | LMS_LPTV_SERVICES | LMS_TRANSLATOR_SERVICES
)
LMS_ACTIVE_FACILITY_STATUSES = frozenset({"LICEN", "LICRP", "LICSL", "PTANF", "INTOP", "CPOFF"})

LMS_REQUIRED_TABLES: tuple[str, ...] = (
    "facility",
    "license_filing_version",
    "application",
    "application_facility",
    "app_location",
    "app_antenna",
    "app_antenna_frequency",
)

_DBFILE_LINK_RE = re.compile(
    r"""href=["'](/dataentry/api/download/dbfile/(\d{2}-\d{2}-\d{4})/([a-zA-Z0-9_]+)\.zip)["']"""
)


@dataclass(frozen=True)
class LmsStationRecord:
    """Single FCC LMS active TV transmitter record (licensed, silent, or granted CP)."""

    call_sign: str
    facility_id: int
    service: str
    rf_channel: int
    virtual_channel: str
    lat: float
    lon: float
    erp_kw: float | None
    haat_m: float | None
    status: str  # "LIC", "LICSL", or "CP"
    city: str
    state: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_sign": self.call_sign,
            "facility_id": self.facility_id,
            "service": self.service,
            "rf_channel": self.rf_channel,
            "virtual_channel": self.virtual_channel,
            "lat": self.lat,
            "lon": self.lon,
            "erp_kw": self.erp_kw,
            "haat_m": self.haat_m,
            "status": self.status,
            "city": self.city,
            "state": self.state,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LmsStationRecord:
        return cls(
            call_sign=str(data["call_sign"]),
            facility_id=int(data["facility_id"]),
            service=str(data["service"]).upper(),
            rf_channel=int(data["rf_channel"]),
            virtual_channel=str(data.get("virtual_channel", "")),
            lat=float(data["lat"]),
            lon=float(data["lon"]),
            erp_kw=None if data.get("erp_kw") is None else float(data["erp_kw"]),
            haat_m=None if data.get("haat_m") is None else float(data["haat_m"]),
            status=str(data.get("status", "LIC")).upper(),
            city=str(data.get("city", "")),
            state=str(data.get("state", "")),
        )


@dataclass(frozen=True)
class LmsDataset:
    """Compact nationwide FCC LMS TV station dataset with schema version and source date."""

    schema_version: int
    source: str
    source_date: str  # YYYY-MM-DD
    generated_at_utc: str
    stations: tuple[LmsStationRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "source_date": self.source_date,
            "generated_at_utc": self.generated_at_utc,
            "count": len(self.stations),
            "stations": [s.to_dict() for s in self.stations],
        }


def _dms_to_decimal(deg: str, minutes: str, seconds: str, direction: str) -> float | None:
    if not deg or not deg.strip():
        return None
    try:
        val = (
            float(deg.strip())
            + float((minutes or "0").strip() or "0") / 60.0
            + float((seconds or "0").strip() or "0") / 3600.0
        )
    except ValueError:
        return None
    if not (-180.0 <= val <= 180.0):
        return None
    if direction.strip().upper() in ("S", "W"):
        val = -val
    return round(val, 5)


def _first_float(*values: str | None) -> float | None:
    for raw in values:
        if raw and raw.strip():
            try:
                return round(float(raw.strip()), 3)
            except ValueError:
                continue
    return None


def _mmddyyyy_to_iso(date_str: str) -> str:
    dt = datetime.strptime(date_str, "%m-%d-%Y")
    return dt.strftime("%Y-%m-%d")


def parse_lms_page_links(
    html_text: str,
    *,
    base_url: str = LMS_DATABASE_PAGE_URL,
) -> tuple[str, dict[str, str]]:
    """Extract the newest dump date (`YYYY-MM-DD`) and download URLs for required LMS tables."""
    unescaped = html_lib.unescape(html_text)
    by_date: dict[str, dict[str, str]] = {}
    for rel_path, mmddyyyy, table_name in _DBFILE_LINK_RE.findall(unescaped):
        if table_name not in LMS_REQUIRED_TABLES:
            continue
        iso_date = _mmddyyyy_to_iso(mmddyyyy)
        by_date.setdefault(iso_date, {})[table_name] = urljoin(base_url, rel_path)

    if not by_date:
        raise ValueError("No FCC LMS table download links found on database portal page.")

    latest_date = max(by_date.keys())
    links = by_date[latest_date]
    missing = [name for name in LMS_REQUIRED_TABLES if name not in links]
    if missing:
        raise ValueError(
            f"FCC LMS dump {latest_date} is missing required tables: {', '.join(missing)}."
        )
    return latest_date, links


def iter_lms_zip_rows(zip_path: Path) -> Iterator[dict[str, str]]:
    """Stream pipe-delimited rows from an FCC LMS table `.zip` archive."""
    with zipfile.ZipFile(zip_path) as zf:
        dat_names = [n for n in zf.namelist() if n.lower().endswith(".dat")]
        target_name = dat_names[0] if dat_names else zf.namelist()[0]
        with zf.open(target_name) as fh:
            header_raw = fh.readline()
            if not header_raw:
                return
            header = [
                col.strip()
                for col in header_raw.decode("utf-8", errors="replace").rstrip("\r\n").split("|")
            ]
            for raw_line in fh:
                parts = raw_line.decode("utf-8", errors="replace").rstrip("\r\n").split("|")
                yield dict(zip(header, parts))


def build_lms_dataset_from_tables(
    tables: Mapping[str, Iterable[Mapping[str, str]]],
    *,
    source_date: str,
    generated_at_utc: str | None = None,
) -> LmsDataset:
    """Build a compact `LmsDataset` by joining the 7 core FCC LMS broadcast tables."""
    # Validate ISO source date
    datetime.strptime(source_date, "%Y-%m-%d")
    gen_ts = generated_at_utc or datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    # 1. Active licensed, silent, or CP-off-air TV facilities
    facs_by_fid: dict[str, Mapping[str, str]] = {}
    facs_by_lfid: dict[str, Mapping[str, str]] = {}
    for row in tables.get("facility", ()):
        if (row.get("active_ind") or "").strip().upper() != "Y":
            continue
        svc = (row.get("service_code") or "").strip().upper()
        st = (row.get("facility_status") or "").strip().upper()
        if svc not in LMS_TV_SERVICES or st not in LMS_ACTIVE_FACILITY_STATUSES:
            continue
        fid = (row.get("facility_id") or "").strip()
        if not fid or not fid.isdigit():
            continue
        facs_by_fid[fid] = row
        lfid = (row.get("license_filing_id") or "").strip()
        if lfid:
            facs_by_lfid[lfid] = row

    # 2. Target filing_version_ids: facility latest + latest unexpired separate granted CP
    fv_meta: dict[str, tuple[str, str, str]] = {}
    for fid, fac in facs_by_fid.items():
        fv = (fac.get("latest_filing_version_id") or "").strip()
        if not fv:
            continue
        raw_status = (fac.get("facility_status") or "").strip().upper()
        if raw_status == "LICSL":
            status_tag = "LICSL"
        elif raw_status == "CPOFF":
            status_tag = "CP"
        else:
            status_tag = "LIC"
        fv_meta[fv] = (fid, status_tag, (fac.get("service_code") or "").strip().upper())

    cp_candidates: dict[str, tuple[str, str, str]] = {}
    for row in tables.get("license_filing_version", ()):
        if (row.get("active_ind") or "").strip().upper() != "Y":
            continue
        if (row.get("auth_type_code") or "").strip().upper() != "C":
            continue
        if (row.get("current_status_code") or "").strip().upper() != "GRA":
            continue
        lfid = (row.get("license_filing_id") or "").strip()
        fac = facs_by_lfid.get(lfid)
        if fac is None:
            continue
        fid = (fac.get("facility_id") or "").strip()
        fv = (row.get("filing_version_id") or "").strip()
        if not fv or fv == (fac.get("latest_filing_version_id") or "").strip():
            continue
        svc = (row.get("service_code") or "").strip().upper() or (fac.get("service_code") or "").strip().upper()
        if svc not in LMS_TV_SERVICES:
            continue
        status_date = (row.get("status_date") or "").strip()
        prev = cp_candidates.get(fid)
        if prev is None or status_date > prev[0]:
            cp_candidates[fid] = (status_date, fv, svc)

    cp_fv_set = {fv for _sd, fv, _svc in cp_candidates.values()}
    if cp_fv_set:
        expired_or_cancelled: set[str] = set()
        seen_apps: set[str] = set()
        for row in tables.get("application", ()):
            aid = (row.get("aapp_application_id") or "").strip()
            if aid not in cp_fv_set:
                continue
            seen_apps.add(aid)
            cancel_dt = (row.get("cancellation_date") or "").strip()[:10]
            exp_dt = (row.get("aapp_expiration_date") or "").strip()[:10]
            if cancel_dt or (exp_dt and exp_dt < source_date):
                expired_or_cancelled.add(aid)
        for fid, (_sd, fv, svc) in cp_candidates.items():
            if fv in expired_or_cancelled:
                continue
            if fv in seen_apps and fv not in fv_meta:
                fv_meta[fv] = (fid, "CP", svc)
            elif not seen_apps and fv not in fv_meta:
                fv_meta[fv] = (fid, "CP", svc)

    # 3. application_facility for CP channel / virtual channel overrides
    afac_by_fv: dict[str, Mapping[str, str]] = {}
    for row in tables.get("application_facility", ()):
        if (row.get("active_ind") or "").strip().upper() != "Y":
            continue
        aid = (row.get("afac_application_id") or "").strip()
        if aid in fv_meta:
            afac_by_fv[aid] = row

    # 4. app_location (NAD83 DMS coords; skip DTS reference points)
    locs_by_id: dict[str, Mapping[str, str]] = {}
    for row in tables.get("app_location", ()):
        if (row.get("aloc_active_ind") or "").strip().upper() != "Y":
            continue
        if (row.get("aloc_dts_reference_location_ind") or "").strip().upper() == "Y":
            continue
        aid = (row.get("aloc_aapp_application_id") or "").strip()
        if aid not in fv_meta:
            continue
        loc_id = (row.get("aloc_loc_record_id") or "").strip()
        if loc_id:
            locs_by_id[loc_id] = row

    # 5. app_antenna (HAAT)
    ants_by_id: dict[str, Mapping[str, str]] = {}
    for row in tables.get("app_antenna", ()):
        if (row.get("aant_active_ind") or "").strip().upper() != "Y":
            continue
        loc_id = (row.get("aant_aloc_loc_record_id") or "").strip()
        if loc_id not in locs_by_id:
            continue
        ant_id = (row.get("aant_antenna_record_id") or "").strip()
        if ant_id:
            ants_by_id[ant_id] = row

    # 6. app_antenna_frequency (RF channel & ERP)
    freqs_by_ant: dict[str, Mapping[str, str]] = {}
    for row in tables.get("app_antenna_frequency", ()):
        if (row.get("aafq_active_ind") or "").strip().upper() != "Y":
            continue
        ant_id = (row.get("aafq_aant_antenna_record_id") or "").strip()
        if ant_id in ants_by_id:
            freqs_by_ant[ant_id] = row

    records: list[LmsStationRecord] = []
    seen_keys: set[tuple[int, int, str, float, float]] = set()

    for ant_id, ant in ants_by_id.items():
        loc = locs_by_id[ant["aant_aloc_loc_record_id"].strip()]
        fv = (loc.get("aloc_aapp_application_id") or "").strip()
        fid_str, status_tag, svc = fv_meta[fv]
        fac = facs_by_fid[fid_str]
        afac = afac_by_fv.get(fv, {})
        fq = freqs_by_ant.get(ant_id, {})

        lat = _dms_to_decimal(
            loc.get("aloc_lat_deg", ""),
            loc.get("aloc_lat_mm", ""),
            loc.get("aloc_lat_ss", ""),
            loc.get("aloc_lat_dir", "N") or "N",
        )
        lon = _dms_to_decimal(
            loc.get("aloc_long_deg", ""),
            loc.get("aloc_long_mm", ""),
            loc.get("aloc_long_ss", ""),
            loc.get("aloc_long_dir", "W") or "W",
        )
        if lat is None or lon is None:
            continue

        ch_raw = (
            (fq.get("aafq_channel") or "").strip()
            or (afac.get("afac_channel") or "").strip()
            or (fac.get("channel") or "").strip()
        )
        if not ch_raw.isdigit():
            continue
        rf_ch = int(ch_raw)
        if tv_channel_to_mhz(rf_ch) is None:
            continue

        call_sign = (fac.get("callsign") or "").strip()
        if not call_sign:
            continue
        fid = int(fid_str)
        dedupe_key = (fid, rf_ch, status_tag, round(lat, 4), round(lon, 4))
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)

        erp_kw = _first_float(
            fq.get("aafq_power_erp_kw"),
            fq.get("aafq_max_erp_kw"),
            fq.get("aafq_horiz_erp_kw"),
            fq.get("aafq_horiz_max_erp_kw"),
        )
        haat_m = _first_float(
            ant.get("aant_rc_haat"),
            ant.get("aant_horiz_rc_haat"),
            ant.get("max_haat"),
        )
        virtual_ch = (
            (fac.get("tv_virtual_channel") or "").strip()
            or (afac.get("afac_tv_virtual_channel") or "").strip()
        )
        if virtual_ch == "-":
            virtual_ch = ""

        records.append(
            LmsStationRecord(
                call_sign=call_sign,
                facility_id=fid,
                service=svc,
                rf_channel=rf_ch,
                virtual_channel=virtual_ch,
                lat=lat,
                lon=lon,
                erp_kw=erp_kw,
                haat_m=haat_m,
                status=status_tag,
                city=(fac.get("community_served_city") or "").strip(),
                state=(fac.get("community_served_state") or "").strip(),
            )
        )

    records.sort(key=lambda r: (r.rf_channel, r.state, r.call_sign, r.facility_id, r.status))
    return LmsDataset(
        schema_version=LMS_DATASET_SCHEMA_VERSION,
        source="FCC LMS",
        source_date=source_date,
        generated_at_utc=gen_ts,
        stations=tuple(records),
    )


def build_lms_dataset_from_zip_dir(
    zip_dir: Path,
    *,
    source_date: str,
    generated_at_utc: str | None = None,
) -> LmsDataset:
    """Build an `LmsDataset` by streaming the 7 required LMS `.zip` files from `zip_dir`."""
    tables: dict[str, Iterable[dict[str, str]]] = {}
    for table_name in LMS_REQUIRED_TABLES:
        zip_path = zip_dir / f"{table_name}.zip"
        if not zip_path.is_file():
            raise FileNotFoundError(f"Required FCC LMS archive missing: {zip_path}")
        tables[table_name] = iter_lms_zip_rows(zip_path)
    return build_lms_dataset_from_tables(
        tables,
        source_date=source_date,
        generated_at_utc=generated_at_utc,
    )


def serialize_lms_dataset_gz(dataset: LmsDataset) -> bytes:
    """Serialize `LmsDataset` as compact gzip-compressed JSON with readable keys."""
    raw = json.dumps(dataset.to_dict(), separators=(",", ":")).encode("utf-8")
    return gzip.compress(raw, compresslevel=9)


def parse_lms_dataset_bytes(raw_bytes: bytes) -> LmsDataset:
    """Parse a gzipped or plain JSON FCC LMS dataset and validate `schema_version`."""
    from clean_sweep.models import validate_schema_version

    if raw_bytes[:2] == b"\x1f\x8b":
        json_bytes = gzip.decompress(raw_bytes)
    else:
        json_bytes = raw_bytes
    data = json.loads(json_bytes.decode("utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError("LMS TV dataset root must be a JSON object.")
    schema_version = validate_schema_version(
        data,
        current_version=LMS_DATASET_SCHEMA_VERSION,
        format_label="LMS TV dataset",
    )
    source_date = str(data.get("source_date", "")).strip()
    if not source_date:
        raise ValueError("LMS TV dataset is missing source_date.")
    datetime.strptime(source_date, "%Y-%m-%d")

    raw_stations = data.get("stations")
    if not isinstance(raw_stations, list):
        raise ValueError("LMS TV dataset is missing stations array.")
    stations = tuple(LmsStationRecord.from_dict(item) for item in raw_stations)
    return LmsDataset(
        schema_version=schema_version,
        source=str(data.get("source", "FCC LMS")),
        source_date=source_date,
        generated_at_utc=str(data.get("generated_at_utc", "")),
        stations=stations,
    )


def is_lms_source_date_fresh(
    source_date: str,
    *,
    max_age_days: int = LMS_MAX_AGE_DAYS,
    now_utc: datetime | None = None,
) -> bool:
    """Return True when `source_date` (`YYYY-MM-DD`) is within `max_age_days` of `now_utc`."""
    try:
        src_dt = datetime.strptime(source_date.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        return False
    now_dt = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)
    age_days = (now_dt.date() - src_dt.date()).days
    return age_days <= int(max_age_days)


def query_lms_stations(
    dataset: LmsDataset,
    latitude: float,
    longitude: float,
    radius_miles: float,
) -> list[TvStation]:
    """Filter `dataset` locally to transmitters within `radius_miles` of `(latitude, longitude)`."""
    from clean_sweep.overlays.fcc_tv import FULL_POWER_TV_SERVICES, TvStation

    seen: dict[tuple[str, int, str], TvStation] = {}
    max_dist = float(radius_miles) + 0.05

    for rec in dataset.stations:
        dist_mi = haversine_miles(latitude, longitude, rec.lat, rec.lon)
        if dist_mi > max_dist:
            continue
        bounds = tv_channel_to_mhz(rec.rf_channel)
        if bounds is None:
            continue
        bearing = initial_bearing_deg(latitude, longitude, rec.lat, rec.lon)
        is_full_power = rec.service in FULL_POWER_TV_SERVICES

        station = TvStation(
            call_sign=rec.call_sign,
            rf_channel=rec.rf_channel,
            virtual_channel=rec.virtual_channel,
            service=rec.service,
            is_full_power=is_full_power,
            city=rec.city,
            state=rec.state,
            distance_mi=round(dist_mi, 1),
            bearing_deg=round(bearing, 1),
            erp_kw=rec.erp_kw,
            start_mhz=bounds[0],
            stop_mhz=bounds[1],
            facility_id=rec.facility_id,
            haat_m=rec.haat_m,
            status=rec.status,
        )
        key = (rec.call_sign, rec.rf_channel, rec.status)
        # Keep the closest transmitter site for multi-site DTS stations
        if key not in seen or station.distance_mi < seen[key].distance_mi:
            seen[key] = station

    results = list(seen.values())
    results.sort(
        key=lambda s: (s.rf_channel, not s.is_full_power, s.is_silent, s.distance_mi, s.call_sign)
    )
    return results
