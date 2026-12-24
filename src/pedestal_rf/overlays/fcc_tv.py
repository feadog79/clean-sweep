"""ZIP geocoding, official FCC TV Query lookup, pure parsing, and local disk cache.

Uses only Python's standard library (`urllib.request`, `json`, `re`) — zero extra dependencies.

Verified live endpoints:
- ZIP -> (lat, lon): `https://api.zippopotam.us/us/{zip_code}`
- FCC TV Query (pipe-delimited):
  `https://transition.fcc.gov/fcc-bin/tvq?list=4&dist={km}&dlat2=...&status=3`
  - Service codes observed:
    - Full-power: `DTV`, `DTS` (Distributed Transmission System)
    - Low-power / Class A / Translators: `DCA` (Digital Class A), `LPD`, `LPT`, `LD`, `TX`, `DTA`, `LPA`
"""

from __future__ import annotations

import json
import logging
import math
import re
import ssl
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pedestal_rf.models import dumps_json
from pedestal_rf.overlays.bands import (
    TBandMatch,
    find_tband_warnings,
    tv_channel_to_mhz,
)
from pedestal_rf.overlays.lms_dataset import (
    LMS_DATASET_URL,
    LMS_MAX_AGE_DAYS,
    LMS_REFRESH_DAYS,
    LmsDataset,
    is_lms_source_date_fresh,
    parse_lms_dataset_bytes,
    query_lms_stations,
)

logger = logging.getLogger(__name__)

TV_CACHE_MAX_AGE_DAYS = 30
FULL_POWER_TV_SERVICES = frozenset({"DTV", "DTS", "TV"})
LOW_POWER_TV_SERVICES = frozenset({"DCA", "LPD", "LPT", "LD", "TX", "DTA", "LPA", "LP", "CA"})

_KM_PER_MILE = 1.609344
_NUM_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)")
_USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Safari/537.36"
_HTML_MARKERS = ("<!doctype", "<html", "<head", "<body", "system-maintenance", "<title", "<script")
_EMPTY_TVQ_MARKERS = (
    "no records",
    "0 records",
    "no stations found",
    "no matching",
    "no matches",
)


class OverlayLookupError(Exception):
    """Raised when ZIP geocoding or FCC TV station lookup fails."""


@dataclass(frozen=True)
class ZipLocation:
    """Resolved US ZIP code geographic centroid."""

    zip_code: str
    place_name: str
    state: str
    latitude: float
    longitude: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "zip_code": self.zip_code,
            "place_name": self.place_name,
            "state": self.state,
            "latitude": self.latitude,
            "longitude": self.longitude,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ZipLocation:
        return cls(
            zip_code=str(data["zip_code"]),
            place_name=str(data.get("place_name", "")),
            state=str(data.get("state", "")),
            latitude=float(data["latitude"]),
            longitude=float(data["longitude"]),
        )


@dataclass(frozen=True)
class TvStation:
    """Active FCC-licensed television transmitter mapped to its physical RF channel."""

    call_sign: str
    rf_channel: int
    virtual_channel: str
    service: str
    is_full_power: bool
    city: str
    state: str
    distance_mi: float
    bearing_deg: float
    erp_kw: float | None
    start_mhz: float
    stop_mhz: float
    facility_id: int | None = None
    haat_m: float | None = None
    status: str = "LIC"

    @property
    def is_silent(self) -> bool:
        return self.status.upper() == "LICSL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_sign": self.call_sign,
            "rf_channel": self.rf_channel,
            "virtual_channel": self.virtual_channel,
            "service": self.service,
            "is_full_power": self.is_full_power,
            "city": self.city,
            "state": self.state,
            "distance_mi": self.distance_mi,
            "bearing_deg": self.bearing_deg,
            "erp_kw": self.erp_kw,
            "start_mhz": self.start_mhz,
            "stop_mhz": self.stop_mhz,
            "facility_id": self.facility_id,
            "haat_m": self.haat_m,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TvStation:
        return cls(
            call_sign=str(data["call_sign"]),
            rf_channel=int(data["rf_channel"]),
            virtual_channel=str(data.get("virtual_channel", "")),
            service=str(data.get("service", "")),
            is_full_power=bool(data["is_full_power"]),
            city=str(data.get("city", "")),
            state=str(data.get("state", "")),
            distance_mi=float(data.get("distance_mi", 0.0)),
            bearing_deg=float(data.get("bearing_deg", 0.0)),
            erp_kw=None if data.get("erp_kw") is None else float(data["erp_kw"]),
            start_mhz=float(data["start_mhz"]),
            stop_mhz=float(data["stop_mhz"]),
            facility_id=None if data.get("facility_id") is None else int(data["facility_id"]),
            haat_m=None if data.get("haat_m") is None else float(data["haat_m"]),
            status=str(data.get("status", "LIC")).upper(),
        )


@dataclass(frozen=True)
class LocalRfLookupResult:
    """Combined local TV station list and Public Safety T-Band warnings for a ZIP code."""

    location: ZipLocation
    radius_miles: float
    fetched_at_utc: str
    stations: tuple[TvStation, ...]
    tband_matches: tuple[TBandMatch, ...]
    from_cache: bool = False
    warning_message: str = ""
    source_label: str = ""
    data_date: str = ""


def default_tv_cache_dir() -> Path:
    from pedestal_rf.platform_utils import get_app_data_dir

    return get_app_data_dir() / "tv_cache"


def normalize_zip_code(zip_code: str) -> str:
    """Validate and normalize a 5-digit US ZIP code."""
    cleaned = zip_code.strip().split("-", 1)[0]
    if not re.fullmatch(r"\d{5}", cleaned):
        raise OverlayLookupError(f"Invalid US ZIP code: {zip_code!r} (expected 5 digits, e.g. 10001).")
    return cleaned


def _decimal_to_dms(value: float) -> tuple[int, int, float]:
    abs_val = abs(value)
    deg = int(math.floor(abs_val))
    rem = (abs_val - deg) * 60.0
    minutes = int(math.floor(rem))
    sec = round((rem - minutes) * 60.0, 2)
    if sec >= 60.0:
        sec = 0.0
        minutes += 1
    if minutes >= 60:
        minutes = 0
        deg += 1
    return deg, minutes, sec


def build_census_zcta_url(zip_code: str) -> str:
    """Build official US Census TIGERweb ZCTA centroid lookup URL (no API key required)."""
    norm = normalize_zip_code(zip_code)
    return (
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/tigerWMS_Current/"
        f"MapServer/2/query?where=ZCTA5%3D%27{norm}%27"
        "&outFields=ZCTA5,BASENAME,CENTLAT,CENTLON&returnGeometry=false&f=json"
    )


def parse_census_zcta_json(raw_bytes: bytes, zip_code: str) -> ZipLocation:
    """Pure parser for US Census TIGERweb ZCTA JSON responses."""
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
        features = data.get("features") or []
        if not features:
            raise OverlayLookupError(f"ZIP code {zip_code} not found in US Census ZCTA database.")
        attrs = features[0].get("attributes") or {}
        return ZipLocation(
            zip_code=normalize_zip_code(zip_code),
            place_name=f"ZIP {normalize_zip_code(zip_code)}",
            state="US",
            latitude=float(attrs["CENTLAT"]),
            longitude=float(attrs["CENTLON"]),
        )
    except OverlayLookupError:
        raise
    except Exception as exc:
        raise OverlayLookupError(f"Failed to parse Census ZCTA response for {zip_code}: {exc}") from exc


def build_fcc_tvq_url(latitude: float, longitude: float, radius_miles: float) -> str:
    """Build the official FCC TV Query pipe-delimited URL (`list=4`, `status=3` licensed)."""
    dist_km = round(max(1.0, float(radius_miles)) * _KM_PER_MILE, 2)
    dlat, mlat, slat = _decimal_to_dms(latitude)
    dlon, mlon, slon = _decimal_to_dms(longitude)
    ns = "N" if latitude >= 0 else "S"
    ew = "E" if longitude >= 0 else "W"
    return (
        "https://transition.fcc.gov/fcc-bin/tvq"
        f"?list=4&dist={dist_km}"
        f"&dlat2={dlat}&mlat2={mlat}&slat2={slat}&ns={ns}"
        f"&dlon2={dlon}&mlon2={mlon}&slon2={slon}&ew={ew}"
        "&status=3"
    )


def parse_zippopotam_json(raw_bytes: bytes, zip_code: str) -> ZipLocation:
    """Pure parser for `api.zippopotam.us/us/{zip}` JSON responses."""
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
        places = data.get("places") or []
        if not places:
            raise OverlayLookupError(f"ZIP code {zip_code} not found.")
        place = places[0]
        return ZipLocation(
            zip_code=normalize_zip_code(zip_code),
            place_name=str(place.get("place name", "")).strip(),
            state=str(place.get("state abbreviation") or place.get("state") or "").strip(),
            latitude=float(place["latitude"]),
            longitude=float(place["longitude"]),
        )
    except OverlayLookupError:
        raise
    except Exception as exc:
        raise OverlayLookupError(f"Failed to parse ZIP geocoding response for {zip_code}: {exc}") from exc


def _extract_float(text: str) -> float | None:
    match = _NUM_RE.search(text)
    return float(match.group(1)) if match else None


def _snippet_200(text: str) -> str:
    """Return first 200 characters compacted onto one readable log line."""
    compact = " ".join(text[:200].split())
    return compact[:200]


def _is_html_response(text: str) -> bool:
    low = text[:4096].lower()
    return any(marker in low for marker in _HTML_MARKERS)


def _is_valid_empty_tvq(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    low = stripped.lower()
    return any(marker in low for marker in _EMPTY_TVQ_MARKERS)


def parse_fcc_tvq_response(
    raw_text: str,
    *,
    max_distance_mi: float | None = None,
    url: str = "",
    http_status: int | str = 200,
) -> list[TvStation]:
    """Pure parser for FCC `tvq?list=4` pipe-delimited text output.

    Verified live column layout (0-indexed after `line.split("|")` where col 0 is empty):
      1: Call sign           3: Service (DTV, DTS, DCA, LPD, LPT, ...)
      4: Physical RF channel 9: Status (LIC)
     10: City               11: State
     14: ERP (e.g. '34. kW')
     28: Distance in km     29: Distance in miles     30: Bearing in deg
     38: Virtual channel (if present)
    """
    if _is_html_response(raw_text):
        snippet = _snippet_200(raw_text)
        logger.warning(
            "FCC TV Query returned HTML/maintenance page: url=%s status=%s body=%r",
            url or "unknown",
            http_status,
            snippet,
        )
        raise OverlayLookupError(
            f"FCC TV Query returned a web/maintenance page instead of station data (HTTP {http_status})."
        )

    seen: dict[tuple[str, int], TvStation] = {}
    pipe_line_count = 0
    saw_valid_pipe_row = False

    for line in raw_text.splitlines():
        if "|" not in line:
            continue
        pipe_line_count += 1
        cols = [c.strip() for c in line.split("|")]
        if len(cols) < 31:
            continue

        call_sign = cols[1]
        service = cols[3].upper()
        rf_ch_str = cols[4]
        status = cols[9].upper()

        if not call_sign or not rf_ch_str.isdigit():
            continue
        saw_valid_pipe_row = True
        if status and status != "LIC":
            continue

        rf_channel = int(rf_ch_str)
        bounds = tv_channel_to_mhz(rf_channel)
        if bounds is None:
            continue

        if service in FULL_POWER_TV_SERVICES:
            is_full_power = True
        elif service in LOW_POWER_TV_SERVICES:
            is_full_power = False
        else:
            is_full_power = False

        # Match distance/bearing by unit suffix first (resilient to minor FCC column shifts)
        dist_mi: float | None = None
        dist_km: float | None = None
        bearing: float | None = None
        for col in cols[26:34]:
            low = col.lower()
            if low.endswith(" mi") and dist_mi is None:
                dist_mi = _extract_float(col)
            elif low.endswith(" km") and dist_km is None:
                dist_km = _extract_float(col)
            elif low.endswith(" deg") and bearing is None:
                bearing = _extract_float(col)

        if dist_mi is None:
            dist_mi = (dist_km / _KM_PER_MILE) if dist_km is not None else (_extract_float(cols[29]) or 0.0)
        if bearing is None:
            bearing = _extract_float(cols[30]) or 0.0

        if max_distance_mi is not None and dist_mi > max_distance_mi + 0.05:
            continue

        erp_kw = _extract_float(cols[14])
        virtual_ch = cols[38] if len(cols) > 38 and cols[38] not in ("", "-") else ""

        station = TvStation(
            call_sign=call_sign,
            rf_channel=rf_channel,
            virtual_channel=virtual_ch,
            service=service,
            is_full_power=is_full_power,
            city=cols[10],
            state=cols[11],
            distance_mi=round(dist_mi, 1),
            bearing_deg=round(bearing, 1),
            erp_kw=erp_kw,
            start_mhz=bounds[0],
            stop_mhz=bounds[1],
        )

        key = (call_sign, rf_channel)
        # Keep the closest transmitter site if a DTS station appears on multiple sites
        if key not in seen or station.distance_mi < seen[key].distance_mi:
            seen[key] = station

    if not saw_valid_pipe_row:
        if pipe_line_count == 0 and _is_valid_empty_tvq(raw_text):
            return []
        snippet = _snippet_200(raw_text)
        logger.warning(
            "FCC TV Query returned malformed/truncated response: url=%s status=%s body=%r",
            url or "unknown",
            http_status,
            snippet,
        )
        raise OverlayLookupError(
            "FCC TV Query returned an incomplete or malformed response."
        )

    stations = list(seen.values())
    stations.sort(key=lambda s: (s.rf_channel, not s.is_full_power, s.distance_mi, s.call_sign))
    return stations


def _build_ssl_context() -> ssl.SSLContext:
    """Create a TLS context that works cleanly in both source and frozen bundles."""
    ctx = ssl.create_default_context()
    try:
        import certifi  # type: ignore[import-not-found]

        ctx.load_verify_locations(cafile=certifi.where())
        return ctx
    except Exception:
        pass
    if sys.platform == "darwin":
        for ca_path in ("/etc/ssl/cert.pem", "/private/etc/ssl/cert.pem"):
            if Path(ca_path).is_file():
                try:
                    ctx.load_verify_locations(cafile=ca_path)
                    break
                except Exception:
                    pass
    return ctx


def _http_get_with_status(
    url: str,
    timeout_s: float = 25.0,
    *,
    label: str = "HTTP request",
) -> tuple[bytes, int]:
    req = Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "text/plain,application/json,*/*",
        },
    )
    try:
        with urlopen(req, timeout=timeout_s, context=_build_ssl_context()) as resp:
            status = int(getattr(resp, "status", resp.getcode() or 200))
            return resp.read(), status
    except HTTPError as exc:
        body_snippet = ""
        try:
            body_snippet = _snippet_200(exc.read(200).decode("utf-8", errors="replace"))
        except Exception:
            pass
        logger.warning(
            "%s failed: url=%s status=%s body=%r",
            label,
            url,
            exc.code,
            body_snippet,
        )
        if exc.code == 404:
            raise OverlayLookupError(f"{label}: not found (HTTP 404).") from exc
        raise OverlayLookupError(f"{label}: HTTP {exc.code} ({exc.reason}).") from exc
    except (URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        logger.warning(
            "%s failed: url=%s status=N/A body=%r",
            label,
            url,
            _snippet_200(str(reason)),
        )
        raise OverlayLookupError(f"{label}: network/SSL error ({reason}).") from exc


def _http_get(url: str, timeout_s: float = 25.0, *, label: str = "HTTP request") -> bytes:
    body, _status = _http_get_with_status(url, timeout_s=timeout_s, label=label)
    return body


def _cache_file_for(cache_dir: Path, zip_code: str, radius_miles: float) -> Path:
    r_tag = int(round(radius_miles))
    return cache_dir / f"zip_{zip_code}_r{r_tag}mi.json"


def _parse_utc_datetime(value: str) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_cache_date(fetched_at_utc: str) -> str:
    dt = _parse_utc_datetime(fetched_at_utc)
    if dt is None:
        return "unknown date"
    return dt.strftime("%Y-%m-%d")


def _load_cached_result(
    cache_path: Path,
    radius_mi: float,
    max_cache_age_days: int,
    now_dt: datetime,
) -> tuple[LocalRfLookupResult, bool] | None:
    if not cache_path.exists():
        return None
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        loc = ZipLocation.from_dict(cached["location"])
        stations = tuple(TvStation.from_dict(s) for s in cached.get("stations", []))
        # Ignore legacy poisoned 0-station entries that were cached before valid_tvq existed.
        if not stations and cached.get("valid_tvq") is not True:
            return None
        fetched_at = str(cached.get("fetched_at_utc", ""))
        fetched_dt = _parse_utc_datetime(fetched_at)
        is_fresh = bool(
            fetched_dt is not None
            and (now_dt - fetched_dt) <= timedelta(days=max(0, int(max_cache_age_days)))
        )
        tband = tuple(find_tband_warnings(loc.latitude, loc.longitude, radius_miles=50.0))
        result = LocalRfLookupResult(
            location=loc,
            radius_miles=radius_mi,
            fetched_at_utc=fetched_at,
            stations=stations,
            tband_matches=tband,
            from_cache=True,
        )
        return result, is_fresh
    except Exception:
        return None


def _lms_cache_path(cache_dir: Path) -> Path:
    return cache_dir / "lms_tv_stations.json.gz"


def _lms_meta_path(cache_dir: Path) -> Path:
    return cache_dir / "lms_tv_stations.meta.json"


def _load_cached_lms_dataset(cache_dir: Path) -> tuple[LmsDataset, datetime | None] | None:
    ds_path = _lms_cache_path(cache_dir)
    if not ds_path.exists():
        return None
    try:
        ds = parse_lms_dataset_bytes(ds_path.read_bytes())
    except Exception as exc:
        logger.warning("Ignoring invalid cached LMS dataset %s: %s", ds_path, exc)
        return None
    downloaded_dt: datetime | None = None
    meta_path = _lms_meta_path(cache_dir)
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            downloaded_dt = _parse_utc_datetime(str(meta.get("downloaded_at_utc", "")))
        except Exception:
            downloaded_dt = None
    if downloaded_dt is None:
        downloaded_dt = _parse_utc_datetime(ds.generated_at_utc)
    return ds, downloaded_dt


def _load_or_refresh_lms_dataset(
    cache_dir: Path,
    *,
    force_refresh: bool,
    now_dt: datetime,
    lms_url: str | None,
    lms_refresh_days: int,
    lms_max_age_days: int,
    fetch_fn: Callable[[str, str], tuple[bytes, int]],
) -> tuple[LmsDataset | None, bool, bool]:
    """Return `(dataset, is_fresh_under_max_age, from_cache)`.

    Never raises on LMS download errors so the lookup cleanly falls through to TV Query.
    """
    cached = _load_cached_lms_dataset(cache_dir)
    cached_ds: LmsDataset | None = cached[0] if cached is not None else None
    downloaded_dt: datetime | None = cached[1] if cached is not None else None

    needs_download = bool(
        lms_url
        and (
            force_refresh
            or cached_ds is None
            or downloaded_dt is None
            or (now_dt - downloaded_dt) > timedelta(days=max(0, int(lms_refresh_days)))
        )
    )

    if needs_download and lms_url:
        try:
            raw_bytes, _status = fetch_fn(lms_url, "FCC LMS dataset")
            fresh_ds = parse_lms_dataset_bytes(raw_bytes)
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                _lms_cache_path(cache_dir).write_bytes(raw_bytes)
                _lms_meta_path(cache_dir).write_text(
                    dumps_json(
                        {
                            "schema_version": 1,
                            "downloaded_at_utc": now_dt.isoformat(),
                            "source_date": fresh_ds.source_date,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            except OSError:
                pass
            is_fresh = is_lms_source_date_fresh(
                fresh_ds.source_date, max_age_days=lms_max_age_days, now_utc=now_dt
            )
            return fresh_ds, is_fresh, False
        except Exception as exc:
            logger.info("LMS TV dataset unavailable (%s); falling through to next source.", exc)

    if cached_ds is None:
        return None, False, False

    is_fresh = is_lms_source_date_fresh(
        cached_ds.source_date, max_age_days=lms_max_age_days, now_utc=now_dt
    )
    return cached_ds, is_fresh, True


def lookup_local_rf(
    zip_code: str,
    *,
    radius_miles: float = 50.0,
    force_refresh: bool = False,
    cache_dir: Path | None = None,
    http_getter: Callable[[str], bytes] | None = None,
    max_cache_age_days: int = TV_CACHE_MAX_AGE_DAYS,
    now_utc: datetime | None = None,
    lms_url: str | None = LMS_DATASET_URL,
    lms_max_age_days: int = LMS_MAX_AGE_DAYS,
    lms_refresh_days: int = LMS_REFRESH_DAYS,
) -> LocalRfLookupResult:
    """Resolve a US ZIP code and return local TV stations + offline T-Band warnings.

    Source order:
      1. FCC LMS dataset (if present and `source_date` is under 30 days old).
      2. Live FCC TV Query (or fresh <30d ZIP TVQ cache when not force-refreshing).
      3. Last-good cached data (most recent valid LMS or TV Query cache).
    """
    norm_zip = normalize_zip_code(zip_code)
    radius_mi = max(5.0, min(150.0, float(radius_miles)))
    c_dir = cache_dir if cache_dir is not None else default_tv_cache_dir()
    cache_path = _cache_file_for(c_dir, norm_zip, radius_mi)
    now_dt = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)

    tvq_cached_entry = _load_cached_result(cache_path, radius_mi, max_cache_age_days, now_dt)
    tvq_cached_result: LocalRfLookupResult | None = (
        tvq_cached_entry[0] if tvq_cached_entry is not None else None
    )
    tvq_cache_fresh = bool(tvq_cached_entry[1]) if tvq_cached_entry is not None else False

    def _fetch(url: str, label: str) -> tuple[bytes, int]:
        if http_getter is not None:
            try:
                return http_getter(url), 200
            except OverlayLookupError as exc:
                logger.warning(
                    "%s failed: url=%s status=N/A body=%r",
                    label,
                    url,
                    _snippet_200(str(exc)),
                )
                raise
        return _http_get_with_status(url, label=label)

    # 1. Resolve ZIP -> lat/lon (reuse cached location if geocoding fails offline)
    location: ZipLocation | None = None
    if not force_refresh and tvq_cached_result is not None and tvq_cache_fresh and not lms_url:
        # Preserve pure TVQ offline cache hit when LMS is explicitly disabled
        cached_date = _format_cache_date(tvq_cached_result.fetched_at_utc)
        return LocalRfLookupResult(
            location=tvq_cached_result.location,
            radius_miles=radius_mi,
            fetched_at_utc=tvq_cached_result.fetched_at_utc,
            stations=tvq_cached_result.stations,
            tband_matches=tvq_cached_result.tband_matches,
            from_cache=True,
            source_label=f"FCC TV Query (cached, {cached_date})",
            data_date=cached_date,
        )

    zip_url = f"https://api.zippopotam.us/us/{norm_zip}"
    try:
        zip_bytes, _zip_status = _fetch(zip_url, f"ZIP {norm_zip} lookup")
        location = parse_zippopotam_json(zip_bytes, norm_zip)
    except OverlayLookupError as primary_exc:
        try:
            census_bytes, _census_status = _fetch(
                build_census_zcta_url(norm_zip),
                f"Census ZIP {norm_zip} fallback",
            )
            location = parse_census_zcta_json(census_bytes, norm_zip)
        except OverlayLookupError as fallback_exc:
            if tvq_cached_result is not None:
                location = tvq_cached_result.location
            else:
                raise OverlayLookupError(
                    f"Could not resolve ZIP {norm_zip}. Primary: {primary_exc} Fallback: {fallback_exc}"
                ) from fallback_exc

    # 2. Check 11 US T-Band Public Safety LMR metro areas (50-mile radius, always offline)
    tband = tuple(find_tband_warnings(location.latitude, location.longitude, radius_miles=50.0))

    # 3. Source 1: FCC LMS dataset (download/refresh weekly; use if source_date < 30 days old)
    lms_ds, lms_is_fresh, lms_from_cache = _load_or_refresh_lms_dataset(
        c_dir,
        force_refresh=force_refresh,
        now_dt=now_dt,
        lms_url=lms_url,
        lms_refresh_days=lms_refresh_days,
        lms_max_age_days=lms_max_age_days,
        fetch_fn=_fetch,
    )
    if lms_ds is not None and lms_is_fresh:
        lms_stations = tuple(
            query_lms_stations(lms_ds, location.latitude, location.longitude, radius_mi)
        )
        return LocalRfLookupResult(
            location=location,
            radius_miles=radius_mi,
            fetched_at_utc=lms_ds.generated_at_utc or lms_ds.source_date,
            stations=lms_stations,
            tband_matches=tband,
            from_cache=lms_from_cache,
            source_label=f"FCC LMS, {lms_ds.source_date}",
            data_date=lms_ds.source_date,
        )

    # 4. Source 2: Live FCC TV Query (or fresh TVQ cache when not force-refreshing)
    if not force_refresh and tvq_cached_result is not None and tvq_cache_fresh:
        cached_date = _format_cache_date(tvq_cached_result.fetched_at_utc)
        return LocalRfLookupResult(
            location=location,
            radius_miles=radius_mi,
            fetched_at_utc=tvq_cached_result.fetched_at_utc,
            stations=tvq_cached_result.stations,
            tband_matches=tband,
            from_cache=True,
            source_label=f"FCC TV Query (cached, {cached_date})",
            data_date=cached_date,
        )

    tvq_url = build_fcc_tvq_url(location.latitude, location.longitude, radius_mi)
    try:
        tvq_bytes, tvq_status = _fetch(tvq_url, "FCC TV Query")
        tvq_text = tvq_bytes.decode("utf-8", errors="replace")
        stations = tuple(
            parse_fcc_tvq_response(
                tvq_text,
                max_distance_mi=radius_mi,
                url=tvq_url,
                http_status=tvq_status,
            )
        )
        fetched_at = now_dt.isoformat()
        data_date = now_dt.strftime("%Y-%m-%d")
        try:
            c_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema_version": 1,
                "fetched_at_utc": fetched_at,
                "radius_miles": radius_mi,
                "valid_tvq": True,
                "location": location.to_dict(),
                "stations": [s.to_dict() for s in stations],
            }
            cache_path.write_text(dumps_json(payload, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
        return LocalRfLookupResult(
            location=location,
            radius_miles=radius_mi,
            fetched_at_utc=fetched_at,
            stations=stations,
            tband_matches=tband,
            from_cache=False,
            source_label="FCC TV Query (live)",
            data_date=data_date,
        )
    except OverlayLookupError:
        pass

    # 5. Source 3: Last-good cache (pick most recent valid cache between LMS and TV Query)
    candidates: list[tuple[str, LocalRfLookupResult]] = []
    if lms_ds is not None:
        lms_date = lms_ds.source_date
        lms_stations = tuple(
            query_lms_stations(lms_ds, location.latitude, location.longitude, radius_mi)
        )
        candidates.append(
            (
                lms_date,
                LocalRfLookupResult(
                    location=location,
                    radius_miles=radius_mi,
                    fetched_at_utc=lms_ds.generated_at_utc or lms_date,
                    stations=lms_stations,
                    tband_matches=tband,
                    from_cache=True,
                    warning_message=f"TV data from {lms_date}; FCC lookup currently unavailable.",
                    source_label=f"FCC LMS (cached, {lms_date})",
                    data_date=lms_date,
                ),
            )
        )
    if tvq_cached_result is not None:
        tvq_date = _format_cache_date(tvq_cached_result.fetched_at_utc)
        sort_key = tvq_date if tvq_date != "unknown date" else "0000-00-00"
        candidates.append(
            (
                sort_key,
                LocalRfLookupResult(
                    location=tvq_cached_result.location,
                    radius_miles=radius_mi,
                    fetched_at_utc=tvq_cached_result.fetched_at_utc,
                    stations=tvq_cached_result.stations,
                    tband_matches=tband,
                    from_cache=True,
                    warning_message=f"TV data from {tvq_date}; FCC lookup currently unavailable.",
                    source_label=f"FCC TV Query (cached, {tvq_date})",
                    data_date=tvq_date,
                ),
            )
        )

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

    return LocalRfLookupResult(
        location=location,
        radius_miles=radius_mi,
        fetched_at_utc="",
        stations=(),
        tband_matches=tband,
        from_cache=False,
        warning_message="FCC lookup currently unavailable. T-Band warnings loaded; try again later.",
        source_label="Unavailable (T-Band only)",
        data_date="",
    )
