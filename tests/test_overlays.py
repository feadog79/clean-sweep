"""Unit tests for US spectrum bands, 47 CFR § 90.303 T-Band warnings, and FCC TV lookup."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from pedestal_rf.channel_plans import ChannelGrid
from pedestal_rf.devices.segmented import detect_occupied_tv_channels, tv_channels_from_grids
from pedestal_rf.models import Sweep, SweepSettings
from pedestal_rf.overlays import (
    LMS_DATASET_SCHEMA_VERSION,
    US_SPECTRUM_BANDS,
    US_TBAND_METROS,
    BandCategory,
    LmsDataset,
    LmsStationRecord,
    OverlayLookupError,
    TvStation,
    build_lms_dataset_from_tables,
    find_tband_warnings,
    initial_bearing_deg,
    lookup_local_rf,
    parse_fcc_tvq_response,
    parse_lms_dataset_bytes,
    parse_lms_page_links,
    parse_zippopotam_json,
    query_lms_stations,
    serialize_lms_dataset_gz,
    tv_channel_to_mhz,
)
from pedestal_rf.overlays.fcc_tv import TV_CACHE_MAX_AGE_DAYS, _cache_file_for, _lms_cache_path, _lms_meta_path

# Real pipe-delimited sample rows captured from transition.fcc.gov/fcc-bin/tvq?list=4
SAMPLE_FCC_TVQ = """\
|WABC-TV     |-         |DTV|7   |ND  |-                   |1  |-  |LIC    |NEW YORK                 |NY |US |             0000227428|34.    kW |-         |405.0   |-       |1328       |N |40 |44 |54.0  |W |73  |59 |9.0   |WABC TELEVISION (NEW YORK), LLC                                             |   0.28 km |   0.17 mi |   228.65 deg |418.5  m|          |-         |-         |1007048   |403.    |227428    |7  |aaa|bbb|
|WMBC-TV     |-         |DTV|18  |DA  |-                   |1  |-  |LIC    |NEWTON                   |NJ |US |             0000196946|250.   kW |-         |520.0   |-       |43952      |N |40 |42 |46.8  |W |74  |0  |47.3  |MOUNTAIN BROADCASTING CORPORATION                                           |   4.82 km |   2.99 mi |   211.41 deg |530.4  m|          |-         |0.        |1263701   |526.1   |196946    |63 |ccc|ddd|
|WZME        |-         |DTS|21  |DA  |-                   |1  |2  |LIC    |BRIDGEPORT               |CT |US |             0000212909|210.   kW |-         |428.0   |-       |70493      |N |40 |44 |54.0  |W |73  |59 |9.0   |WZME-TV LLC                                                                 |   0.28 km |   0.17 mi |   228.65 deg |441.   m|          |-         |0.        |1007048   |425.5   |212909    |43 |eee|fff|
|WNYZ-LD     |-         |LPD|28  |ND  |-                   |1  |-  |LIC    |NEW YORK                 |NY |US |             0000111111|15.    kW |-         |200.0   |-       |55555      |N |40 |44 |54.0  |W |73  |59 |9.0   |LOW POWER EXAMPLE LLC                                                       |   5.00 km |   3.11 mi |   180.00 deg |200.0  m|          |-         |-         |1007048   |200.    |111111    |6  |ggg|hhh|
|WCAX-CD     |-         |DCA|31  |DA  |-                   |1  |-  |LIC    |BROOKLYN                 |NY |US |             0000222222|12.    kW |-         |150.0   |-       |66666      |N |40 |40 |00.0  |W |73  |55 |0.0   |CLASS A EXAMPLE LLC                                                         |  12.00 km |   7.46 mi |   140.00 deg |150.0  m|          |-         |-         |1007048   |150.    |222222    |31 |iii|jjj|
|WFAR-TV     |-         |DTV|34  |ND  |-                   |1  |-  |LIC    |FARAWAY                  |PA |US |             0000333333|500.   kW |-         |400.0   |-       |77777      |N |41 |30 |00.0  |W |75  |00 |0.0   |FAR STATION LLC                                                             | 110.00 km |  68.35 mi |   300.00 deg |400.0  m|          |-         |-         |1007048   |400.    |333333    |34 |kkk|lll|
"""

SAMPLE_ZIPPOPOTAM_NYC = json.dumps(
    {
        "country": "United States",
        "post code": "10001",
        "places": [
            {
                "place name": "New York City",
                "longitude": "-73.9967",
                "latitude": "40.7484",
                "state": "New York",
                "state abbreviation": "NY",
            }
        ],
    }
).encode("utf-8")


def test_tv_channel_to_mhz_mapping() -> None:
    assert tv_channel_to_mhz(2) == (54.0, 60.0)
    assert tv_channel_to_mhz(6) == (82.0, 88.0)
    assert tv_channel_to_mhz(7) == (174.0, 180.0)
    assert tv_channel_to_mhz(13) == (210.0, 216.0)
    assert tv_channel_to_mhz(14) == (470.0, 476.0)
    assert tv_channel_to_mhz(36) == (602.0, 608.0)
    # Channel 37 is Radio Astronomy (never TV)
    assert tv_channel_to_mhz(37) is None
    assert tv_channel_to_mhz(1) is None


def test_us_spectrum_bands_cover_normal_and_ultra_ranges() -> None:
    lmr = next(b for b in US_SPECTRUM_BANDS if b.start_mhz == 450.0 and b.stop_mhz == 470.0)
    assert lmr.category == BandCategory.LAND_MOBILE
    assert "Land mobile" in lmr.short_label
    assert any(b.start_mhz == 608.0 and b.stop_mhz == 614.0 for b in US_SPECTRUM_BANDS)
    assert any(b.start_mhz == 1920.0 and b.stop_mhz == 1930.0 for b in US_SPECTRUM_BANDS)
    assert any(b.start_mhz == 2400.0 for b in US_SPECTRUM_BANDS)
    assert any(b.stop_mhz == 5350.0 for b in US_SPECTRUM_BANDS)


def test_tband_11_metros_and_50_mile_detection() -> None:
    assert len(US_TBAND_METROS) == 11

    # Midtown Manhattan -> inside NYC T-Band (Ch 14, 15, 16)
    nyc_matches = find_tband_warnings(40.7484, -73.9967, radius_miles=50.0)
    assert len(nyc_matches) == 1
    assert nyc_matches[0].metro.short_name == "NYC"
    assert nyc_matches[0].metro.channels == (14, 15, 16)
    assert nyc_matches[0].distance_miles < 2.0

    # Philadelphia -> Ch 19, 20
    philly = find_tband_warnings(39.9526, -75.1652, radius_miles=50.0)
    assert philly[0].metro.short_name == "Philly"
    assert philly[0].metro.channels == (19, 20)

    # Los Angeles -> Ch 14, 16, 20
    la = find_tband_warnings(34.0522, -118.2437, radius_miles=50.0)
    assert la[0].metro.short_name == "LA"
    assert la[0].metro.channels == (14, 16, 20)

    # Denver, CO -> not within 50 miles of any of the 11 T-Band metros
    assert find_tband_warnings(39.7392, -104.9903, radius_miles=50.0) == []


def test_parse_fcc_tvq_separates_full_power_and_lptv_and_filters_radius() -> None:
    stations = parse_fcc_tvq_response(SAMPLE_FCC_TVQ, max_distance_mi=50.0)

    # WFAR-TV (68.35 mi) must be filtered out
    calls = {s.call_sign for s in stations}
    assert "WFAR-TV" not in calls
    assert calls == {"WABC-TV", "WMBC-TV", "WZME", "WNYZ-LD", "WCAX-CD"}

    full = [s for s in stations if s.is_full_power]
    lptv = [s for s in stations if not s.is_full_power]
    assert {s.call_sign for s in full} == {"WABC-TV", "WMBC-TV", "WZME"}
    assert {s.call_sign for s in lptv} == {"WNYZ-LD", "WCAX-CD"}

    # Physical RF channel 18 -> 494–500 MHz (even though virtual channel is 63!)
    wmbc = next(s for s in stations if s.call_sign == "WMBC-TV")
    assert wmbc.rf_channel == 18
    assert wmbc.virtual_channel == "63"
    assert (wmbc.start_mhz, wmbc.stop_mhz) == (494.0, 500.0)


def test_lookup_local_rf_caches_to_disk_for_offline_use(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake_get(url: str) -> bytes:
        calls.append(url)
        if "zippopotam" in url:
            return SAMPLE_ZIPPOPOTAM_NYC
        if "fcc-bin/tvq" in url:
            return SAMPLE_FCC_TVQ.encode("utf-8")
        raise AssertionError(f"Unexpected URL: {url}")

    # First lookup hits HTTP and writes cache (LMS explicitly disabled for pure TVQ cache test)
    r1 = lookup_local_rf(
        "10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get, lms_url=None
    )
    assert not r1.from_cache
    assert len(calls) == 2
    assert r1.location.place_name == "New York City"
    assert len(r1.stations) == 5
    assert r1.tband_matches[0].metro.short_name == "NYC"
    assert r1.source_label == "FCC TV Query (live)"

    # Second lookup loads cleanly from disk with zero network requests
    r2 = lookup_local_rf(
        "10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get, lms_url=None
    )
    assert r2.from_cache
    assert len(calls) == 2  # No additional HTTP calls!
    assert len(r2.stations) == 5
    assert r2.source_label.startswith("FCC TV Query (cached,")

    # Invalid ZIP raises clean error
    with pytest.raises(OverlayLookupError):
        lookup_local_rf("abc", cache_dir=tmp_path, http_getter=fake_get, lms_url=None)


def test_parse_zippopotam_json() -> None:
    loc = parse_zippopotam_json(SAMPLE_ZIPPOPOTAM_NYC, "10001")
    assert loc.place_name == "New York City"
    assert loc.state == "NY"
    assert pytest.approx(loc.latitude, abs=1e-4) == 40.7484


def test_census_zcta_fallback_used_when_zippopotam_fails(tmp_path: Path) -> None:
    census_payload = json.dumps(
        {
            "features": [
                {
                    "attributes": {
                        "ZCTA5": "10001",
                        "BASENAME": "10001",
                        "CENTLAT": "+40.7506490",
                        "CENTLON": "-073.9972976",
                    }
                }
            ]
        }
    ).encode("utf-8")

    def fake_get(url: str) -> bytes:
        if "zippopotam" in url:
            raise OverlayLookupError("ZIP lookup: not found (HTTP 404).")
        if "tigerweb.geo.census.gov" in url:
            return census_payload
        if "fcc-bin/tvq" in url:
            return SAMPLE_FCC_TVQ.encode("utf-8")
        raise AssertionError(f"Unexpected URL: {url}")

    res = lookup_local_rf(
        "10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get, lms_url=None
    )
    assert len(res.stations) == 5
    assert res.tband_matches[0].metro.short_name == "NYC"


def test_html_maintenance_page_rejected_logged_and_not_cached(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    html = (
        "<!DOCTYPE html><html><head><title>System Maintenance</title></head>"
        "<body>Our system is undergoing maintenance upgrades. Please check back later.</body></html>"
    )
    tvq_url = "https://transition.fcc.gov/fcc-bin/tvq?list=4&dist=80.47"
    with caplog.at_level(logging.WARNING, logger="pedestal_rf.overlays.fcc_tv"):
        with pytest.raises(OverlayLookupError, match="maintenance"):
            parse_fcc_tvq_response(html, url=tvq_url, http_status=200)

    assert any(
        tvq_url in rec.message and "200" in rec.message and "System Maintenance" in rec.message
        for rec in caplog.records
    )

    def fake_get(url: str) -> bytes:
        if "zippopotam" in url:
            return SAMPLE_ZIPPOPOTAM_NYC
        if "fcc-bin/tvq" in url:
            return html.encode("utf-8")
        raise AssertionError(f"Unexpected URL: {url}")

    # When ZIP resolves but FCC returns HTML, T-Band still loads and nothing is cached
    res = lookup_local_rf(
        "10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get, lms_url=None
    )
    assert res.stations == ()
    assert res.tband_matches[0].metro.short_name == "NYC"
    assert "FCC lookup currently unavailable" in res.warning_message
    assert not _cache_file_for(tmp_path, "10001", 50.0).exists()


def test_truncated_pipe_response_rejected_and_not_cached(tmp_path: Path) -> None:
    truncated = "|WABC-TV | - |DTV|7 |ND"
    with pytest.raises(OverlayLookupError, match="incomplete|malformed"):
        parse_fcc_tvq_response(truncated, url="https://transition.fcc.gov/fcc-bin/tvq", http_status=200)

    def fake_get(url: str) -> bytes:
        if "zippopotam" in url:
            return SAMPLE_ZIPPOPOTAM_NYC
        return truncated.encode("utf-8")

    res = lookup_local_rf(
        "10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get, lms_url=None
    )
    assert res.stations == ()
    assert res.warning_message != ""
    assert not _cache_file_for(tmp_path, "10001", 50.0).exists()


def test_valid_empty_tvq_response_is_cached_with_flag(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake_get(url: str) -> bytes:
        calls.append(url)
        if "zippopotam" in url:
            return SAMPLE_ZIPPOPOTAM_NYC
        return b"No records found for query."

    r1 = lookup_local_rf(
        "10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get, lms_url=None
    )
    assert r1.stations == ()
    assert r1.warning_message == ""
    assert not r1.from_cache
    cache_path = _cache_file_for(tmp_path, "10001", 50.0)
    assert cache_path.exists()
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert payload["valid_tvq"] is True

    # Second call uses cached valid empty result with no HTTP calls
    r2 = lookup_local_rf(
        "10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get, lms_url=None
    )
    assert r2.from_cache
    assert r2.stations == ()
    assert len(calls) == 2


def test_poisoned_legacy_empty_cache_is_ignored_and_refreshed(tmp_path: Path) -> None:
    cache_path = _cache_file_for(tmp_path, "10001", 50.0)
    now = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    legacy_payload = {
        "schema_version": 1,
        "fetched_at_utc": now.isoformat(),
        "radius_miles": 50.0,
        "location": {
            "zip_code": "10001",
            "place_name": "New York City",
            "state": "NY",
            "latitude": 40.7484,
            "longitude": -73.9967,
        },
        "stations": [],
    }
    cache_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    def fake_get(url: str) -> bytes:
        if "zippopotam" in url:
            return SAMPLE_ZIPPOPOTAM_NYC
        return SAMPLE_FCC_TVQ.encode("utf-8")

    res = lookup_local_rf(
        "10001",
        radius_miles=50.0,
        cache_dir=tmp_path,
        http_getter=fake_get,
        now_utc=now,
        lms_url=None,
    )
    assert not res.from_cache
    assert len(res.stations) == 5
    refreshed = json.loads(cache_path.read_text(encoding="utf-8"))
    assert refreshed["valid_tvq"] is True


def test_cache_freshness_30_days_and_stale_fallback(tmp_path: Path) -> None:
    t0 = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
    calls: list[str] = []

    def good_get(url: str) -> bytes:
        calls.append(url)
        if "zippopotam" in url:
            return SAMPLE_ZIPPOPOTAM_NYC
        return SAMPLE_FCC_TVQ.encode("utf-8")

    r1 = lookup_local_rf(
        "10001",
        radius_miles=50.0,
        cache_dir=tmp_path,
        http_getter=good_get,
        now_utc=t0,
        lms_url=None,
    )
    assert not r1.from_cache
    assert len(calls) == 2

    # 20 days later -> still fresh
    t_fresh = t0 + timedelta(days=TV_CACHE_MAX_AGE_DAYS - 10)
    r2 = lookup_local_rf(
        "10001",
        radius_miles=50.0,
        cache_dir=tmp_path,
        http_getter=good_get,
        now_utc=t_fresh,
        lms_url=None,
    )
    assert r2.from_cache
    assert r2.warning_message == ""
    assert len(calls) == 2

    # 31 days later -> refresh attempted; FCC returns maintenance page -> keep stale data
    t_stale = t0 + timedelta(days=TV_CACHE_MAX_AGE_DAYS + 1)

    def failing_fcc_get(url: str) -> bytes:
        calls.append(url)
        if "zippopotam" in url:
            return SAMPLE_ZIPPOPOTAM_NYC
        return b"<html><body>maintenance</body></html>"

    r3 = lookup_local_rf(
        "10001",
        radius_miles=50.0,
        cache_dir=tmp_path,
        http_getter=failing_fcc_get,
        now_utc=t_stale,
        lms_url=None,
    )
    assert r3.from_cache
    assert len(r3.stations) == 5
    assert r3.warning_message == "TV data from 2026-11-01; FCC lookup currently unavailable."


def test_tv_channels_from_grids_uses_width_mhz_and_detects_uhf_fixture() -> None:
    grid = ChannelGrid(start_mhz=470.0, stop_mhz=608.0, width_mhz=6.0, first_channel=14, label_prefix="TV")
    channels = tv_channels_from_grids([grid])
    assert len(channels) == 23
    assert channels[0] == (470.0, 476.0)
    assert channels[-1] == (602.0, 608.0)

    # Also verify non-6 MHz grids honor width_mhz
    custom = ChannelGrid(start_mhz=100.0, stop_mhz=110.0, width_mhz=2.0, first_channel=1, label_prefix="CH")
    assert len(tv_channels_from_grids([custom])) == 5

    fixture = Path(__file__).parent / "fixtures" / "uhf_scan_A.csv"
    rows = np.loadtxt(fixture, delimiter=",")
    freqs_hz = rows[:, 0] * 1e6
    amps_dbm = rows[:, 1]
    occupied = detect_occupied_tv_channels(freqs_hz, amps_dbm, channels)
    assert len(occupied) >= 1


def test_main_window_detected_tv_overlay_toggle_and_labels(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from PySide6.QtWidgets import QApplication

    from pedestal_rf.gui.main_window import MainWindow
    from pedestal_rf.overlays.fcc_tv import LocalRfLookupResult, ZipLocation
    from pedestal_rf.presets import PresetStore

    app = QApplication.instance() or QApplication([])
    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        assert win._chk_tv_overlay.text() == "FCC TV database"
        assert "may be out of date" not in win._chk_tv_overlay.text()
        assert "TV channels detected in this scan" in win._chk_detected_tv.text()
        assert win._chk_detected_tv.isChecked()

        # Verify Overlays popover displays active source and logs once per session
        loc = ZipLocation("15213", "Pittsburgh", "PA", 40.442, -79.956)
        res_lms = LocalRfLookupResult(
            location=loc,
            radius_miles=50.0,
            fetched_at_utc="2026-12-19T12:00:00+00:00",
            stations=(),
            tband_matches=(),
            from_cache=False,
            source_label="FCC LMS, 2026-12-19",
            data_date="2026-12-19",
        )
        with caplog.at_level(logging.INFO, logger="pedestal_rf.gui.main_window"):
            win.apply_overlay_result(res_lms)
            win.apply_overlay_result(res_lms)
        assert "Source: FCC LMS, 2026-12-19" in win._overlay_status_text.toPlainText()
        source_logs = [r for r in caplog.records if "Active TV data source:" in r.message]
        assert len(source_logs) == 1

        fixture = Path(__file__).parent / "fixtures" / "uhf_scan_A.csv"
        rows = np.loadtxt(fixture, delimiter=",")
        freqs_hz = rows[:, 0] * 1e6
        amps_dbm = rows[:, 1]
        sweep = Sweep(
            timestamp=100.0,
            frequencies_hz=freqs_hz,
            amplitudes_dbm=amps_dbm,
            device_id="sim-test",
            firmware_version="sim",
            settings=SweepSettings(
                start_hz=int(freqs_hz[0]),
                stop_hz=int(freqs_hz[-1]),
                points=int(freqs_hz.size),
                rbw_khz=100.0,
                lna=False,
                attenuation_db=0,
            ),
        )
        win._on_sweep_received(sweep)
        assert len(win._spectrum_widget._detected_tv_channels) >= 1
        app.processEvents()
    finally:
        win.close()


# ------------------------------------------------------------------ FCC LMS Dataset Tests


def test_parse_lms_page_links_extracts_latest_date_and_all_7_tables() -> None:
    sample_html = "\n".join(
        f'<a href="/dataentry/api/download/dbfile/12-18-2026/{t}.zip">{t}.zip</a>'
        for t in (
            "facility",
            "license_filing_version",
            "application",
            "application_facility",
            "app_location",
            "app_antenna",
            "app_antenna_frequency",
        )
    ) + "\n" + "\n".join(
        f'<a href="/dataentry/api/download/dbfile/12-19-2026/{t}.zip">{t}.zip</a>'
        for t in (
            "facility",
            "license_filing_version",
            "application",
            "application_facility",
            "app_location",
            "app_antenna",
            "app_antenna_frequency",
        )
    )
    iso_date, links = parse_lms_page_links(sample_html)
    assert iso_date == "2026-12-19"
    assert len(links) == 7
    assert links["facility"].endswith("/12-19-2026/facility.zip")


def test_build_lms_dataset_joins_lic_silent_cp_and_excludes_invalid() -> None:
    tables = {
        "facility": [
            # Active DTV LICEN (KDKA-TV Ch 25)
            {
                "active_ind": "Y", "facility_id": "25454", "callsign": "KDKA-TV",
                "service_code": "DTV", "facility_status": "LICEN", "channel": "25",
                "tv_virtual_channel": "2", "community_served_city": "PITTSBURGH",
                "community_served_state": "PA", "license_filing_id": "lf-kdka",
                "latest_filing_version_id": "fv-kdka",
            },
            # Licensed & Silent station (LICSL)
            {
                "active_ind": "Y", "facility_id": "99001", "callsign": "WSIL-LD",
                "service_code": "LPD", "facility_status": "LICSL", "channel": "30",
                "tv_virtual_channel": "30", "community_served_city": "PITTSBURGH",
                "community_served_state": "PA", "license_filing_id": "lf-sil",
                "latest_filing_version_id": "fv-sil",
            },
            # Cancelled station (must be excluded)
            {
                "active_ind": "Y", "facility_id": "99002", "callsign": "DEAD-TV",
                "service_code": "DTV", "facility_status": "LICAN", "channel": "19",
                "tv_virtual_channel": "19", "community_served_city": "PITTSBURGH",
                "community_served_state": "PA", "license_filing_id": "lf-dead",
                "latest_filing_version_id": "fv-dead",
            },
            # Auxiliary DTX service (must be excluded)
            {
                "active_ind": "Y", "facility_id": "99003", "callsign": "AUX-TX",
                "service_code": "DTX", "facility_status": "LICEN", "channel": "22",
                "tv_virtual_channel": "", "community_served_city": "PITTSBURGH",
                "community_served_state": "PA", "license_filing_id": "lf-aux",
                "latest_filing_version_id": "fv-aux",
            },
        ],
        "license_filing_version": [
            # Active unexpired CP for KDKA-TV moving to RF 24
            {
                "active_ind": "Y", "license_filing_id": "lf-kdka",
                "filing_version_id": "fv-kdka-cp", "auth_type_code": "C",
                "current_status_code": "GRA", "service_code": "DTV",
                "status_date": "2026-12-01",
            },
            # Expired CP for WSIL-LD (must be excluded)
            {
                "active_ind": "Y", "license_filing_id": "lf-sil",
                "filing_version_id": "fv-sil-cp-old", "auth_type_code": "C",
                "current_status_code": "GRA", "service_code": "LPD",
                "status_date": "2020-01-01",
            },
        ],
        "application": [
            {"aapp_application_id": "fv-kdka-cp", "aapp_expiration_date": "2028-01-01", "cancellation_date": ""},
            {"aapp_application_id": "fv-sil-cp-old", "aapp_expiration_date": "2022-01-01", "cancellation_date": ""},
        ],
        "application_facility": [
            {"active_ind": "Y", "afac_application_id": "fv-kdka-cp", "afac_channel": "24", "afac_tv_virtual_channel": "2"},
        ],
        "app_location": [
            {
                "aloc_active_ind": "Y", "aloc_aapp_application_id": "fv-kdka",
                "aloc_loc_record_id": "loc-kdka", "aloc_dts_reference_location_ind": "N",
                "aloc_lat_deg": "40", "aloc_lat_mm": "29", "aloc_lat_ss": "38.0", "aloc_lat_dir": "N",
                "aloc_long_deg": "80", "aloc_long_mm": "1", "aloc_long_ss": "8.0", "aloc_long_dir": "W",
            },
            # DTS reference point (must be skipped!)
            {
                "aloc_active_ind": "Y", "aloc_aapp_application_id": "fv-kdka",
                "aloc_loc_record_id": "loc-dts-ref", "aloc_dts_reference_location_ind": "Y",
                "aloc_lat_deg": "40", "aloc_lat_mm": "30", "aloc_lat_ss": "0.0", "aloc_lat_dir": "N",
                "aloc_long_deg": "80", "aloc_long_mm": "0", "aloc_long_ss": "0.0", "aloc_long_dir": "W",
            },
            {
                "aloc_active_ind": "Y", "aloc_aapp_application_id": "fv-kdka-cp",
                "aloc_loc_record_id": "loc-kdka-cp", "aloc_dts_reference_location_ind": "N",
                "aloc_lat_deg": "40", "aloc_lat_mm": "29", "aloc_lat_ss": "38.0", "aloc_lat_dir": "N",
                "aloc_long_deg": "80", "aloc_long_mm": "1", "aloc_long_ss": "8.0", "aloc_long_dir": "W",
            },
            {
                "aloc_active_ind": "Y", "aloc_aapp_application_id": "fv-sil",
                "aloc_loc_record_id": "loc-sil", "aloc_dts_reference_location_ind": "N",
                "aloc_lat_deg": "40", "aloc_lat_mm": "26", "aloc_lat_ss": "0.0", "aloc_lat_dir": "N",
                "aloc_long_deg": "79", "aloc_long_mm": "58", "aloc_long_ss": "0.0", "aloc_long_dir": "W",
            },
            {
                "aloc_active_ind": "Y", "aloc_aapp_application_id": "fv-sil-cp-old",
                "aloc_loc_record_id": "loc-sil-old", "aloc_dts_reference_location_ind": "N",
                "aloc_lat_deg": "40", "aloc_lat_mm": "26", "aloc_lat_ss": "0.0", "aloc_lat_dir": "N",
                "aloc_long_deg": "79", "aloc_long_mm": "58", "aloc_long_ss": "0.0", "aloc_long_dir": "W",
            },
        ],
        "app_antenna": [
            {"aant_active_ind": "Y", "aant_aloc_loc_record_id": "loc-kdka", "aant_antenna_record_id": "ant-kdka", "aant_rc_haat": "311.0"},
            {"aant_active_ind": "Y", "aant_aloc_loc_record_id": "loc-dts-ref", "aant_antenna_record_id": "ant-dts-ref", "aant_rc_haat": "100.0"},
            {"aant_active_ind": "Y", "aant_aloc_loc_record_id": "loc-kdka-cp", "aant_antenna_record_id": "ant-kdka-cp", "aant_rc_haat": "320.0"},
            {"aant_active_ind": "Y", "aant_aloc_loc_record_id": "loc-sil", "aant_antenna_record_id": "ant-sil", "aant_rc_haat": "90.0"},
            {"aant_active_ind": "Y", "aant_aloc_loc_record_id": "loc-sil-old", "aant_antenna_record_id": "ant-sil-old", "aant_rc_haat": "80.0"},
        ],
        "app_antenna_frequency": [
            {"aafq_active_ind": "Y", "aafq_aant_antenna_record_id": "ant-kdka", "aafq_channel": "25", "aafq_power_erp_kw": "1000.0"},
            {"aafq_active_ind": "Y", "aafq_aant_antenna_record_id": "ant-dts-ref", "aafq_channel": "25", "aafq_power_erp_kw": "1000.0"},
            {"aafq_active_ind": "Y", "aafq_aant_antenna_record_id": "ant-kdka-cp", "aafq_channel": "24", "aafq_power_erp_kw": "900.0"},
            {"aafq_active_ind": "Y", "aafq_aant_antenna_record_id": "ant-sil", "aafq_channel": "30", "aafq_power_erp_kw": "15.0"},
            {"aafq_active_ind": "Y", "aafq_aant_antenna_record_id": "ant-sil-old", "aafq_channel": "31", "aafq_power_erp_kw": "10.0"},
        ],
    }

    ds = build_lms_dataset_from_tables(tables, source_date="2026-12-19")
    assert ds.schema_version == LMS_DATASET_SCHEMA_VERSION
    assert {(r.call_sign, r.rf_channel, r.status) for r in ds.stations} == {
        ("KDKA-TV", 25, "LIC"),
        ("KDKA-TV", 24, "CP"),
        ("WSIL-LD", 30, "LICSL"),
    }

    # Round-trip gzipped readable JSON
    gz = serialize_lms_dataset_gz(ds)
    assert gz[:2] == b"\x1f\x8b"
    parsed = parse_lms_dataset_bytes(gz)
    assert parsed.source_date == "2026-12-19"
    assert len(parsed.stations) == 3

    # Future schema_version rejected
    from pedestal_rf.models import UnsupportedSchemaVersionError

    bad_json = json.dumps({"schema_version": 99, "source_date": "2026-12-19", "stations": []}).encode("utf-8")
    with pytest.raises(UnsupportedSchemaVersionError, match="newer than supported"):
        parse_lms_dataset_bytes(bad_json)


def test_lms_radius_math_pittsburgh_stations() -> None:
    ds = LmsDataset(
        schema_version=1,
        source="FCC LMS",
        source_date="2026-12-19",
        generated_at_utc="2026-12-19T12:00:00+00:00",
        stations=(
            LmsStationRecord("KDKA-TV", 25454, "DTV", 25, "2", 40.49389, -80.01889, 1000.0, 311.0, "LIC", "PITTSBURGH", "PA"),
            LmsStationRecord("WTAE-TV", 65681, "DTV", 27, "4", 40.28028, -79.80278, 850.0, 269.2, "LIC", "PITTSBURGH", "PA"),
            LmsStationRecord("WPGH-TV", 73875, "DTV", 20, "53", 40.49528, -80.00444, 800.0, 302.8, "LIC", "PITTSBURGH", "PA"),
            # Out of 50 mi radius (Philadelphia)
            LmsStationRecord("WPVI-TV", 8616, "DTV", 6, "6", 40.04194, -75.23972, 30.0, 332.0, "LIC", "PHILADELPHIA", "PA"),
        ),
    )
    hits = query_lms_stations(ds, 40.442, -79.956, 50.0)
    by_call = {s.call_sign: s for s in hits}
    assert set(by_call.keys()) == {"KDKA-TV", "WTAE-TV", "WPGH-TV"}
    assert by_call["KDKA-TV"].rf_channel == 25 and 4.0 <= by_call["KDKA-TV"].distance_mi <= 6.0
    assert by_call["WTAE-TV"].rf_channel == 27 and 12.0 <= by_call["WTAE-TV"].distance_mi <= 16.0
    assert by_call["WPGH-TV"].rf_channel == 20 and 3.5 <= by_call["WPGH-TV"].distance_mi <= 5.5
    assert 0.0 <= initial_bearing_deg(40.442, -79.956, 40.49389, -80.01889) < 360.0


def test_lookup_source_fallback_order_lms_then_tvq_then_cache(tmp_path: Path) -> None:
    zip_pgh = json.dumps(
        {
            "places": [
                {
                    "place name": "Pittsburgh",
                    "state abbreviation": "PA",
                    "latitude": "40.442",
                    "longitude": "-79.956",
                }
            ]
        }
    ).encode("utf-8")
    now = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    lms_url = "https://example.test/tv_stations.json.gz"

    fresh_lms_gz = serialize_lms_dataset_gz(
        LmsDataset(
            schema_version=1,
            source="FCC LMS",
            source_date="2026-12-18",
            generated_at_utc=now.isoformat(),
            stations=(
                LmsStationRecord("KDKA-TV", 25454, "DTV", 25, "2", 40.49389, -80.01889, 1000.0, 311.0, "LIC", "PITTSBURGH", "PA"),
            ),
        )
    )

    # 1. Fresh LMS (<30d) takes priority without calling TV Query
    def get_lms_only(url: str) -> bytes:
        if "zippopotam" in url:
            return zip_pgh
        if url == lms_url:
            return fresh_lms_gz
        raise AssertionError(f"Should not call TV Query when fresh LMS available: {url}")

    r_lms = lookup_local_rf(
        "15213", radius_miles=50.0, cache_dir=tmp_path, http_getter=get_lms_only, now_utc=now, lms_url=lms_url
    )
    assert r_lms.source_label == "FCC LMS, 2026-12-18"
    assert r_lms.data_date == "2026-12-18"
    assert [s.call_sign for s in r_lms.stations] == ["KDKA-TV"]
    assert r_lms.warning_message == ""

    # 2. Missing/unreachable LMS falls through cleanly to live TV Query with no error
    tmp_tvq = tmp_path / "no_lms"

    def get_tvq_fallback(url: str) -> bytes:
        if "zippopotam" in url:
            return zip_pgh
        if url == lms_url:
            raise OverlayLookupError("HTTP 404")
        if "fcc-bin/tvq" in url:
            return SAMPLE_FCC_TVQ.encode("utf-8")
        raise AssertionError(f"Unexpected URL: {url}")

    r_tvq = lookup_local_rf(
        "15213", radius_miles=50.0, cache_dir=tmp_tvq, http_getter=get_tvq_fallback, now_utc=now, lms_url=lms_url
    )
    assert r_tvq.source_label == "FCC TV Query (live)"
    assert r_tvq.warning_message == ""
    assert len(r_tvq.stations) == 5

    # 3. Stale LMS (>30d) + failing live TV Query falls back to last-good cache
    tmp_stale = tmp_path / "stale_both"
    tmp_stale.mkdir()
    stale_lms_gz = serialize_lms_dataset_gz(
        LmsDataset(
            schema_version=1,
            source="FCC LMS",
            source_date="2026-11-01",
            generated_at_utc="2026-11-01T12:00:00+00:00",
            stations=(
                LmsStationRecord("WPGH-TV", 73875, "DTV", 20, "53", 40.49528, -80.00444, 800.0, 302.8, "LIC", "PITTSBURGH", "PA"),
            ),
        )
    )
    _lms_cache_path(tmp_stale).write_bytes(stale_lms_gz)
    _lms_meta_path(tmp_stale).write_text(json.dumps({"downloaded_at_utc": now.isoformat()}))

    def get_tvq_down(url: str) -> bytes:
        if "zippopotam" in url:
            return zip_pgh
        if url == lms_url:
            return stale_lms_gz
        return b"<html><body>maintenance</body></html>"

    r_stale = lookup_local_rf(
        "15213", radius_miles=50.0, cache_dir=tmp_stale, http_getter=get_tvq_down, now_utc=now, lms_url=lms_url
    )
    assert r_stale.from_cache
    assert [s.call_sign for s in r_stale.stations] == ["WPGH-TV"]
    assert r_stale.warning_message == "TV data from 2026-11-01; FCC lookup currently unavailable."


def test_silent_stations_marked_in_overlay_signal_list_and_pdf(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from pedestal_rf.gui.spectrum_widget import SpectrumWaterfallWidget
    from pedestal_rf.report_pdf import export_survey_report_pdf
    from pedestal_rf.signal_list import detect_signals

    _app = QApplication.instance() or QApplication([])
    silent_st = TvStation(
        call_sign="WOLD-TV",
        rf_channel=22,
        virtual_channel="22",
        service="DTV",
        is_full_power=True,
        city="PITTSBURGH",
        state="PA",
        distance_mi=8.0,
        bearing_deg=180.0,
        erp_kw=50.0,
        start_mhz=518.0,
        stop_mhz=524.0,
        facility_id=12345,
        haat_m=150.0,
        status="LICSL",
    )
    assert silent_st.is_silent

    widget = SpectrumWaterfallWidget()
    widget.set_local_tv_stations([silent_st])
    assert widget._tv_visuals[0].label.toPlainText() == "Ch 22 (silent)"
    assert "silent" in widget.describe_overlays_at(521.0)
    widget.close()

    # Quiet spectrum inside Ch 22 (518-524 MHz) still appears as "licensed, silent"
    freqs_hz = np.linspace(500e6, 540e6, 401)
    amps_dbm = np.full_like(freqs_hz, -102.0)
    sw = Sweep(
        timestamp=100.0,
        frequencies_hz=freqs_hz,
        amplitudes_dbm=amps_dbm,
        device_id="test",
        firmware_version="v1",
        settings=SweepSettings(
            start_hz=500_000_000,
            stop_hz=540_000_000,
            points=401,
            rbw_khz=100.0,
            lna=False,
            attenuation_db=0,
        ),
    )
    sigs, _floor = detect_signals([sw], tv_stations=[silent_st])
    assert any("licensed, silent" in s.channel_label and "WOLD-TV" in s.channel_label for s in sigs)

    pdf_res = export_survey_report_pdf(tmp_path / "silent_report.pdf", [sw], tv_stations=[silent_st])
    assert pdf_res.output_path.exists() and pdf_res.output_path.stat().st_size > 1000


def test_release_gate_check_lms_dataset(tmp_path: Path) -> None:
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "packaging" / "check_lms_dataset.py"
    spec = importlib.util.spec_from_file_location("check_lms_dataset", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    now = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    good_gz = serialize_lms_dataset_gz(
        LmsDataset(
            schema_version=1,
            source="FCC LMS",
            source_date="2026-12-15",
            generated_at_utc=now.isoformat(),
            stations=(
                LmsStationRecord("KDKA-TV", 25454, "DTV", 25, "2", 40.49389, -80.01889, 1000.0, 311.0, "LIC", "PITTSBURGH", "PA"),
            ),
        )
    )
    good_path = tmp_path / "good.json.gz"
    good_path.write_bytes(good_gz)
    ok, msg = mod.check_lms_dataset(file_path=good_path, max_age_days=14, now_utc=now)
    assert ok and "2026-12-15" in msg

    stale_gz = serialize_lms_dataset_gz(
        LmsDataset(
            schema_version=1,
            source="FCC LMS",
            source_date="2026-11-20",
            generated_at_utc=now.isoformat(),
            stations=(
                LmsStationRecord("KDKA-TV", 25454, "DTV", 25, "2", 40.49389, -80.01889, 1000.0, 311.0, "LIC", "PITTSBURGH", "PA"),
            ),
        )
    )
    stale_path = tmp_path / "stale.json.gz"
    stale_path.write_bytes(stale_gz)
    ok2, msg2 = mod.check_lms_dataset(file_path=stale_path, max_age_days=14, now_utc=now)
    assert not ok2
    assert mod.REQUIRED_FAILURE_MESSAGE in msg2

    missing_ok, missing_msg = mod.check_lms_dataset(file_path=tmp_path / "nope.json.gz", now_utc=now)
    assert not missing_ok
    assert mod.REQUIRED_FAILURE_MESSAGE in missing_msg

