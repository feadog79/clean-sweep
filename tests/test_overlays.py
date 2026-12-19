"""Unit tests for US spectrum bands, 47 CFR § 90.303 T-Band warnings, and FCC TV lookup."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from clean_sweep.channel_plans import ChannelGrid
from clean_sweep.devices.segmented import detect_occupied_tv_channels, tv_channels_from_grids
from clean_sweep.models import Sweep, SweepSettings
from clean_sweep.overlays import (
    US_SPECTRUM_BANDS,
    US_TBAND_METROS,
    BandCategory,
    OverlayLookupError,
    find_tband_warnings,
    lookup_local_rf,
    parse_fcc_tvq_response,
    parse_zippopotam_json,
    tv_channel_to_mhz,
)
from clean_sweep.overlays.fcc_tv import TV_CACHE_MAX_AGE_DAYS, _cache_file_for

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

    # First lookup hits HTTP and writes cache
    r1 = lookup_local_rf("10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get)
    assert not r1.from_cache
    assert len(calls) == 2
    assert r1.location.place_name == "New York City"
    assert len(r1.stations) == 5
    assert r1.tband_matches[0].metro.short_name == "NYC"

    # Second lookup loads cleanly from disk with zero network requests
    r2 = lookup_local_rf("10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get)
    assert r2.from_cache
    assert len(calls) == 2  # No additional HTTP calls!
    assert len(r2.stations) == 5

    # Invalid ZIP raises clean error
    with pytest.raises(OverlayLookupError):
        lookup_local_rf("abc", cache_dir=tmp_path, http_getter=fake_get)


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

    res = lookup_local_rf("10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get)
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
    with caplog.at_level(logging.WARNING, logger="clean_sweep.overlays.fcc_tv"):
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
    res = lookup_local_rf("10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get)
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

    res = lookup_local_rf("10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get)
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

    r1 = lookup_local_rf("10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get)
    assert r1.stations == ()
    assert r1.warning_message == ""
    assert not r1.from_cache
    cache_path = _cache_file_for(tmp_path, "10001", 50.0)
    assert cache_path.exists()
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert payload["valid_tvq"] is True

    # Second call uses cached valid empty result with no HTTP calls
    r2 = lookup_local_rf("10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get)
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
        "10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=fake_get, now_utc=now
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
        "10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=good_get, now_utc=t0
    )
    assert not r1.from_cache
    assert len(calls) == 2

    # 20 days later -> still fresh
    t_fresh = t0 + timedelta(days=TV_CACHE_MAX_AGE_DAYS - 10)
    r2 = lookup_local_rf(
        "10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=good_get, now_utc=t_fresh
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
        "10001", radius_miles=50.0, cache_dir=tmp_path, http_getter=failing_fcc_get, now_utc=t_stale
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


def test_main_window_detected_tv_overlay_toggle_and_labels(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from clean_sweep.gui.main_window import MainWindow
    from clean_sweep.presets import PresetStore

    app = QApplication.instance() or QApplication([])
    win = MainWindow(preset_store=PresetStore(tmp_path / "presets.json"))
    try:
        assert "FCC TV database (may be out of date)" in win._chk_tv_overlay.text()
        assert "TV channels detected in this scan" in win._chk_detected_tv.text()
        assert win._chk_detected_tv.isChecked()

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
