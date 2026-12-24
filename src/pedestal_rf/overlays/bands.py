"""Static US FCC spectrum band allocations, physical TV channel mapping, and 47 CFR § 90.303 T-Band table.

All data in this module works 100% offline across the full tinySA Ultra+ ZS406 range (0.1–5400 MHz).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class BandCategory(str, Enum):
    """Visual and regulatory category for an RF spectrum allocation band."""

    WIRELESS_SAFE = "wireless_safe"   # Wireless mic safe harbors / guard / duplex gap
    ISM_WIFI = "ism_wifi"             # Unlicensed ISM, DECT, Wi-Fi
    BROADCAST = "broadcast"           # FM / Broadcast TV reference bands
    PROHIBITED = "prohibited"         # Cellular / LTE / 5G / Radio Astronomy Ch 37
    LAND_MOBILE = "land_mobile"       # Licensed Land Mobile Radio / FRS / GMRS (not for mics)
    TBAND = "tband"                   # Public Safety LMR T-Band (47 CFR § 90.303)


@dataclass(frozen=True)
class SpectrumBand:
    """Named FCC spectrum allocation span in MHz."""

    name: str
    short_label: str
    start_mhz: float
    stop_mhz: float
    category: BandCategory
    notes: str = ""


@dataclass(frozen=True)
class TBandMetro:
    """FCC 47 CFR § 90.303 T-Band urbanized area reference center and shared UHF TV channels."""

    name: str
    short_name: str
    latitude: float
    longitude: float
    channels: tuple[int, ...]


@dataclass(frozen=True)
class TBandMatch:
    """Active T-Band Public Safety LMR warning for a location within radius of a T-Band metro."""

    metro: TBandMetro
    distance_miles: float

    @property
    def channel_ranges_mhz(self) -> list[tuple[int, float, float]]:
        out: list[tuple[int, float, float]] = []
        for ch in self.metro.channels:
            bounds = tv_channel_to_mhz(ch)
            if bounds is not None:
                out.append((ch, bounds[0], bounds[1]))
        return out


def tv_channel_to_mhz(channel: int) -> tuple[float, float] | None:
    """Map a US physical RF TV channel (2–36) to its exact 6 MHz (start_mhz, stop_mhz) bounds.

    Returns None for invalid channels or Channel 37 (608–614 MHz Radio Astronomy).
    """
    if 2 <= channel <= 4:
        lo = 54.0 + (channel - 2) * 6.0
        return lo, lo + 6.0
    if 5 <= channel <= 6:
        lo = 76.0 + (channel - 5) * 6.0
        return lo, lo + 6.0
    if 7 <= channel <= 13:
        lo = 174.0 + (channel - 7) * 6.0
        return lo, lo + 6.0
    if 14 <= channel <= 36:
        lo = 470.0 + (channel - 14) * 6.0
        return lo, lo + 6.0
    return None


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in statute miles between two WGS84 lat/lon points."""
    earth_radius_mi = 3958.7613
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * earth_radius_mi * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial compass bearing in degrees [0.0, 360.0) from point 1 to point 2."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    y = math.sin(dlambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


# Authoritative 11 active US T-Band metro areas under 47 CFR § 90.303
# (UHF TV Channels 14–20 shared with Public Safety / Land Mobile Radio within 50 miles)
US_TBAND_METROS: tuple[TBandMetro, ...] = (
    TBandMetro("Boston, MA", "Boston", 42.3567, -71.0569, (14, 16)),
    TBandMetro("Chicago, IL", "Chicago", 41.8744, -87.6394, (14, 15)),
    TBandMetro("Dallas / Fort Worth, TX", "Dallas", 32.7858, -96.7936, (16,)),
    TBandMetro("Houston, TX", "Houston", 29.7572, -95.3603, (17,)),
    TBandMetro("Los Angeles, CA", "LA", 34.0542, -118.2411, (14, 16, 20)),
    TBandMetro("Miami, FL", "Miami", 25.7769, -80.1922, (14,)),
    TBandMetro("New York, NY / NE NJ", "NYC", 40.7517, -73.9942, (14, 15, 16)),
    TBandMetro("Philadelphia, PA", "Philly", 39.9494, -75.1558, (19, 20)),
    TBandMetro("Pittsburgh, PA", "Pittsburgh", 40.4386, -80.0000, (14, 18)),
    TBandMetro("San Francisco / Oakland, CA", "SF", 37.7775, -122.4111, (16, 17)),
    TBandMetro("Washington, DC / MD / VA", "DC", 38.8975, -77.0092, (17, 18)),
)


def find_tband_warnings(
    latitude: float,
    longitude: float,
    radius_miles: float = 50.0,
) -> list[TBandMatch]:
    """Return all US T-Band metro areas whose reference center lies within `radius_miles`."""
    matches: list[TBandMatch] = []
    for metro in US_TBAND_METROS:
        dist = haversine_miles(latitude, longitude, metro.latitude, metro.longitude)
        if dist <= radius_miles:
            matches.append(TBandMatch(metro=metro, distance_miles=round(dist, 1)))
    matches.sort(key=lambda m: m.distance_miles)
    return matches


# US FCC Spectrum Allocation Overlays across the full tinySA Ultra+ ZS406 range (0.1–5400 MHz)
US_SPECTRUM_BANDS: tuple[SpectrumBand, ...] = (
    # VHF Broadcast & Wireless Mic
    SpectrumBand("VHF-Low TV (Ch 2–4)", "VHF-Lo TV", 54.0, 72.0, BandCategory.BROADCAST),
    SpectrumBand("VHF-Low TV (Ch 5–6)", "TV 5–6", 76.0, 88.0, BandCategory.BROADCAST),
    SpectrumBand("FM Broadcast", "FM", 88.0, 108.0, BandCategory.BROADCAST),
    SpectrumBand("VHF-High TV / VHF Mics (Ch 7–13)", "VHF-Hi / Mics", 174.0, 216.0, BandCategory.BROADCAST),
    SpectrumBand(
        "Land Mobile / FRS / GMRS (not for mics)",
        "Land mobile (not for mics)",
        450.0,
        470.0,
        BandCategory.LAND_MOBILE,
        "Licensed UHF Land Mobile Radio (LMR) and FRS/GMRS (not allocated for wireless microphones).",
    ),
    # UHF TV / Wireless Mic Band (470–608 MHz)
    SpectrumBand(
        "UHF TV / Wireless Mic Band (Ch 14–36)",
        "UHF TV/Mics",
        470.0,
        608.0,
        BandCategory.BROADCAST,
        "Primary US UHF wireless microphone spectrum (coordinate around active local TV & T-Band).",
    ),
    # 600 MHz Protected / Cellular / Safe Harbors
    SpectrumBand(
        "Radio Astronomy (Ch 37, Prohibited)",
        "Ch 37 RAS",
        608.0,
        614.0,
        BandCategory.PROHIBITED,
        "Protected Radio Astronomy & Wireless Medical Telemetry. Strictly prohibited for mics.",
    ),
    SpectrumBand(
        "600 MHz Guard Band (Unlicensed Mic Safe Harbor)",
        "600 Guard",
        614.0,
        616.0,
        BandCategory.WIRELESS_SAFE,
        "Unlicensed wireless microphone guard band (max 20 mW).",
    ),
    SpectrumBand(
        "600 MHz Cellular / 5G Downlink (Prohibited)",
        "600 MHz 5G DL",
        617.0,
        652.0,
        BandCategory.PROHIBITED,
        "Licensed 600 MHz cellular/5G service (T-Mobile, etc.). Illegal for wireless mics.",
    ),
    SpectrumBand(
        "600 MHz Duplex Gap (Mic Safe Harbor)",
        "600 Duplex Gap",
        653.0,
        663.0,
        BandCategory.WIRELESS_SAFE,
        "653–657 MHz licensed mics; 657–663 MHz unlicensed mics (max 20 mW).",
    ),
    SpectrumBand(
        "600 MHz Cellular / 5G Uplink (Prohibited)",
        "600 MHz 5G UL",
        663.0,
        698.0,
        BandCategory.PROHIBITED,
        "Licensed 600 MHz cellular/5G uplink. Illegal for wireless mics.",
    ),
    # 700 / 800 MHz Cellular & Public Safety
    SpectrumBand(
        "700 MHz LTE & Public Safety (Prohibited)",
        "700 LTE/PS",
        698.0,
        806.0,
        BandCategory.PROHIBITED,
    ),
    SpectrumBand(
        "800 MHz Public Safety / SMR / Cellular",
        "800 PS/Cell",
        806.0,
        894.0,
        BandCategory.PROHIBITED,
    ),
    # Ultra Mode Bands (> 900 MHz up to 5.4 GHz)
    SpectrumBand("900 MHz ISM (Unlicensed)", "900 ISM", 902.0, 928.0, BandCategory.ISM_WIFI),
    SpectrumBand("941.5–960 MHz STL / Licensed Mic", "941 STL/Mic", 941.5, 960.0, BandCategory.WIRELESS_SAFE),
    SpectrumBand("1.4 GHz Part 74 Licensed Mic", "1.4G Mic", 1435.0, 1525.0, BandCategory.WIRELESS_SAFE),
    SpectrumBand("1.9 GHz UPCS / DECT Intercom", "DECT 1.9G", 1920.0, 1930.0, BandCategory.ISM_WIFI),
    SpectrumBand("2.4 GHz ISM / Wi-Fi", "2.4G Wi-Fi", 2400.0, 2483.5, BandCategory.ISM_WIFI),
    SpectrumBand("5 GHz U-NII-1 Wi-Fi", "5G U-NII-1", 5150.0, 5250.0, BandCategory.ISM_WIFI),
    SpectrumBand("5 GHz U-NII-2A Wi-Fi", "5G U-NII-2A", 5250.0, 5350.0, BandCategory.ISM_WIFI),
)
