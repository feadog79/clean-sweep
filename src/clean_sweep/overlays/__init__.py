"""RF spectrum overlay data: US FCC band allocations, Public Safety T-Band, and local TV stations."""

from clean_sweep.overlays.bands import (
    US_SPECTRUM_BANDS,
    US_TBAND_METROS,
    BandCategory,
    SpectrumBand,
    TBandMatch,
    TBandMetro,
    find_tband_warnings,
    haversine_miles,
    tv_channel_to_mhz,
)
from clean_sweep.overlays.fcc_tv import (
    LocalRfLookupResult,
    OverlayLookupError,
    TvStation,
    ZipLocation,
    lookup_local_rf,
    parse_fcc_tvq_response,
    parse_zippopotam_json,
)

__all__ = [
    "BandCategory",
    "LocalRfLookupResult",
    "OverlayLookupError",
    "SpectrumBand",
    "TBandMatch",
    "TBandMetro",
    "TvStation",
    "US_SPECTRUM_BANDS",
    "US_TBAND_METROS",
    "ZipLocation",
    "find_tband_warnings",
    "haversine_miles",
    "lookup_local_rf",
    "parse_fcc_tvq_response",
    "parse_zippopotam_json",
    "tv_channel_to_mhz",
]
