"""Capability registry and auto-detection for tinySA models (Basic, ZS405, ZS406, ZS407)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from pedestal_rf.models import (
    MAX_SAFE_INPUT_DBM,
    TINYSA_BASIC_MAX_SAFE_INPUT_DBM,
    DeviceCapabilities,
    coerce_enum,
)

if TYPE_CHECKING:
    from pedestal_rf.presets import ScanPreset

TINYSA4_DEFAULT_RBW_KHZ: tuple[float, ...] = (0.2, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 600.0, 850.0)
TINYSA_BASIC_RBW_KHZ: tuple[float, ...] = (3.0, 10.0, 30.0, 100.0, 300.0, 600.0)

# Nominal 30 MHz CAL output fundamental level per tinysa.org specs into 50 ohms.
CAL_OUTPUT_FREQ_HZ = 30_000_000
CAL_OUTPUT_EXPECTED_DBM = -35.6
CAL_OUTPUT_TOLERANCE_DB = 3.0


class TinySAModel(str, Enum):
    """Known tinySA hardware model identifiers."""

    BASIC = "tinysa_basic"
    ULTRA_ZS405 = "tinysa_ultra_zs405"
    ULTRA_PLUS_ZS406 = "tinysa_ultra_plus_zs406"
    ULTRA_PLUS_ZS407 = "tinysa_ultra_plus_zs407"


@dataclass(frozen=True)
class TinySAProfile:
    """Static hardware capability and protocol profile for one tinySA model."""

    model: TinySAModel
    display_name: str
    short_name: str
    supported_for_hardware: bool
    tested: bool
    min_freq_hz: int
    normal_max_freq_hz: int
    ultra_max_freq_hz: int
    supports_ultra: bool
    supports_lna: bool
    supports_spur: bool
    supports_ui_off: bool
    supports_high_input: bool
    high_input_min_hz: int | None
    high_input_max_hz: int | None
    attenuation_min_db: int
    attenuation_max_db: int
    attenuator_on_high_input: bool
    high_input_has_no_spur_removal: bool
    raw_offset_dbm: float
    default_segment_size: int
    rbw_steps_khz: tuple[float, ...]
    cal_freq_hz: int = CAL_OUTPUT_FREQ_HZ
    cal_expected_dbm: float = CAL_OUTPUT_EXPECTED_DBM
    cal_level_tolerance_db: float = CAL_OUTPUT_TOLERANCE_DB
    max_safe_input_dbm: float = MAX_SAFE_INPUT_DBM

    def to_capabilities(self, *, simulated: bool = False) -> DeviceCapabilities:
        """Convert this profile into a DeviceCapabilities object for GUI and driver consumers."""
        name = f"{self.display_name} (Simulated)" if simulated else self.display_name
        max_hz = self.high_input_max_hz if (self.supports_high_input and self.high_input_max_hz) else self.ultra_max_freq_hz
        return DeviceCapabilities(
            model_name=name,
            min_freq_hz=self.min_freq_hz,
            max_freq_hz=max_hz,
            normal_max_freq_hz=self.normal_max_freq_hz,
            min_points=51,
            max_points=20000,
            default_points=self.default_segment_size,
            rbw_options_khz=self.rbw_steps_khz,
            supports_lna=self.supports_lna,
            attenuation_min_db=self.attenuation_min_db,
            attenuation_max_db=self.attenuation_max_db,
            lna_attenuation_mutually_exclusive=self.supports_lna,
            max_safe_input_dbm=self.max_safe_input_dbm,
            model_id=self.model.value,
            supports_ultra=self.supports_ultra,
            supports_high_input=self.supports_high_input,
            high_input_min_hz=self.high_input_min_hz,
            high_input_max_hz=self.high_input_max_hz,
            attenuator_on_high_input=self.attenuator_on_high_input,
            high_input_has_no_spur_removal=self.high_input_has_no_spur_removal,
            tested=self.tested,
            cal_freq_hz=self.cal_freq_hz,
            cal_expected_dbm=self.cal_expected_dbm,
        )

    def preset_incompatibility_reason(
        self,
        preset: ScanPreset,
        *,
        ultra_mode: bool = False,
    ) -> str | None:
        """Return a short human reason if `preset` cannot run on this profile, else None."""
        start_hz = int(round(preset.start_mhz * 1e6))
        stop_hz = int(round(preset.stop_mhz * 1e6))

        if self.supports_high_input and self.high_input_min_hz is not None and self.high_input_max_hz is not None:
            # tinySA Basic: LOW input covers 0.1-350 MHz, HIGH input covers 240-960 MHz.
            if stop_hz > self.high_input_max_hz:
                return f"Exceeds {self.short_name} {self.high_input_max_hz // 1_000_000} MHz limit"
            fits_low = start_hz >= self.min_freq_hz and stop_hz <= self.normal_max_freq_hz
            fits_high = start_hz >= self.high_input_min_hz and stop_hz <= self.high_input_max_hz
            if not fits_low and not fits_high:
                return f"Spans both LOW and HIGH SMA inputs on {self.short_name}"
            return None

        if not ultra_mode:
            if stop_hz > self.normal_max_freq_hz or start_hz > self.normal_max_freq_hz:
                return (
                    f"Exceeds {self.short_name} {self.normal_max_freq_hz // 1_000_000} MHz "
                    "Normal mode limit"
                )
        else:
            if stop_hz > self.ultra_max_freq_hz or start_hz > self.ultra_max_freq_hz:
                return (
                    f"Exceeds {self.short_name} {self.ultra_max_freq_hz / 1e9:.1f} GHz "
                    "Ultra mode limit"
                )
        return None


TINYSA_BASIC_PROFILE = TinySAProfile(
    model=TinySAModel.BASIC,
    display_name="tinySA Basic",
    short_name="tinySA Basic",
    supported_for_hardware=False,
    tested=False,
    min_freq_hz=100_000,
    normal_max_freq_hz=350_000_000,
    ultra_max_freq_hz=350_000_000,
    supports_ultra=False,
    supports_lna=False,
    supports_spur=False,
    supports_ui_off=False,
    supports_high_input=True,
    high_input_min_hz=240_000_000,
    high_input_max_hz=960_000_000,
    attenuation_min_db=0,
    attenuation_max_db=30,
    attenuator_on_high_input=False,
    high_input_has_no_spur_removal=True,
    raw_offset_dbm=128.0,
    default_segment_size=290,
    rbw_steps_khz=TINYSA_BASIC_RBW_KHZ,
    cal_freq_hz=CAL_OUTPUT_FREQ_HZ,
    cal_expected_dbm=CAL_OUTPUT_EXPECTED_DBM,
    cal_level_tolerance_db=CAL_OUTPUT_TOLERANCE_DB,
    max_safe_input_dbm=TINYSA_BASIC_MAX_SAFE_INPUT_DBM,
)

TINYSA_ZS405_PROFILE = TinySAProfile(
    model=TinySAModel.ULTRA_ZS405,
    display_name="tinySA Ultra ZS405",
    short_name="ZS405",
    supported_for_hardware=True,
    tested=False,
    min_freq_hz=100_000,
    normal_max_freq_hz=800_000_000,
    ultra_max_freq_hz=5_300_000_000,
    supports_ultra=True,
    supports_lna=True,
    supports_spur=True,
    supports_ui_off=True,
    supports_high_input=False,
    high_input_min_hz=None,
    high_input_max_hz=None,
    attenuation_min_db=0,
    attenuation_max_db=31,
    attenuator_on_high_input=True,
    high_input_has_no_spur_removal=False,
    raw_offset_dbm=174.0,
    default_segment_size=450,
    rbw_steps_khz=TINYSA4_DEFAULT_RBW_KHZ,
    cal_freq_hz=CAL_OUTPUT_FREQ_HZ,
    cal_expected_dbm=CAL_OUTPUT_EXPECTED_DBM,
    cal_level_tolerance_db=CAL_OUTPUT_TOLERANCE_DB,
)

TINYSA_ZS406_PROFILE = TinySAProfile(
    model=TinySAModel.ULTRA_PLUS_ZS406,
    display_name="tinySA Ultra+ ZS406",
    short_name="ZS406",
    supported_for_hardware=True,
    tested=True,
    min_freq_hz=100_000,
    normal_max_freq_hz=900_000_000,
    ultra_max_freq_hz=5_400_000_000,
    supports_ultra=True,
    supports_lna=True,
    supports_spur=True,
    supports_ui_off=True,
    supports_high_input=False,
    high_input_min_hz=None,
    high_input_max_hz=None,
    attenuation_min_db=0,
    attenuation_max_db=31,
    attenuator_on_high_input=True,
    high_input_has_no_spur_removal=False,
    raw_offset_dbm=174.0,
    default_segment_size=450,
    rbw_steps_khz=TINYSA4_DEFAULT_RBW_KHZ,
    cal_freq_hz=CAL_OUTPUT_FREQ_HZ,
    cal_expected_dbm=CAL_OUTPUT_EXPECTED_DBM,
    cal_level_tolerance_db=CAL_OUTPUT_TOLERANCE_DB,
)

TINYSA_ZS407_PROFILE = TinySAProfile(
    model=TinySAModel.ULTRA_PLUS_ZS407,
    display_name="tinySA Ultra+ ZS407",
    short_name="ZS407",
    supported_for_hardware=True,
    tested=False,
    min_freq_hz=100_000,
    normal_max_freq_hz=900_000_000,
    ultra_max_freq_hz=7_300_000_000,
    supports_ultra=True,
    supports_lna=True,
    supports_spur=True,
    supports_ui_off=True,
    supports_high_input=False,
    high_input_min_hz=None,
    high_input_max_hz=None,
    attenuation_min_db=0,
    attenuation_max_db=31,
    attenuator_on_high_input=True,
    high_input_has_no_spur_removal=False,
    raw_offset_dbm=174.0,
    default_segment_size=450,
    rbw_steps_khz=TINYSA4_DEFAULT_RBW_KHZ,
    cal_freq_hz=CAL_OUTPUT_FREQ_HZ,
    cal_expected_dbm=CAL_OUTPUT_EXPECTED_DBM,
    cal_level_tolerance_db=CAL_OUTPUT_TOLERANCE_DB,
)

TINYSA_PROFILES: dict[TinySAModel, TinySAProfile] = {
    TinySAModel.BASIC: TINYSA_BASIC_PROFILE,
    TinySAModel.ULTRA_ZS405: TINYSA_ZS405_PROFILE,
    TinySAModel.ULTRA_PLUS_ZS406: TINYSA_ZS406_PROFILE,
    TinySAModel.ULTRA_PLUS_ZS407: TINYSA_ZS407_PROFILE,
}

SUPPORTED_HARDWARE_MODELS: tuple[TinySAModel, ...] = (
    TinySAModel.ULTRA_ZS405,
    TinySAModel.ULTRA_PLUS_ZS406,
    TinySAModel.ULTRA_PLUS_ZS407,
)

ALL_SIMULATED_MODELS: tuple[TinySAModel, ...] = (
    TinySAModel.ULTRA_PLUS_ZS406,
    TinySAModel.ULTRA_ZS405,
    TinySAModel.ULTRA_PLUS_ZS407,
    TinySAModel.BASIC,
)


def get_tinysa_profile(model: TinySAModel | str) -> TinySAProfile:
    """Look up a TinySAProfile by enum member or string ID."""
    return TINYSA_PROFILES[coerce_enum(model, TinySAModel)]


def detect_tinysa_profile(version_text: str, info_text: str = "") -> tuple[TinySAProfile | None, bool]:
    """Identify the tinySA model from `version` and `info` replies.

    Returns `(profile, used_conservative_fallback)`.
    - Returns `(None, False)` for non-tinySA devices (such as NanoVNA).
    - For unrecognized `tinySA4` hardware strings, falls back conservatively to ZS405
      (`800 MHz` Normal limit) with `used_conservative_fallback=True`.
    - For non-Ultra `tinySA` firmware (e.g. `tinySA_v1.3...`), returns `(BASIC, False)`.
    """
    ver_lower = (version_text or "").lower()
    combined = f"{version_text or ''}\n{info_text or ''}"
    combined_upper = combined.upper()
    combined_lower = combined.lower()

    if "nanovna" in ver_lower:
        return None, False

    if "tinysa4" in ver_lower or "tinysa4" in combined_lower:
        if re.search(r"\bZS\s*-?\s*407\b", combined_upper):
            return TINYSA_ZS407_PROFILE, False
        if re.search(r"\bZS\s*-?\s*406\b", combined_upper):
            return TINYSA_ZS406_PROFILE, False
        if re.search(r"\bZS\s*-?\s*405\b", combined_upper) or "V0.4.5" in combined_upper:
            return TINYSA_ZS405_PROFILE, False
        # Conservative fallback for unrecognized tinySA4 variants
        return TINYSA_ZS405_PROFILE, True

    if "tinysa" in ver_lower:
        return TINYSA_BASIC_PROFILE, False

    return None, False
