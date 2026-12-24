"""Pure-function RF Explorer serial protocol parser, command builders, and profiles.

Covers classic, Plus, and Slim RF Explorer Spectrum Analyzer USB/UART models
(Silicon Labs CP2102 at 500,000 baud, 8N1). Does NOT cover RF Explorer Pro.
All protocol helpers operate on `bytes`/`str` and NumPy arrays for hardware-free
unit testing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from pedestal_rf.devices.base import (
    ConfigurationError,
    DeviceIdentificationError,
    FrequencyRangeError,
    ProtocolError,
)
from pedestal_rf.models import DeviceCapabilities, SweepSettings, coerce_enum

if TYPE_CHECKING:
    from pedestal_rf.presets import ScanPreset

RFE_DC_BLOCK_NOTICE = (
    "Use a DC block when connecting to antenna distribution outputs that may carry bias power."
)

RFE_MODEL_NAMES: dict[int, str] = {
    0: "433M",
    1: "868M",
    2: "915M",
    3: "WSUB1G",
    4: "2.4G",
    5: "WSUB3G",
    6: "6G",
    7: "RFGen",
    10: "WSUB1G+",
    11: "6G+",
    12: "WSUB1G+ (Slim)",
    13: "6G+ (Slim)",
    14: "WSUB1G+ (Combo)",
    15: "2.4G+",
    16: "RFGen+",
    60: "RFGen",
    255: "None",
}

_RFE_PLUS_CODES = frozenset({10, 11, 12, 13, 14, 15})
_RFE_6G_EXP_CODES = frozenset({6, 11, 13})
_RFE_EXP_NONE = 255
_RFE_SIGNAL_GEN_CODES = frozenset({7, 16, 60})

_C2M_RE = re.compile(r"#C2-M:\s*(\d+)\s*,\s*(\d+)\s*,\s*([^\s#]+)")
_C2F_RE = re.compile(r"#C2-F:\s*([^\r\n]+)")


class RFExplorerModel(str, Enum):
    """Supported RF Explorer Spectrum Analyzer hardware profiles."""

    WSUB1G = "rfe_wsub1g"
    WSUB1G_PLUS = "rfe_wsub1g_plus"
    COMBO_6G_PLUS = "rfe_6g_combo_plus"


@dataclass(frozen=True)
class RFExplorerProfile:
    """Static hardware capability and protocol profile for one RF Explorer model."""

    model: RFExplorerModel
    display_name: str
    short_name: str
    tested: bool
    min_freq_hz: int
    normal_max_freq_hz: int
    high_input_min_hz: int | None
    high_input_max_hz: int | None
    supports_high_input: bool
    supports_lna: bool
    attenuation_options_db: tuple[int, ...]
    attenuator_on_high_input: bool
    max_points_per_sweep: int
    default_segment_size: int
    supports_high_res_z: bool
    dc_block_notice: str = RFE_DC_BLOCK_NOTICE
    dual_port_main_label: str = "Main SMA"
    dual_port_high_label: str = "Expansion SMA"
    supported_for_hardware: bool = True

    def to_capabilities(self, *, simulated: bool = False) -> DeviceCapabilities:
        """Convert this profile into a DeviceCapabilities object for GUI and driver code."""
        name = f"{self.display_name} (Simulated)" if simulated else self.display_name
        max_hz = (
            self.high_input_max_hz
            if (self.supports_high_input and self.high_input_max_hz is not None)
            else self.normal_max_freq_hz
        )
        atten_min = min(self.attenuation_options_db) if self.attenuation_options_db else 0
        atten_max = max(self.attenuation_options_db) if self.attenuation_options_db else 0
        return DeviceCapabilities(
            model_name=name,
            min_freq_hz=self.min_freq_hz,
            max_freq_hz=max_hz,
            normal_max_freq_hz=self.normal_max_freq_hz,
            min_points=112,
            max_points=20000,
            default_points=self.default_segment_size,
            rbw_options_khz=(2.6, 5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0, 300.0, 600.0),
            supports_lna=self.supports_lna,
            attenuation_min_db=atten_min,
            attenuation_max_db=atten_max,
            lna_attenuation_mutually_exclusive=self.supports_lna,
            max_safe_input_dbm=None,
            model_id=self.model.value,
            supports_ultra=False,
            supports_high_input=self.supports_high_input,
            high_input_min_hz=self.high_input_min_hz,
            high_input_max_hz=self.high_input_max_hz,
            attenuator_on_high_input=self.attenuator_on_high_input,
            high_input_has_no_spur_removal=False,
            tested=self.tested,
            device_family="rfexplorer",
            rbw_auto_only=True,
            attenuation_options_db=self.attenuation_options_db,
            supports_cal_verification=False,
            dc_block_notice=self.dc_block_notice,
            max_points_per_sweep=self.max_points_per_sweep,
            dual_port_main_label=self.dual_port_main_label,
            dual_port_high_label=self.dual_port_high_label,
        )

    def preset_incompatibility_reason(
        self,
        preset: ScanPreset,
        *,
        ultra_mode: bool = False,
    ) -> str | None:
        """Return a short reason string if `preset` cannot run on this RF Explorer profile."""
        start_hz = int(round(preset.start_mhz * 1e6))
        stop_hz = int(round(preset.stop_mhz * 1e6))

        if start_hz < self.min_freq_hz:
            return (
                f"Below {self.short_name} minimum ({self.min_freq_hz / 1e6:g} MHz)"
            )

        if self.supports_high_input and self.high_input_min_hz and self.high_input_max_hz:
            if stop_hz > self.high_input_max_hz:
                return f"Exceeds {self.short_name} {self.high_input_max_hz / 1e6:.0f} MHz limit"
            fits_main = start_hz >= self.min_freq_hz and stop_hz <= self.normal_max_freq_hz
            fits_exp = start_hz >= self.high_input_min_hz and stop_hz <= self.high_input_max_hz
            if not fits_main and not fits_exp:
                return f"Spans both Main and Expansion SMA ports on {self.short_name}"
            return None

        if stop_hz > self.normal_max_freq_hz:
            return (
                f"Exceeds {self.short_name} {self.normal_max_freq_hz / 1e6:.0f} MHz limit"
            )
        return None


RFE_WSUB1G_PROFILE = RFExplorerProfile(
    model=RFExplorerModel.WSUB1G,
    display_name="RF Explorer WSUB1G",
    short_name="WSUB1G",
    tested=False,
    min_freq_hz=240_000_000,
    normal_max_freq_hz=960_000_000,
    high_input_min_hz=None,
    high_input_max_hz=None,
    supports_high_input=False,
    supports_lna=False,
    attenuation_options_db=(),
    attenuator_on_high_input=False,
    max_points_per_sweep=112,
    default_segment_size=112,
    supports_high_res_z=False,
)

RFE_WSUB1G_PLUS_PROFILE = RFExplorerProfile(
    model=RFExplorerModel.WSUB1G_PLUS,
    display_name="RF Explorer WSUB1G+ / Slim",
    short_name="WSUB1G+",
    tested=False,
    min_freq_hz=50_000,
    normal_max_freq_hz=960_000_000,
    high_input_min_hz=None,
    high_input_max_hz=None,
    supports_high_input=False,
    supports_lna=True,
    attenuation_options_db=(0, 30),
    attenuator_on_high_input=True,
    max_points_per_sweep=4096,
    default_segment_size=450,
    supports_high_res_z=True,
)

RFE_6G_COMBO_PLUS_PROFILE = RFExplorerProfile(
    model=RFExplorerModel.COMBO_6G_PLUS,
    display_name="RF Explorer 6G Combo+",
    short_name="6G Combo+",
    tested=False,
    min_freq_hz=50_000,
    normal_max_freq_hz=960_000_000,
    high_input_min_hz=960_000_000,
    high_input_max_hz=6_100_000_000,
    supports_high_input=True,
    supports_lna=True,
    attenuation_options_db=(0, 30),
    attenuator_on_high_input=False,
    max_points_per_sweep=4096,
    default_segment_size=450,
    supports_high_res_z=True,
    dual_port_main_label="Main SMA (Right)",
    dual_port_high_label="Expansion SMA (Left)",
)

RFE_PROFILES: dict[RFExplorerModel, RFExplorerProfile] = {
    RFExplorerModel.WSUB1G: RFE_WSUB1G_PROFILE,
    RFExplorerModel.WSUB1G_PLUS: RFE_WSUB1G_PLUS_PROFILE,
    RFExplorerModel.COMBO_6G_PLUS: RFE_6G_COMBO_PLUS_PROFILE,
}

SUPPORTED_RFE_MODELS: tuple[RFExplorerModel, ...] = (
    RFExplorerModel.WSUB1G,
    RFExplorerModel.WSUB1G_PLUS,
    RFExplorerModel.COMBO_6G_PLUS,
)

ALL_SIMULATED_RFE_MODELS: tuple[RFExplorerModel, ...] = SUPPORTED_RFE_MODELS


def get_rfe_profile(model: RFExplorerModel | str) -> RFExplorerProfile:
    """Look up an RF Explorer profile by enum or raw model identifier."""
    mdl = coerce_enum(model, RFExplorerModel)
    return RFE_PROFILES[mdl]


@dataclass(frozen=True)
class RFEModelInfo:
    """Parsed `#C2-M:` identity response from an RF Explorer."""

    main_model_code: int
    expansion_model_code: int
    firmware_version: str
    raw_line: str

    @property
    def main_model_name(self) -> str:
        return RFE_MODEL_NAMES.get(self.main_model_code, f"Model-{self.main_model_code}")

    @property
    def expansion_model_name(self) -> str:
        return RFE_MODEL_NAMES.get(self.expansion_model_code, f"Exp-{self.expansion_model_code}")

    @property
    def is_signal_generator(self) -> bool:
        return self.main_model_code in _RFE_SIGNAL_GEN_CODES


@dataclass(frozen=True)
class RFEConfigInfo:
    """Parsed `#C2-F:` active sweep configuration response from an RF Explorer."""

    start_khz: int
    freq_step_hz: float
    amp_top_dbm: int
    amp_bottom_dbm: int
    sweep_steps: int
    exp_module_active: bool
    mode: int
    min_freq_khz: int
    max_freq_khz: int
    max_span_khz: int
    rbw_khz: float
    amp_offset_db: float = 0.0
    calc_mode: int = 0
    raw_line: str = ""

    @property
    def start_hz(self) -> int:
        return int(self.start_khz) * 1000

    @property
    def stop_hz(self) -> int:
        return int(round(self.start_hz + self.freq_step_hz * max(0, self.sweep_steps - 1)))


def build_rfe_command(payload: str) -> bytes:
    """Encode an RF Explorer length-prefixed command packet: `#<len><payload>`."""
    data = payload.encode("ascii")
    length = len(data) + 2  # '#' + length byte + payload
    if length > 255:
        raise ValueError(f"RF Explorer command payload too long ({len(data)} bytes).")
    return b"#" + bytes([length]) + data


def build_rfe_request_config() -> bytes:
    """Request `#C2-M:` and `#C2-F:` configuration/identity info (`#\\x04C0`)."""
    return build_rfe_command("C0")


def build_rfe_hold() -> bytes:
    """Pause live sweep streaming (`#\\x04CH`)."""
    return build_rfe_command("CH")


def build_rfe_config_command(
    start_hz: int,
    stop_hz: int,
    *,
    amp_top_dbm: int = 0,
    amp_bottom_dbm: int = -120,
) -> bytes:
    """Build `#C2-F:<start_kHz>,<end_kHz>,<top_dBm>,<bottom_dBm>` sweep config command."""
    start_khz = max(0, int(round(start_hz / 1000.0)))
    stop_khz = max(start_khz + 1, int(round(stop_hz / 1000.0)))
    top_i = max(-110, min(50, int(round(amp_top_dbm))))
    bot_i = max(-140, min(top_i - 10, int(round(amp_bottom_dbm))))
    payload = f"C2-F:{start_khz:07d},{stop_khz:07d},{top_i:+04d},{bot_i:+04d}"
    return build_rfe_command(payload)


def build_rfe_input_stage_command(*, lna: bool = False, attenuation_db: int | None = 0) -> bytes:
    """Build Plus/Slim input stage command: `C+a0` direct, `C+a1` -30 dB atten, `C+a2` +25 dB LNA."""
    if lna:
        return build_rfe_command("C+a2")
    if attenuation_db is not None and int(attenuation_db) >= 30:
        return build_rfe_command("C+a1")
    return build_rfe_command("C+a0")


def build_rfe_select_module_command(*, expansion: bool) -> bytes:
    """Select active RF module on Combo units (`CM1` expansion, `CM0` main)."""
    return build_rfe_command("CM1" if expansion else "CM0")


def build_rfe_sweep_points_command(points: int) -> bytes:
    """Request high-resolution sweep points on Plus/Slim units (`C3-` style / `CJ`)."""
    clamped = max(112, min(4096, int(points)))
    return build_rfe_command(f"C3-P:{clamped:04d}")


def parse_rfe_c2m(line: str | bytes) -> RFEModelInfo:
    """Parse an RF Explorer `#C2-M:<main>,<exp>,<fw>` response line."""
    text = line.decode("ascii", errors="replace") if isinstance(line, (bytes, bytearray)) else line
    match = _C2M_RE.search(text)
    if not match:
        raise ProtocolError(f"Malformed RF Explorer #C2-M response: {text!r}")
    main_code = int(match.group(1))
    exp_code = int(match.group(2))
    fw = match.group(3).strip()
    return RFEModelInfo(
        main_model_code=main_code,
        expansion_model_code=exp_code,
        firmware_version=fw,
        raw_line=text.strip(),
    )


def detect_rfe_profile(model_info: RFEModelInfo) -> tuple[RFExplorerProfile, bool]:
    """Map parsed `#C2-M:` info to an RFExplorerProfile.

    Returns `(profile, used_conservative_fallback)`. Rejects RF Explorer Signal
    Generator devices with `DeviceIdentificationError`.
    """
    if model_info.is_signal_generator:
        raise DeviceIdentificationError(
            f"Connected RF Explorer is a Signal Generator ({model_info.main_model_name}), "
            "not a Spectrum Analyzer."
        )

    main_code = model_info.main_model_code
    exp_code = model_info.expansion_model_code
    is_plus = main_code in _RFE_PLUS_CODES or exp_code in _RFE_PLUS_CODES
    has_6g_exp = exp_code in _RFE_6G_EXP_CODES or (exp_code != _RFE_EXP_NONE and exp_code >= 6)

    if is_plus and has_6g_exp:
        return RFE_6G_COMBO_PLUS_PROFILE, False
    if main_code in {11, 13}:
        return RFE_6G_COMBO_PLUS_PROFILE, False
    if is_plus:
        return RFE_WSUB1G_PLUS_PROFILE, False
    if main_code == 3:
        if has_6g_exp:
            # Classic 6G Combo: keep conservative 112-pt limits without LNA/atten
            return RFE_WSUB1G_PROFILE, True
        return RFE_WSUB1G_PROFILE, False
    return RFE_WSUB1G_PROFILE, True


def parse_rfe_c2f(line: str | bytes) -> RFEConfigInfo:
    """Parse an RF Explorer `#C2-F:...` configuration response line."""
    text = line.decode("ascii", errors="replace") if isinstance(line, (bytes, bytearray)) else line
    match = _C2F_RE.search(text)
    if not match:
        raise ProtocolError(f"Malformed RF Explorer #C2-F response: {text!r}")

    parts = [p.strip() for p in match.group(1).split(",")]
    if len(parts) < 11:
        raise ProtocolError(
            f"RF Explorer #C2-F response expected at least 11 fields, got {len(parts)}: {text!r}"
        )
    try:
        start_khz = int(parts[0])
        freq_step_hz = float(parts[1])
        amp_top = int(parts[2])
        amp_bottom = int(parts[3])
        sweep_steps = int(parts[4])
        exp_active = parts[5] == "1"
        mode = int(parts[6])
        min_khz = int(parts[7])
        max_khz = int(parts[8])
        max_span_khz = int(parts[9])
        rbw_khz = float(parts[10])
        amp_offset = float(parts[11]) if len(parts) > 11 and parts[11] else 0.0
        calc_mode = int(parts[12]) if len(parts) > 12 and parts[12] else 0
    except ValueError as exc:
        raise ProtocolError(f"Invalid numeric field in RF Explorer #C2-F response: {text!r}") from exc

    return RFEConfigInfo(
        start_khz=start_khz,
        freq_step_hz=freq_step_hz,
        amp_top_dbm=amp_top,
        amp_bottom_dbm=amp_bottom,
        sweep_steps=sweep_steps,
        exp_module_active=exp_active,
        mode=mode,
        min_freq_khz=min_khz,
        max_freq_khz=max_khz,
        max_span_khz=max_span_khz,
        rbw_khz=rbw_khz,
        amp_offset_db=amp_offset,
        calc_mode=calc_mode,
        raw_line=text.strip(),
    )


def decode_rfe_amplitude_bytes(raw_bytes: bytes | bytearray, *, offset_db: float = 0.0) -> np.ndarray:
    """Decode RF Explorer raw amplitude bytes (`dBm = -raw_u8 / 2.0 + offset_db`)."""
    raw = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float64)
    return (-0.5 * raw) + float(offset_db)


def encode_rfe_amplitude_bytes(amplitudes_dbm: np.ndarray) -> bytes:
    """Encode dBm values into RF Explorer unsigned half-dB bytes (clamped to 0..255)."""
    vals = np.round(-2.0 * np.asarray(amplitudes_dbm, dtype=np.float64))
    return np.clip(vals, 0, 255).astype(np.uint8).tobytes()


def build_rfe_s_frame(amplitudes_dbm: np.ndarray) -> bytes:
    """Build a synthetic `$S<len><bytes>\\r\\n` RF Explorer sweep frame (<= 255 points)."""
    payload = encode_rfe_amplitude_bytes(amplitudes_dbm)
    if len(payload) > 255:
        raise ValueError(f"$S frame supports at most 255 points, got {len(payload)}.")
    return b"$S" + bytes([len(payload)]) + payload + b"\r\n"


def build_rfe_z_frame(amplitudes_dbm: np.ndarray) -> bytes:
    """Build a synthetic `$z<hi><lo><bytes>\\r\\n` high-res RF Explorer sweep frame."""
    payload = encode_rfe_amplitude_bytes(amplitudes_dbm)
    count = len(payload)
    if count > 65535:
        raise ValueError(f"$z frame supports at most 65535 points, got {count}.")
    return b"$z" + count.to_bytes(2, "big") + payload + b"\r\n"


def parse_rfe_sweep_frame(
    frame: bytes | bytearray,
    *,
    start_hz: float,
    step_hz: float,
    offset_db: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, bytes]:
    """Parse one complete `$S` or `$z` RF Explorer binary sweep frame.

    Returns `(frequencies_hz, amplitudes_dbm, raw_amplitude_bytes)`.
    """
    data = bytes(frame)
    if len(data) < 3 or data[0:1] != b"$":
        raise ProtocolError("RF Explorer sweep frame must start with '$S' or '$z'.")

    kind = data[1:2]
    if kind == b"S":
        count = data[2]
        header_len = 3
    elif kind == b"z":
        if len(data) < 4:
            raise ProtocolError("Truncated RF Explorer '$z' frame header.")
        count = int.from_bytes(data[2:4], "big")
        header_len = 4
    else:
        raise ProtocolError(f"Unsupported RF Explorer frame header: {data[:2]!r}")

    expected_min = header_len + count
    if len(data) < expected_min:
        raise ProtocolError(
            f"Truncated RF Explorer ${kind.decode('ascii')} frame: "
            f"expected {expected_min} bytes, got {len(data)}."
        )

    raw_payload = data[header_len : header_len + count]
    amps = decode_rfe_amplitude_bytes(raw_payload, offset_db=offset_db)
    freqs = float(start_hz) + np.arange(count, dtype=np.float64) * float(step_hz)
    return freqs, amps, raw_payload


def extract_rfe_frames(buffer: bytearray) -> list[tuple[str, bytes]]:
    """Extract complete RF Explorer text (`#...\\r\\n`) and binary (`$S`/`$z`) frames.

    Binary `$S` and `$z` frames are framed strictly by their declared byte count so
    amplitude bytes equal to `0x0D` (`\\r`) or `0x0A` (`\\n`) never split a frame.
    """
    frames: list[tuple[str, bytes]] = []
    while buffer:
        b0 = buffer[0]
        if b0 == ord("$"):
            if len(buffer) < 2:
                break
            kind = chr(buffer[1])
            if kind == "S":
                if len(buffer) < 3:
                    break
                count = buffer[2]
                header_len = 3
            elif kind == "z":
                if len(buffer) < 4:
                    break
                count = int.from_bytes(buffer[2:4], "big")
                header_len = 4
            else:
                # Unknown '$' token: discard '$' and resync
                del buffer[:1]
                continue

            total = header_len + count
            if len(buffer) < total:
                break
            # Consume optional trailing CRLF/LF if already present
            end = total
            if end < len(buffer) and buffer[end] == 0x0D:
                end += 1
            if end < len(buffer) and buffer[end] == 0x0A:
                end += 1
            frame_bytes = bytes(buffer[:total])
            del buffer[:end]
            frames.append((f"${kind}", frame_bytes))
            continue

        if b0 == ord("#"):
            nl_idx = buffer.find(b"\n")
            if nl_idx < 0:
                cr_idx = buffer.find(b"\r")
                if cr_idx < 0:
                    break
                line_bytes = bytes(buffer[:cr_idx])
                del buffer[: cr_idx + 1]
            else:
                line_bytes = bytes(buffer[:nl_idx]).rstrip(b"\r")
                del buffer[: nl_idx + 1]
            if line_bytes.startswith(b"#C2-M"):
                frames.append(("#C2-M", line_bytes))
            elif line_bytes.startswith(b"#C2-F"):
                frames.append(("#C2-F", line_bytes))
            else:
                frames.append(("#", line_bytes))
            continue

        # Discard leading noise / CRLF bytes until next '#' or '$'
        next_hash = buffer.find(b"#")
        next_dollar = buffer.find(b"$")
        candidates = [i for i in (next_hash, next_dollar) if i >= 0]
        if not candidates:
            buffer.clear()
            break
        del buffer[: min(candidates)]

    return frames


def estimate_rfe_rbw_khz(span_hz: float, sweep_steps: int = 112) -> float:
    """Estimate firmware-selected RBW in kHz for an RF Explorer span/step count."""
    step_khz = max(1.0, (float(span_hz) / max(1, sweep_steps - 1)) / 1000.0)
    # RF Explorer firmware typically chooses RBW near ~1.1-1.5x frequency step within 2.6-600 kHz.
    raw = step_khz * 1.15
    return round(min(600.0, max(2.6, raw)), 1)


def validate_rfe_settings(
    settings: SweepSettings,
    *,
    profile: RFExplorerProfile,
) -> SweepSettings:
    """Validate sweep settings against an RF Explorer profile."""
    if settings.start_hz >= settings.stop_hz:
        raise ConfigurationError(
            f"Start frequency ({settings.start_hz} Hz) must be less than stop frequency ({settings.stop_hz} Hz)."
        )
    if settings.ultra_mode:
        raise ConfigurationError(f"{profile.short_name} does not use tinySA Ultra mode.")
    if settings.start_hz < profile.min_freq_hz:
        raise FrequencyRangeError(
            f"Start frequency ({settings.start_hz / 1e6:.3f} MHz) is below {profile.short_name} "
            f"minimum ({profile.min_freq_hz / 1e6:g} MHz)."
        )
    if profile.supports_high_input and profile.high_input_min_hz and profile.high_input_max_hz:
        if settings.stop_hz > profile.high_input_max_hz:
            raise FrequencyRangeError(
                f"Stop frequency ({settings.stop_hz / 1e6:.3f} MHz) exceeds {profile.short_name} "
                f"maximum ({profile.high_input_max_hz / 1e6:.0f} MHz)."
            )
        fits_main = settings.stop_hz <= profile.normal_max_freq_hz
        fits_exp = settings.start_hz >= profile.high_input_min_hz and settings.stop_hz <= profile.high_input_max_hz
        if not fits_main and not fits_exp:
            raise FrequencyRangeError(
                f"Range {settings.start_hz / 1e6:.1f}-{settings.stop_hz / 1e6:.1f} MHz spans both "
                f"Main SMA (0.05-{profile.normal_max_freq_hz / 1e6:.0f} MHz) and Expansion SMA "
                f"({profile.high_input_min_hz / 1e6:.0f}-{profile.high_input_max_hz / 1e6:.0f} MHz) "
                f"on {profile.short_name}."
            )
    elif settings.stop_hz > profile.normal_max_freq_hz:
        raise FrequencyRangeError(
            f"Stop frequency ({settings.stop_hz / 1e6:.3f} MHz) exceeds {profile.short_name} "
            f"maximum ({profile.normal_max_freq_hz / 1e6:.0f} MHz)."
        )

    if settings.lna and not profile.supports_lna:
        raise ConfigurationError(f"{profile.short_name} does not have a built-in LNA.")
    if settings.attenuation_db is not None and profile.attenuation_options_db:
        if settings.attenuation_db not in profile.attenuation_options_db:
            allowed = ", ".join(f"{v} dB" for v in profile.attenuation_options_db)
            raise ConfigurationError(
                f"Attenuation {settings.attenuation_db} dB is not supported on {profile.short_name}. "
                f"Allowed values: {allowed}."
            )
    elif settings.attenuation_db not in (None, 0) and not profile.attenuation_options_db:
        raise ConfigurationError(f"{profile.short_name} does not have a built-in attenuator.")

    return settings
