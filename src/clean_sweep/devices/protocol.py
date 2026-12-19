"""Pure-function tinySA Ultra+ (tinySA4) serial protocol encoder and decoder.

All functions in this module operate strictly on bytes, primitives, and numpy arrays
with zero serial-port side effects so they can be unit tested deterministically
without hardware attached.

Protocol references verified against official tinySA documentation (tinysa.org)
and firmware source (erikkaashoek/tinySA):
- USB CDC VID:PID = 0x0483:0x5740 (shared with NanoVNA; verify via `version` -> "tinySA4").
- Text shell prompt: `ch> ` (or `ch>`).
- `scanraw {start_hz} {stop_hz} {points} {options}`:
  - options bitmask: 1 = unbuffered, 2 = continuous, 3 = unbuffered + continuous.
  - Continuous mode requires `abort on` beforehand; send `abort` to halt cleanly.
  - Binary frame format: `{` + points * (`x`, LSB, MSB) + `}` where (LSB, MSB) is a
    little-endian uint16 raw level count.
  - tinySA4 (Ultra family) conversion: dBm = (raw_uint16 / 32.0) - 174.0
    (basic tinySA uses -128.0; Ultra family uses -174.0).
- Fallback text `scan {start_hz} {stop_hz} {points} 3`:
  - outmask 3 = 1 (frequencies in Hz) | 2 (measured levels in dBm).
- Front-end control:
  - `rbw auto` or `rbw <kHz>` (0.2, 1, 3, 10, 30, 100, 300, 600, 850 kHz).
  - `lna on` / `lna off` (mutually exclusive with internal step attenuator).
  - `attenuate auto` or `attenuate <0..31>` (dB, only when LNA is off).
"""

from __future__ import annotations

import re

from typing import TYPE_CHECKING

import numpy as np

from clean_sweep.devices.base import ConfigurationError, FrequencyRangeError, ProtocolError
from clean_sweep.models import (
    NORMAL_MODE_MAX_HZ,
    NORMAL_MODE_MIN_HZ,
    ULTRA_MODE_MAX_HZ,
    SweepSettings,
)

if TYPE_CHECKING:
    from clean_sweep.devices.profiles import TinySAProfile

# USB identification:
# - Firmware >= V1.4273 uses VID:PID 0x1781:0x0A44
# - Older firmware uses STMicroelectronics 0x0483:0x5740 (shared with NanoVNA; verify via `version`)
TINYSA_USB_VID_NEW = 0x1781
TINYSA_USB_PID_NEW = 0x0A44
TINYSA_USB_VID = 0x0483
TINYSA_USB_PID = 0x5740
TINYSA_USB_IDS: frozenset[tuple[int, int]] = frozenset(
    {
        (TINYSA_USB_VID_NEW, TINYSA_USB_PID_NEW),
        (TINYSA_USB_VID, TINYSA_USB_PID),
    }
)

# Shell prompt marker
PROMPT_BYTES = b"ch>"

# tinySA4 (Ultra / Ultra+ ZS406) raw-to-dBm constants from tinySA wiki & firmware
TINYSA4_RAW_SCALE = 32.0
TINYSA4_RAW_OFFSET_DBM = 174.0

# Supported discrete RBW steps in kHz on tinySA Ultra+ ZS406
TINYSA4_RBW_STEPS_KHZ: tuple[float, ...] = (
    0.2,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
    300.0,
    600.0,
    850.0,
)

TINYSA4_ATTENUATION_MIN_DB = 0
TINYSA4_ATTENUATION_MAX_DB = 31
TINYSA4_MIN_POINTS = 51
TINYSA4_MAX_POINTS = 20000  # Supports full UHF 25 kHz sweeps (e.g. 470-616 MHz = 5,841 pts)

# scanraw options bitmask
SCANRAW_OPT_SINGLE_BUFFERED = 0
SCANRAW_OPT_SINGLE_UNBUFFERED = 1
SCANRAW_OPT_CONTINUOUS_BUFFERED = 2
SCANRAW_OPT_CONTINUOUS_UNBUFFERED = 3

# scan text command output mask
SCAN_OUTMASK_FREQ = 1
SCAN_OUTMASK_LEVEL = 2
SCAN_OUTMASK_FREQ_AND_LEVEL = 3

# Wire framing bytes for scanraw
SCANRAW_FRAME_START = ord("{")
SCANRAW_FRAME_END = ord("}")
SCANRAW_POINT_MARKER = ord("x")
SCANRAW_BYTES_PER_POINT = 3  # b'x' + uint16 little-endian

_SCANRAW_POINT_DTYPE = np.dtype([("marker", "u1"), ("raw", "<u2")])
_FLOAT_PAIR_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)


def format_command(command: str) -> bytes:
    """Encode a tinySA text console command with carriage return terminator."""
    return f"{command.strip()}\r".encode("ascii")


def validate_tinysa4_settings(
    settings: SweepSettings,
    *,
    profile: TinySAProfile | None = None,
) -> SweepSettings:
    """Validate sweep settings against the active tinySA profile (defaults to ZS406).

    Raises FrequencyRangeError if frequencies exceed the profile's Normal mode limit
    while `ultra_mode=False`, exceed Ultra mode ceiling when `ultra_mode=True`, or
    straddle the two physical SMA ports on tinySA Basic. Ultra mode is never enabled
    silently.
    """
    if settings.start_hz >= settings.stop_hz:
        raise ConfigurationError(
            f"Start frequency ({settings.start_hz} Hz) must be less than stop frequency ({settings.stop_hz} Hz)."
        )

    min_hz = profile.min_freq_hz if profile is not None else NORMAL_MODE_MIN_HZ
    normal_max_hz = profile.normal_max_freq_hz if profile is not None else NORMAL_MODE_MAX_HZ
    ultra_max_hz = profile.ultra_max_freq_hz if profile is not None else ULTRA_MODE_MAX_HZ
    rbw_steps = profile.rbw_steps_khz if profile is not None else TINYSA4_RBW_STEPS_KHZ
    atten_min = profile.attenuation_min_db if profile is not None else TINYSA4_ATTENUATION_MIN_DB
    atten_max = profile.attenuation_max_db if profile is not None else TINYSA4_ATTENUATION_MAX_DB
    supports_lna = profile.supports_lna if profile is not None else True
    supports_ultra = profile.supports_ultra if profile is not None else True
    supports_high = profile.supports_high_input if profile is not None else False
    high_min_hz = profile.high_input_min_hz if profile is not None else None
    high_max_hz = profile.high_input_max_hz if profile is not None else None
    short_name = profile.short_name if profile is not None else "tinySA Ultra+ ZS406"

    if settings.start_hz < min_hz:
        raise FrequencyRangeError(
            f"Start frequency ({settings.start_hz / 1e3:.1f} kHz) is below hardware minimum "
            f"({min_hz / 1e3:.0f} kHz)."
        )

    if supports_high and high_min_hz is not None and high_max_hz is not None:
        if settings.ultra_mode:
            raise ConfigurationError(f"{short_name} does not support Ultra mode.")
        if settings.stop_hz > high_max_hz:
            raise FrequencyRangeError(
                f"Stop frequency ({settings.stop_hz / 1e6:.3f} MHz) exceeds {short_name} "
                f"HIGH input maximum ({high_max_hz / 1e6:.0f} MHz)."
            )
        fits_low = settings.stop_hz <= normal_max_hz
        fits_high = settings.start_hz >= high_min_hz and settings.stop_hz <= high_max_hz
        if not fits_low and not fits_high:
            raise FrequencyRangeError(
                f"Range {settings.start_hz / 1e6:.1f}-{settings.stop_hz / 1e6:.1f} MHz spans both "
                f"LOW (0.1-{normal_max_hz / 1e6:.0f} MHz) and HIGH "
                f"({high_min_hz / 1e6:.0f}-{high_max_hz / 1e6:.0f} MHz) SMA ports on {short_name}."
            )
    else:
        if settings.ultra_mode and not supports_ultra:
            raise ConfigurationError(f"{short_name} does not support Ultra mode.")
        if not settings.ultra_mode and settings.stop_hz > normal_max_hz:
            raise FrequencyRangeError(
                f"Stop frequency ({settings.stop_hz / 1e6:.3f} MHz) exceeds Normal mode maximum "
                f"({normal_max_hz / 1e6:.0f} MHz) on {short_name}. Switch explicitly to Ultra mode "
                f"(up to {ultra_max_hz / 1e9:.1f} GHz) or keep frequencies <= {normal_max_hz / 1e6:.0f} MHz."
            )
        if settings.ultra_mode and settings.stop_hz > ultra_max_hz:
            raise FrequencyRangeError(
                f"Stop frequency ({settings.stop_hz / 1e6:.3f} MHz) exceeds {short_name} "
                f"Ultra mode maximum ({ultra_max_hz / 1e9:.1f} GHz)."
            )

    if settings.points < TINYSA4_MIN_POINTS or settings.points > TINYSA4_MAX_POINTS:
        raise ConfigurationError(
            f"Sweep points ({settings.points}) must be between {TINYSA4_MIN_POINTS} and {TINYSA4_MAX_POINTS}."
        )
    if settings.rbw_khz is not None:
        if settings.rbw_khz not in rbw_steps:
            valid = ", ".join(_format_rbw_value(v) for v in rbw_steps)
            raise ConfigurationError(
                f"Unsupported RBW {settings.rbw_khz} kHz for {short_name}. Valid steps: auto, {valid} kHz."
            )
    if settings.attenuation_db is not None:
        if not (atten_min <= settings.attenuation_db <= atten_max):
            raise ConfigurationError(
                f"Attenuation ({settings.attenuation_db} dB) must be between "
                f"{atten_min} and {atten_max} dB (or auto) on {short_name}."
            )
    if settings.lna and not supports_lna:
        raise ConfigurationError(f"{short_name} does not have a built-in LNA.")
    if settings.lna and settings.attenuation_db not in (None, 0):
        raise ConfigurationError(
            "Internal LNA and manual attenuation (> 0 dB) are mutually exclusive on tinySA Ultra+. "
            "Disable LNA to use the internal step attenuator."
        )
    return settings


def _format_rbw_value(rbw_khz: float) -> str:
    """Format an RBW value in kHz for tinySA console syntax (e.g. 0.2, 3, 10, 300)."""
    if rbw_khz.is_integer():
        return str(int(rbw_khz))
    return f"{rbw_khz:g}"


def build_rbw_command(rbw_khz: float | None) -> bytes:
    """Build the `rbw` console command."""
    if rbw_khz is None:
        return format_command("rbw auto")
    return format_command(f"rbw {_format_rbw_value(rbw_khz)}")


def build_lna_command(enabled: bool) -> bytes:
    """Build the `lna` console command."""
    return format_command("lna on" if enabled else "lna off")


def build_attenuate_command(attenuation_db: int | None) -> bytes:
    """Build the `attenuate` console command."""
    if attenuation_db is None:
        return format_command("attenuate auto")
    return format_command(f"attenuate {int(attenuation_db)}")


def build_ultra_command(enabled: bool) -> bytes:
    """Build `ultra on` / `ultra off` console command."""
    return format_command("ultra on" if enabled else "ultra off")


def build_ultra_off_command() -> bytes:
    """Build command to ensure Ultra mode is OFF."""
    return build_ultra_command(False)


def build_mode_low_input_command() -> bytes:
    """Ensure analyzer is in Low Input (spectrum analyzer) mode rather than signal generator."""
    return format_command("mode low input")


def build_mode_high_input_command() -> bytes:
    """Switch tinySA Basic to High Input (240-960 MHz) analyzer port."""
    return format_command("mode high input")


def build_caloutput_command(freq_mhz: int | None) -> bytes:
    """Enable the built-in CAL output reference at `freq_mhz` (e.g. 30) or turn it off."""
    if freq_mhz is None or int(freq_mhz) <= 0:
        return format_command("caloutput off")
    return format_command(f"caloutput {int(freq_mhz)}")


def build_ext_gain_command(gain_db: float = 0.0) -> bytes:
    """Set external attenuator/amplifier gain offset in dB (0 resets stale touchscreen offset)."""
    val = str(int(gain_db)) if float(gain_db).is_integer() else f"{float(gain_db):g}"
    return format_command(f"ext_gain {val}")


def build_spur_command(mode: str = "auto") -> bytes:
    """Set spur removal mode (`auto`, `on`, or `off`)."""
    return format_command(f"spur {mode}")


def build_pause_command() -> bytes:
    """Pause the tinySA's standalone touchscreen sweep while PC scanning runs."""
    return format_command("pause")


def build_resume_command() -> bytes:
    """Resume the tinySA's standalone touchscreen sweep on stop/disconnect."""
    return format_command("resume")


def build_ui_off_command(banner: str = "WWB Scan") -> bytes:
    """Blank the tinySA touchscreen UI during USB streaming with a short status label."""
    safe = banner.replace('"', "").strip() or "WWB Scan"
    return format_command(f'ui off "{safe}"')


def build_ui_on_command() -> bytes:
    """Restore the tinySA touchscreen UI on stop/disconnect."""
    return format_command("ui on")


def build_connect_reset_commands() -> list[bytes]:
    """Reset stale touchscreen front-end state cleanly upon connecting."""
    return [
        build_caloutput_command(None),
        build_mode_low_input_command(),
        build_ultra_off_command(),
        build_lna_command(False),
        build_attenuate_command(None),
        build_ext_gain_command(0.0),
        build_spur_command("auto"),
    ]


def points_for_step(start_hz: int, stop_hz: int, step_hz: float = 25_000.0) -> int:
    """Compute endpoint-inclusive point count (`round((stop - start) / step) + 1`).

    Example: 470 MHz to 616 MHz at 25 kHz step -> 5,841 points (lands cleanly on 25 kHz grid).
    """
    if stop_hz <= start_hz:
        raise ConfigurationError("Stop frequency must be greater than start frequency.")
    if step_hz <= 0:
        raise ConfigurationError("Step size must be positive.")
    return max(2, int(round((stop_hz - start_hz) / float(step_hz))) + 1)


def rbw_for_step(step_khz: float) -> float:
    """Return the smallest discrete tinySA Ultra+ RBW (kHz) that is >= `step_khz`.

    Never relies on hardware `rbw auto`; guarantees explicit, reproducible filter width.
    Examples: 25 kHz step -> 30 kHz RBW; 100 kHz step -> 100 kHz RBW.
    """
    for candidate in TINYSA4_RBW_STEPS_KHZ:
        if candidate >= (step_khz - 1e-6):
            return candidate
    return TINYSA4_RBW_STEPS_KHZ[-1]


def check_rbw_step_ratio(rbw_khz: float | None, step_khz: float) -> str | None:
    """Warn if RBW is < 0.5x step (carriers can fall between points) or > 3x step (smearing)."""
    if rbw_khz is None:
        return "RBW is set to hardware Auto; select an explicit discrete RBW for repeatable scans."
    if step_khz <= 0:
        return None
    ratio = rbw_khz / step_khz
    if ratio < 0.5:
        return (
            f"RBW ({rbw_khz:g} kHz) is < 0.5× step ({step_khz:.1f} kHz): "
            "narrowband carriers can fall between frequency points."
        )
    if ratio > 3.0:
        return (
            f"RBW ({rbw_khz:g} kHz) is > 3× step ({step_khz:.1f} kHz): "
            "adjacent signals may smear together."
        )
    return None


def detect_device_lockout(raw: bytes) -> str | None:
    """Detect blocking tinySA touchscreen / USB states in serial responses.

    Returns a clear user-facing error message if the device reports
    'keypad active' or 'usb disk mode active'; otherwise returns None.
    """
    text = raw.decode("utf-8", errors="ignore").lower()
    if "keypad active" in text:
        return (
            "tinySA Ultra+ touchscreen keypad is open ('keypad active'). "
            "Close or dismiss the numeric keypad on the device screen, then retry."
        )
    if "usb disk mode active" in text:
        return (
            "tinySA Ultra+ is in USB Disk (SD card) mode ('usb disk mode active'). "
            "Exit USB Disk mode on the device screen, then retry."
        )
    return None


def build_abort_enable_command(enabled: bool = True) -> bytes:
    """Build `abort on` / `abort off` command required for continuous scanraw."""
    return format_command("abort on" if enabled else "abort off")


def build_abort_command() -> bytes:
    """Build standalone `abort` command to halt an active continuous scan."""
    return format_command("abort")


def build_scanraw_command(
    start_hz: int,
    stop_hz: int,
    points: int,
    options: int = SCANRAW_OPT_CONTINUOUS_UNBUFFERED,
) -> bytes:
    """Build the `scanraw` command for binary sweep streaming."""
    return format_command(f"scanraw {int(start_hz)} {int(stop_hz)} {int(points)} {int(options)}")


def build_scan_command(
    start_hz: int,
    stop_hz: int,
    points: int,
    outmask: int = SCAN_OUTMASK_FREQ_AND_LEVEL,
) -> bytes:
    """Build the text fallback `scan` command."""
    return format_command(f"scan {int(start_hz)} {int(stop_hz)} {int(points)} {int(outmask)}")


def build_configure_commands(
    settings: SweepSettings,
    *,
    profile: TinySAProfile | None = None,
) -> list[bytes]:
    """Build the ordered sequence of configuration commands for the active tinySA profile.

    Sets Ultra mode explicitly (`ultra on` or `ultra off`) on Ultra models, configures RBW,
    and respects LNA / attenuator mutual exclusivity:
    - When LNA is OFF: disable LNA first, then apply requested attenuation.
    - When LNA is ON: set attenuation to 0, then enable LNA.
    """
    validate_tinysa4_settings(settings, profile=profile)
    supports_ultra = profile.supports_ultra if profile is not None else True
    supports_lna = profile.supports_lna if profile is not None else True
    supports_high = profile.supports_high_input if profile is not None else False
    normal_max = profile.normal_max_freq_hz if profile is not None else NORMAL_MODE_MAX_HZ

    commands: list[bytes] = []
    if supports_high and settings.stop_hz > normal_max:
        commands.append(build_mode_high_input_command())
    elif supports_high:
        commands.append(build_mode_low_input_command())

    if supports_ultra:
        commands.append(build_ultra_command(settings.ultra_mode))
    commands.append(build_rbw_command(settings.rbw_khz))

    if supports_lna:
        if settings.lna:
            commands.append(build_attenuate_command(0))
            commands.append(build_lna_command(True))
        else:
            commands.append(build_lna_command(False))
            commands.append(build_attenuate_command(settings.attenuation_db))
    elif not supports_high or settings.stop_hz <= normal_max:
        commands.append(build_attenuate_command(settings.attenuation_db))
    return commands


def strip_shell_response(raw: bytes, sent_command: str | None = None) -> str:
    """Strip echoed command, control characters, and trailing `ch>` prompt from raw bytes."""
    text = raw.decode("utf-8", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in text.split("\n")]

    cleaned: list[str] = []
    skipped_echo = False
    for line in lines:
        if not line:
            continue
        if line == "ch>" or line.startswith("ch>"):
            remainder = line[3:].strip()
            if remainder and (sent_command is None or remainder != sent_command.strip()):
                cleaned.append(remainder)
            continue
        if sent_command and not skipped_echo and line == sent_command.strip():
            skipped_echo = True
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def parse_version_response(raw: bytes) -> str:
    """Extract the firmware version string from a raw `version` command response."""
    cleaned = strip_shell_response(raw, sent_command="version")
    for line in cleaned.splitlines():
        if line.strip():
            return line.strip()
    return ""


def is_tinysa_ultra_version(version_text: str) -> bool:
    """Return True if the version response identifies an Ultra-family tinySA (tinySA4).

    VID:PID 0483:5740 is shared with NanoVNA and basic tinySA, so we explicitly
    require `tinySA4` in the version banner.
    """
    return "tinysa4" in version_text.lower()


def is_tinysa_basic_version(version_text: str) -> bool:
    """Return True if the version response identifies a non-Ultra tinySA Basic unit."""
    low = version_text.lower()
    return "tinysa" in low and "tinysa4" not in low and "nanovna" not in low


def parse_info_response(raw: bytes) -> str:
    """Extract cleaned hardware/build info text from a raw `info` command response."""
    return strip_shell_response(raw, sent_command="info")


def parse_deviceid_response(raw: bytes) -> str:
    """Extract optional `deviceid` output; returns empty string if unsupported."""
    cleaned = strip_shell_response(raw, sent_command="deviceid")
    if not cleaned or "?" in cleaned or "unknown" in cleaned.lower():
        return ""
    # Typical output: "deviceid 123456" or just the id
    tokens = cleaned.splitlines()[0].split()
    if len(tokens) >= 2 and tokens[0].lower() == "deviceid":
        return " ".join(tokens[1:])
    return cleaned.splitlines()[0].strip()


def parse_attenuate_query_response(raw: bytes) -> int | None:
    """Parse `attenuate` query output (e.g. `attenuate 10`, `10`, or `auto`) into integer dB."""
    cleaned = strip_shell_response(raw, sent_command="attenuate")
    if not cleaned or "?" in cleaned:
        return None
    for line in cleaned.splitlines():
        for token in line.replace("dB", "").replace("db", "").split():
            low = token.lower()
            if low == "auto":
                return None
            if low.isdigit():
                val = int(low)
                if TINYSA4_ATTENUATION_MIN_DB <= val <= TINYSA4_ATTENUATION_MAX_DB:
                    return val
    return None


def raw_counts_to_dbm(
    raw_counts: np.ndarray,
    offset_dbm: float = TINYSA4_RAW_OFFSET_DBM,
    scale: float = TINYSA4_RAW_SCALE,
) -> np.ndarray:
    """Convert tinySA4 uint16 raw level counts to dBm.

    Official tinySA Ultra (tinySA4) formula:
        dBm = (raw_uint16 / 32.0) - 174.0
    """
    return (raw_counts.astype(np.float64) / float(scale)) - float(offset_dbm)


def build_frequency_axis(start_hz: int, stop_hz: int, points: int) -> np.ndarray:
    """Generate the linearly spaced frequency array in Hz for a sweep."""
    if points <= 0:
        raise ProtocolError(f"Point count must be positive, got {points}.")
    return np.linspace(float(start_hz), float(stop_hz), int(points), dtype=np.float64)


def parse_scanraw_frame(
    frame_bytes: bytes,
    expected_points: int | None = None,
    offset_dbm: float = TINYSA4_RAW_OFFSET_DBM,
) -> np.ndarray:
    """Parse a single binary `scanraw` frame into an array of dBm values.

    Expected wire layout:
        b'{' + N * (b'x', LSB, MSB) + b'}'

    Raises ProtocolError on framing errors, missing `x` point markers, or
    point-count mismatch.
    """
    if len(frame_bytes) < 2:
        raise ProtocolError(f"scanraw frame too short ({len(frame_bytes)} bytes).")
    if frame_bytes[0] != SCANRAW_FRAME_START or frame_bytes[-1] != SCANRAW_FRAME_END:
        raise ProtocolError(
            f"scanraw frame missing '{{'/'}}' delimiters "
            f"(got start=0x{frame_bytes[0]:02x}, end=0x{frame_bytes[-1]:02x})."
        )

    payload = frame_bytes[1:-1]
    if len(payload) == 0 or (len(payload) % SCANRAW_BYTES_PER_POINT) != 0:
        raise ProtocolError(
            f"scanraw payload length {len(payload)} is not a positive multiple of "
            f"{SCANRAW_BYTES_PER_POINT} bytes."
        )

    point_count = len(payload) // SCANRAW_BYTES_PER_POINT
    if expected_points is not None and point_count != expected_points:
        raise ProtocolError(
            f"scanraw point count mismatch: expected {expected_points}, got {point_count}."
        )

    records = np.frombuffer(payload, dtype=_SCANRAW_POINT_DTYPE)
    if not np.all(records["marker"] == SCANRAW_POINT_MARKER):
        bad_indices = np.nonzero(records["marker"] != SCANRAW_POINT_MARKER)[0]
        first_bad = int(bad_indices[0])
        raise ProtocolError(
            f"scanraw marker byte mismatch at point {first_bad}: "
            f"expected 0x78 ('x'), got 0x{int(records['marker'][first_bad]):02x}."
        )

    return raw_counts_to_dbm(records["raw"], offset_dbm=offset_dbm)


def extract_scanraw_frames(
    buffer: bytes,
    expected_points: int,
) -> tuple[list[bytes], bytes]:
    """Extract all complete `scanraw` frames from an arbitrary streaming byte buffer.

    IMPORTANT: Because binary uint16 amplitudes can legitimately contain the bytes
    0x7B ('{') or 0x7D ('}') (for example, -82.09 dBm has LSB 0x7D), we NEVER
    split frames by searching for '}'. Instead we use the exact expected frame
    length `2 + 3 * expected_points` and validate the opening '{', closing '}',
    and all 'x' point markers before accepting a frame.

    Returns:
        (frames, remaining_bytes)
    """
    if expected_points <= 0:
        raise ProtocolError(f"expected_points must be positive, got {expected_points}.")

    frame_len = 2 + SCANRAW_BYTES_PER_POINT * expected_points
    frames: list[bytes] = []
    pos = 0
    buf_len = len(buffer)

    while pos < buf_len:
        start = buffer.find(b"{", pos)
        if start == -1:
            # Discard leading command echo / prompt bytes that cannot start a frame
            return frames, b""

        if buf_len - start < frame_len:
            # Wait for more serial bytes to arrive
            return frames, buffer[start:]

        candidate = buffer[start : start + frame_len]
        if candidate[-1] == SCANRAW_FRAME_END and _has_valid_scanraw_markers(candidate):
            frames.append(candidate)
            pos = start + frame_len
        else:
            # False '{' (e.g. inside text noise/echo); advance by 1 and resync
            pos = start + 1

    return frames, b""


def _has_valid_scanraw_markers(frame: bytes) -> bool:
    """Fast check that every 3-byte point tuple inside `{...}` starts with b'x'."""
    payload = frame[1:-1]
    records = np.frombuffer(payload, dtype=_SCANRAW_POINT_DTYPE)
    return bool(np.all(records["marker"] == SCANRAW_POINT_MARKER))


def parse_scan_text_response(
    raw: bytes,
    sent_command: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Parse fallback text `scan start stop points 3` output into (freq_hz, dbm).

    Each data line has whitespace-separated `<frequency_hz> <amplitude_dbm>`
    (optionally followed by stored trace data if outmask includes bit 4).
    """
    cleaned = strip_shell_response(raw, sent_command=sent_command)
    freqs: list[float] = []
    levels: list[float] = []

    for line in cleaned.splitlines():
        match = _FLOAT_PAIR_RE.match(line)
        if not match:
            continue
        freqs.append(float(match.group(1)))
        levels.append(float(match.group(2)))

    if not freqs:
        raise ProtocolError(
            f"Text `scan` response contained no valid frequency/level rows: {cleaned[:160]!r}"
        )

    return np.asarray(freqs, dtype=np.float64), np.asarray(levels, dtype=np.float64)


def estimate_sweep_time_s(
    start_hz: int,
    stop_hz: int,
    points: int,
    rbw_khz: float | None,
) -> float:
    """Estimate tinySA Ultra+ sweep duration in seconds for UI display/warnings.

    Narrower RBW increases digital IF filter settling time dramatically (roughly
    inversely proportional to RBW^2 at very narrow RBWs on tinySA Ultra).
    This is an informational estimate; actual measured sweep time is shown live.
    """
    span_hz = max(1.0, float(stop_hz - start_hz))
    step_khz = (span_hz / max(1, points - 1)) / 1e3

    if rbw_khz is None:
        # Auto RBW roughly tracks step size, clamped to filter range
        effective_rbw_khz = max(3.0, min(600.0, step_khz * 1.5))
    else:
        effective_rbw_khz = rbw_khz

    # Empirical tinySA Ultra+ settling model: ~0.6 ms/point fast baseline + filter charge time
    if effective_rbw_khz >= 100.0:
        ms_per_point = 0.65
    elif effective_rbw_khz >= 30.0:
        ms_per_point = 1.4
    elif effective_rbw_khz >= 10.0:
        ms_per_point = 3.2
    elif effective_rbw_khz >= 3.0:
        ms_per_point = 10.0
    elif effective_rbw_khz >= 1.0:
        ms_per_point = 32.0
    else:  # 0.2 kHz
        ms_per_point = 160.0

    # Extra sweep steps occur when RBW is narrower than frequency step (multi-measurement bins)
    coverage_factor = max(1.0, min(12.0, step_khz / max(0.2, effective_rbw_khz)))
    return round((points * ms_per_point * (0.5 + 0.5 * coverage_factor)) / 1000.0, 2)
