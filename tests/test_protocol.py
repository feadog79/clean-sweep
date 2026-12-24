"""Pure-function unit tests for tinySA Ultra+ (tinySA4) serial protocol."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from pedestal_rf.devices.base import ConfigurationError, FrequencyRangeError, ProtocolError
from pedestal_rf.devices.protocol import (
    SCANRAW_OPT_CONTINUOUS_UNBUFFERED,
    TINYSA4_RAW_OFFSET_DBM,
    TINYSA4_RAW_SCALE,
    build_abort_command,
    build_abort_enable_command,
    build_attenuate_command,
    build_configure_commands,
    build_connect_reset_commands,
    build_lna_command,
    build_rbw_command,
    build_scan_command,
    build_scanraw_command,
    detect_device_lockout,
    estimate_sweep_time_s,
    extract_scanraw_frames,
    is_tinysa_ultra_version,
    parse_deviceid_response,
    parse_info_response,
    parse_scan_text_response,
    parse_scanraw_frame,
    parse_version_response,
    points_for_step,
    raw_counts_to_dbm,
    validate_tinysa4_settings,
)
from pedestal_rf.models import SafetyLevel, SweepSettings, evaluate_input_safety


def make_scanraw_frame(raw_counts: list[int]) -> bytes:
    """Helper to synthesize exact tinySA4 wire bytes: '{' + ('x', LSB, MSB)*N + '}'."""
    body = b"".join(struct.pack("<cH", b"x", val) for val in raw_counts)
    return b"{" + body + b"}"


def dbm_to_tinysa4_raw(dbm: float) -> int:
    return int(round((dbm + TINYSA4_RAW_OFFSET_DBM) * TINYSA4_RAW_SCALE))


class TestRawToDbmConversion:
    def test_tinysa4_official_formula(self) -> None:
        # tinySA4 (Ultra family): dBm = raw / 32.0 - 174.0
        counts = np.array([0, 2368, 3968, 5568, 5888], dtype=np.uint16)
        dbm = raw_counts_to_dbm(counts)
        expected = np.array([-174.0, -100.0, -50.0, 0.0, 10.0], dtype=np.float64)
        np.testing.assert_allclose(dbm, expected, atol=1e-9)

    def test_lsb_containing_brace_bytes_decodes_accurately(self) -> None:
        # 0x0B7D = 2941 -> LSB is 0x7D (b'}'), value = 2941/32 - 174 = -82.09375 dBm
        # 0x0B7B = 2939 -> LSB is 0x7B (b'{'), value = 2939/32 - 174 = -82.15625 dBm
        raw_vals = [0x0B7D, 0x0B7B, 0x7D7B, 0x7B7D]
        frame = make_scanraw_frame(raw_vals)
        amps = parse_scanraw_frame(frame, expected_points=4)
        expected = np.array([(v / 32.0) - 174.0 for v in raw_vals])
        np.testing.assert_allclose(amps, expected, atol=1e-9)


class TestScanrawParsingAndFraming:
    def test_parse_valid_frame(self) -> None:
        target_dbm = [-105.0, -82.09375, -45.5, -12.25, 0.0]
        raw_vals = [dbm_to_tinysa4_raw(v) for v in target_dbm]
        frame = make_scanraw_frame(raw_vals)

        parsed = parse_scanraw_frame(frame, expected_points=len(raw_vals))
        np.testing.assert_allclose(parsed, target_dbm, atol=1.0 / 32.0)

    def test_parse_rejects_bad_delimiters(self) -> None:
        frame = make_scanraw_frame([2400, 2500])
        with pytest.raises(ProtocolError):
            parse_scanraw_frame(frame[1:], expected_points=2)
        with pytest.raises(ProtocolError):
            parse_scanraw_frame(frame[:-1], expected_points=2)

    def test_parse_rejects_bad_marker_byte(self) -> None:
        bad = b"{" + struct.pack("<cH", b"x", 2400) + struct.pack("<cH", b"z", 2500) + b"}"
        with pytest.raises(ProtocolError, match="marker byte mismatch"):
            parse_scanraw_frame(bad, expected_points=2)

    def test_parse_rejects_point_count_mismatch(self) -> None:
        frame = make_scanraw_frame([2400, 2500, 2600])
        with pytest.raises(ProtocolError, match="point count mismatch"):
            parse_scanraw_frame(frame, expected_points=2)

    def test_extract_frames_across_arbitrary_chunks_with_embedded_braces(self) -> None:
        # Deliberately include 0x7D ('}') and 0x7B ('{') in payload bytes!
        f1 = make_scanraw_frame([0x0B7D, 0x0B7B, 0x0A00, 0x0C7D, 0x0D7B])
        f2 = make_scanraw_frame([0x0900, 0x0B7D, 0x0B7D, 0x0B7B, 0x1000])
        # Include command echo with stray '{' before the actual binary stream
        wire = b"scanraw 470000000 700000000 5 3\r\nnoise{echo" + f1 + f2 + b"ch> "

        buf = b""
        extracted: list[bytes] = []
        # Feed 4 bytes at a time to exercise partial-frame reassembly
        for i in range(0, len(wire), 4):
            buf += wire[i : i + 4]
            frames, buf = extract_scanraw_frames(buf, expected_points=5)
            extracted.extend(frames)

        assert len(extracted) == 2
        assert extracted[0] == f1
        assert extracted[1] == f2

    def test_parse_text_scan_fallback(self) -> None:
        raw = (
            b"scan 470000000 472000000 3 3\r\n"
            b"470000000 -98.250000\r\n"
            b"471000000 -54.125000\r\n"
            b"472000000 -101.500000\r\n"
            b"ch> "
        )
        freqs, amps = parse_scan_text_response(raw, sent_command="scan 470000000 472000000 3 3")
        np.testing.assert_allclose(freqs, [470e6, 471e6, 472e6])
        np.testing.assert_allclose(amps, [-98.25, -54.125, -101.5])

    def test_parse_text_scan_rejects_empty_output(self) -> None:
        with pytest.raises(ProtocolError):
            parse_scan_text_response(b"scan?\r\nch> ")


class TestIdentityAndCommands:
    def test_version_and_info_parsing(self) -> None:
        v_raw = b"version\r\ntinySA4_v1.4-197-g1234567\r\nch> "
        v = parse_version_response(v_raw)
        assert v == "tinySA4_v1.4-197-g1234567"
        assert is_tinysa_ultra_version(v)

        assert not is_tinysa_ultra_version("tinySA_v1.4-100")
        assert not is_tinysa_ultra_version("NanoVNA-H4 v1.2.20")

        info_raw = b"info\r\nBoard: tinySA4 ZS406\r\nBuild Time: Feb 2026\r\nch> "
        info = parse_info_response(info_raw)
        assert "Board: tinySA4 ZS406" in info
        assert "ch>" not in info

        dev_raw = b"deviceid\r\ndeviceid 40600123\r\nch> "
        assert parse_deviceid_response(dev_raw) == "40600123"
        assert parse_deviceid_response(b"deviceid\r\ndeviceid?\r\nch> ") == ""

    def test_command_builders(self) -> None:
        assert build_rbw_command(None) == b"rbw auto\r"
        assert build_rbw_command(0.2) == b"rbw 0.2\r"
        assert build_rbw_command(10.0) == b"rbw 10\r"
        assert build_lna_command(False) == b"lna off\r"
        assert build_lna_command(True) == b"lna on\r"
        assert build_attenuate_command(None) == b"attenuate auto\r"
        assert build_attenuate_command(15) == b"attenuate 15\r"
        assert build_abort_enable_command(True) == b"abort on\r"
        assert build_abort_command() == b"abort\r"
        assert (
            build_scanraw_command(470_000_000, 700_000_000, 450, SCANRAW_OPT_CONTINUOUS_UNBUFFERED)
            == b"scanraw 470000000 700000000 450 3\r"
        )
        assert build_scan_command(470_000_000, 700_000_000, 450, 3) == b"scan 470000000 700000000 450 3\r"

    def test_configure_commands_respect_lna_attenuator_exclusivity(self) -> None:
        s_off = SweepSettings(470_000_000, 700_000_000, 450, rbw_khz=30.0, lna=False, attenuation_db=10)
        assert build_configure_commands(s_off) == [
            b"ultra off\r",
            b"rbw 30\r",
            b"lna off\r",
            b"attenuate 10\r",
        ]

        s_on = SweepSettings(470_000_000, 700_000_000, 450, rbw_khz=None, lna=True, attenuation_db=None)
        assert build_configure_commands(s_on) == [
            b"ultra off\r",
            b"rbw auto\r",
            b"attenuate 0\r",
            b"lna on\r",
        ]

        s_ultra = SweepSettings(
            5_150_000_000, 5_400_000_000, 450, rbw_khz=100.0, lna=False, attenuation_db=0, ultra_mode=True
        )
        assert build_configure_commands(s_ultra) == [
            b"ultra on\r",
            b"rbw 100\r",
            b"lna off\r",
            b"attenuate 0\r",
        ]

    def test_validation_blocks_above_900mhz_normal_mode(self) -> None:
        with pytest.raises(FrequencyRangeError, match="900 MHz"):
            validate_tinysa4_settings(SweepSettings(470_000_000, 950_000_000, 450, ultra_mode=False))

        # Ultra mode explicitly enabled allows up to 5.4 GHz, blocks > 5.4 GHz
        valid_ultra = validate_tinysa4_settings(
            SweepSettings(5_150_000_000, 5_400_000_000, 450, ultra_mode=True)
        )
        assert valid_ultra.ultra_mode is True
        with pytest.raises(FrequencyRangeError, match="5.4 GHz"):
            validate_tinysa4_settings(
                SweepSettings(5_150_000_000, 5_600_000_000, 450, ultra_mode=True)
            )

        with pytest.raises(FrequencyRangeError, match="100 kHz"):
            validate_tinysa4_settings(SweepSettings(50_000, 700_000_000, 450))

        with pytest.raises(ConfigurationError, match="mutually exclusive"):
            validate_tinysa4_settings(
                SweepSettings(470_000_000, 700_000_000, 450, lna=True, attenuation_db=10)
            )

        with pytest.raises(ConfigurationError, match="Unsupported RBW"):
            validate_tinysa4_settings(SweepSettings(470_000_000, 700_000_000, 450, rbw_khz=42.0))

    def test_sweep_time_increases_with_narrower_rbw(self) -> None:
        t_wide = estimate_sweep_time_s(470_000_000, 700_000_000, 450, 300.0)
        t_mid = estimate_sweep_time_s(470_000_000, 700_000_000, 450, 10.0)
        t_narrow = estimate_sweep_time_s(470_000_000, 700_000_000, 450, 0.2)
        assert t_wide < t_mid < t_narrow

    def test_connect_reset_lockout_detection_and_grid_math(self) -> None:
        reset_cmds = build_connect_reset_commands()
        assert b"caloutput off\r" in reset_cmds
        assert reset_cmds[0] == b"caloutput off\r"
        assert b"mode low input\r" in reset_cmds
        assert b"ultra off\r" in reset_cmds
        assert b"lna off\r" in reset_cmds
        assert b"attenuate auto\r" in reset_cmds
        assert b"ext_gain 0\r" in reset_cmds
        assert b"spur auto\r" in reset_cmds

        # Endpoint-inclusive (+1) 25 kHz grid math
        assert points_for_step(470_000_000, 616_000_000, 25_000.0) == 5841
        assert points_for_step(470_000_000, 608_000_000, 25_000.0) == 5521

        # Touchscreen / USB Disk lockouts
        assert "keypad" in (detect_device_lockout(b"scanraw ...\r\nkeypad active\r\nch> ") or "").lower()
        assert "usb disk" in (detect_device_lockout(b"usb disk mode active\r\nch> ") or "").lower()
        assert detect_device_lockout(b"version\r\ntinySA4_v1.4\r\nch> ") is None


class TestInputSafetyEvaluation:
    def test_safety_thresholds(self) -> None:
        freqs = np.array([500e6, 550e6, 600e6])

        safe = evaluate_input_safety(freqs, np.array([-90.0, -45.0, -85.0]))
        assert safe.level == SafetyLevel.OK

        warn = evaluate_input_safety(freqs, np.array([-90.0, -8.5, -85.0]))
        assert warn.level == SafetyLevel.WARNING
        assert warn.peak_freq_hz == 550e6

        danger = evaluate_input_safety(freqs, np.array([-90.0, -1.0, -85.0]))
        assert danger.level == SafetyLevel.DANGER
        assert "+6 dBm" in danger.message

    def test_input_safety_model_dependent_limits(self) -> None:
        from pedestal_rf.devices.profiles import (
            TINYSA_BASIC_PROFILE,
            TINYSA_ZS405_PROFILE,
            TINYSA_ZS406_PROFILE,
            TINYSA_ZS407_PROFILE,
        )
        from pedestal_rf.devices.rfexplorer_protocol import RFE_WSUB1G_PROFILE

        freqs = np.array([500e6, 550e6, 600e6])
        warn_amps = np.array([-90.0, -8.5, -85.0])
        danger_amps = np.array([-90.0, -1.0, -85.0])

        # Default (unknown model) uses +6 dBm
        assert "+6 dBm" in evaluate_input_safety(freqs, warn_amps).message
        assert "+6 dBm" in evaluate_input_safety(freqs, danger_amps).message

        # Ultra family profiles use +6 dBm
        for profile in (TINYSA_ZS405_PROFILE, TINYSA_ZS406_PROFILE, TINYSA_ZS407_PROFILE):
            caps = profile.to_capabilities()
            assert caps.max_safe_input_dbm == 6.0
            res_w = evaluate_input_safety(freqs, warn_amps, max_safe_input_dbm=caps.max_safe_input_dbm)
            res_d = evaluate_input_safety(freqs, danger_amps, max_safe_input_dbm=caps.max_safe_input_dbm)
            assert res_w.level == SafetyLevel.WARNING and "+6 dBm" in res_w.message
            assert res_d.level == SafetyLevel.DANGER and "+6 dBm" in res_d.message

        # Original tinySA Basic uses +10 dBm
        basic_caps = TINYSA_BASIC_PROFILE.to_capabilities()
        assert basic_caps.max_safe_input_dbm == 10.0
        basic_w = evaluate_input_safety(freqs, warn_amps, max_safe_input_dbm=basic_caps.max_safe_input_dbm)
        basic_d = evaluate_input_safety(freqs, danger_amps, max_safe_input_dbm=basic_caps.max_safe_input_dbm)
        assert "+10 dBm" in basic_w.message
        assert "+10 dBm" in basic_d.message

        # RF Explorer does not invent a numeric figure
        rfe_caps = RFE_WSUB1G_PROFILE.to_capabilities()
        assert rfe_caps.max_safe_input_dbm is None
        rfe_d = evaluate_input_safety(freqs, danger_amps, max_safe_input_dbm=rfe_caps.max_safe_input_dbm)
        assert rfe_d.level == SafetyLevel.DANGER
        assert "+6 dBm" not in rfe_d.message
        assert "+10 dBm" not in rfe_d.message
        assert "—" not in rfe_d.message
