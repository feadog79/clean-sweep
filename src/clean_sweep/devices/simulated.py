"""Simulated tinySA Ultra+ driver for hardware-free operation and testing.

Generates realistic live-venue UHF RF sweeps: thermal noise floor,
broadband 6 MHz DTV channels, narrowband wireless microphone carriers
(470–700 MHz and 800 MHz duplex gap), intermittent bursts, and physically
plausible responses to RBW, LNA, and input attenuation settings.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from clean_sweep.devices.base import DeviceDisconnectedError, SpectrumAnalyzerDriver
from clean_sweep.devices.diagnostics import DiagnosticDumpSample
from clean_sweep.devices.profiles import (
    TinySAModel,
    TinySAProfile,
    get_tinysa_profile,
)
from clean_sweep.devices.rfexplorer_protocol import (
    RFExplorerModel,
    RFExplorerProfile,
    build_rfe_s_frame,
    estimate_rfe_rbw_khz,
    get_rfe_profile,
    validate_rfe_settings,
)
from clean_sweep.devices.protocol import (
    build_frequency_axis,
    build_scanraw_command,
    validate_tinysa4_settings,
)
from clean_sweep.devices.segmented import (
    SegmentSizeComparison,
    evaluate_segment_size_agreement,
    plan_segments,
    stitch_segments,
)
from clean_sweep.devices.verification import UnitVerificationResult, evaluate_cal_sweep
from clean_sweep.models import (
    NORMAL_MODE_MAX_HZ,
    DeviceCapabilities,
    DeviceInfo,
    Sweep,
    SweepSettings,
)


@dataclass(frozen=True)
class SimulatedCarrier:
    """Narrowband RF carrier (e.g. UHF wireless microphone transmitter)."""

    freq_hz: float
    peak_dbm: float
    bandwidth_hz: float = 200_000.0
    intermittent_period_s: float | None = None  # If set, cycles ON/OFF


@dataclass(frozen=True)
class SimulatedDtvChannel:
    """6 MHz wide ATSC DTV broadcast channel with pilot tone."""

    center_hz: float
    level_dbm: float
    width_hz: float = 6_000_000.0


DEFAULT_CARRIERS: tuple[SimulatedCarrier, ...] = (
    # FM broadcast & VHF wireless mic band (Normal mode)
    SimulatedCarrier(101_100_000.0, -44.0, 200_000.0),
    SimulatedCarrier(184_200_000.0, -52.0, 200_000.0),
    SimulatedCarrier(202_600_000.0, -49.0, 200_000.0, intermittent_period_s=8.0),
    # UHF wireless mic band (470–700 MHz)
    SimulatedCarrier(492_400_000.0, -48.0, 220_000.0),
    SimulatedCarrier(534_125_000.0, -42.5, 220_000.0),
    SimulatedCarrier(558_750_000.0, -54.0, 200_000.0, intermittent_period_s=6.0),
    SimulatedCarrier(608_200_000.0, -58.5, 240_000.0),
    SimulatedCarrier(654_500_000.0, -46.0, 200_000.0, intermittent_period_s=9.0),
    # 800 MHz band (duplex gap / ISM / regional wireless)
    SimulatedCarrier(823_500_000.0, -51.0, 220_000.0),
    SimulatedCarrier(830_250_000.0, -45.0, 220_000.0, intermittent_period_s=7.0),
    SimulatedCarrier(863_500_000.0, -56.0, 200_000.0),
    # Ultra mode bands (> 900 MHz up to 5.4 GHz)
    SimulatedCarrier(915_200_000.0, -50.0, 500_000.0, intermittent_period_s=5.0),     # 900 MHz ISM
    SimulatedCarrier(1_921_536_000.0, -46.0, 1_700_000.0),                            # DECT intercom ch 4
    SimulatedCarrier(1_926_720_000.0, -51.0, 1_700_000.0, intermittent_period_s=7.0), # DECT intercom ch 1
)

DEFAULT_DTV_CHANNELS: tuple[SimulatedDtvChannel, ...] = (
    # UHF DTV & LTE
    SimulatedDtvChannel(479_000_000.0, -64.0),  # Ch 15 (476–482 MHz)
    SimulatedDtvChannel(521_000_000.0, -57.0),  # Ch 22 (518–524 MHz)
    SimulatedDtvChannel(575_000_000.0, -68.0),  # Ch 31 (572–578 MHz)
    SimulatedDtvChannel(629_000_000.0, -61.0),  # Ch 40 (626–632 MHz)
    SimulatedDtvChannel(796_000_000.0, -66.0, width_hz=10_000_000.0),  # LTE downlink
    # 2.4 GHz Wi-Fi channels (20 MHz wide)
    SimulatedDtvChannel(2_412_000_000.0, -54.0, width_hz=20_000_000.0),  # Wi-Fi Ch 1
    SimulatedDtvChannel(2_437_000_000.0, -49.0, width_hz=20_000_000.0),  # Wi-Fi Ch 6
    SimulatedDtvChannel(2_462_000_000.0, -58.0, width_hz=20_000_000.0),  # Wi-Fi Ch 11
    # 5 GHz Wi-Fi / wireless intercom channels (up to 5.4 GHz on ZS406)
    SimulatedDtvChannel(5_180_000_000.0, -56.0, width_hz=20_000_000.0),  # UNII-1 Ch 36
    SimulatedDtvChannel(5_260_000_000.0, -60.0, width_hz=40_000_000.0),  # UNII-2A Ch 52/56
    SimulatedDtvChannel(5_320_000_000.0, -53.0, width_hz=20_000_000.0),  # UNII-2A Ch 64
)


class SimulatedDriver(SpectrumAnalyzerDriver):
    """Realistic software-simulated tinySA Ultra+ ZS406 driver."""

    DRIVER_NAME = "simulated_tinysa_ultra_plus"

    def __init__(
        self,
        *,
        model: TinySAModel | RFExplorerModel | str = TinySAModel.ULTRA_PLUS_ZS406,
        sweep_interval_s: float = 0.12,
        seed: int | None = None,
        carriers: tuple[SimulatedCarrier, ...] = DEFAULT_CARRIERS,
        dtv_channels: tuple[SimulatedDtvChannel, ...] = DEFAULT_DTV_CHANNELS,
    ) -> None:
        self._profile: TinySAProfile | RFExplorerProfile = self._resolve_profile(model)
        self._sweep_interval_s = max(0.01, float(sweep_interval_s))
        self._rng = np.random.default_rng(seed)
        self._carriers = carriers
        self._dtv_channels = dtv_channels

        self._connected = False
        self._stop_event = threading.Event()
        self._settings = SweepSettings(
            start_hz=450_000_000,
            stop_hz=616_000_000,
            points=1661,
            rbw_khz=100.0,
            lna=False,
            attenuation_db=0 if not self._is_rfe() else None,
            segment_size=self._profile.default_segment_size,
            overlap_mhz=2.0,
        )
        self._overload_test_dbm: float | None = None
        self._inject_segment_step_db: float | None = None
        self._inject_segment_step_sequence: list[float] = []
        self._inject_step_cursor: int = 0
        self._wideband_occupancy_mhz: tuple[tuple[float, float, float], ...] = ()
        self._progress_callback = None
        self.cal_output_active: bool = False
        self.cal_output_off_calls: int = 0
        self._cal_override_peak_dbm: float | None = None
        self._cal_override_freq_offset_hz: float = 0.0
        self._cal_override_error: Exception | None = None
        self._cal_override_delay_s: float = 0.0
        self._simulated_internal_spurs: tuple[tuple[float, float], ...] = ()
        self._simulate_empty_spectrum: bool = False
        self._device_info = self._build_device_info()

    @staticmethod
    def _resolve_profile(
        model: TinySAModel | RFExplorerModel | str,
    ) -> TinySAProfile | RFExplorerProfile:
        if isinstance(model, RFExplorerModel):
            return get_rfe_profile(model)
        if isinstance(model, TinySAModel):
            return get_tinysa_profile(model)
        raw = str(model)
        if raw.startswith("rfe_"):
            return get_rfe_profile(raw)
        return get_tinysa_profile(raw)

    def _is_rfe(self) -> bool:
        return isinstance(self._profile, RFExplorerProfile)

    def _build_device_info(self) -> DeviceInfo:
        if isinstance(self._profile, RFExplorerProfile):
            return DeviceInfo(
                device_id=f"SIM-{self._profile.model.value}",
                model=f"{self._profile.display_name} (Simulated)",
                firmware_version="01.33-sim",
                hardware_info=f"Simulated {self._profile.display_name}",
                port=f"sim://{self._profile.model.value}",
                driver_name=self.DRIVER_NAME,
                model_id=self._profile.model.value,
                tested=self._profile.tested,
                device_family="rfexplorer",
            )
        return DeviceInfo(
            device_id=f"SIM-{self._profile.model.value}",
            model=f"{self._profile.display_name} (Simulated)",
            firmware_version=(
                "tinySA4_v1.4-sim" if self._profile.model != TinySAModel.BASIC else "tinySA_v1.3-sim"
            ),
            hardware_info=f"Simulated {self._profile.display_name}",
            port=f"sim://{self._profile.model.value}",
            driver_name=self.DRIVER_NAME,
            model_id=self._profile.model.value,
            tested=self._profile.tested,
            device_family="tinysa",
        )

    @property
    def profile(self) -> TinySAProfile | RFExplorerProfile:
        return self._profile

    def set_model(self, model: TinySAModel | RFExplorerModel | str) -> DeviceInfo:
        """Switch the emulated tinySA or RF Explorer model profile."""
        self._profile = self._resolve_profile(model)
        self._device_info = self._build_device_info()
        return self._device_info

    @property
    def is_connected(self) -> bool:
        return self._connected

    def set_overload_test_level(self, peak_dbm: float | None) -> None:
        """Optional hook to inject a high-level signal (e.g. -2 dBm) to test safety warnings."""
        self._overload_test_dbm = peak_dbm

    def set_segment_step_injection(self, step_db: float | None) -> None:
        """Optional test hook to inject a dB offset into segment >= 1 across passes."""
        self._inject_segment_step_db = step_db

    def set_segment_step_sequence(self, sequence_db: list[float] | tuple[float, ...] | None) -> None:
        """Optional hook injecting a per-pass signed offset into segment >= 1 for multi-pass tests."""
        self._inject_segment_step_sequence = list(sequence_db) if sequence_db else []
        self._inject_step_cursor = 0

    def set_wideband_occupancy_mhz(
        self,
        ranges_dbm: tuple[tuple[float, float, float], ...] | list[tuple[float, float, float]] | None,
    ) -> None:
        """Optional hook injecting flat elevated wideband energy across `(lo_mhz, hi_mhz, level_dbm)`."""
        self._wideband_occupancy_mhz = tuple(ranges_dbm) if ranges_dbm else ()

    def set_progress_callback(self, callback) -> None:
        self._progress_callback = callback

    def set_cal_verification_override(
        self,
        *,
        peak_dbm: float | None = None,
        freq_offset_hz: float = 0.0,
        error: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        """Test hook to force specific CAL verification outcomes or delays."""
        self._cal_override_peak_dbm = peak_dbm
        self._cal_override_freq_offset_hz = float(freq_offset_hz)
        self._cal_override_error = error
        self._cal_override_delay_s = max(0.0, float(delay_s))

    def set_simulated_internal_spurs(
        self, spurs: list[tuple[float, float]] | tuple[tuple[float, float], ...] | None
    ) -> None:
        """Test hook injecting narrow internal spurs as `(freq_mhz, level_dbm)` tuples."""
        self._simulated_internal_spurs = tuple((float(f), float(lvl)) for f, lvl in (spurs or ()))

    def set_simulate_empty_spectrum(self, enabled: bool) -> None:
        """Test hook to suppress DTV/carriers and emit noise-floor-only sweeps."""
        self._simulate_empty_spectrum = bool(enabled)

    def ensure_cal_output_off(self) -> bool:
        """Mark simulated CAL output OFF and record the call for safety assertions."""
        self.cal_output_active = False
        self.cal_output_off_calls += 1
        return True

    def connect(self, port: str | None = None) -> DeviceInfo:
        self._connected = True
        self._stop_event.clear()
        self.ensure_cal_output_off()
        return self._device_info

    def disconnect(self) -> None:
        self._stop_event.set()
        self.ensure_cal_output_off()
        self._connected = False

    def identify(self) -> DeviceInfo:
        if not self._connected:
            raise DeviceDisconnectedError("Simulated driver is not connected.")
        return self._device_info

    def get_capabilities(self) -> DeviceCapabilities:
        return self._profile.to_capabilities(simulated=True)

    def configure(
        self,
        start_hz: int,
        stop_hz: int,
        points: int,
        rbw: float | None = None,
        lna: bool = False,
        attenuation: int | None = None,
        ultra_mode: bool = False,
        cable_offset_db: float = 0.0,
        segment_size: int = 450,
        overlap_mhz: float = 2.0,
        avoid_ranges_mhz: tuple[tuple[float, float], ...] = (),
    ) -> SweepSettings:
        if isinstance(self._profile, RFExplorerProfile):
            clamped_seg = max(112, min(self._profile.max_points_per_sweep, int(segment_size)))
            est_rbw = estimate_rfe_rbw_khz(
                (stop_hz - start_hz) * (clamped_seg / max(1, points)),
                clamped_seg,
            )
            settings = SweepSettings(
                start_hz=int(start_hz),
                stop_hz=int(stop_hz),
                points=int(points),
                rbw_khz=est_rbw,
                lna=bool(lna and self._profile.supports_lna),
                attenuation_db=attenuation if self._profile.attenuation_options_db else None,
                ultra_mode=False,
                cable_offset_db=float(cable_offset_db),
                segment_size=clamped_seg,
                overlap_mhz=float(overlap_mhz),
                avoid_ranges_mhz=tuple((float(lo), float(hi)) for lo, hi in avoid_ranges_mhz),
            )
            validate_rfe_settings(settings, profile=self._profile)
        else:
            settings = SweepSettings(
                start_hz=int(start_hz),
                stop_hz=int(stop_hz),
                points=int(points),
                rbw_khz=rbw,
                lna=bool(lna),
                attenuation_db=attenuation,
                ultra_mode=bool(ultra_mode),
                cable_offset_db=float(cable_offset_db),
                segment_size=max(51, int(segment_size)),
                overlap_mhz=float(overlap_mhz),
                avoid_ranges_mhz=tuple((float(lo), float(hi)) for lo, hi in avoid_ranges_mhz),
            )
            validate_tinysa4_settings(settings, profile=self._profile)
        self._settings = settings
        return settings

    def run_cal_verification(self, *, progress_callback=None) -> UnitVerificationResult:
        """Simulate the CAL output verification check (tinySA only)."""
        if not self._connected:
            raise DeviceDisconnectedError("Simulated driver is not connected.")
        if isinstance(self._profile, RFExplorerProfile):
            raise DeviceDisconnectedError("RF Explorer models do not have a built-in CAL output.")

        def _emit_stage(stage: str) -> None:
            if progress_callback is not None:
                try:
                    progress_callback(stage)
                except Exception:
                    pass

        self._stop_event.clear()
        try:
            _emit_stage("enable_cal")
            self.cal_output_active = True
            if self._cal_override_delay_s > 0:
                if self._stop_event.wait(self._cal_override_delay_s * 0.5):
                    raise RuntimeError("CAL verification cancelled.")
            if self._stop_event.is_set():
                raise RuntimeError("CAL verification cancelled.")
            _emit_stage("sweep")
            if self._cal_override_delay_s > 0:
                if self._stop_event.wait(self._cal_override_delay_s * 0.5):
                    raise RuntimeError("CAL verification cancelled.")
            if self._cal_override_error is not None:
                raise self._cal_override_error
            if self._stop_event.is_set():
                raise RuntimeError("CAL verification cancelled.")

            cal_hz = self._profile.cal_freq_hz
            freqs = build_frequency_axis(cal_hz - 500_000, cal_hz + 500_000, 201)
            amps = -98.0 + self._rng.normal(0.0, 0.4, size=freqs.size)
            target_hz = cal_hz + self._cal_override_freq_offset_hz
            peak_idx = int(np.argmin(np.abs(freqs - target_hz)))
            if self._cal_override_peak_dbm is not None:
                amps[peak_idx] = float(self._cal_override_peak_dbm)
            else:
                amps[peak_idx] = self._profile.cal_expected_dbm + float(self._rng.normal(0.0, 0.35))
            _emit_stage("evaluate")
            return evaluate_cal_sweep(
                freqs,
                amps,
                profile=self._profile,
                device_id=self._device_info.device_id,
                firmware_version=self._device_info.firmware_version,
            )
        finally:
            _emit_stage("disable_cal")
            self.ensure_cal_output_off()

    def collect_diagnostic_dumps(self) -> list[DiagnosticDumpSample]:
        """Generate synthetic raw byte dumps for diagnostic ZIP testing."""
        if isinstance(self._profile, RFExplorerProfile):
            amps = -96.0 + self._rng.normal(0.0, 1.0, size=112)
            amps[56] = -52.0
            return [
                DiagnosticDumpSample(
                    label="rfe_c0_config",
                    command="#C0",
                    start_hz=0,
                    stop_hz=0,
                    points=0,
                    rbw_khz=None,
                    lna=False,
                    attenuation_db=None,
                    raw_bytes=(
                        b"#C2-M:010,255,01.33\r\n"
                        b"#C2-F:0470000,108108,+000,-120,0112,0,0,0000050,0960000,0959950,0100\r\n"
                    ),
                ),
                DiagnosticDumpSample(
                    label="rfe_uhf_470_482_raw",
                    command="#C2-F:0470000,0482000,+000,-120",
                    start_hz=470_000_000,
                    stop_hz=482_000_000,
                    points=112,
                    rbw_khz=100.0,
                    lna=False,
                    attenuation_db=None,
                    raw_bytes=build_rfe_s_frame(amps),
                ),
            ]

        import struct

        freqs = build_frequency_axis(29_500_000, 30_500_000, 101)
        raw_vals = np.clip(
            np.round((-95.0 + self._profile.raw_offset_dbm) * 32.0), 0, 65535
        ).astype(np.uint16)
        raw_vals[50] = int(round((self._profile.cal_expected_dbm + self._profile.raw_offset_dbm) * 32.0))
        frame = b"{" + b"".join(struct.pack("<cH", b"x", int(v)) for v in raw_vals) + b"}ch> "
        cmd = build_scanraw_command(29_500_000, 30_500_000, 101, options=1)
        return [
            DiagnosticDumpSample(
                label="cal_30mhz_101pt",
                command=cmd.decode("ascii", errors="replace").strip(),
                start_hz=29_500_000,
                stop_hz=30_500_000,
                points=int(freqs.size),
                rbw_khz=10.0,
                lna=False,
                attenuation_db=0,
                raw_bytes=cmd + b"\r\n" + frame,
            )
        ]

    def stop_stream(self) -> None:
        self._stop_event.set()

    def _simulate_range(
        self,
        start_hz: int,
        stop_hz: int,
        points: int,
        settings: SweepSettings,
        ts: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        freqs = build_frequency_axis(start_hz, stop_hz, points)
        bin_hz = (stop_hz - start_hz) / max(1, points - 1)

        effective_rbw_khz = settings.rbw_khz if settings.rbw_khz is not None else 100.0
        rbw_shift_db = 10.0 * math.log10(max(0.2, effective_rbw_khz) / 100.0)
        lna_shift_db = -16.0 if settings.lna else 0.0
        atten_shift_db = (
            float(settings.attenuation_db)
            if (not settings.lna and settings.attenuation_db)
            else 0.0
        )
        ultra_slope_db = np.where(
            freqs > NORMAL_MODE_MAX_HZ,
            6.0 + 2.5 * np.clip((freqs - NORMAL_MODE_MAX_HZ) / 1e9, 0.0, 4.5),
            0.0,
        )
        noise_floor_dbm = -102.0 + rbw_shift_db + lna_shift_db + 0.75 * atten_shift_db + ultra_slope_db

        spectrum_mw = np.power(
            10.0, (noise_floor_dbm + self._rng.normal(0.0, 2.2, size=freqs.size)) / 10.0
        )

        if not self._simulate_empty_spectrum:
            for dtv in self._dtv_channels:
                half_w = dtv.width_hz * 0.5
                dist = np.abs(freqs - dtv.center_hz)
                edge = np.clip((half_w - dist) / (0.35e6) + 0.5, 0.0, 1.0)
                if np.any(edge > 0.01):
                    ripple = self._rng.normal(0.0, 1.0, size=freqs.size)
                    chan_dbm = dtv.level_dbm + ripple
                    spectrum_mw += edge * np.power(10.0, chan_dbm / 10.0)

            for idx, carrier in enumerate(self._carriers):
                if carrier.intermittent_period_s is not None:
                    phase = (ts % carrier.intermittent_period_s) / carrier.intermittent_period_s
                    if phase > 0.55:
                        continue

                fade_db = 2.0 * math.sin(ts * (0.7 + 0.25 * idx) + idx)
                sigma_hz = max(carrier.bandwidth_hz * 0.45, effective_rbw_khz * 450.0, bin_hz * 0.55)
                shape = np.exp(-0.5 * np.square((freqs - carrier.freq_hz) / sigma_hz))
                if np.max(shape) > 1e-4:
                    peak_mw = math.pow(10.0, (carrier.peak_dbm + fade_db) / 10.0)
                    spectrum_mw += shape * peak_mw

        for spur_mhz, spur_dbm in self._simulated_internal_spurs:
            sigma_hz = max(bin_hz * 0.45, 35_000.0)
            shape = np.exp(-0.5 * np.square((freqs - spur_mhz * 1e6) / sigma_hz))
            if np.max(shape) > 1e-4:
                spectrum_mw += shape * math.pow(10.0, spur_dbm / 10.0)

        if self._overload_test_dbm is not None:
            mid_hz = 0.5 * (settings.start_hz + settings.stop_hz)
            sigma_hz = max(300_000.0, bin_hz * 0.8)
            shape = np.exp(-0.5 * np.square((freqs - mid_hz) / sigma_hz))
            spectrum_mw += shape * math.pow(10.0, self._overload_test_dbm / 10.0)

        for lo_mhz, hi_mhz, lvl_dbm in self._wideband_occupancy_mhz:
            wb_mask = (freqs >= lo_mhz * 1e6) & (freqs <= hi_mhz * 1e6)
            if np.any(wb_mask):
                wb_noise = self._rng.normal(0.0, 0.8, size=freqs.size)
                spectrum_mw[wb_mask] += np.power(10.0, (lvl_dbm + wb_noise[wb_mask]) / 10.0)

        amps_dbm = 10.0 * np.log10(np.maximum(spectrum_mw, 1e-16))
        return freqs, amps_dbm

    def generate_sweep(self, now: float | None = None) -> Sweep:
        """Generate a single realistic Sweep (segmented if points > segment_size)."""
        if not self._connected:
            raise DeviceDisconnectedError("Simulated driver is not connected.")

        ts = time.time() if now is None else float(now)
        settings = self._settings
        segments = plan_segments(
            settings.start_hz,
            settings.stop_hz,
            settings.points,
            max_points_per_segment=settings.segment_size,
            overlap_hz=settings.overlap_mhz * 1e6,
            avoid_ranges_mhz=settings.avoid_ranges_mhz,
        )

        pass_step_db: float | None = self._inject_segment_step_db
        if self._inject_segment_step_sequence:
            idx = min(self._inject_step_cursor, len(self._inject_segment_step_sequence) - 1)
            pass_step_db = float(self._inject_segment_step_sequence[idx])
            self._inject_step_cursor += 1

        seg_amps: list[np.ndarray] = []
        total_pts = sum(s.points for s in segments)
        done_pts = 0
        for seg in segments:
            _, amps = self._simulate_range(seg.start_hz, seg.stop_hz, seg.points, settings, ts)
            if pass_step_db is not None and seg.index >= 1:
                amps = amps + pass_step_db
            seg_amps.append(amps)
            done_pts += seg.points
            if self._progress_callback is not None:
                try:
                    self._progress_callback(done_pts, total_pts)
                except Exception:
                    pass

        stitch = stitch_segments(
            settings.start_hz,
            settings.stop_hz,
            settings.points,
            segments,
            seg_amps,
        )
        raw_amps = stitch.amplitudes_dbm
        raw_peak_dbm = float(np.max(raw_amps))
        final_amps = raw_amps + float(settings.cable_offset_db)
        return Sweep(
            timestamp=ts,
            frequencies_hz=stitch.frequencies_hz,
            amplitudes_dbm=final_amps,
            device_id=self._device_info.device_id,
            firmware_version=self._device_info.firmware_version,
            hardware_info=self._device_info.hardware_info,
            settings=settings,
            sweep_time_s=self._sweep_interval_s * stitch.segment_count,
            raw_mode="rfe_simulated" if self._is_rfe() else "simulated",
            raw_peak_dbm=raw_peak_dbm,
            segment_count=stitch.segment_count,
            overlap_max_diff_db=stitch.overlap_max_diff_db,
            overlap_warnings=stitch.warnings,
            overlap_boundaries=tuple(b.to_record() for b in stitch.boundaries),
        )

    def run_empirical_segment_test(
        self,
        *,
        start_hz: int = 470_000_000,
        span_hz: int = 20_000_000,
        large_points: int = 900,
        small_segment_size: int = 450,
    ) -> SegmentSizeComparison:
        """Compare one 900-point sweep vs. two 450-point segments over 20 MHz in Simulated mode."""
        if not self._connected:
            raise DeviceDisconnectedError("Simulated driver is not connected.")
        saved = self._settings
        stop_hz = start_hz + span_hz
        try:
            self.configure(
                start_hz, stop_hz, large_points,
                rbw=saved.rbw_khz or 30.0, lna=saved.lna,
                attenuation=saved.attenuation_db, ultra_mode=saved.ultra_mode,
                cable_offset_db=0.0, segment_size=large_points,
            )
            single = self.generate_sweep(now=100.0)
            self.configure(
                start_hz, stop_hz, large_points,
                rbw=saved.rbw_khz or 30.0, lna=saved.lna,
                attenuation=saved.attenuation_db, ultra_mode=saved.ultra_mode,
                cable_offset_db=0.0, segment_size=small_segment_size,
            )
            seg = self.generate_sweep(now=100.0)
            return evaluate_segment_size_agreement(
                single.frequencies_hz,
                single.amplitudes_dbm,
                seg.frequencies_hz,
                seg.amplitudes_dbm,
                segment_size=small_segment_size,
                tolerance_db=1.0,
            )
        finally:
            self._settings = saved

    def start_stream(self) -> Iterator[Sweep]:
        if not self._connected:
            raise DeviceDisconnectedError("Simulated driver is not connected.")
        self._stop_event.clear()

        while not self._stop_event.is_set():
            t0 = time.monotonic()
            sweep = self.generate_sweep()
            yield sweep
            elapsed = time.monotonic() - t0
            remaining = self._sweep_interval_s - elapsed
            if remaining > 0:
                self._stop_event.wait(remaining)
