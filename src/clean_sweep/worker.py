"""Background Qt acquisition thread for non-blocking RF sweep streaming."""

from __future__ import annotations

import logging
import time

import numpy as np
from PySide6.QtCore import QThread, Signal

from clean_sweep.devices.base import (
    DeviceDisconnectedError,
    DeviceError,
    SpectrumAnalyzerDriver,
)
from clean_sweep.devices.spurs import SpurMapResult, detect_internal_spurs, now_utc_iso
from clean_sweep.models import DeviceInfo, SweepSettings
from clean_sweep.overlays import OverlayLookupError, lookup_local_rf

logger = logging.getLogger(__name__)


class AcquisitionWorker(QThread):
    """Streams sweeps from any SpectrumAnalyzerDriver off the GUI thread.

    Emits Qt signals using thread-safe queued connections so the GUI never
    blocks on serial I/O and recovers cleanly from mid-stream USB disconnects.
    """

    sweep_received = Signal(object)     # Sweep
    sweep_progress = Signal(int, int)   # (points_received, total_points)
    status_changed = Signal(str)
    disconnected = Signal(str)          # Clean disconnect notification
    error_occurred = Signal(str)
    stream_finished = Signal()

    def __init__(self, driver: SpectrumAnalyzerDriver, parent=None) -> None:
        super().__init__(parent)
        self._driver = driver
        self._stop_requested = False

    def request_stop(self) -> None:
        """Signal the driver to stop streaming cleanly."""
        self._stop_requested = True
        try:
            self._driver.stop_stream()
        except Exception:
            logger.exception("Error while requesting driver stop_stream()")

    def run(self) -> None:
        self._stop_requested = False
        set_cb = getattr(self._driver, "set_progress_callback", None)
        if callable(set_cb):
            set_cb(lambda done, total: self.sweep_progress.emit(done, total))
        try:
            for sweep in self._driver.start_stream():
                if self._stop_requested:
                    break
                self.sweep_received.emit(sweep)
        except DeviceDisconnectedError as exc:
            logger.warning("Device disconnected mid-stream: %s", exc)
            self.disconnected.emit(str(exc))
        except DeviceError as exc:
            logger.error("Device error during stream: %s", exc)
            self.error_occurred.emit(str(exc))
        except Exception as exc:
            logger.exception("Unexpected error in AcquisitionWorker")
            self.error_occurred.emit(f"Unexpected acquisition error: {exc}")
        finally:
            if callable(set_cb):
                set_cb(None)
            self.stream_finished.emit()


class OverlayFetchWorker(QThread):
    """Background worker that resolves a US ZIP code and fetches FCC TV & T-Band overlays."""

    lookup_succeeded = Signal(object)  # LocalRfLookupResult
    lookup_failed = Signal(str)

    def __init__(
        self,
        zip_code: str,
        radius_miles: float = 50.0,
        *,
        force_refresh: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._zip_code = zip_code
        self._radius_miles = radius_miles
        self._force_refresh = force_refresh

    def run(self) -> None:
        try:
            result = lookup_local_rf(
                self._zip_code,
                radius_miles=self._radius_miles,
                force_refresh=self._force_refresh,
            )
            self.lookup_succeeded.emit(result)
        except OverlayLookupError as exc:
            self.lookup_failed.emit(str(exc))
        except Exception as exc:
            logger.exception("Unexpected error during RF overlay lookup")
            self.lookup_failed.emit(f"Unexpected overlay lookup error: {exc}")


class SegmentTestWorker(QThread):
    """Background worker to run the empirical 900-pt vs 2x450-pt segment test off the GUI thread."""

    test_finished = Signal(object)  # SegmentSizeComparison
    test_failed = Signal(str)

    def __init__(
        self,
        driver: SpectrumAnalyzerDriver,
        *,
        start_hz: int = 470_000_000,
        span_hz: int = 20_000_000,
        large_points: int = 900,
        small_segment_size: int = 450,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._driver = driver
        self._start_hz = start_hz
        self._span_hz = span_hz
        self._large_points = large_points
        self._small_segment_size = small_segment_size

    def run(self) -> None:
        try:
            runner = getattr(self._driver, "run_empirical_segment_test", None)
            if not callable(runner):
                self.test_failed.emit("Active driver does not support empirical segment testing.")
                return
            result = runner(
                start_hz=self._start_hz,
                span_hz=self._span_hz,
                large_points=self._large_points,
                small_segment_size=self._small_segment_size,
            )
            self.test_finished.emit(result)
        except Exception as exc:
            logger.exception("Empirical segment test failed")
            self.test_failed.emit(str(exc))


class UnitVerifyWorker(QThread):
    """Background worker to run the CAL output verification sweep off the GUI thread."""

    stage_changed = Signal(str)
    verification_finished = Signal(object)  # UnitVerificationResult
    verification_failed = Signal(str)

    def __init__(self, driver: SpectrumAnalyzerDriver, parent=None) -> None:
        super().__init__(parent)
        self._driver = driver
        self._cancelled = False

    def request_cancel(self) -> None:
        """Cancel an in-flight verification sweep and stop streaming."""
        self._cancelled = True
        try:
            self._driver.stop_stream()
        except Exception:
            logger.exception("Error while cancelling CAL verification")

    def run(self) -> None:
        try:
            if self._cancelled:
                self.verification_failed.emit("CAL verification cancelled.")
                return
            runner = getattr(self._driver, "run_cal_verification", None)
            if not callable(runner):
                self.verification_failed.emit(
                    "Active driver does not support built-in CAL verification."
                )
                return
            try:
                result = runner(progress_callback=lambda stage: self.stage_changed.emit(stage))
            except TypeError:
                result = runner()
            if self._cancelled:
                self.verification_failed.emit("CAL verification cancelled.")
                return
            self.verification_finished.emit(result)
        except Exception as exc:
            if self._cancelled:
                self.verification_failed.emit("CAL verification cancelled.")
            else:
                logger.exception("Unit CAL verification failed")
                self.verification_failed.emit(str(exc))
        finally:
            cal_off = getattr(self._driver, "ensure_cal_output_off", None)
            if callable(cal_off):
                try:
                    cal_off()
                except Exception:
                    logger.exception("Error ensuring CAL output off after verification")


class SpurMapWorker(QThread):
    """Background worker collecting Max Hold sweeps with CAL off to map internal spurs."""

    progress_updated = Signal(float, float, int)  # (elapsed_s, total_s, sweep_count)
    mapping_finished = Signal(object)             # SpurMapResult
    mapping_failed = Signal(str)

    def __init__(
        self,
        driver: SpectrumAnalyzerDriver,
        *,
        settings: SweepSettings,
        device_info: DeviceInfo,
        termination: str = "terminator",
        duration_s: float = 120.0,
        threshold_db: float = 6.0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._driver = driver
        self._settings = settings
        self._device_info = device_info
        self._termination = termination if termination in ("terminator", "jumper") else "terminator"
        self._duration_s = max(0.05, float(duration_s))
        self._threshold_db = float(threshold_db)
        self._cancelled = False
        self._keep_partial = False

    def request_cancel(self, *, keep_partial: bool = False) -> None:
        """Stop spur mapping early; optionally analyze sweeps captured so far."""
        self._cancelled = True
        self._keep_partial = bool(keep_partial)
        try:
            self._driver.stop_stream()
        except Exception:
            logger.exception("Error while cancelling spur mapping")

    def _safe_cal_off(self) -> None:
        cal_off = getattr(self._driver, "ensure_cal_output_off", None)
        if callable(cal_off):
            try:
                cal_off()
            except Exception:
                logger.exception("Error ensuring CAL output off during spur mapping")

    def run(self) -> None:
        saved_settings = getattr(self._driver, "_settings", None)
        freqs_hz: np.ndarray | None = None
        max_hold_dbm: np.ndarray | None = None
        sweep_count = 0
        t0 = time.monotonic()

        try:
            if self._cancelled and not self._keep_partial:
                self.mapping_failed.emit("Internal spur mapping cancelled.")
                return
            # Safety first: always ensure CAL output is OFF before starting spur mapping.
            self._safe_cal_off()
            self._driver.configure(
                start_hz=self._settings.start_hz,
                stop_hz=self._settings.stop_hz,
                points=self._settings.points,
                rbw=self._settings.rbw_khz,
                lna=False,
                attenuation=0 if self._settings.attenuation_db is None else self._settings.attenuation_db,
                ultra_mode=self._settings.ultra_mode,
                cable_offset_db=0.0,
                segment_size=self._settings.segment_size,
                overlap_mhz=self._settings.overlap_mhz,
                avoid_ranges_mhz=self._settings.avoid_ranges_mhz,
            )

            gen = self._driver.start_stream()
            try:
                for sweep in gen:
                    if self._cancelled and not self._keep_partial:
                        break
                    sw_f = np.asarray(sweep.frequencies_hz, dtype=np.float64)
                    sw_a = np.asarray(sweep.amplitudes_dbm, dtype=np.float64)
                    if freqs_hz is None or freqs_hz.shape != sw_f.shape:
                        freqs_hz = sw_f.copy()
                        max_hold_dbm = sw_a.copy()
                    else:
                        assert max_hold_dbm is not None
                        np.maximum(max_hold_dbm, sw_a, out=max_hold_dbm)
                    sweep_count += 1
                    elapsed = time.monotonic() - t0
                    self.progress_updated.emit(min(elapsed, self._duration_s), self._duration_s, sweep_count)
                    if elapsed >= self._duration_s or self._cancelled:
                        break
            finally:
                try:
                    self._driver.stop_stream()
                except Exception:
                    pass
                close_fn = getattr(gen, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass

            if self._cancelled and not self._keep_partial:
                self.mapping_failed.emit("Internal spur mapping cancelled.")
                return
            if freqs_hz is None or max_hold_dbm is None or sweep_count == 0:
                self.mapping_failed.emit("No sweeps were captured during spur mapping.")
                return

            elapsed_total = max(0.0, time.monotonic() - t0)
            spurs = detect_internal_spurs(
                freqs_hz,
                max_hold_dbm,
                threshold_db=self._threshold_db,
            )
            step_khz = (
                float(np.median(np.abs(np.diff(freqs_hz)))) / 1e3
                if freqs_hz.size >= 2
                else self._settings.step_khz
            )
            serial_number = self._device_info.device_id
            result = SpurMapResult(
                mapped_at_utc=now_utc_iso(),
                device_id=self._device_info.device_id,
                serial_number=serial_number,
                model_id=self._device_info.model_id,
                model_name=self._device_info.model,
                firmware_version=self._device_info.firmware_version,
                termination=self._termination,
                start_mhz=float(np.min(freqs_hz)) / 1e6,
                stop_mhz=float(np.max(freqs_hz)) / 1e6,
                step_khz=step_khz,
                rbw_khz=self._settings.rbw_khz,
                duration_s=elapsed_total,
                sweep_count=sweep_count,
                spurs=tuple(spurs),
            )
            self.mapping_finished.emit(result)
        except Exception as exc:
            if self._cancelled and not self._keep_partial:
                self.mapping_failed.emit("Internal spur mapping cancelled.")
            else:
                logger.exception("Internal spur mapping failed")
                self.mapping_failed.emit(str(exc))
        finally:
            self._safe_cal_off()
            if saved_settings is not None and getattr(self._driver, "is_connected", False):
                try:
                    self._driver.configure(
                        start_hz=saved_settings.start_hz,
                        stop_hz=saved_settings.stop_hz,
                        points=saved_settings.points,
                        rbw=saved_settings.rbw_khz,
                        lna=saved_settings.lna,
                        attenuation=saved_settings.attenuation_db,
                        ultra_mode=saved_settings.ultra_mode,
                        cable_offset_db=saved_settings.cable_offset_db,
                        segment_size=saved_settings.segment_size,
                        overlap_mhz=saved_settings.overlap_mhz,
                        avoid_ranges_mhz=saved_settings.avoid_ranges_mhz,
                    )
                except Exception:
                    pass


class DiagnosticCaptureWorker(QThread):
    """Background worker to collect raw `scanraw` diagnostic dumps off the GUI thread."""

    dumps_finished = Signal(object)  # list[DiagnosticDumpSample]
    dumps_failed = Signal(str)

    def __init__(self, driver: SpectrumAnalyzerDriver, parent=None) -> None:
        super().__init__(parent)
        self._driver = driver

    def run(self) -> None:
        try:
            runner = getattr(self._driver, "collect_diagnostic_dumps", None)
            if not callable(runner):
                self.dumps_finished.emit([])
                return
            dumps = runner()
            self.dumps_finished.emit(dumps)
        except Exception as exc:
            logger.exception("Diagnostic dump collection failed")
            self.dumps_failed.emit(str(exc))
