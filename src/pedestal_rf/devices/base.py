"""Abstract spectrum analyzer device interface and error hierarchy.

All device drivers (TinySADriver, SimulatedDriver, ReplayDriver, and future
hardware drivers such as RF Explorer or other analyzers) implement
SpectrumAnalyzerDriver so GUI, recording, and export code remain device-agnostic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence

from pedestal_rf.models import DeviceCapabilities, DeviceInfo, Sweep, SweepSettings


class DeviceError(Exception):
    """Base error for spectrum analyzer driver operations."""


class DeviceNotFoundError(DeviceError):
    """No compatible hardware device was found on serial ports."""


class DeviceIdentificationError(DeviceError):
    """A serial port opened, but the device failed identity verification."""


class UnsupportedDeviceError(DeviceIdentificationError):
    """A recognized tinySA model was detected that is not yet enabled for live scanning."""

    def __init__(
        self,
        message: str,
        *,
        detected_model: str,
        version_text: str = "",
        info_text: str = "",
        port: str = "",
    ) -> None:
        super().__init__(message)
        self.detected_model = detected_model
        self.version_text = version_text
        self.info_text = info_text
        self.port = port


class DeviceDisconnectedError(DeviceError):
    """The device was unplugged or lost communication mid-operation."""


class ConfigurationError(DeviceError):
    """Requested sweep settings violate hardware limits or constraints."""


class FrequencyRangeError(ConfigurationError):
    """Requested frequency range exceeds Normal mode bounds (e.g. > 900 MHz)."""


class ProtocolError(DeviceError):
    """Malformed or unexpected wire data received from the device."""


class DeviceLockoutError(DeviceError):
    """Device touchscreen or USB state is blocking commands (e.g. keypad or USB Disk mode)."""


class SpectrumAnalyzerDriver(ABC):
    """Device-agnostic interface for streaming RF spectrum analyzers."""

    @abstractmethod
    def connect(self, port: str | None = None) -> DeviceInfo:
        """Connect to the device, verify its identity, and return DeviceInfo."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close the connection cleanly (safe to call multiple times)."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if the driver currently has an active connection."""

    @abstractmethod
    def identify(self) -> DeviceInfo:
        """Return device identity, firmware version, and hardware info."""

    @abstractmethod
    def get_capabilities(self) -> DeviceCapabilities:
        """Return static capabilities and safety limits for this device."""

    @abstractmethod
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
        avoid_ranges_mhz: Sequence[tuple[float, float]] = (),
    ) -> SweepSettings:
        """Validate and apply sweep settings to the device."""

    @abstractmethod
    def start_stream(self) -> Iterator[Sweep]:
        """Yield Sweep objects continuously until stop_stream() is called."""

    @abstractmethod
    def stop_stream(self) -> None:
        """Request an active stream to stop cleanly."""
