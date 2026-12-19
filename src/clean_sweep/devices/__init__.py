"""Device abstraction layer and concrete drivers."""

from clean_sweep.devices.base import (
    ConfigurationError,
    DeviceDisconnectedError,
    DeviceError,
    DeviceIdentificationError,
    DeviceLockoutError,
    DeviceNotFoundError,
    FrequencyRangeError,
    ProtocolError,
    SpectrumAnalyzerDriver,
    UnsupportedDeviceError,
)
from clean_sweep.devices.diagnostics import DiagnosticDumpSample, write_device_diagnostic_zip
from clean_sweep.devices.profiles import (
    ALL_SIMULATED_MODELS,
    SUPPORTED_HARDWARE_MODELS,
    TINYSA_PROFILES,
    TinySAModel,
    TinySAProfile,
    detect_tinysa_profile,
    get_tinysa_profile,
)
from clean_sweep.devices.replay import ReplayDriver
from clean_sweep.devices.rfexplorer import (
    RFE_BAUDRATE,
    RFE_USB_VID_PIDS,
    SILABS_CP210X_DRIVER_URL,
    RFECandidatePort,
    RFExplorerDriver,
    discover_rfe_ports,
)
from clean_sweep.devices.rfexplorer_protocol import (
    ALL_SIMULATED_RFE_MODELS,
    RFE_DC_BLOCK_NOTICE,
    RFE_PROFILES,
    SUPPORTED_RFE_MODELS,
    RFEConfigInfo,
    RFEModelInfo,
    RFExplorerModel,
    RFExplorerProfile,
    detect_rfe_profile,
    get_rfe_profile,
)
from clean_sweep.devices.simulated import SimulatedDriver
from clean_sweep.devices.tinysa import CandidatePort, TinySADriver, discover_tinysa_ports
from clean_sweep.devices.verification import (
    UnitVerificationResult,
    UnitVerificationStore,
    evaluate_cal_sweep,
)

__all__ = [
    "ALL_SIMULATED_MODELS",
    "ALL_SIMULATED_RFE_MODELS",
    "CandidatePort",
    "ConfigurationError",
    "DeviceDisconnectedError",
    "DeviceError",
    "DeviceIdentificationError",
    "DeviceLockoutError",
    "DeviceNotFoundError",
    "DiagnosticDumpSample",
    "FrequencyRangeError",
    "ProtocolError",
    "RFECandidatePort",
    "RFEConfigInfo",
    "RFEModelInfo",
    "RFE_BAUDRATE",
    "RFE_DC_BLOCK_NOTICE",
    "RFE_PROFILES",
    "RFE_USB_VID_PIDS",
    "RFExplorerDriver",
    "RFExplorerModel",
    "RFExplorerProfile",
    "ReplayDriver",
    "SILABS_CP210X_DRIVER_URL",
    "SUPPORTED_HARDWARE_MODELS",
    "SUPPORTED_RFE_MODELS",
    "SimulatedDriver",
    "SpectrumAnalyzerDriver",
    "TINYSA_PROFILES",
    "TinySADriver",
    "TinySAModel",
    "TinySAProfile",
    "UnitVerificationResult",
    "UnitVerificationStore",
    "UnsupportedDeviceError",
    "detect_rfe_profile",
    "detect_tinysa_profile",
    "discover_rfe_ports",
    "discover_tinysa_ports",
    "evaluate_cal_sweep",
    "get_rfe_profile",
    "get_tinysa_profile",
    "write_device_diagnostic_zip",
]
