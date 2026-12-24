"""Tests for SimulatedDriver (hardware-free realistic UHF RF generator)."""

from __future__ import annotations

import numpy as np
import pytest

from pedestal_rf.devices.base import FrequencyRangeError
from pedestal_rf.devices.simulated import SimulatedDriver
from pedestal_rf.models import SafetyLevel, evaluate_input_safety


def test_simulated_driver_streaming_and_rf_response() -> None:
    driver = SimulatedDriver(sweep_interval_s=0.01, seed=42)
    info = driver.connect()
    assert "tinySA4" in info.firmware_version
    assert driver.is_connected

    driver.configure(470_000_000, 700_000_000, 450, rbw=100.0, lna=False, attenuation=0)
    sweep_lna_off = driver.generate_sweep(now=100.0)
    assert sweep_lna_off.frequencies_hz.shape == (450,)
    assert sweep_lna_off.amplitudes_dbm.shape == (450,)
    assert sweep_lna_off.raw_mode == "simulated"
    # Carriers should rise well above median noise floor
    assert float(np.max(sweep_lna_off.amplitudes_dbm)) > float(np.median(sweep_lna_off.amplitudes_dbm)) + 25.0

    # Enabling LNA should drop the median noise floor
    driver.configure(470_000_000, 700_000_000, 450, rbw=100.0, lna=True, attenuation=None)
    sweep_lna_on = driver.generate_sweep(now=100.0)
    assert float(np.median(sweep_lna_on.amplitudes_dbm)) < float(np.median(sweep_lna_off.amplitudes_dbm)) - 10.0

    # Overload test signal should trigger DANGER safety assessment
    driver.set_overload_test_level(-1.5)
    sweep_hot = driver.generate_sweep(now=100.0)
    assert evaluate_input_safety(sweep_hot.frequencies_hz, sweep_hot.amplitudes_dbm).level == SafetyLevel.DANGER

    # Enforces Normal mode <= 900 MHz limit when ultra_mode=False
    with pytest.raises(FrequencyRangeError):
        driver.configure(470_000_000, 1_200_000_000, 450, ultra_mode=False)

    # Allows up to 5.4 GHz when Ultra mode is explicitly selected
    driver.set_overload_test_level(None)
    driver.configure(5_150_000_000, 5_400_000_000, 450, ultra_mode=True)
    sweep_5g = driver.generate_sweep(now=100.0)
    assert sweep_5g.settings.ultra_mode is True
    assert sweep_5g.frequencies_hz[0] == 5_150_000_000.0
    assert sweep_5g.frequencies_hz[-1] == 5_400_000_000.0
    assert float(np.max(sweep_5g.amplitudes_dbm)) > float(np.median(sweep_5g.amplitudes_dbm)) + 20.0

    # Rejects above 5.4 GHz even in Ultra mode
    with pytest.raises(FrequencyRangeError):
        driver.configure(5_150_000_000, 5_600_000_000, 450, ultra_mode=True)

    # Stream yields multiple sweeps and stops cleanly
    collected = []
    for sw in driver.start_stream():
        collected.append(sw)
        if len(collected) >= 3:
            driver.stop_stream()
    assert len(collected) == 3
    driver.disconnect()
    assert not driver.is_connected
