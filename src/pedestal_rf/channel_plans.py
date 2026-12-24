"""Named RF channel plans and uniform channel grids for overlays, jump checks, and exports."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class NamedChannel:
    """Single named RF channel centered at `center_mhz`."""

    label: str
    center_mhz: float
    bandwidth_khz: float = 25.0


@dataclass(frozen=True)
class ChannelGrid:
    """Uniformly spaced RF channel grid (for example US 6 MHz broadcast TV channels)."""

    start_mhz: float
    stop_mhz: float
    width_mhz: float
    first_channel: int = 1
    label_prefix: str = "TV"

    def edges_mhz(self) -> tuple[float, ...]:
        """Return every channel edge from `start_mhz` through `stop_mhz` inclusive."""
        if self.width_mhz <= 0 or self.stop_mhz <= self.start_mhz:
            return ()
        count = int(round((self.stop_mhz - self.start_mhz) / self.width_mhz))
        return tuple(round(self.start_mhz + i * self.width_mhz, 6) for i in range(count + 1))

    def is_near_edge(self, freq_mhz: float, tolerance_mhz: float = 1.0) -> bool:
        """Return True if `freq_mhz` lies within `tolerance_mhz` of a grid boundary."""
        if not (self.start_mhz - tolerance_mhz <= freq_mhz <= self.stop_mhz + tolerance_mhz):
            return False
        nearest = self.start_mhz + self.width_mhz * round(
            (freq_mhz - self.start_mhz) / self.width_mhz
        )
        if not (self.start_mhz - 1e-6 <= nearest <= self.stop_mhz + 1e-6):
            return False
        return abs(freq_mhz - nearest) <= tolerance_mhz

    def channel_number_for_freq(self, freq_mhz: float) -> int | None:
        """Return the channel number containing `freq_mhz`, or None if outside the grid."""
        if self.width_mhz <= 0:
            return None
        if freq_mhz < self.start_mhz - 1e-6 or freq_mhz > self.stop_mhz + 1e-6:
            return None
        idx = int(math.floor((freq_mhz - self.start_mhz) / self.width_mhz + 1e-9))
        max_idx = max(0, int(round((self.stop_mhz - self.start_mhz) / self.width_mhz)) - 1)
        if idx > max_idx:
            if abs(freq_mhz - self.stop_mhz) <= 1e-3:
                idx = max_idx
            else:
                return None
        if idx < 0:
            return None
        return self.first_channel + idx

    def label_for_freq(self, freq_mhz: float) -> str | None:
        """Return formatted label like `'TV 22'` for a frequency inside this grid."""
        ch = self.channel_number_for_freq(freq_mhz)
        if ch is None:
            return None
        return f"{self.label_prefix} {ch}"

    def labels_for_span(
        self,
        lo_mhz: float,
        hi_mhz: float,
        *,
        min_overlap_mhz: float = 1.5,
    ) -> list[str]:
        """Return labels of channels overlapping `[lo_mhz, hi_mhz]` by >= `min_overlap_mhz`."""
        if hi_mhz <= lo_mhz or self.width_mhz <= 0:
            return []
        count = int(round((self.stop_mhz - self.start_mhz) / self.width_mhz))
        labels: list[str] = []
        for idx in range(max(0, count)):
            ch_lo = self.start_mhz + idx * self.width_mhz
            ch_hi = ch_lo + self.width_mhz
            overlap = min(hi_mhz, ch_hi) - max(lo_mhz, ch_lo)
            if overlap >= min_overlap_mhz:
                labels.append(f"{self.label_prefix} {self.first_channel + idx}")
        return labels

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "start_mhz": self.start_mhz,
            "stop_mhz": self.stop_mhz,
            "width_mhz": self.width_mhz,
            "first_channel": self.first_channel,
            "label_prefix": self.label_prefix,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ChannelGrid:
        return cls(
            start_mhz=float(data["start_mhz"]),  # type: ignore[arg-type]
            stop_mhz=float(data["stop_mhz"]),  # type: ignore[arg-type]
            width_mhz=float(data["width_mhz"]),  # type: ignore[arg-type]
            first_channel=int(data.get("first_channel", 1)),  # type: ignore[arg-type]
            label_prefix=str(data.get("label_prefix", "TV")),
        )


@dataclass(frozen=True)
class ChannelPlan:
    """Collection of discrete named channels (e.g. FRS/GMRS, MURS, NOAA, FM Broadcast)."""

    plan_id: str
    name: str
    channels: tuple[NamedChannel, ...]

    def label_for_freq(
        self,
        freq_mhz: float,
        *,
        tolerance_khz: float | None = None,
    ) -> str | None:
        """Return the closest named channel matching `freq_mhz` within tolerance."""
        best_label: str | None = None
        best_dist_khz = float("inf")
        for ch in self.channels:
            dist_khz = abs(freq_mhz - ch.center_mhz) * 1000.0
            limit_khz = max(0.5 * ch.bandwidth_khz, 0.0 if tolerance_khz is None else tolerance_khz)
            if dist_khz <= limit_khz and dist_khz < best_dist_khz:
                best_dist_khz = dist_khz
                best_label = ch.label
        return best_label


def _build_frs_gmrs_plan() -> ChannelPlan:
    channels: list[NamedChannel] = []
    # FRS/GMRS 1-7: 462.5625 to 462.7125 MHz (25 kHz spacing, interleaved with 15-22)
    for i in range(7):
        channels.append(NamedChannel(f"FRS {i + 1}", round(462.5625 + i * 0.025, 4), bandwidth_khz=12.5))
    # FRS/GMRS 8-14: 467.5625 to 467.7125 MHz (25 kHz spacing)
    for i in range(7):
        channels.append(NamedChannel(f"FRS {i + 8}", round(467.5625 + i * 0.025, 4), bandwidth_khz=12.5))
    # FRS/GMRS 15-22: 462.5500 to 462.7250 MHz (25 kHz spacing)
    for i in range(8):
        channels.append(NamedChannel(f"FRS {i + 15}", round(462.5500 + i * 0.025, 4), bandwidth_khz=12.5))
    channels.sort(key=lambda c: c.center_mhz)
    return ChannelPlan(plan_id="frs_gmrs", name="FRS/GMRS", channels=tuple(channels))


def _build_murs_plan() -> ChannelPlan:
    return ChannelPlan(
        plan_id="murs",
        name="MURS",
        channels=(
            NamedChannel("MURS 1", 151.820, bandwidth_khz=12.5),
            NamedChannel("MURS 2", 151.880, bandwidth_khz=12.5),
            NamedChannel("MURS 3", 151.940, bandwidth_khz=12.5),
            NamedChannel("MURS 4", 154.570, bandwidth_khz=20.0),
            NamedChannel("MURS 5", 154.600, bandwidth_khz=20.0),
        ),
    )


def _build_noaa_plan() -> ChannelPlan:
    channels = tuple(
        NamedChannel(f"NOAA {i + 1}", round(162.400 + i * 0.025, 3), bandwidth_khz=25.0)
        for i in range(7)
    )
    return ChannelPlan(plan_id="noaa_weather", name="NOAA Weather", channels=channels)


def _build_murs_noaa_plan() -> ChannelPlan:
    murs = _build_murs_plan()
    noaa = _build_noaa_plan()
    merged = tuple(sorted((*murs.channels, *noaa.channels), key=lambda c: c.center_mhz))
    return ChannelPlan(plan_id="murs_noaa", name="MURS and NOAA Weather", channels=merged)


def _build_fm_broadcast_plan() -> ChannelPlan:
    channels: list[NamedChannel] = []
    # US FM Broadcast: 88.1 to 107.9 MHz in 0.2 MHz steps (100 channels)
    for i in range(100):
        freq = round(88.1 + i * 0.2, 1)
        channels.append(NamedChannel(f"{freq:.1f} FM", freq, bandwidth_khz=200.0))
    return ChannelPlan(plan_id="fm_broadcast", name="FM Broadcast", channels=tuple(channels))


FRS_GMRS_PLAN = _build_frs_gmrs_plan()
MURS_PLAN = _build_murs_plan()
NOAA_WEATHER_PLAN = _build_noaa_plan()
MURS_NOAA_PLAN = _build_murs_noaa_plan()
FM_BROADCAST_PLAN = _build_fm_broadcast_plan()

CHANNEL_PLANS_BY_ID: dict[str, ChannelPlan] = {
    FRS_GMRS_PLAN.plan_id: FRS_GMRS_PLAN,
    MURS_PLAN.plan_id: MURS_PLAN,
    NOAA_WEATHER_PLAN.plan_id: NOAA_WEATHER_PLAN,
    MURS_NOAA_PLAN.plan_id: MURS_NOAA_PLAN,
    FM_BROADCAST_PLAN.plan_id: FM_BROADCAST_PLAN,
}


def get_channel_plan(plan_id: str | None) -> ChannelPlan | None:
    """Look up a built-in ChannelPlan by ID."""
    if not plan_id:
        return None
    return CHANNEL_PLANS_BY_ID.get(str(plan_id))
