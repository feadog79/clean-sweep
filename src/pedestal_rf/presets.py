"""Persistent scan preset library with categories, check profiles, edges, and channel plans."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pedestal_rf.channel_plans import ChannelGrid, ChannelPlan, get_channel_plan
from pedestal_rf.devices.protocol import points_for_step
from pedestal_rf.models import (
    UnsupportedSchemaVersionError,
    coerce_enum,
    dumps_json,
    enum_or_str_value,
    validate_schema_version,
)

PRESETS_SCHEMA_VERSION = 1


class CheckProfile(str, Enum):
    """Which pre-export RF sanity checks run for a preset."""

    COORDINATION = "coordination"
    SURVEY = "survey"
    MINIMAL = "minimal"


class PresetCategory(str, Enum):
    """Display categories for grouping presets in the dropdown."""

    WIRELESS_AUDIO = "Wireless audio"
    FACILITIES_IT = "Facilities and IT"
    HOBBY_TEACHING = "Hobby and teaching"
    REQUIRES_ULTRA = "Requires Ultra mode"
    MY_PRESETS = "My Presets"


PRESET_CATEGORY_ORDER: tuple[str, ...] = (
    PresetCategory.WIRELESS_AUDIO.value,
    PresetCategory.FACILITIES_IT.value,
    PresetCategory.HOBBY_TEACHING.value,
    PresetCategory.REQUIRES_ULTRA.value,
    PresetCategory.MY_PRESETS.value,
)


@dataclass(frozen=True)
class ScanPreset:
    """Named RF scan configuration preset with validation profile and channel metadata."""

    name: str
    start_mhz: float
    stop_mhz: float
    points: int = 1661
    rbw_khz: float | None = 100.0
    lna: bool = False
    attenuation_db: int | None = 0
    ultra_mode: bool = False
    builtin: bool = False
    description: str = ""
    category: str = PresetCategory.MY_PRESETS.value
    step_khz: float | None = None
    known_edges_mhz: tuple[float, ...] = ()
    channel_grids: tuple[ChannelGrid, ...] = ()
    channel_plan_id: str | None = None
    check_profile: CheckProfile = CheckProfile.COORDINATION
    default_tv_overlay: bool = False
    default_tband_overlay: bool = False
    center_span_mode: bool = False
    default_center_mhz: float | None = None
    fixed_span_mhz: float | None = None

    def __post_init__(self) -> None:
        coerced_profile = coerce_enum(self.check_profile, CheckProfile)
        object.__setattr__(self, "check_profile", coerced_profile)
        if self.step_khz is None and self.stop_mhz > self.start_mhz and self.points >= 2:
            computed = ((self.stop_mhz - self.start_mhz) * 1000.0) / float(self.points - 1)
            object.__setattr__(self, "step_khz", round(computed, 4))
        if self.builtin and self.rbw_khz is not None and self.step_khz is not None:
            if self.rbw_khz + 1e-9 < self.step_khz:
                raise ValueError(
                    f"Built-in preset {self.name!r} has RBW {self.rbw_khz} kHz < step {self.step_khz} kHz."
                )

    @property
    def effective_step_khz(self) -> float:
        if self.step_khz is not None and self.step_khz > 0:
            return float(self.step_khz)
        if self.stop_mhz > self.start_mhz and self.points >= 2:
            return ((self.stop_mhz - self.start_mhz) * 1000.0) / float(self.points - 1)
        return 0.0

    @property
    def channel_plan(self) -> ChannelPlan | None:
        return get_channel_plan(self.channel_plan_id)

    def is_near_known_edge(self, freq_mhz: float, tolerance_mhz: float = 1.0) -> bool:
        """Return True if `freq_mhz` lies near one of this preset's known edges or grid edges."""
        if any(abs(freq_mhz - edge) <= tolerance_mhz for edge in self.known_edges_mhz):
            return True
        return any(grid.is_near_edge(freq_mhz, tolerance_mhz=tolerance_mhz) for grid in self.channel_grids)

    def label_for_signal(
        self,
        *,
        center_mhz: float,
        peak_mhz: float,
        start_mhz: float,
        stop_mhz: float,
        step_khz: float = 100.0,
    ) -> str:
        """Return channel label from this preset's channel plan or grid, else empty string."""
        plan = self.channel_plan
        if plan is not None:
            tol_khz = max(0.0, 0.6 * step_khz)
            label = plan.label_for_freq(peak_mhz, tolerance_khz=tol_khz)
            if label:
                return label
            label = plan.label_for_freq(center_mhz, tolerance_khz=tol_khz)
            if label:
                return label

        if self.channel_grids:
            span_mhz = max(0.0, stop_mhz - start_mhz)
            for grid in self.channel_grids:
                if span_mhz >= grid.width_mhz * 0.8:
                    overlapping = grid.labels_for_span(
                        start_mhz,
                        stop_mhz,
                        min_overlap_mhz=min(1.5, 0.35 * grid.width_mhz),
                    )
                    if len(overlapping) == 1:
                        return overlapping[0]
                    if len(overlapping) > 1:
                        peak_lbl = grid.label_for_freq(peak_mhz)
                        if peak_lbl:
                            return peak_lbl
                        return ", ".join(overlapping[:3])
                peak_lbl = grid.label_for_freq(peak_mhz)
                if peak_lbl:
                    return peak_lbl
                center_lbl = grid.label_for_freq(center_mhz)
                if center_lbl:
                    return center_lbl
        return ""

    def duplicate(self, new_name: str) -> ScanPreset:
        """Return an editable user copy of this preset placed in `My Presets`."""
        cleaned_name = new_name.strip()
        if not cleaned_name:
            raise ValueError("Preset name cannot be empty.")
        return ScanPreset(
            name=cleaned_name,
            start_mhz=self.start_mhz,
            stop_mhz=self.stop_mhz,
            points=self.points,
            rbw_khz=self.rbw_khz,
            lna=self.lna,
            attenuation_db=self.attenuation_db,
            ultra_mode=self.ultra_mode,
            builtin=False,
            description=self.description,
            category=PresetCategory.MY_PRESETS.value,
            step_khz=self.step_khz,
            known_edges_mhz=self.known_edges_mhz,
            channel_grids=self.channel_grids,
            channel_plan_id=self.channel_plan_id,
            check_profile=self.check_profile,
            default_tv_overlay=self.default_tv_overlay,
            default_tband_overlay=self.default_tband_overlay,
            center_span_mode=self.center_span_mode,
            default_center_mhz=self.default_center_mhz,
            fixed_span_mhz=self.fixed_span_mhz,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "category": self.category,
            "start_mhz": self.start_mhz,
            "stop_mhz": self.stop_mhz,
            "points": self.points,
            "step_khz": self.effective_step_khz,
            "rbw_khz": self.rbw_khz,
            "lna": self.lna,
            "attenuation_db": self.attenuation_db,
            "ultra_mode": self.ultra_mode,
            "check_profile": enum_or_str_value(self.check_profile),
            "default_tv_overlay": self.default_tv_overlay,
            "default_tband_overlay": self.default_tband_overlay,
        }
        if self.description:
            out["description"] = self.description
        if self.known_edges_mhz:
            out["known_edges_mhz"] = list(self.known_edges_mhz)
        if self.channel_grids:
            out["channel_grids"] = [g.to_dict() for g in self.channel_grids]
        if self.channel_plan_id:
            out["channel_plan_id"] = self.channel_plan_id
        if self.center_span_mode:
            out["center_span_mode"] = True
            out["default_center_mhz"] = self.default_center_mhz
            out["fixed_span_mhz"] = self.fixed_span_mhz
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, builtin: bool = False) -> ScanPreset:
        stop_mhz = float(data["stop_mhz"])
        raw_edges = data.get("known_edges_mhz") or ()
        raw_grids = data.get("channel_grids") or ()
        raw_profile = data.get("check_profile", CheckProfile.COORDINATION.value)
        try:
            profile = coerce_enum(raw_profile, CheckProfile)
        except ValueError:
            profile = CheckProfile.COORDINATION
        return cls(
            name=str(data["name"]),
            start_mhz=float(data["start_mhz"]),
            stop_mhz=stop_mhz,
            points=int(data.get("points", 450)),
            rbw_khz=100.0 if data.get("rbw_khz") is None else float(data["rbw_khz"]),
            lna=bool(data.get("lna", False)),
            attenuation_db=(
                0 if data.get("attenuation_db") is None else int(data["attenuation_db"])
            ),
            ultra_mode=bool(data.get("ultra_mode", stop_mhz > 900.0)),
            builtin=builtin,
            description=str(data.get("description", "")),
            category=(
                str(data.get("category"))
                if (builtin and data.get("category"))
                else PresetCategory.MY_PRESETS.value
            ),
            step_khz=None if data.get("step_khz") is None else float(data["step_khz"]),
            known_edges_mhz=tuple(float(v) for v in raw_edges),
            channel_grids=tuple(ChannelGrid.from_dict(g) for g in raw_grids if isinstance(g, dict)),
            channel_plan_id=(
                None if not data.get("channel_plan_id") else str(data["channel_plan_id"])
            ),
            check_profile=profile,
            default_tv_overlay=bool(data.get("default_tv_overlay", False)),
            default_tband_overlay=bool(data.get("default_tband_overlay", False)),
            center_span_mode=bool(data.get("center_span_mode", False)),
            default_center_mhz=(
                None
                if data.get("default_center_mhz") is None
                else float(data["default_center_mhz"])
            ),
            fixed_span_mhz=(
                None if data.get("fixed_span_mhz") is None else float(data["fixed_span_mhz"])
            ),
        )


def _builtin_preset(
    *,
    name: str,
    category: PresetCategory,
    start_mhz: float,
    stop_mhz: float,
    step_khz: float,
    rbw_khz: float,
    check_profile: CheckProfile,
    description: str = "",
    known_edges_mhz: tuple[float, ...] = (),
    channel_grids: tuple[ChannelGrid, ...] = (),
    channel_plan_id: str | None = None,
    default_tv_overlay: bool = False,
    default_tband_overlay: bool = False,
    center_span_mode: bool = False,
    default_center_mhz: float | None = None,
    fixed_span_mhz: float | None = None,
) -> ScanPreset:
    points = points_for_step(
        int(round(start_mhz * 1e6)),
        int(round(stop_mhz * 1e6)),
        float(step_khz) * 1000.0,
    )
    return ScanPreset(
        name=name,
        category=category.value,
        start_mhz=start_mhz,
        stop_mhz=stop_mhz,
        points=points,
        step_khz=step_khz,
        rbw_khz=rbw_khz,
        lna=False,
        attenuation_db=0,
        ultra_mode=False,
        builtin=True,
        description=description,
        known_edges_mhz=known_edges_mhz,
        channel_grids=channel_grids,
        channel_plan_id=channel_plan_id,
        check_profile=check_profile,
        default_tv_overlay=default_tv_overlay,
        default_tband_overlay=default_tband_overlay,
        center_span_mode=center_span_mode,
        default_center_mhz=default_center_mhz,
        fixed_span_mhz=fixed_span_mhz,
    )


_UHF_TV_GRID = ChannelGrid(470.0, 608.0, 6.0, first_channel=14, label_prefix="TV")
_VHF_HIGH_TV_GRID = ChannelGrid(174.0, 216.0, 6.0, first_channel=7, label_prefix="TV")
_VHF_LOW_TV_GRID_A = ChannelGrid(54.0, 72.0, 6.0, first_channel=2, label_prefix="TV")
_VHF_LOW_TV_GRID_B = ChannelGrid(76.0, 88.0, 6.0, first_channel=5, label_prefix="TV")

# All built-in presets in this pass run in Normal mode (<= 900 MHz).
# 900 MHz Band (902-928 MHz), DECT (1920-1930 MHz), and 2.4 GHz are reserved
# for the future "Requires Ultra mode" category once Ultra mode is verified.
DEFAULT_PRESETS: tuple[ScanPreset, ...] = (
    # --- Wireless audio ---
    _builtin_preset(
        name="UHF Mic Coordination (fast)",
        category=PresetCategory.WIRELESS_AUDIO,
        start_mhz=450.0,
        stop_mhz=616.0,
        step_khz=100.0,
        rbw_khz=100.0,
        check_profile=CheckProfile.COORDINATION,
        description="Default fast UHF mic survey covering 450-470 MHz LMR and 470-616 MHz mic bands.",
        known_edges_mhz=(450.0, 470.0, 608.0, 614.0, 616.0),
        channel_grids=(_UHF_TV_GRID,),
        default_tv_overlay=True,
        default_tband_overlay=True,
    ),
    _builtin_preset(
        name="UHF Mic Coordination (quality)",
        category=PresetCategory.WIRELESS_AUDIO,
        start_mhz=450.0,
        stop_mhz=616.0,
        step_khz=25.0,
        rbw_khz=100.0,
        check_profile=CheckProfile.COORDINATION,
        description="Slower. Matches the 25 kHz grid coordination tools use.",
        known_edges_mhz=(450.0, 470.0, 608.0, 614.0, 616.0),
        channel_grids=(_UHF_TV_GRID,),
        default_tv_overlay=True,
        default_tband_overlay=True,
    ),
    _builtin_preset(
        name="VHF Mic Coordination",
        category=PresetCategory.WIRELESS_AUDIO,
        start_mhz=174.0,
        stop_mhz=216.0,
        step_khz=25.0,
        rbw_khz=100.0,
        check_profile=CheckProfile.COORDINATION,
        description="VHF-High wireless mic coordination across TV channels 7 to 13.",
        known_edges_mhz=(174.0, 216.0),
        channel_grids=(_VHF_HIGH_TV_GRID,),
        default_tv_overlay=True,
        default_tband_overlay=False,
    ),
    _builtin_preset(
        name="Assistive Listening (72-76 MHz)",
        category=PresetCategory.WIRELESS_AUDIO,
        start_mhz=72.0,
        stop_mhz=76.0,
        step_khz=10.0,
        rbw_khz=10.0,
        check_profile=CheckProfile.SURVEY,
        description="72-76 MHz assistive listening systems.",
        known_edges_mhz=(72.0, 76.0),
    ),
    _builtin_preset(
        name="Assistive Listening (216-217 MHz)",
        category=PresetCategory.WIRELESS_AUDIO,
        start_mhz=215.5,
        stop_mhz=217.5,
        step_khz=10.0,
        rbw_khz=10.0,
        check_profile=CheckProfile.SURVEY,
        description="216-217 MHz assistive listening systems.",
        known_edges_mhz=(216.0, 217.0),
    ),
    _builtin_preset(
        name="Transmitter Spot Check",
        category=PresetCategory.WIRELESS_AUDIO,
        start_mhz=499.0,
        stop_mhz=501.0,
        step_khz=5.0,
        rbw_khz=10.0,
        check_profile=CheckProfile.MINIMAL,
        description="Check a transmitter's frequency and look for spurs.",
        center_span_mode=True,
        default_center_mhz=500.0,
        fixed_span_mhz=2.0,
    ),
    # --- Facilities and IT ---
    _builtin_preset(
        name="Two-Way Radio (UHF)",
        category=PresetCategory.FACILITIES_IT,
        start_mhz=450.0,
        stop_mhz=470.0,
        step_khz=12.5,
        rbw_khz=30.0,
        check_profile=CheckProfile.SURVEY,
        description="Business radios, FRS/GMRS.",
        known_edges_mhz=(450.0, 462.55, 462.75, 467.55, 467.75, 470.0),
        channel_plan_id="frs_gmrs",
    ),
    _builtin_preset(
        name="Two-Way Radio (VHF)",
        category=PresetCategory.FACILITIES_IT,
        start_mhz=150.0,
        stop_mhz=174.0,
        step_khz=12.5,
        rbw_khz=30.0,
        check_profile=CheckProfile.SURVEY,
        description="Business radios, MURS, NOAA weather.",
        known_edges_mhz=(150.0, 151.82, 154.6, 162.4, 162.55, 174.0),
        channel_plan_id="murs_noaa",
    ),
    _builtin_preset(
        name="Cellular Downlink",
        category=PresetCategory.FACILITIES_IT,
        start_mhz=617.0,
        stop_mhz=894.0,
        step_khz=250.0,
        rbw_khz=300.0,
        check_profile=CheckProfile.SURVEY,
        description="600/700/850 MHz cell service. Coverage, boosters, interference near mic bands.",
        known_edges_mhz=(
            617.0,
            652.0,
            663.0,
            698.0,
            728.0,
            746.0,
            756.0,
            758.0,
            768.0,
            869.0,
            894.0,
        ),
    ),
    _builtin_preset(
        name="Over-the-Air TV",
        category=PresetCategory.FACILITIES_IT,
        start_mhz=54.0,
        stop_mhz=608.0,
        step_khz=250.0,
        rbw_khz=300.0,
        check_profile=CheckProfile.SURVEY,
        description="TV reception survey and antenna aiming.",
        known_edges_mhz=(54.0, 72.0, 76.0, 88.0, 174.0, 216.0, 470.0, 608.0),
        channel_grids=(
            _VHF_LOW_TV_GRID_A,
            _VHF_LOW_TV_GRID_B,
            _VHF_HIGH_TV_GRID,
            _UHF_TV_GRID,
        ),
        default_tv_overlay=True,
    ),
    _builtin_preset(
        name="Noise Hunt",
        category=PresetCategory.FACILITIES_IT,
        start_mhz=30.0,
        stop_mhz=900.0,
        step_khz=500.0,
        rbw_khz=600.0,
        check_profile=CheckProfile.MINIMAL,
        description="Find electrical interference. Compare scans with equipment on and off.",
    ),
    # --- Hobby and teaching ---
    _builtin_preset(
        name="FM Broadcast",
        category=PresetCategory.HOBBY_TEACHING,
        start_mhz=88.0,
        stop_mhz=108.0,
        step_khz=50.0,
        rbw_khz=100.0,
        check_profile=CheckProfile.SURVEY,
        description="US FM broadcast band (88.1 to 107.9 MHz at 200 kHz spacing).",
        known_edges_mhz=(88.0, 108.0),
        channel_plan_id="fm_broadcast",
    ),
    _builtin_preset(
        name="Key Fobs and Sensors (433 MHz)",
        category=PresetCategory.HOBBY_TEACHING,
        start_mhz=433.0,
        stop_mhz=435.0,
        step_khz=10.0,
        rbw_khz=10.0,
        check_profile=CheckProfile.SURVEY,
        description="433 MHz ISM remotes, weather sensors, and key fobs.",
        known_edges_mhz=(433.05, 434.79),
    ),
    _builtin_preset(
        name="Key Fobs and Sensors (315 MHz)",
        category=PresetCategory.HOBBY_TEACHING,
        start_mhz=314.0,
        stop_mhz=316.0,
        step_khz=10.0,
        rbw_khz=10.0,
        check_profile=CheckProfile.SURVEY,
        description="315 MHz key fobs, TPMS, and short-range sensors.",
    ),
)

_BUILTIN_NAMES: frozenset[str] = frozenset(p.name for p in DEFAULT_PRESETS)


def default_presets_path() -> Path:
    """Default per-user config file path for saved presets."""
    from pedestal_rf.platform_utils import get_app_data_dir

    return get_app_data_dir() / "presets.json"


class PresetStore:
    """Loads and saves user-defined scan presets alongside read-only built-in defaults."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_presets_path()
        self._user_presets: list[ScanPreset] = []
        self._skipped_count: int = 0
        self._backup_path: Path | None = None
        self._load_warning: str | None = None
        self._file_damaged: bool = False
        self.load()

    @property
    def skipped_count(self) -> int:
        return self._skipped_count

    @property
    def backup_path(self) -> Path | None:
        return self._backup_path

    @property
    def load_warning(self) -> str | None:
        return self._load_warning

    def _create_backup(self) -> Path | None:
        if not self.path.exists():
            return None
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        candidate = self.path.parent / f"{self.path.name}.bak-{stamp}"
        counter = 1
        while candidate.exists():
            candidate = self.path.parent / f"{self.path.name}.bak-{stamp}-{counter}"
            counter += 1
        try:
            shutil.copy2(self.path, candidate)
        except OSError:
            return None
        self._backup_path = candidate
        return candidate

    def load(self) -> list[ScanPreset]:
        self._user_presets = []
        self._skipped_count = 0
        self._backup_path = None
        self._load_warning = None
        self._file_damaged = False
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                items: list[Any] | None = None
                if isinstance(raw, list):
                    # Legacy bare-list presets file (treated as older schema version 0)
                    items = raw
                elif isinstance(raw, dict):
                    validate_schema_version(
                        raw,
                        current_version=PRESETS_SCHEMA_VERSION,
                        format_label="Presets file",
                    )
                    maybe_items = raw.get("presets", [])
                    if isinstance(maybe_items, list):
                        items = maybe_items
                if items is None:
                    self._file_damaged = True
                    backup = self._create_backup()
                    backup_msg = (
                        f"A backup was saved to {backup}."
                        if backup is not None
                        else "A backup could not be created."
                    )
                    self._load_warning = (
                        f"Presets file was unreadable and could not be loaded. {backup_msg}"
                    )
                    return self.all_presets()

                loaded: list[ScanPreset] = []
                skipped = 0
                for item in items:
                    if not isinstance(item, dict) or "name" not in item:
                        skipped += 1
                        continue
                    raw_name = item["name"]
                    if not isinstance(raw_name, str) or not raw_name.strip():
                        skipped += 1
                        continue
                    if raw_name in _BUILTIN_NAMES:
                        continue
                    try:
                        loaded.append(ScanPreset.from_dict(item, builtin=False))
                    except (ValueError, KeyError, TypeError):
                        skipped += 1

                self._user_presets = loaded
                if skipped > 0:
                    self._skipped_count = skipped
                    self._file_damaged = True
                    backup = self._create_backup()
                    noun = "preset" if skipped == 1 else "presets"
                    backup_msg = (
                        f"A backup was saved to {backup}."
                        if backup is not None
                        else "A backup could not be created."
                    )
                    self._load_warning = (
                        f"Skipped {skipped} damaged {noun} while loading presets. "
                        f"Valid presets were kept. {backup_msg}"
                    )
            except UnsupportedSchemaVersionError:
                raise
            except (OSError, ValueError, TypeError):
                self._user_presets = []
                self._file_damaged = True
                backup = self._create_backup()
                backup_msg = (
                    f"A backup was saved to {backup}."
                    if backup is not None
                    else "A backup could not be created."
                )
                self._load_warning = (
                    f"Presets file was unreadable and could not be loaded. {backup_msg}"
                )
        return self.all_presets()

    def builtin_names(self) -> frozenset[str]:
        return _BUILTIN_NAMES

    def all_presets(self) -> list[ScanPreset]:
        return [*DEFAULT_PRESETS, *self._user_presets]

    def presets_by_category(self) -> list[tuple[str, list[ScanPreset]]]:
        """Return non-empty `(category_name, presets)` groups in display order."""
        grouped: dict[str, list[ScanPreset]] = {}
        for preset in self.all_presets():
            cat = preset.category or PresetCategory.MY_PRESETS.value
            grouped.setdefault(cat, []).append(preset)
        result: list[tuple[str, list[ScanPreset]]] = []
        for cat in PRESET_CATEGORY_ORDER:
            items = grouped.pop(cat, [])
            if items:
                result.append((cat, items))
        for cat, items in grouped.items():
            if items:
                result.append((cat, items))
        return result

    def save_preset(self, preset: ScanPreset) -> ScanPreset:
        cleaned_name = preset.name.strip()
        if not cleaned_name:
            raise ValueError("Preset name cannot be empty.")
        if cleaned_name in _BUILTIN_NAMES:
            raise ValueError(
                f"'{cleaned_name}' is a built-in read-only preset. Use Duplicate to create an editable copy."
            )
        cleaned = preset.duplicate(cleaned_name)
        self._user_presets = [p for p in self._user_presets if p.name != cleaned.name]
        self._user_presets.append(cleaned)
        self._persist()
        return cleaned

    def duplicate_preset(self, source: ScanPreset, new_name: str) -> ScanPreset:
        """Create and persist an editable copy of `source` in `My Presets`."""
        copy = source.duplicate(new_name)
        return self.save_preset(copy)

    def delete_preset(self, name: str) -> bool:
        if name in _BUILTIN_NAMES:
            return False
        before = len(self._user_presets)
        self._user_presets = [p for p in self._user_presets if p.name != name]
        if len(self._user_presets) != before:
            self._persist()
            return True
        return False

    def _persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._file_damaged and self._backup_path is None and self.path.exists():
            self._create_backup()
        payload = {
            "schema_version": PRESETS_SCHEMA_VERSION,
            "presets": [p.to_dict() for p in self._user_presets],
        }
        text = dumps_json(payload, indent=2) + "\n"
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(text)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self.path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
