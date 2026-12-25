# Changelog

All notable changes to Pedestal RF are documented in this file.

## [Unreleased]

## [0.3.0] - 2026-12-24

Beta release tested on tinySA Ultra+ ZS406 only. Other tinySA models and RF Explorer support are untested.

### Changed
- Renamed application from Clean Sweep to **Pedestal RF** ("RF scans you can trust.").
- Updated bundle identifier to `com.joewilsononline.pedestalrf`, app data folder to `Pedestal RF`, log file to `pedestal-rf.log`, Python package to `pedestal_rf`, CLI command to `pedestal-rf`, and installer/artifact filenames to `Pedestal-RF-*`.
- Replaced brand artwork with the new Pedestal RF icons and wordmarks (preserving all existing UI color tokens).
- Updated GitHub repository, issue tracker, and FCC LMS GitHub Pages URLs to `jw7997/pedestal-rf`.
- Updated exports (Survey Report PDF, PNG snapshot, `.meta.json` sidecars, recorded sessions, and diagnostic zips) to identify `Pedestal RF` while remaining backward-compatible with older `Clean Sweep` files.
- Gated `.github/workflows/release.yml` on Windows `pytest` (`QT_QPA_PLATFORM: offscreen`) before all build and publish jobs; macOS tests are run locally before tagging, a missing macOS runner no longer blocks publishing, and `.github/workflows/ci.yml` remains manual only.

### Added
- One-time first-launch migration from legacy `Clean Sweep`, `tinySA-RF-Capture`, and `tinySA RF Capture` app data folders (recorded via `legacy_migration_done` in `settings.json` and logged to `pedestal-rf.log`).

### Fixed
- Made the maximum safe input level model-dependent: `+6 dBm` for the tinySA Ultra family (and unknown models), `+10 dBm` for the original tinySA Basic, and no invented numeric limit for RF Explorer (kept `-10 dBm` and `-3 dBm` warning thresholds).
- Added `INCONSISTENT` segment join status (3+ conclusive passes, not `FAIL`, with median difference over 3 dB or at least half of passes over 3 dB in either direction); warned without blocking on `INCONCLUSIVE` and `INCONSISTENT` joins with affected counts and frequencies, and reported joins as agreed only when every join is `PASS` (median within 3 dB).
- Guarded all acquisition worker signals by worker identity and stopped starting replacement workers or dropping thread references if the previous worker fails to stop, preventing live-scan tracking loss when clicking Apply or starting recording.
- Applied pending RF settings and reset the session before starting a recording (stopping and restarting safely when already streaming), blocked recording if settings are invalid, and kept suggested filenames aligned with the recorded range.
- Recovered every complete sweep before damage when opening or replaying truncated `.jsonl.gz` and `.jsonl` recordings, notified the user of the incomplete file and recovered count, reported unreadable files clearly without tracebacks, and never modified the damaged file.
- Used sweep capture timestamps in local time for Survey Report PDFs, PNG snapshots, WSM CSV headers, `.meta.json` sidecars, and default filenames, labeling export time separately.
- Loaded valid presets individually when `presets.json` contains damaged entries (including `TypeError` cases), created a timestamped backup before overwriting damaged or unreadable files, showed a warning banner with skipped count and backup path, and wrote preset saves atomically.
- Snapped fine-step WWB resampling to the nearest 25 kHz grid point instead of flooring to the lower edge, eliminating downward peak bias while keeping peak-hold, even 25 kHz spacing, ascending order, and bounds inside the scanned range.
- Aligned preview segment joins, segment count, and sweep-time estimate with the connected driver plan by removing TV-channel placement arguments from the preview planner, and updated the README wording.
- Evaluated RF overload and flat-top saturation checks strictly on pre-offset levels at the analyzer input (subtracting each sweep's own `cable_offset_db` when `raw_peak_dbm` is missing) so positive offsets do not trigger false warnings and negative offsets do not hide real overloads.
- Changed Reference Comparison's Apply Offset action to add the suggested delta to the compared scan's offset, display the resulting offset on the button, and refuse to apply/clamp values outside the allowed offset range.
- Tracked whether RF settings were actually applied to the connected driver; rejected settings on Connect keep the connection open with a clear not-applied message, mark settings pending, and block scanning until valid settings are applied.
- Warned before export when older sweeps exceeded the 2,000-sweep in-memory limit (noting the recording file when present), and recorded truncation details in the Survey Report PDF and `.meta.json` sidecars.
- Preserved the captured session's preset for checks, labels, detected-TV overlays, and exports when loading or saving another preset until a new scan starts or data is cleared.
- Imported `DeviceError` in `devices/tinysa.py` so cancelling a CAL output check raises a clean cancellation error while turning CAL output off and restoring previous settings.

## [0.2.0] - 2026-12-19

Beta release tested on tinySA Ultra+ ZS406 only. Other tinySA models and RF Explorer support are untested.

### Added
- FCC LMS TV station dataset source published via weekly GitHub Action (`tv_stations.json.gz`), with local radius/bearing filtering and `Source: ...` display in the Overlays popover.
- Silent-station (`LICSL`) handling: dimmer `(silent)` overlay label and `licensed, silent` annotation in Signal List CSV and Survey Report PDF exports.
- Release workflow gate verifying the live LMS dataset is reachable, valid, and under 14 days old before publishing a release.
- Offline "TV channels detected in this scan" overlay that highlights occupied 6 MHz channels directly from the current Max Hold trace without internet access.
- Cross-platform packaging scripts for macOS (Apple Silicon and Intel) and Windows (`--onedir` layout for LGPL-3.0 Qt library compliance).
- Automated CI tests and tagged release workflow with changelog extraction and version verification.
- Guided 5-step **Device > Verify this unit...** wizard with built-in CAL output check, automatic `caloutput off` safety on every exit, and optional internal spur mapping.
- Help menu with **Getting Good Scans**, **Licenses**, and **Report an Issue** (opening GitHub Issues with diagnostic reminder).
- Simulated mode export safeguards blocking Coordination CSV and WSM exports and tagging other exports as `SIMULATED`.
- Schema versioning (`schema_version`) across session files, `.meta.json` sidecars, presets, preferences, verifications, and spur maps.

### Changed
- Kept the online TV toggle labeled "FCC TV database" (TV Query uses current LMS data) and added active source/date display in the Overlays popover.
- Hardened FCC TV Query parsing to reject HTML/maintenance pages and truncated responses instead of caching empty results.
- Added 30-day cache freshness tracking for ZIP TV lookups, falling back to the last good cached data when FCC lookup is unavailable.
- Logged every overlay lookup failure to `clean-sweep.log` with URL, HTTP status, and the first 200 characters of the response.
- Preserved T-Band warnings even when FCC TV lookup is unavailable.
- Fixed `ChannelGrid.width_mhz` lookup in `tv_channels_from_grids()` so non-6 MHz channel grids expand accurately.
