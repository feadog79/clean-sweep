# Changelog

All notable changes to Clean Sweep are documented in this file.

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
