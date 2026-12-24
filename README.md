# Pedestal RF

RF scans you can trust.

A pedestal is the flat-topped shape a digital TV channel makes on a spectrum scan, the first thing to learn when reading one.

Beta. Tested on tinySA Ultra+ ZS406 only. Other tinySA models and RF Explorer support are untested.

Pedestal RF is a desktop RF spectrum capture and verification app for **macOS** and **Windows**. It connects over USB to tinySA and RF Explorer analyzers, streams live spectrum and waterfall data, validates segmented sweeps for accuracy, and exports clean scan files ready for wireless microphone coordination tools like Shure Wireless Workbench, SoundBase, and IAS.

![Pedestal RF main window showing live UHF spectrum trace, Inferno waterfall, scan-detected TV channel overlays, and passing segment overlap checks](docs/screenshots/main-window.png)

## Key Features

- **Real-time spectrum and waterfall**: Smooth PyQtGraph display with toggleable **Live**, **Max Hold**, and **Average** traces, an Inferno perceptual waterfall, auto-fit scaling, and a fixed-width cursor readout that identifies overlapping bands and TV channels.
- **Segmented high-resolution scanning**: Splits wide spans into overlapping segments with locked RBW, attenuation, and LNA settings, steering joins away from busy cellular and Public Safety T-Band blocks toward quieter bands when possible. Automatically checks segment overlap across multiple passes so systematic seam offsets are caught before export.
- **Local TV and Public Safety T-Band overlays**:
  - Offline **TV channels detected in this scan** overlay highlights occupied 6 MHz TV channels straight from Max Hold with no internet required.
  - Weekly **FCC LMS** dataset lookup (`tv_stations.json.gz`) plus live FCC TV Query fallback shows full-power, Class A, LPTV, translator, and silent (`LICSL`) stations by ZIP code and radius. Silent stations are dimmed and tagged so empty channels are never confusing.
  - Offline **Public Safety T-Band (Ch 14-20)** warnings for the 11 US metro areas under 47 CFR 90.303, plus toggleable US spectrum band allocations across 0.1 to 5400 MHz.
- **Guided hardware verification and spur mapping**: **Device > Verify this unit...** walks through connecting the tinySA's built-in 30 MHz CAL output to RF, measures frequency and level against the device profile, guarantees `caloutput off` on every exit, and offers an optional 2-minute internal spur map that marks likely internal spurs on the plot and in Signal List exports.
- **Curated preset library**: Ready-to-use presets grouped into **Wireless audio** (UHF Mic Coordination fast/quality, VHF Mic, Assistive Listening, Transmitter Spot Check), **Facilities and IT** (Two-Way Radio UHF/VHF with FRS/GMRS/MURS/NOAA plans, Cellular Downlink, Over-the-Air TV, Noise Hunt), and **Hobby and teaching** (FM Broadcast, 315/433 MHz ISM). Built-in presets are read-only; duplicate any preset to customize it.
- **Pre-export sanity checks and safety**: Checks for clipping, sustained unexpected baseline steps (ignoring narrow radio bursts), high noise floor, and segment overlap mismatches. Keeps attenuation locked during recordings and displays a visible warning when signals approach 0 dBm.
- **Session recording, replay, and simulated mode**: Record timestamped `.jsonl.gz` sessions with antenna, location, and notes for offline replay. Simulated mode lets you explore the full UI with no hardware attached, while blocking coordination CSV exports so fake data can never be imported into a real show file.

![Guided tinySA verification wizard showing passing 30 MHz CAL output check](docs/screenshots/verify-unit.png)

## Supported Analyzers

| Analyzer | Status | Notes |
| --- | --- | --- |
| tinySA Ultra+ ZS406 | Tested on hardware | Full support for Normal mode (0.1 to 900 MHz), `scanraw`, guided CAL check, and internal spur mapping. |
| tinySA Ultra ZS405 | Untested | Profile-based support with automatic detection and manual model override. |
| tinySA Ultra+ ZS407 | Untested | Profile-based support with automatic detection and manual model override. |
| tinySA Basic | Planned | Detected and blocked with a prompt to save a diagnostic zip. |
| RF Explorer (classic, Plus, Slim) | Untested | Serial support for WSUB1G, WSUB1G+, and 6G Combo+ (not RF Explorer Pro), plus overload, wraparound, and block-offset integrity checks. |

> **RF input safety:** The tinySA Ultra family maximum safe input is **+6 dBm** at 0 dB attenuation (**+10 dBm** on the original tinySA Basic). Always check amplified antenna distribution outputs before connecting, keep attenuation fixed during recordings, and avoid enabling the built-in LNA on strong feeds. On RF Explorer units, use a DC block whenever an antenna output may carry bias power.

## Export Formats

One **Export...** button opens the format picker with sensible defaults per preset:

| Format | Purpose | Notes |
| --- | --- | --- |
| **Coordination CSV** | Wireless Workbench, SoundBase, IAS | Plain 2-column `MHz,dBm` (ASCII, CRLF, no header). Automatically decimates with max-of-bin if step is under 25 kHz. Writes a `.meta.json` sidecar. |
| **Sennheiser WSM (untested)** | Sennheiser WSM | RF Explorer-compatible CSV layout. Marked untested until confirmed against live WSM imports. |
| **Survey Report (PDF)** | Documentation and sharing | Compact 1-page report (optional 2nd page with waterfall) containing metadata, spectrum plot, check results, and top 15 detected signals. |
| **Signal List (CSV)** | Spectrum analysis | Detected signals sorted strongest first with width, channel label, `licensed, silent` notes, `likely internal` spur flags, and presence percentage. |
| **Analysis CSV** | Spreadsheets and scripts | Full CSV with headers. Displays warnings but never blocks export. |
| **Spectrum Snapshot (PNG)** | Quick sharing | Plot and waterfall image with active overlays, range, date, trace, and file name stamped in the corner. |
| **Replayable Session (`.jsonl.gz`)** | Archive and replay | Saves every in-memory sweep with metadata and segment boundary records for reopening later. |

Simulated scans cannot be exported as Coordination CSV or Sennheiser WSM CSV. Other exports from Simulated mode are tagged `SIMULATED` in the file name, PDF/PNG header, and `.meta.json` sidecar.

## Installing

Release builds are **unsigned** during the beta, so macOS and Windows will display an unrecognized-developer warning on first launch.

### macOS (Apple Silicon and Intel)
1. Download the matching `.dmg` (`arm64` for Apple Silicon, `x86_64` for Intel), open it, and drag **Pedestal RF** into **Applications**.
2. Try launching **Pedestal RF** once from **Applications**, then open **System Settings > Privacy & Security** and click **Open Anyway**.
3. Only if macOS says the app "is damaged" and does not show **Open Anyway**, run:
   ```bash
   xattr -cr "/Applications/Pedestal RF.app"
   ```
   This removes the downloaded quarantine flag so macOS will open the unsigned app.

Intel macOS builds are produced in CI when a runner is available, or locally on an Intel Mac using `./packaging/build_macos_intel.sh`.

### Windows (x64)
1. Run the installer (`Pedestal-RF-<version>-windows-x64-setup.exe`) or extract the portable `.zip` and run `Pedestal RF.exe`.
2. If Windows SmartScreen appears, click **More info**, then click **Run anyway**.
3. Uninstalling keeps your saved presets, settings, and logs in `%LOCALAPPDATA%\Pedestal RF`.

## Running from Source

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pedestal-rf
```

Run the test suite:

```bash
QT_QPA_PLATFORM=offscreen uv run pytest -v
```

### Headless CLI

Capture unattended scans directly from the terminal and export to Coordination CSV when done:

```bash
uv run pedestal-rf record --start 450M --stop 616M --step 100k --duration 5m --out scan.jsonl.gz --wwb-out scan.csv
```

## Building the Desktop Bundle (`--onedir`)

Pedestal RF packages as a PyInstaller **onedir** bundle so Qt/PySide6 shared libraries remain separate, replaceable files in accordance with LGPL-3.0.

```bash
uv sync --group packaging
uv run pyinstaller --noconfirm --clean packaging/pedestal_rf.spec
```

On macOS, this outputs `dist/Pedestal RF.app`. On Windows, the same spec outputs `dist/Pedestal RF/Pedestal RF.exe` using `assets/brand/pedestal-rf.ico`.

For release tagging, GitHub Pages LMS dataset setup, and the first-release checklist, see [RELEASING.md](RELEASING.md).

## Reporting Issues

Open an issue on GitHub via **Help > Report an Issue...** (https://github.com/jw7997/pedestal-rf/issues). When reporting hardware behavior or an untested analyzer, please attach a privacy-safe diagnostic zip from **Help > Save device diagnostic...**.

## Licensing

- App license: MIT License, Copyright (c) 2026 Joe Wilson. See [LICENSE](LICENSE).
- Third-party notices (including PySide6/Qt LGPL-3.0, Qt source locations, pyqtgraph, NumPy, and pyserial): see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) or **Help > About Pedestal RF... > Licenses...**.
