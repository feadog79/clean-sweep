# Clean Sweep

Beta. Tested on tinySA Ultra+ ZS406 only. Other tinySA models and RF Explorer support are untested.

Real-time RF spectrum capture, verification, recording, and coordination export for tinySA and RF Explorer analyzers (Apple Silicon macOS primary, Windows-ready). No prebuilt release binaries are published yet.

## Highlights
- **Supported analyzers**: tinySA Ultra+ ZS406 (tested on hardware), plus profile-based support for tinySA Ultra ZS405 and Ultra+ ZS407, and untested serial support for RF Explorer classic, Plus, and Slim (not RF Explorer Pro).
- **Live display**: PyQtGraph spectrum plot (Max Hold, Average, Live) with Inferno waterfall, HiDPI readouts, and toggleable US band, FCC TV, Public Safety T-Band, and internal spur overlays.
- **Guided verification**: **Device > Verify this unit...** walks through the built-in 30 MHz CAL check and optional 2-minute internal spur map, with automatic `caloutput off` safety on every exit.
- **Presets**: Curated library across Wireless audio, Facilities and IT, and Hobby and teaching, plus editable user presets.
- **Exports**: Coordination CSV (Wireless Workbench, SoundBase, IAS), Sennheiser WSM CSV (untested), Survey Report PDF, Signal List CSV, Analysis CSV, Spectrum Snapshot PNG, and replayable `.jsonl.gz` sessions.
- **Simulated mode safeguards**: Simulated scans cannot be exported as Coordination CSV or WSM CSV. Other exports are clearly tagged `SIMULATED` in the filename, PDF/PNG header, and `.meta.json` sidecar.
- **Input safety**: The tinySA maximum safe input is **+10 dBm**. Always check amplified antenna distribution outputs and keep attenuation fixed during recordings. Use a DC block on RF Explorer inputs if bias power may be present.

## Installing

Release builds are **unsigned** during the beta, so macOS and Windows will display an unrecognized-developer warning on first launch.

### macOS (Apple Silicon and Intel)
1. Download the matching `.dmg` (`arm64` for Apple Silicon, `x86_64` for Intel), open it, and drag **Clean Sweep** into **Applications**.
2. Try launching **Clean Sweep** once from **Applications**, then open **System Settings > Privacy & Security** and click **Open Anyway**.
3. Only if macOS says the app "is damaged" and does not show **Open Anyway**, run:
   ```bash
   xattr -cr "/Applications/Clean Sweep.app"
   ```
   This removes the downloaded quarantine flag so macOS will open the unsigned app.

Intel macOS builds are produced in CI when a runner is available, or locally on an Intel Mac using `./packaging/build_macos_intel.sh`.

### Windows (x64)
1. Run the installer (`Clean-Sweep-<version>-windows-x64-setup.exe`) or extract the portable `.zip` and run `Clean Sweep.exe`.
2. If Windows SmartScreen appears, click **More info**, then click **Run anyway**.
3. Uninstalling keeps your saved presets, settings, and logs in `%LOCALAPPDATA%\Clean Sweep`.

## Running from source

```bash
uv sync
uv run clean-sweep
```

Run the test suite:

```bash
QT_QPA_PLATFORM=offscreen uv run pytest -v
```

Headless CLI recording example:

```bash
uv run clean-sweep record --start 450M --stop 616M --step 100k --duration 5m --out scan.jsonl.gz --wwb-out scan.csv
```

## Building the desktop bundle (onedir)

Clean Sweep packages as a PyInstaller **onedir** bundle so Qt/PySide6 shared libraries remain separate, replaceable files in accordance with LGPL-3.0.

```bash
uv sync --group packaging
uv run pyinstaller --noconfirm --clean packaging/clean_sweep.spec
```

On Apple Silicon macOS, this outputs `dist/Clean Sweep.app`. On Windows, the same spec targets `dist/Clean Sweep/Clean Sweep.exe` using `assets/brand/clean-sweep.ico`.

## Reporting issues
Open an issue on GitHub via **Help > Report an Issue...** (https://github.com/feadog79/clean-sweep/issues). Please attach a privacy-safe diagnostic zip from **Help > Save device diagnostic...**.

## Licensing
- App license: MIT License, Copyright (c) 2026 Joe Wilson. See [LICENSE](LICENSE).
- Third-party notices (including PySide6/Qt LGPL-3.0, source locations, pyqtgraph, NumPy, and pyserial): see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) or **Help > About Clean Sweep... > Licenses...**.
