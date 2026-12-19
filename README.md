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
