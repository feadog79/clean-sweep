"""Tests for packaging readiness: licensing, simulated safeguards, schema versioning, Help dialogs, and version/logging."""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QTextBrowser

from pedestal_rf import __version__
from pedestal_rf.devices.profiles import TinySAModel
from pedestal_rf.devices.simulated import SimulatedDriver
from pedestal_rf.devices.spurs import SpurMapStore
from pedestal_rf.devices.verification import UnitVerificationStore
from pedestal_rf.export_wwb import (
    ExportFormat,
    ExportPreferences,
    ExportPrefsStore,
    ExportValidationError,
    SIMULATED_COORDINATION_BLOCK_MSG,
    build_default_export_filename,
    ensure_simulated_filename,
    export_sweeps_to_generic_csv,
    export_sweeps_to_session_archive,
    export_sweeps_to_wsm_csv,
    export_sweeps_to_wwb_csv,
    is_simulated_scan,
    read_export_metadata,
)
from pedestal_rf.gui.export_dialogs import ExportScanDialog, render_spectrum_snapshot_pixmap
from pedestal_rf.gui.help_dialogs import (
    AboutPedestalDialog,
    GettingGoodScansDialog,
    LicensesDialog,
    ReportIssueDialog,
)
from pedestal_rf.models import UnsupportedSchemaVersionError
from pedestal_rf.platform_utils import configure_app_logging, get_resource_path
from pedestal_rf.presets import PresetStore, ScanPreset
from pedestal_rf.recording import SessionRecorder, load_session, read_session_metadata
from pedestal_rf.report_pdf import export_survey_report_pdf


def _app() -> QApplication:
    inst = QApplication.instance()
    if inst is None:
        inst = QApplication([])
    assert isinstance(inst, QApplication)
    return inst


def _make_sim_sweep():
    drv = SimulatedDriver(model=TinySAModel.ULTRA_PLUS_ZS406)
    info = drv.connect()
    sw = drv.generate_sweep(now=1000.0)
    drv.disconnect()
    return info, sw


# ------------------------------------------------------------------ Version & logging


def test_version_matches_pyproject_and_logging_records_version(tmp_path: Path, monkeypatch) -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert __version__ == data["project"]["version"]

    monkeypatch.setattr("pedestal_rf.platform_utils.get_app_data_dir", lambda migrate_legacy=True: tmp_path)
    log_path = configure_app_logging(app_version=__version__)
    assert log_path.exists()
    content = log_path.read_text(encoding="utf-8")
    assert f"v{__version__}" in content


# ------------------------------------------------------------------ Licensing & Help dialogs


def test_licenses_and_help_dialogs_no_em_dashes() -> None:
    _app()
    lic_path = get_resource_path("LICENSE")
    tp_path = get_resource_path("THIRD_PARTY_LICENSES")
    assert lic_path.is_file()
    assert tp_path.is_file()
    tp_text = tp_path.read_text(encoding="utf-8")
    for required in ("PySide6", "LGPL", "download.qt.io", "pyqtgraph", "NumPy", "pyserial", "onedir"):
        assert required in tp_text

    about = AboutPedestalDialog()
    assert __version__ in about.version_text
    about_text = " ".join(lbl.text() for lbl in about.findChildren(QLabel))
    assert any(f"Version {__version__}" in lbl.text() for lbl in about.findChildren(QLabel))
    assert "RF scans you can trust." in about_text
    assert (
        "A pedestal is the flat-topped shape a digital TV channel makes on a spectrum scan, "
        "the first thing to learn when reading one."
    ) in about_text
    assert "—" not in about_text

    lic_dlg = LicensesDialog()
    assert lic_dlg.windowTitle().endswith("Licenses")

    guide_dlg = GettingGoodScansDialog()
    guide_text = guide_dlg.markdown_content
    for topic in (
        "fixed attenuation",
        "Max Hold",
        "antenna zone",
        "noise floor",
        "Verify this unit",
        "Reconnect the antenna",
    ):
        assert topic.lower() in guide_text.lower()
    assert "—" not in guide_text

    report_dlg = ReportIssueDialog()
    report_text = " ".join(lbl.text() for lbl in report_dlg.findChildren(QLabel))
    assert "diagnostic" in report_text.lower()
    assert "—" not in report_text


# ------------------------------------------------------------------ Simulated safeguards


def test_simulated_blocks_coordination_exports_and_tags_others(tmp_path: Path) -> None:
    _app()
    info, sw = _make_sim_sweep()
    assert is_simulated_scan([sw], info) is True

    with pytest.raises(ExportValidationError, match=SIMULATED_COORDINATION_BLOCK_MSG):
        export_sweeps_to_wwb_csv(tmp_path / "sim_wwb.csv", [sw], device_info=info)

    with pytest.raises(ExportValidationError, match=SIMULATED_COORDINATION_BLOCK_MSG):
        export_sweeps_to_wsm_csv(tmp_path / "sim_wsm.csv", [sw], device_info=info)

    # Export dialog disables Export for Coordination CSV & WSM when simulated
    dlg = ExportScanDialog(is_simulated=True)
    dlg.set_selected_format(ExportFormat.COORDINATION_CSV)
    assert dlg._export_ok_btn.isEnabled() is False
    assert SIMULATED_COORDINATION_BLOCK_MSG in dlg._simulated_notice_label.text()
    dlg.set_selected_format(ExportFormat.SENNHEISER_WSM)
    assert dlg._export_ok_btn.isEnabled() is False
    dlg.set_selected_format(ExportFormat.ANALYSIS_CSV)
    assert dlg._export_ok_btn.isEnabled() is True
    assert "SIMULATED" in dlg._simulated_notice_label.text()
    assert "—" not in dlg._simulated_notice_label.text()
    dlg.close()

    # Filenames carry SIMULATED
    def_name = build_default_export_filename(450.0, 616.0, venue="Hall", is_simulated=True)
    assert "SIMULATED" in def_name
    assert ensure_simulated_filename(tmp_path / "scan.jsonl.gz", is_simulated=True).name == "scan_SIMULATED.jsonl.gz"

    # Generic CSV writes SIMULATED filename and .meta.json with app_version & schema_version
    gen_res = export_sweeps_to_generic_csv(tmp_path / "analysis.csv", [sw], device_info=info)
    assert "SIMULATED" in gen_res.output_path.name
    meta_path = gen_res.output_path.with_suffix(gen_res.output_path.suffix + ".meta.json")
    meta = read_export_metadata(meta_path)
    assert meta["schema_version"] == 1
    assert meta["app_version"] == __version__
    assert meta["simulated"] is True
    assert meta["source_label"] == "SIMULATED"

    # Session archive tags filename & header
    arch_res = export_sweeps_to_session_archive(tmp_path / "session.jsonl.gz", [sw], device_info=info)
    assert "SIMULATED" in arch_res.output_path.name
    s_meta, _ = load_session(arch_res.output_path)
    assert s_meta.schema_version == 1
    assert s_meta.extra["simulated"] is True
    assert s_meta.extra["app_version"] == __version__

    # PDF report renders cleanly with SIMULATED flag
    pdf_res = export_survey_report_pdf(
        tmp_path / "report_SIMULATED.pdf",
        [sw],
        device_info=info,
        is_simulated=True,
    )
    assert pdf_res.output_path.exists() and pdf_res.output_path.stat().st_size > 1000

    # PNG snapshot draws banner without crashing
    base = QPixmap(640, 360)
    base.fill()
    snap = render_spectrum_snapshot_pixmap(
        base,
        filename="snap_SIMULATED.png",
        range_text="450 to 616 MHz",
        trace_text="Max Hold",
        timestamp_text="2026-12-19 10:00",
        is_simulated=True,
    )
    assert not snap.isNull()


# ------------------------------------------------------------------ Schema versioning


def test_schema_version_accepts_older_and_rejects_newer(tmp_path: Path) -> None:
    info, sw = _make_sim_sweep()

    # 1. Session file: current writes 1, missing/0 accepted, 99 rejected
    sess_path = tmp_path / "s.jsonl.gz"
    with SessionRecorder(sess_path, info) as rec:
        rec.write_sweep(sw)
    assert read_session_metadata(sess_path).schema_version == 1

    legacy_sess = tmp_path / "legacy.jsonl"
    header = read_session_metadata(sess_path).to_dict()
    del header["schema_version"]
    legacy_sess.write_text(json.dumps(header) + "\n", encoding="utf-8")
    assert read_session_metadata(legacy_sess).schema_version == 1

    future_sess = tmp_path / "future.jsonl"
    header["schema_version"] = 99
    future_sess.write_text(json.dumps(header) + "\n", encoding="utf-8")
    with pytest.raises(UnsupportedSchemaVersionError, match="newer than supported"):
        read_session_metadata(future_sess)

    # 2. Export .meta.json
    meta_file = tmp_path / "scan.csv.meta.json"
    meta_file.write_text(json.dumps({"format": "test"}), encoding="utf-8")
    assert read_export_metadata(meta_file)["format"] == "test"
    meta_file.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(UnsupportedSchemaVersionError, match="newer than supported"):
        read_export_metadata(meta_file)

    # 3. Presets store: writes dict with schema_version=1, accepts legacy bare list, rejects 99
    preset_file = tmp_path / "presets.json"
    ps = PresetStore(preset_file)
    ps.save_preset(ScanPreset(name="My Band", start_mhz=470.0, stop_mhz=500.0, points=301, rbw_khz=100.0))
    raw_ps = json.loads(preset_file.read_text(encoding="utf-8"))
    assert raw_ps["schema_version"] == 1
    assert isinstance(raw_ps["presets"], list)

    legacy_ps = tmp_path / "legacy_presets.json"
    legacy_ps.write_text(json.dumps(raw_ps["presets"]), encoding="utf-8")
    assert any(p.name == "My Band" for p in PresetStore(legacy_ps).all_presets())

    future_ps = tmp_path / "future_presets.json"
    future_ps.write_text(json.dumps({"schema_version": 99, "presets": []}), encoding="utf-8")
    with pytest.raises(UnsupportedSchemaVersionError, match="newer than supported"):
        PresetStore(future_ps)

    # 4. Export preferences store
    prefs_file = tmp_path / "export_prefs.json"
    es = ExportPrefsStore(prefs_file)
    es.save(ExportPreferences())
    assert json.loads(prefs_file.read_text(encoding="utf-8"))["schema_version"] == 1
    prefs_file.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(UnsupportedSchemaVersionError, match="newer than supported"):
        ExportPrefsStore(prefs_file)

    # 5. Unit verifications store
    ver_file = tmp_path / "unit_verifications.json"
    vs = UnitVerificationStore(ver_file)
    vs._persist()
    assert json.loads(ver_file.read_text(encoding="utf-8"))["schema_version"] == 1
    ver_file.write_text(json.dumps({"schema_version": 99, "verifications": {}}), encoding="utf-8")
    with pytest.raises(UnsupportedSchemaVersionError, match="newer than supported"):
        UnitVerificationStore(ver_file)

    # 6. Internal spurs store
    spur_file = tmp_path / "internal_spurs.json"
    ss = SpurMapStore(spur_file)
    ss._persist()
    assert json.loads(spur_file.read_text(encoding="utf-8"))["schema_version"] == 1
    spur_file.write_text(json.dumps({"schema_version": 99, "spur_maps": {}}), encoding="utf-8")
    with pytest.raises(UnsupportedSchemaVersionError, match="newer than supported"):
        SpurMapStore(spur_file)


# ------------------------------------------------------------------ Release notes extractor


def test_extract_release_notes_validates_tag_and_changelog(tmp_path: Path) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "packaging" / "extract_release_notes.py"
    spec = importlib.util.spec_from_file_location("extract_release_notes", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    repo_root = Path(__file__).resolve().parents[1]
    pyproject = repo_root / "pyproject.toml"
    changelog = repo_root / "CHANGELOG.md"

    ver, notes = mod.build_release_notes(
        tag=f"v{__version__}",
        pyproject_path=pyproject,
        changelog_path=changelog,
    )
    assert ver == __version__
    assert f"# Pedestal RF v{__version__}" in notes
    assert "Open Anyway" in notes
    assert 'xattr -cr "/Applications/Pedestal RF.app"' in notes
    assert "More info" in notes
    assert "Run anyway" in notes
    assert "—" not in notes

    # Mismatched tag must fail
    with pytest.raises(ValueError, match="does not match"):
        mod.build_release_notes(
            tag="v9.9.9",
            pyproject_path=pyproject,
            changelog_path=changelog,
        )

    # Missing changelog section must fail
    empty_log = tmp_path / "CHANGELOG.md"
    empty_log.write_text("# Changelog\n\n## [0.0.1] - 2026-01-01\n\n- Old\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No CHANGELOG.md section"):
        mod.build_release_notes(
            tag=f"v{__version__}",
            pyproject_path=pyproject,
            changelog_path=empty_log,
        )


def test_new_exports_say_pedestal_rf_and_legacy_clean_sweep_files_replay(tmp_path: Path) -> None:
    import gzip
    from pedestal_rf.devices.replay import ReplayDriver

    info, sw = _make_sim_sweep()

    # 1. New session archive and .meta.json sidecar say "Pedestal RF"
    new_session = tmp_path / "new.jsonl.gz"
    res = export_sweeps_to_session_archive(new_session, [sw], device_info=info)
    new_meta = read_session_metadata(res.output_path)
    assert new_meta.extra.get("app_name") == "Pedestal RF"

    csv_out = tmp_path / "new_analysis.csv"
    csv_res = export_sweeps_to_generic_csv(csv_out, [sw], device_info=info, write_metadata_sidecar=True)
    sidecar = read_export_metadata(csv_res.output_path.with_suffix(csv_res.output_path.suffix + ".meta.json"))
    assert sidecar["app_name"] == "Pedestal RF"

    # 2. Legacy .meta.json saying "Clean Sweep" imports cleanly
    legacy_meta_path = tmp_path / "legacy_scan.csv.meta.json"
    legacy_meta_path.write_text(
        json.dumps({"schema_version": 1, "app_name": "Clean Sweep", "app_version": "0.2.0"}),
        encoding="utf-8",
    )
    loaded_meta = read_export_metadata(legacy_meta_path)
    assert loaded_meta["app_name"] == "Clean Sweep"

    # 3. Legacy .jsonl.gz saying "Clean Sweep" loads and replays normally
    raw_lines = []
    with gzip.open(res.output_path, "rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            obj = json.loads(line)
            if idx == 0 and obj.get("type") == "session_header":
                obj.setdefault("extra", {})["app_name"] = "Clean Sweep"
            raw_lines.append(json.dumps(obj))
    legacy_session = tmp_path / "legacy_clean_sweep.jsonl.gz"
    with gzip.open(legacy_session, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(raw_lines) + "\n")

    legacy_hdr = read_session_metadata(legacy_session)
    assert legacy_hdr.extra.get("app_name") == "Clean Sweep"
    _m, legacy_sweeps = load_session(legacy_session)
    assert len(legacy_sweeps) == 1

    replay = ReplayDriver(legacy_session)
    replay.connect()
    replayed = list(replay.start_stream())
    replay.disconnect()
    assert len(replayed) == 1



def test_release_workflow_runs_tests_on_macos_and_windows_before_builds_and_publish() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    release_yml = (repo_root / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    ci_yml = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    # ci.yml stays manual only
    assert "workflow_dispatch:" in ci_yml
    assert "\n  push:" not in ci_yml
    assert "\n  pull_request:" not in ci_yml

    # release.yml runs pytest on macOS and Windows with QT_QPA_PLATFORM: offscreen
    assert "\n  test:" in release_yml
    assert "macos-15" in release_yml
    assert "windows-latest" in release_yml
    assert "QT_QPA_PLATFORM: offscreen" in release_yml
    assert "uv run pytest -v" in release_yml

    # All build jobs and publish-release depend on test passing
    for job_name in ("build-windows", "build-macos-arm64", "build-macos-intel", "publish-release"):
        marker = f"\n  {job_name}:"
        assert marker in release_yml
        section = release_yml.split(marker, 1)[1].split("\n\n  ", 1)[0]
        assert "needs:" in section, f"{job_name} missing needs:"
        assert "test" in section.split("needs:", 1)[1].splitlines()[0], f"{job_name} does not depend on test"

    assert "needs.test.result == 'success'" in release_yml
