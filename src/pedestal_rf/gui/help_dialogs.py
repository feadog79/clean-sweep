"""Help menu dialogs: About Pedestal RF, Licenses viewer, Getting Good Scans, and Report an Issue."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from pedestal_rf import __version__
from pedestal_rf.gui.brand import render_brand_icon_pixmap
from pedestal_rf.gui.theme import DARK
from pedestal_rf.platform_utils import (
    APP_NAME,
    APP_TAGLINE,
    GITHUB_ISSUES_URL,
    get_resource_path,
    mono_font_families,
    ui_font_families,
)


def _ui_font() -> str:
    fams = ui_font_families()
    return fams[1] if (len(fams) > 1 and fams[0].startswith(".")) else fams[0]


def _mono_font() -> str:
    return mono_font_families()[0]


def _dialog_qss(obj_name: str) -> str:
    t = DARK
    return f"""
    QDialog#{obj_name} {{
        background-color: {t.bg_base};
        color: {t.text_primary};
        font-family: "{_ui_font()}", sans-serif;
        font-size: 13px;
    }}
    QDialog#{obj_name} QLabel {{
        color: {t.text_primary};
        background: transparent;
    }}
    QDialog#{obj_name} QLabel#mutedText {{
        color: {t.text_secondary};
        font-size: 12px;
    }}
    QDialog#{obj_name} QLabel#titleText {{
        font-size: 20px;
        font-weight: 700;
        color: {t.text_primary};
    }}
    QDialog#{obj_name} QLabel#taglineText {{
        color: {t.text_secondary};
        font-size: 13px;
        font-style: italic;
    }}
    QDialog#{obj_name} QFrame#calloutCard {{
        background-color: {t.bg_panel};
        border: 1px solid {t.divider};
        border-radius: 8px;
    }}
    QDialog#{obj_name} QPlainTextEdit, QDialog#{obj_name} QTextBrowser {{
        background-color: {t.bg_panel};
        color: {t.text_primary};
        border: 1px solid {t.divider};
        border-radius: 6px;
        padding: 10px;
    }}
    QDialog#{obj_name} QPlainTextEdit {{
        font-family: "{_mono_font()}", monospace;
        font-size: 11px;
    }}
    QDialog#{obj_name} QTabWidget::pane {{
        border: 1px solid {t.divider};
        border-radius: 6px;
        background-color: {t.bg_panel};
    }}
    QDialog#{obj_name} QTabBar::tab {{
        background-color: {t.bg_raised};
        color: {t.text_secondary};
        border: 1px solid {t.divider};
        border-bottom: none;
        padding: 6px 14px;
        margin-right: 4px;
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
    }}
    QDialog#{obj_name} QTabBar::tab:selected {{
        background-color: {t.bg_panel};
        color: {t.text_primary};
        font-weight: 600;
    }}
    QDialog#{obj_name} QPushButton {{
        background-color: {t.bg_raised};
        color: {t.text_primary};
        border: 1px solid {t.divider};
        border-radius: 6px;
        padding: 7px 14px;
        font-weight: 500;
    }}
    QDialog#{obj_name} QPushButton:hover {{
        background-color: {t.bg_input};
    }}
    QDialog#{obj_name} QPushButton#primaryBtn {{
        background-color: {t.accent_fill};
        color: {t.on_accent};
        border: 1px solid {t.accent_fill};
        font-weight: 600;
    }}
    QDialog#{obj_name} QPushButton#primaryBtn:hover {{
        background-color: {t.accent_fill_hover};
    }}
    """


def _read_text_or_fallback(filename: str, fallback: str, *parts: str) -> str:
    path = get_resource_path(*parts, filename) if parts else get_resource_path(filename)
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8")
    except OSError:
        pass
    return fallback


class LicensesDialog(QDialog):
    """Displays Pedestal RF's app LICENSE and THIRD_PARTY_LICENSES notices."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("licensesDialog")
        self.setWindowTitle(f"{APP_NAME} Licenses")
        self.resize(680, 520)
        self.setStyleSheet(_dialog_qss("licensesDialog"))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        tabs = QTabWidget()

        app_lic = QPlainTextEdit()
        app_lic.setReadOnly(True)
        app_lic.setPlainText(
            _read_text_or_fallback("LICENSE", "LICENSE file was not found in this bundle.")
        )
        tabs.addTab(app_lic, "App License")

        tp_lic = QPlainTextEdit()
        tp_lic.setReadOnly(True)
        tp_lic.setPlainText(
            _read_text_or_fallback(
                "THIRD_PARTY_LICENSES",
                "THIRD_PARTY_LICENSES file was not found in this bundle.",
            )
        )
        tabs.addTab(tp_lic, "Third-Party Licenses")

        layout.addWidget(tabs, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.setObjectName("primaryBtn")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)


class AboutPedestalDialog(QDialog):
    """About dialog showing brand icon, version, tagline, pedestal definition, and Licenses button."""

    def __init__(self, parent: QWidget | None = None, *, version: str = __version__) -> None:
        super().__init__(parent)
        self.setObjectName("aboutPedestalDialog")
        self.setWindowTitle(f"About {APP_NAME}")
        self.setMinimumWidth(460)
        self.setStyleSheet(_dialog_qss("aboutPedestalDialog"))
        self._version = version

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)

        top = QHBoxLayout()
        top.setSpacing(16)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(
            render_brand_icon_pixmap(80, dpr=2.0, rounded_frac=0.175, border=True)
        )
        icon_lbl.setFixedSize(80, 80)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        top.addWidget(icon_lbl)

        info_col = QVBoxLayout()
        info_col.setSpacing(4)
        title = QLabel(APP_NAME)
        title.setObjectName("titleText")
        ver_lbl = QLabel(f"Version {version}")
        ver_lbl.setObjectName("mutedText")
        tagline_lbl = QLabel(APP_TAGLINE)
        tagline_lbl.setObjectName("taglineText")
        desc = QLabel(
            "Real-time RF spectrum capture, verification, and coordination export "
            "for tinySA and RF Explorer analyzers."
        )
        desc.setWordWrap(True)
        pedestal_note = QLabel(
            "A pedestal is the flat-topped shape a digital TV channel makes on a "
            "spectrum scan, the first thing to learn when reading one."
        )
        pedestal_note.setObjectName("mutedText")
        pedestal_note.setWordWrap(True)
        info_col.addWidget(title)
        info_col.addWidget(ver_lbl)
        info_col.addWidget(tagline_lbl)
        info_col.addSpacing(4)
        info_col.addWidget(desc)
        info_col.addSpacing(4)
        info_col.addWidget(pedestal_note)
        top.addLayout(info_col, 1)
        layout.addLayout(top)

        note_card = QFrame()
        note_card.setObjectName("calloutCard")
        n_lay = QVBoxLayout(note_card)
        n_lay.setContentsMargins(12, 9, 12, 9)
        lgpl_note = QLabel(
            "Built with PySide6 / Qt 6 (dynamically linked under LGPL-3.0), pyqtgraph, NumPy, and pyserial."
        )
        lgpl_note.setObjectName("mutedText")
        lgpl_note.setWordWrap(True)
        n_lay.addWidget(lgpl_note)
        layout.addWidget(note_card)

        btn_row = QHBoxLayout()
        self._licenses_btn = QPushButton("Licenses...")
        self._licenses_btn.clicked.connect(self._open_licenses)
        btn_row.addWidget(self._licenses_btn)
        btn_row.addStretch(1)
        ok_btn = QPushButton("Close")
        ok_btn.setObjectName("primaryBtn")
        ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)

    @property
    def version_text(self) -> str:
        return self._version

    def _open_licenses(self) -> None:
        dlg = LicensesDialog(self)
        dlg.exec()


class GettingGoodScansDialog(QDialog):
    """Displays the bundled Getting Good Scans practical RF checklist guide."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("gettingGoodScansDialog")
        self.setWindowTitle("Getting Good Scans")
        self.resize(620, 520)
        self.setStyleSheet(_dialog_qss("gettingGoodScansDialog"))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self._browser = QTextBrowser()
        self._browser.setOpenExternalLinks(True)
        md_text = _read_text_or_fallback(
            "getting_good_scans.md",
            "# Getting Good Scans\n\nGuide file was not found in this bundle.",
            "assets",
            "docs",
        )
        self._browser.setMarkdown(md_text)
        layout.addWidget(self._browser, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.setObjectName("primaryBtn")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    @property
    def markdown_content(self) -> str:
        return self._browser.toPlainText()


class ReportIssueDialog(QDialog):
    """Guides users to report issues on GitHub and attach a privacy-safe device diagnostic."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        on_save_diagnostic: Callable[[], None] | None = None,
        issues_url: str = GITHUB_ISSUES_URL,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("reportIssueDialog")
        self.setWindowTitle("Report an Issue")
        self.setMinimumWidth(460)
        self.setStyleSheet(_dialog_qss("reportIssueDialog"))
        self._on_save_diagnostic = on_save_diagnostic
        self._issues_url = issues_url

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        title = QLabel("Report an Issue")
        title.setObjectName("titleText")
        layout.addWidget(title)

        card = QFrame()
        card.setObjectName("calloutCard")
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(14, 12, 14, 12)
        c_lay.setSpacing(6)
        body = QLabel(
            "When reporting a hardware or scanning issue on GitHub, please attach a device diagnostic "
            "bundle using Save Device Diagnostic below (or Help > Save device diagnostic...). "
            "The diagnostic zip includes only version/info strings, raw dumps, and CAL check results, "
            "with no personal files or paths."
        )
        body.setWordWrap(True)
        url_lbl = QLabel(f"Issues page: {issues_url}")
        url_lbl.setObjectName("mutedText")
        url_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        url_lbl.setWordWrap(True)
        c_lay.addWidget(body)
        c_lay.addWidget(url_lbl)
        layout.addWidget(card)

        btn_row = QHBoxLayout()
        save_btn = QPushButton("Save Device Diagnostic...")
        save_btn.clicked.connect(self._save_diag)
        open_btn = QPushButton("Open GitHub Issues")
        open_btn.setObjectName("primaryBtn")
        open_btn.clicked.connect(self._open_issues)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(save_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        btn_row.addWidget(open_btn)
        layout.addLayout(btn_row)

    def _save_diag(self) -> None:
        if self._on_save_diagnostic is not None:
            self._on_save_diagnostic()

    def _open_issues(self) -> None:
        QDesktopServices.openUrl(QUrl(self._issues_url))
