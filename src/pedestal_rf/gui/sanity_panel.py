"""Collapsible multi-pass segment overlap boundary sanity check panel."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtGui import QColor, QFontDatabase
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pedestal_rf.devices.segmented import BoundaryStatus, SessionBoundarySummary
from pedestal_rf.gui.theme import DARK
from pedestal_rf.platform_utils import mono_font_families

_STATUS_COLORS: dict[BoundaryStatus, QColor] = {
    BoundaryStatus.PASS: QColor(DARK.success),
    BoundaryStatus.FAIL: QColor(DARK.danger),
    BoundaryStatus.INCONSISTENT: QColor(DARK.warning),
    BoundaryStatus.PROVISIONAL: QColor(DARK.warning),
    BoundaryStatus.INCONCLUSIVE: QColor(DARK.accent_text),
}

_STATUS_LABELS: dict[BoundaryStatus, str] = {
    BoundaryStatus.PASS: "PASS",
    BoundaryStatus.FAIL: "FAIL (Blocked)",
    BoundaryStatus.INCONSISTENT: "INCONSISTENT",
    BoundaryStatus.PROVISIONAL: "PROVISIONAL (<3)",
    BoundaryStatus.INCONCLUSIVE: "INCONCLUSIVE",
}


class SanityCheckPanel(QFrame):
    """Compact collapsible panel reporting per-boundary pass/fail/provisional/inconclusive status."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("sanityPanel")
        self._collapsed = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(5)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(8)
        self._section_label = QLabel("SANITY CHECK · SEGMENT OVERLAPS")
        self._section_label.setObjectName("sectionHeader")
        self._summary_label = QLabel("No segmented boundaries yet.")
        self._summary_label.setProperty("mono", True)
        self._toggle_btn = QPushButton("Details ▾")
        self._toggle_btn.setObjectName("collapseBtn")
        self._toggle_btn.clicked.connect(self._on_toggle_clicked)
        top_row.addWidget(self._section_label)
        top_row.addWidget(self._summary_label, 1)
        top_row.addWidget(self._toggle_btn)
        layout.addLayout(top_row)

        mono_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        mono_font.setFamilies(list(mono_font_families()))
        mono_font.setPointSize(11)

        self.table = QTableWidget(0, 4)
        self.table.setFont(mono_font)
        self.table.setHorizontalHeaderLabels(
            ["Boundary (MHz)", "Pass Δ (dB)", "Median", "Status"]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMaximumHeight(120)
        self.table.setVisible(False)
        layout.addWidget(self.table)

        self.setVisible(False)

    def is_collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = bool(collapsed)
        self.table.setVisible(not self._collapsed)
        self._toggle_btn.setText("Details ▾" if self._collapsed else "Hide Details ▴")

    def _on_toggle_clicked(self) -> None:
        self.set_collapsed(not self._collapsed)

    def clear(self) -> None:
        self.table.setRowCount(0)
        self._summary_label.setText("No segmented boundaries yet.")
        self.setVisible(False)

    def update_summaries(self, summaries: Sequence[SessionBoundarySummary]) -> None:
        self.table.setRowCount(len(summaries))
        if not summaries:
            self.clear()
            return

        self.setVisible(True)
        n_fail = sum(1 for b in summaries if b.status == BoundaryStatus.FAIL)
        n_incons = sum(1 for b in summaries if b.status == BoundaryStatus.INCONSISTENT)
        n_prov = sum(1 for b in summaries if b.status == BoundaryStatus.PROVISIONAL)
        n_inc = sum(1 for b in summaries if b.status == BoundaryStatus.INCONCLUSIVE)
        n_pass = sum(1 for b in summaries if b.status == BoundaryStatus.PASS)
        self._summary_label.setText(
            f"{len(summaries)} boundaries (PASS: {n_pass}, INCONSISTENT: {n_incons}, "
            f"PROVISIONAL: {n_prov}, INCONCLUSIVE: {n_inc}, FAIL: {n_fail})"
        )

        for row, b in enumerate(summaries):
            rng_item = QTableWidgetItem(
                f"Seg {b.left_segment_index + 1}→{b.right_segment_index + 1}: "
                f"{b.overlap_start_mhz:.1f}–{b.overlap_stop_mhz:.1f}"
            )
            all_diffs = ", ".join("inc" if d is None else f"{d:+.1f}" for d in b.pass_diffs_db)
            shown_diffs = (
                all_diffs
                if len(b.pass_diffs_db) <= 8
                else "…, " + ", ".join("inc" if d is None else f"{d:+.1f}" for d in b.pass_diffs_db[-8:])
            )
            diffs_item = QTableWidgetItem(shown_diffs)
            diffs_item.setToolTip(f"All passes ({b.total_passes}): [{all_diffs}]")

            med_text = "--" if b.median_signed_diff_db is None else f"{b.median_signed_diff_db:+.1f} dB"
            med_item = QTableWidgetItem(med_text)

            st_item = QTableWidgetItem(_STATUS_LABELS[b.status])
            st_item.setForeground(_STATUS_COLORS[b.status])
            st_item.setToolTip(b.summary)

            self.table.setItem(row, 0, rng_item)
            self.table.setItem(row, 1, diffs_item)
            self.table.setItem(row, 2, med_item)
            self.table.setItem(row, 3, st_item)
