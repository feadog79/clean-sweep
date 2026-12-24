"""Reusable focus-gated wheel-protected input widgets and Shift-stepped spinboxes."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QKeyEvent, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QWidget,
)

from pedestal_rf.gui.theme import DARK


class FocusWheelComboBox(QComboBox):
    """QComboBox that ignores scroll-wheel events unless it has keyboard focus."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMaxVisibleItems(18)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)


class FocusWheelSpinBox(QSpinBox):
    """QSpinBox that ignores scroll-wheel events unless it has keyboard focus."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)


class FocusWheelDoubleSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox with focus-gated wheel protection and optional Shift-key step size."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        shift_step: float | None = None,
    ) -> None:
        super().__init__(parent)
        self._shift_step = shift_step
        self._pending_shift_from_event: bool | None = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    @property
    def shift_step(self) -> float | None:
        """Step increment applied when Shift is held during stepper click or arrow key."""
        return self._shift_step

    @shift_step.setter
    def shift_step(self, value: float | None) -> None:
        self._shift_step = value

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._pending_shift_from_event = bool(
            event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        )
        try:
            super().mousePressEvent(event)
        finally:
            self._pending_shift_from_event = None

    def keyPressEvent(self, event: QKeyEvent) -> None:
        shift_held = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if shift_held and self._shift_step is not None:
            if event.key() == Qt.Key.Key_Up:
                self._apply_shift_step(1)
                event.accept()
                return
            if event.key() == Qt.Key.Key_Down:
                self._apply_shift_step(-1)
                event.accept()
                return
        super().keyPressEvent(event)

    def _apply_shift_step(self, steps: int) -> None:
        assert self._shift_step is not None
        next_val = self.value() + steps * self._shift_step
        clamped = max(self.minimum(), min(self.maximum(), next_val))
        self.setValue(round(clamped, self.decimals()))

    def stepBy(self, steps: int) -> None:
        if self._shift_step is not None:
            shift_held = (
                self._pending_shift_from_event
                if self._pending_shift_from_event is not None
                else bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
            )
            if shift_held:
                self._apply_shift_step(steps)
                return
        super().stepBy(steps)


class ToggleSwitch(QAbstractButton):
    """Sleek pill toggle switch using Pedestal RF theme tokens."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setText(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        if self.text():
            fm = QFontMetricsF(self.font())
            return QSize(int(fm.horizontalAdvance(self.text())) + 50, 24)
        return QSize(40, 22)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        tw, th = 38.0, 21.0
        cy = self.height() * 0.5
        enabled = self.isEnabled()
        checked = self.isChecked()

        if self.text():
            p.setPen(QColor(DARK.text_primary if enabled else DARK.disabled_text))
            p.drawText(
                QRectF(0.0, 0.0, self.width() - tw - 10.0, float(self.height())),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self.text(),
            )
            tx = self.width() - tw - 1.0
        else:
            tx = (self.width() - tw) * 0.5

        track_rect = QRectF(tx, cy - th * 0.5, tw, th)
        if not enabled:
            track_col = QColor(DARK.disabled_bg)
            knob_col = QColor(DARK.disabled_text)
        elif checked:
            track_col = QColor(DARK.accent)
            knob_col = QColor(DARK.knob_on)
        else:
            track_col = QColor(DARK.toggle_off_track)
            knob_col = QColor(DARK.knob_off)

        p.setPen(QPen(QColor(DARK.accent), 1.5) if self.hasFocus() else Qt.PenStyle.NoPen)
        p.setBrush(track_col)
        p.drawRoundedRect(track_rect, th * 0.5, th * 0.5)

        knob_d = th - 4.0
        kx = track_rect.right() - knob_d - 2.0 if checked else track_rect.left() + 2.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(knob_col)
        p.drawEllipse(QRectF(kx, track_rect.top() + 2.0, knob_d, knob_d))
        p.end()


class _TraceDotButton(QPushButton):
    """Compact pill button with an optional non-blue colored indicator dot."""

    def __init__(
        self,
        label: str,
        *,
        dot_color: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(label, parent)
        self._dot_color = dot_color
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        enabled = self.isEnabled()
        checked = self.isChecked()

        if self._dot_color:
            # Multi-select trace pills keep tonal bg + colored dot & subtle matching border
            if checked:
                bg = QColor(DARK.bg_input)
                border = QColor(self._dot_color).darker(120)
                fg = QColor(DARK.text_primary)
                dot = QColor(self._dot_color)
            else:
                bg = QColor(0, 0, 0, 0)
                border = None
                fg = QColor(DARK.text_secondary if enabled else DARK.disabled_text)
                dot = QColor(DARK.text_muted)
        else:
            # Exclusive segmented pills use #2563EB (accent_fill) with crisp white text
            if checked:
                bg = QColor(DARK.accent_fill if enabled else DARK.disabled_bg)
                border = None
                fg = QColor(DARK.on_accent if enabled else DARK.disabled_text)
            else:
                bg = QColor(DARK.bg_input) if self.underMouse() and enabled else QColor(0, 0, 0, 0)
                border = None
                fg = QColor(DARK.text_secondary if enabled else DARK.disabled_text)
            dot = None

        p.setBrush(bg)
        p.setPen(QPen(border, 1.0) if border is not None else Qt.PenStyle.NoPen)
        p.drawRoundedRect(rect, 6.0, 6.0)

        font = self.font()
        font.setWeight(QFont.Weight.DemiBold if checked else QFont.Weight.Medium)
        p.setFont(font)
        fm = QFontMetricsF(font)
        text = self.text()
        tw = fm.horizontalAdvance(text)

        if dot is not None:
            total_w = tw + 12.0
            sx = rect.center().x() - total_w * 0.5
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(dot)
            p.drawEllipse(QPointF(sx + 3.5, rect.center().y()), 3.5, 3.5)
            p.setPen(fg)
            p.drawText(
                QRectF(sx + 11.0, rect.top(), tw + 2.0, rect.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                text,
            )
        else:
            p.setPen(fg)
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        p.end()


class SegmentedPillBar(QWidget):
    """Tonal segmented pill group supporting exclusive or multi-select modes."""

    selection_changed = Signal(object)  # emits selected key (exclusive) or list[key] (multi)

    def __init__(
        self,
        items: list[tuple[str, object, str | None]],
        *,
        multi: bool = False,
        height: int = 30,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("segmentedPillBar")
        self._multi = multi
        self._buttons: dict[object, _TraceDotButton] = {}
        self.setFixedHeight(height)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)

        for label, key, dot_color in items:
            btn = _TraceDotButton(label, dot_color=dot_color, parent=self)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            btn.clicked.connect(lambda checked, k=key: self._on_btn_clicked(k, checked))
            layout.addWidget(btn)
            self._buttons[key] = btn

    def button(self, key: object) -> QPushButton:
        return self._buttons[key]

    def set_current(self, key: object, *, emit: bool = False) -> None:
        for k, btn in self._buttons.items():
            btn.setChecked(k == key)
        if emit:
            self.selection_changed.emit(key)

    def set_checked(self, key: object, checked: bool, *, emit: bool = False) -> None:
        btn = self._buttons.get(key)
        if btn is not None:
            btn.setChecked(bool(checked))
        if emit:
            self.selection_changed.emit(self.selected_keys())

    def selected_key(self) -> object | None:
        for k, btn in self._buttons.items():
            if btn.isChecked():
                return k
        return None

    def selected_keys(self) -> list[object]:
        return [k for k, btn in self._buttons.items() if btn.isChecked()]

    def set_label(self, key: object, label: str) -> None:
        btn = self._buttons.get(key)
        if btn is not None:
            btn.setText(label)

    def set_tooltip(self, key: object, tip: str) -> None:
        btn = self._buttons.get(key)
        if btn is not None:
            btn.setToolTip(tip)

    def _on_btn_clicked(self, key: object, checked: bool) -> None:
        if not self._multi:
            for k, btn in self._buttons.items():
                btn.setChecked(k == key)
            self.selection_changed.emit(key)
        else:
            self._buttons[key].setChecked(checked)
            self.selection_changed.emit(self.selected_keys())

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setBrush(QColor(DARK.bg_raised))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(self.rect()), 8.0, 8.0)
        p.end()
