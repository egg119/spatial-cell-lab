"""Shared event filter blocking accidental mouse-wheel parameter edits."""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QAbstractSpinBox, QComboBox, QSlider, QWidget


class _WheelGuard(QObject):
    """Prevent accidental mouse-wheel edits on parameter controls."""

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Wheel:
            event.ignore()
            return True
        return False


WheelGuard = _WheelGuard


def install_wheel_guard(owner: QObject, controls: Iterable[QWidget] | None = None) -> _WheelGuard:
    """Install a shared wheel guard owned by ``owner`` on parameter widgets."""
    guard = getattr(owner, "_wheel_guard", None)
    if not isinstance(guard, _WheelGuard):
        guard = _WheelGuard(owner)
        owner._wheel_guard = guard
    if controls is not None:
        targets = controls
    else:
        targets = (
            *owner.findChildren(QComboBox),
            *owner.findChildren(QAbstractSpinBox),
            *owner.findChildren(QSlider),
        )
    for control in targets:
        if control is None:
            continue
        control.installEventFilter(guard)
        editor = control.lineEdit() if hasattr(control, "lineEdit") else None
        if editor is not None:
            editor.installEventFilter(guard)
    return guard
