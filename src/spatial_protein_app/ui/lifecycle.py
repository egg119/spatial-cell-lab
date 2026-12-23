"""Deterministic, GUI-thread-only retirement of a complete UI ownership tree."""

from __future__ import annotations

from PySide6.QtCore import QObject, QTimer
from shiboken6 import isValid


def retire_task(task) -> None:
    if task is None:
        return
    task.cancel()
    signals = task.signals
    if isValid(signals):
        # Leave finished -> sender.deleteLater connected. Already queued
        # deliveries are also rejected by each controller's generation guard.
        for name, signature in (("result", "result(PyObject)"), ("error", "error(QString,QString)"),
                                ("progress", "progress(int,QString)"), ("cancelled", "cancelled()")):
            signal = getattr(signals, name)
            if signals.receivers("2" + signature):
                signal.disconnect()


def dispose_ui(owner) -> None:
    if getattr(owner, "_ui_disposed", False):
        return
    from spatial_protein_app.ui.figure_viewer import OpenFigureButton
    from spatial_protein_app.ui.widgets.figure_canvas import ManagedFigureCanvas
    from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget
    objects = [owner, *owner.findChildren(QObject)]
    for obj in objects:
        obj._ui_disposed = True
        for name in ("_generation", "_dataset_generation"):
            if hasattr(obj, name):
                setattr(obj, name, getattr(obj, name) + 1)
        if hasattr(obj, "task"):
            retire_task(obj.task)
            obj.task = None
        if isinstance(obj, QTimer):
            obj.stop()
    for obj in objects:
        if isinstance(obj, OpenFigureButton):
            obj.dispose()
    for obj in objects:
        if isinstance(obj, ResponsiveFigureWidget):
            obj.dispose()
        elif isinstance(obj, ManagedFigureCanvas):
            obj.dispose()
