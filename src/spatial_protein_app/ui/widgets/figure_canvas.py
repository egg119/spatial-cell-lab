"""Qt-owned redraws and explicit lifetime for embedded Matplotlib canvases."""

from __future__ import annotations

import logging

from matplotlib.backend_bases import FigureCanvasBase
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtCore import QTimer
from PySide6.QtGui import QWindow
from PySide6.QtWidgets import QWidget
from shiboken6 import isValid

LOGGER = logging.getLogger("spatial_protein_app.ui.canvas")


class ManagedFigureCanvas(FigureCanvasQTAgg):
    """An idle callback belongs to its canvas, never an uncancellable singleShot."""

    invalid_window_handle_events = 0

    def __init__(self, figure=None, parent: QWidget | None = None) -> None:
        self._disposed = False
        self._filter_window: QWindow | None = None
        self.invalid_window_handles = 0
        super().__init__(figure)
        if parent is not None:
            self.setParent(parent)
        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.timeout.connect(self._draw_idle)

    def draw_idle(self) -> None:
        if self._disposed or not hasattr(self, "_idle_timer"):
            return
        if not (self._draw_pending or self._is_drawing):
            self._draw_pending = True
            self._idle_timer.start(0)

    def showEvent(self, event) -> None:
        # Qt >=6.6 uses DevicePixelRatioChange (the project's supported Qt).
        # Do not call backend_qt.showEvent, which assumes a QWindow exists.
        QWidget.showEvent(self, event)
        if self._disposed:
            return
        self._update_pixel_ratio()
        window = self.window().windowHandle()
        if window is not None and (not isinstance(window, QWindow) or not isValid(window)):
            self.invalid_window_handles += 1
            ManagedFigureCanvas.invalid_window_handle_events += 1
            LOGGER.error("Canvas received invalid windowHandle wrapper: %s", type(window).__name__)
            return
        if window is not self._filter_window:
            self._detach_window_filter()
            if window is not None:
                window.installEventFilter(self)
                self._filter_window = window
        self.draw_idle()

    def _detach_window_filter(self) -> None:
        if self._filter_window is not None and isValid(self._filter_window):
            self._filter_window.removeEventFilter(self)
        self._filter_window = None

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        self._idle_timer.stop()
        self._draw_pending = False
        self._detach_window_filter()
        figure = self.figure
        # Direct Figure() instances have no pyplot manager; close is still
        # needed if a caller supplied a managed Figure. Break the canvas cycle.
        from matplotlib import pyplot as plt
        plt.close(figure)
        # close() releases the manager; detaching the Qt canvas breaks its
        # native lifetime cycle. Do not erase artists from an independent
        # snapshot still held by a Result, export producer, or Viewer caller.
        FigureCanvasBase(figure)

    def closeEvent(self, event) -> None:
        self.dispose()
        super().closeEvent(event)
