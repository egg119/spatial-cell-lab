"""Matplotlib canvas synchronized with Qt's final layout and resize lifecycle."""

from __future__ import annotations

from matplotlib.backend_bases import FigureCanvasBase
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QTimer
from PySide6.QtGui import QResizeEvent, QShowEvent
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from spatial_protein_app.ui.figure_viewer import OpenFigureButton, toolbar_with_open_button
from spatial_protein_app.ui.widgets.figure_canvas import ManagedFigureCanvas


class ResponsiveFigureWidget(QWidget):
    """A toolbar/canvas pair that redraws only after visible geometry is stable."""

    def __init__(self, parent: QWidget | None = None, *, button_type=OpenFigureButton) -> None:
        super().__init__(parent)
        self._disposed = False
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas = ManagedFigureCanvas(Figure(figsize=(8, 5)), self)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.open_figure_button = button_type(self.canvas, self)
        self.toolbar_row = toolbar_with_open_button(self.toolbar, None, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar_row)
        layout.addWidget(self.canvas, 1)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(100)
        self._refresh_timer.timeout.connect(self._run_scheduled_refresh)
        self._immediate_refresh_timer = QTimer(self)
        self._immediate_refresh_timer.setSingleShot(True)
        self._immediate_refresh_timer.setInterval(0)
        self._immediate_refresh_timer.timeout.connect(self._run_scheduled_refresh)
        self._refresh_pending = False
        from spatial_protein_app.ui.widgets.trspa_layout import HoverFigureAction
        self.open_figure_button.hover_action = HoverFigureAction(self.open_figure_button)

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        self._refresh_timer.stop()
        self._immediate_refresh_timer.stop()
        self._refresh_pending = False
        self.open_figure_button.dispose()
        self.canvas.dispose()

    def closeEvent(self, event) -> None:
        self.dispose()
        super().closeEvent(event)

    def set_figure(self, figure: Figure) -> None:
        """Swap a computed figure and defer drawing until Qt completes layout."""

        if self._disposed:
            return
        previous = self.canvas.figure
        if previous is not figure:
            # Directly-created Figure objects have no pyplot manager to close. Clear
            # their artists and replace the Qt canvas with an inert base canvas so
            # the retired Figure cannot keep this live widget reachable.
            previous.clear()
            FigureCanvasBase(previous)
        self.canvas.figure = figure
        figure.set_canvas(self.canvas)
        self.toolbar.update()
        self.open_figure_button.set_figure_available(True)
        self.open_figure_button.hover_action.sync()
        self.canvas.updateGeometry()
        self.schedule_refresh(80)

    def schedule_refresh(self, delay_ms: int = 80) -> None:
        """Request an immediate and a debounced redraw after Qt settles geometry.

        A request made while this widget is hidden stays pending. ``showEvent``
        schedules it again when a parent tab makes the canvas visible.
        """

        if self._disposed:
            return
        self._refresh_pending = True
        if not self._immediate_refresh_timer.isActive():
            self._immediate_refresh_timer.start()
        self._refresh_timer.start(max(1, delay_ms))

    def _run_scheduled_refresh(self) -> None:
        if self._disposed or not self._refresh_pending:
            return
        if not self.canvas.isVisible() or self.canvas.width() < 2 or self.canvas.height() < 2:
            return
        self.refresh_layout()
        self._refresh_pending = False

    def refresh_layout(self) -> None:
        """Resize the Figure to the current Canvas device-pixel dimensions."""

        if not self.canvas.isVisible() or self.canvas.width() < 2 or self.canvas.height() < 2:
            return
        figure = self.canvas.figure
        pixel_ratio = float(self.canvas.device_pixel_ratio)
        target_width = self.canvas.width() * pixel_ratio
        target_height = self.canvas.height() * pixel_ratio
        current_width, current_height = figure.get_size_inches() * figure.dpi
        if abs(current_width - target_width) > 1 or abs(current_height - target_height) > 1:
            figure.set_size_inches(target_width / figure.dpi, target_height / figure.dpi, forward=False)
        self.canvas.draw_idle()
        self._refresh_pending = False

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.schedule_refresh(100)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.schedule_refresh(80)
