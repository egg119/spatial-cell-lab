"""Presentation-only building blocks for the TR-Spa desktop workspace.

Controllers keep their existing parameters, workers and Result objects. The
small page API below preserves their redraw signals without using a tab stack.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.ui.figure_viewer import OpenFigureButton
from spatial_protein_app.ui.widgets.responsive_figure import ResponsiveFigureWidget


class ParameterGrid(QGridLayout):
    """Construct card fields once, without first mounting a legacy layout.

    Legacy addWidget/addRow calls only assign stable ownership in native mode.
    finish() then inserts the intended fields, not detached QLayoutItems.
    """

    def __init__(self, parent: QWidget, *, native: bool = False) -> None:
        super().__init__(parent)
        self.native = native

    def addWidget(self, widget: QWidget, *position) -> None:
        if not self.native:
            super().addWidget(widget, *position)
        else:
            widget.setParent(self.parentWidget())
            widget.hide()

    def addRow(self, label, widget=None) -> None:
        for child in (label, widget):
            if isinstance(child, QWidget):
                self.addWidget(child)

    def finish(self, fields, columns=3) -> None:
        if not self.native:
            return
        if hasattr(self.parentWidget(), "setTitle"):
            self.parentWidget().setTitle("")
        self.setContentsMargins(0, 4, 0, 8)
        self.setHorizontalSpacing(18)
        self.setVerticalSpacing(7)
        row, column = 0, 0
        for text, widget in fields:
            wide = widget.inherits("PopulationMultiSelect")
            if wide and column:
                row, column = row + 2, 0
            span = columns if wide else 1
            label = text if isinstance(text, QLabel) else QLabel(text, self.parentWidget())
            super().addWidget(label, row, column, 1, span)
            super().addWidget(widget, row + 1, column, 1, span)
            self.setColumnStretch(column, 1)
            widget.setMaximumWidth(16777215)
            label.show()
            widget.show()
            column += span
            if column >= columns:
                row, column = row + 2, 0


class ResultFlow(QWidget):
    """All result pages in one vertical layout; selecting never hides siblings."""

    currentChanged = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.pages: list[QWidget] = []
        self.titles: list[str] = []
        self.visible_pages: list[bool] = []
        self._detail_pages: set[int] = set()
        self._current = 0
        self._show_timer = QTimer(self)
        self._show_timer.setSingleShot(True)
        self._show_timer.timeout.connect(self.show)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(22)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

    def addTab(self, page: QWidget, title: str) -> int:
        self.pages.append(page)
        self.titles.append(title)
        self.visible_pages.append(True)
        self.layout().addWidget(page)
        page.show()
        return len(self.pages) - 1

    @Slot(object)
    def show_result(self, _result: object) -> None:
        """QObject-bound receiver: automatically disconnected on page disposal."""
        # Finish the controller's model/artist updates before Qt polishes the
        # newly visible multi-page layout. The owned timer dies with the flow.
        self._show_timer.start(0)

    def hide(self) -> None:
        """Invalidation supersedes an already queued result-display request."""
        self._show_timer.stop()
        super().hide()

    def count(self) -> int:
        return len(self.pages)

    def widget(self, index: int) -> QWidget:
        return self.pages[index]

    def indexOf(self, page: QWidget) -> int:
        return self.pages.index(page) if page in self.pages else -1

    def currentIndex(self) -> int:
        return self._current

    def currentWidget(self) -> QWidget:
        return self.pages[self._current]

    def setCurrentIndex(self, index: int) -> None:
        if 0 <= index < len(self.pages):
            self._current = index
            self.currentChanged.emit(index)

    def setCurrentWidget(self, page: QWidget) -> None:
        self.setCurrentIndex(self.indexOf(page))

    def tabText(self, index: int) -> str:
        return self.titles[index]

    def setTabText(self, index: int, text: str) -> None:
        self.titles[index] = text

    def setTabVisible(self, index: int, visible: bool) -> None:
        self.visible_pages[index] = visible
        self.pages[index].setVisible(visible and index not in self._detail_pages)

    def isTabVisible(self, index: int) -> bool:
        return self.visible_pages[index] and index not in self._detail_pages

    def hide_detail_tables(self) -> None:
        """Hide table-only pages, retaining their models, handles and exports.

        Keep this presentation policy separate from mode-specific visibility:
        switching a controller's mode must not reveal the detail tables again.
        Plot pages and compact textual summaries remain unchanged.
        """
        for index, page in enumerate(self.pages):
            tables = isinstance(page, QTableView) or page.findChildren(QTableView)
            plots = isinstance(page, ResponsiveFigureWidget) or page.findChildren(ResponsiveFigureWidget)
            if tables and not plots and not page.property("showRequiredResultTable"):
                self._detail_pages.add(index)
                page.hide()

    def arrange(self, order: list[int]) -> None:
        """Change visual order only, retaining stable controller page indices."""
        for index in order:
            self.layout().removeWidget(self.pages[index])
        for index in order:
            self.layout().addWidget(self.pages[index])


def replace_result_tabs(owner: QWidget, attribute: str, *, order: list[int] | None = None) -> ResultFlow:
    """Configure the directly constructed flow; never detach/reparent old tabs."""
    flow: ResultFlow = getattr(owner, attribute)
    if not isinstance(flow, ResultFlow):
        raise TypeError("Formal result pages must be constructed as ResultFlow.")
    flow.hide_detail_tables()
    for page in flow.pages:
        for table in ([page] if isinstance(page, QTableView) else page.findChildren(QTableView)):
            table.setMinimumHeight(270)
            table.setMaximumHeight(360)
        for plot in ([page] if isinstance(page, ResponsiveFigureWidget) else page.findChildren(ResponsiveFigureWidget)):
            plot.setMinimumHeight(max(500, plot.minimumHeight()))
    if order is not None:
        flow.arrange(order)
    return flow


class ContentScroll(QScrollArea):
    """One outer vertical scroller, without trapping wheel events in inputs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.body.setObjectName("contentBody")
        layout = QVBoxLayout(self.body)
        layout.setContentsMargins(32, 28, 32, 36)
        layout.setSpacing(16)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.setWidget(self.body)
        self.guard = ScrollGuard(self)

    def protect(self, widget: QWidget) -> None:
        for child in [widget, *widget.findChildren(QWidget)]:
            editor = isinstance(child, QLineEdit) and isinstance(child.parentWidget(), (QComboBox, QAbstractSpinBox))
            if editor or isinstance(child, (QComboBox, QAbstractSpinBox)) or child.inherits("FigureCanvasQTAgg"):
                child.installEventFilter(self.guard)


class ScrollGuard(QObject):
    def __init__(self, scroll: ContentScroll) -> None:
        super().__init__(scroll)
        self.scroll = scroll

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Wheel:
            # Focus must not turn scrolling through results into a parameter
            # edit/invalidation. Keyboard, arrow buttons and popup clicks work
            # normally; only the wheel is routed to the surrounding page.
            bar = self.scroll.verticalScrollBar()
            delta = event.pixelDelta().y() or event.angleDelta().y()
            bar.setValue(bar.value() - delta)
            event.accept()
            return True
        return False


class AnalysisCard(QFrame):
    """Collapsible card; its actual controller buttons are reused, not copied."""

    def __init__(self, title: str, explanation: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("analysisCard")
        self.title = title
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 8, 16, 16)
        header = QHBoxLayout()
        self.toggle = QPushButton()
        self.toggle.setObjectName("cardHeader")
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(True)
        self.toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.arrow = QToolButton()
        self.arrow.setText("⌃")
        self.arrow.setAutoRaise(True)
        self.arrow.clicked.connect(self.toggle.click)
        header.addWidget(self.toggle, 1)
        header.addWidget(self.arrow)
        root.addLayout(header)
        self.content = QWidget()
        content = QVBoxLayout(self.content)
        content.setContentsMargins(0, 4, 0, 0)
        header = QHBoxLayout()
        details = QToolButton()
        details.setText("功能详解")
        details.setObjectName("functionDetails")
        details.setCheckable(True)
        header.addWidget(details)
        header.addStretch(1)
        self.actions = header
        content.addLayout(header)
        self.explanation = QLabel(explanation)
        self.explanation.setWordWrap(True)
        self.explanation.hide()
        details.toggled.connect(self.explanation.setVisible)
        content.addWidget(self.explanation)
        root.addWidget(self.content)
        self.toggle.toggled.connect(self.set_expanded)
        self.set_expanded(False)

    def set_expanded(self, expanded: bool) -> None:
        self.content.setVisible(expanded)
        self.toggle.setChecked(expanded)
        self.arrow.setText("⌃" if expanded else "⌄")


class HoverFigureAction(QObject):
    """Permanent, canvas-relative action (legacy name kept for compatibility)."""

    def __init__(self, button: OpenFigureButton) -> None:
        canvas = button.source_canvas
        super().__init__(canvas.parentWidget())
        self.canvas, self.button = canvas, button
        if button.parentWidget() is not canvas.parentWidget():
            raise ValueError("Viewer action must be constructed alongside its canvas")
        self._disposed = False
        button.setText("⛶ 放大")
        button.setToolTip("点击此按钮或双击结果图，打开独立放大窗口")
        button.setFixedSize(82, 32)
        button.setStyleSheet("QToolButton {background: white; color:#243247; border:1px solid #DDE1E8; "
                            "border-radius:6px; padding:3px 8px;}")
        canvas.setMouseTracking(True)
        canvas.installEventFilter(self)
        button.installEventFilter(self)
        self.sync()

    def sync(self) -> None:
        if self._disposed:
            return
        self.button.setVisible(self.button.isEnabled() and self.canvas.isVisible())
        self._position()

    def _position(self) -> None:
        position = QPoint(max(0, self.canvas.width() - self.button.width() - 10), 10)
        self.button.move(self.canvas.mapTo(self.button.parentWidget(), position))
        self.button.raise_()

    def dispose(self) -> None:
        self._disposed = True
        self.canvas.removeEventFilter(self)
        self.button.removeEventFilter(self)
        self.button.hide()

    def eventFilter(self, watched, event) -> bool:
        if self._disposed:
            return False
        if watched is self.canvas:
            if event.type() == QEvent.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton:
                self.button.open_figure()
                event.accept()
                return True
            if event.type() == QEvent.Type.Wheel:
                parent = self.canvas.parentWidget()
                while parent is not None:
                    if isinstance(parent, ContentScroll):
                        bar = parent.verticalScrollBar()
                        bar.setValue(bar.value() - event.angleDelta().y())
                        event.accept()
                        return True
                    parent = parent.parentWidget()
            if event.type() in (QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Move):
                self.sync()
            elif event.type() == QEvent.Type.Hide:
                self.button.hide()
        elif event.type() == QEvent.Type.EnabledChange:
            self.sync()
        return False


def hover_figures(panel: QWidget) -> None:
    for plot in panel.findChildren(ResponsiveFigureWidget):
        plot.toolbar.hide()
        # Keep accepted display-only switches (e.g. local red/blue enhancement).
        plot.toolbar_row.layout().setContentsMargins(0, 0, 0, 0)
    for button in panel.findChildren(OpenFigureButton):
        if not hasattr(button, "hover_action"):
            button.hover_action = HoverFigureAction(button)


def expand_nested_scroll(scroll: QScrollArea) -> None:
    """Keep the existing handle for controllers, but let the outer page scroll."""
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
    child = scroll.widget()
    if child is not None:
        class FollowMinimum(QObject):
            def eventFilter(self, watched, event):
                if event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize, QEvent.Type.Show):
                    scroll.setMinimumHeight(child.minimumHeight() + 4)
                return False
        scroll.minimum_follower = FollowMinimum(scroll)
        child.installEventFilter(scroll.minimum_follower)
        scroll.setMinimumHeight(child.minimumHeight() + 4)
