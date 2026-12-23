"""Shared independent Matplotlib figure viewer for embedded result plots."""

from __future__ import annotations

import pickle
import weakref
from collections.abc import Callable

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget
from shiboken6 import isValid

from spatial_protein_app.ui.widgets.figure_canvas import ManagedFigureCanvas

FigureFactory = Callable[[], Figure]


def clone_figure(source: Figure) -> Figure:
    """Return an independent Matplotlib Figure without moving the source canvas."""

    cloned = pickle.loads(pickle.dumps(source, protocol=pickle.HIGHEST_PROTOCOL))
    if not isinstance(cloned, Figure):
        raise TypeError("The cloned object is not a Matplotlib Figure.")
    return cloned


def figure_title(figure: Figure) -> str:
    """Return the visible plot title used by the viewer window."""

    suptitle = figure.get_suptitle().strip()
    if suptitle:
        return suptitle
    for axes in figure.axes:
        if axes.get_title().strip():
            return axes.get_title().strip()
    return "Figure"


class FigurePopupDialog(QDialog):
    """Resizable viewer containing an independent canvas and standard toolbar."""

    def __init__(
        self,
        figure: Figure,
        *,
        title: str,
        initial_width: int,
        initial_height: int,
        parent: QWidget | None = None,
        scroll_height: int | None = None,
        source_button: OpenFigureButton | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"{title} — Figure Viewer")
        self.setMinimumSize(640, 480)
        self.scroll = QScrollArea(self) if scroll_height is not None else None
        self._source_button = weakref.ref(source_button) if source_button is not None else None
        self.canvas = ManagedFigureCanvas(figure, self.scroll.viewport() if self.scroll else self)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        tips = {
            "home": "主页/复位视图", "back": "后退", "forward": "前进",
            "pan": "平移拖动（左键拖动平移，右键拖动缩放）",
            "zoom": "框选放大（左键画框局部放大，右键画框缩小）",
            "configure_subplots": "配置边距", "edit_parameters": "调整坐标轴与曲线", "save_figure": "保存图片",
        }
        for name, action in self.toolbar._actions.items():
            if name in tips:
                action.setToolTip(tips[name])
                action.setStatusTip(tips[name])
        self.instructions = QLabel(
            "操作说明：点击工具栏 [🔍 放大镜] 后在图上左键画框可局部放大；点击 [✥ 十字箭头] "
            "可按住左键拖拽平移；点击 [🏠 主页] 一键恢复原图大小；也可直接拖拽窗口边缘放大。", self)
        self.instructions.setWordWrap(True)
        self.instructions.setStyleSheet("QLabel {background:#f1f3f5; color:#344054; padding:7px; border-radius:4px;}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.instructions)
        if self.scroll is not None:
            self.scroll.setWidgetResizable(True)
            self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.canvas.setMinimumHeight(scroll_height)
            self.scroll.setWidget(self.canvas)
        layout.addWidget(self.scroll or self.canvas, 1)
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.timeout.connect(self._settle_content)
        self.resize(max(640, initial_width), max(480, initial_height))
        self._settle_timer.start(0)
        self.canvas.draw_idle()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Redraw after Qt resizes the canvas; no analysis is recomputed."""

        super().resizeEvent(event)
        self.canvas.draw_idle()
        if hasattr(self, "_settle_timer"):
            self._settle_timer.start(0)

    def _settle_content(self) -> None:
        # Revealing the result and opening the Viewer can occur in the same
        # event turn. Read settled source geometry without moving its widgets.
        button = self._source_button() if self._source_button is not None else None
        if self.scroll is not None and button is not None and isValid(button):
            self.canvas.setMinimumHeight(button.viewer_content_height())
        self.canvas.draw_idle()

    def closeEvent(self, event) -> None:
        self._settle_timer.stop()
        self._source_button = None
        self.canvas.dispose()
        super().closeEvent(event)


class OpenFigureButton(QToolButton):
    """Small shared button that opens an independent copy of one canvas figure."""

    def __init__(
        self,
        source_canvas: FigureCanvasQTAgg,
        parent: QWidget | None = None,
        *,
        title: str | None = None,
        figure_factory: FigureFactory | None = None,
    ) -> None:
        super().__init__(parent)
        self.source_canvas = source_canvas
        self.explicit_title = title
        self.figure_factory = figure_factory
        self.scroll_viewer = False
        self._viewers: set[FigurePopupDialog] = set()
        self.setObjectName("openFigureButton")
        self.setText("↗")
        self.setToolTip("Open figure in a separate window")
        self.setAccessibleName("Open figure")
        self.setAutoRaise(True)
        self.setEnabled(False)
        self.clicked.connect(self.open_figure)

    def dispose(self) -> None:
        if hasattr(self, "hover_action"):
            self.hover_action.dispose()
        for viewer in tuple(self._viewers):
            viewer.close()
        self._viewers.clear()
        self.setEnabled(False)

    @property
    def open_viewers(self) -> tuple[FigurePopupDialog, ...]:
        """Expose live viewers for GUI lifecycle tests and diagnostics."""

        return tuple(self._viewers)

    def set_figure_available(self, available: bool = True) -> None:
        """Enable the action only after a real result figure exists."""

        self.setEnabled(available)
        if hasattr(self, "hover_action"):
            self.hover_action.sync()

    def viewer_content_height(self) -> int:
        parent = self.source_canvas.parentWidget()
        return max(self.source_canvas.height(), parent.minimumHeight() if parent is not None else 0)

    def open_figure(self) -> FigurePopupDialog | None:
        """Clone/rebuild the source Figure and show it without reparenting."""

        if not self.isEnabled():
            return None
        source = self.source_canvas.figure
        independent = self.figure_factory() if self.figure_factory is not None else clone_figure(source)
        title = self.explicit_title or figure_title(independent)
        viewer = FigurePopupDialog(
            independent,
            title=title,
            initial_width=self.source_canvas.width(),
            initial_height=self.source_canvas.height() + self.source_canvas.sizeHint().height() // 10,
            parent=self.window(),
            scroll_height=self.viewer_content_height() if self.scroll_viewer else None,
            source_button=self if self.scroll_viewer else None,
        )
        if self.scroll_viewer:
            available = self.screen().availableGeometry()
            viewer.resize(min(viewer.width(), available.width() - 40), min(850, available.height() - 60))
            viewer.move(available.center() - viewer.rect().center())
        self._viewers.add(viewer)
        viewer_ref = weakref.ref(viewer)
        viewer.destroyed.connect(lambda: self._release_viewer(viewer_ref))
        viewer.show()
        viewer.raise_()
        viewer.activateWindow()
        return viewer

    def _release_viewer(self, viewer_ref: weakref.ReferenceType[FigurePopupDialog]) -> None:
        viewer = viewer_ref()
        if viewer is not None:
            self._viewers.discard(viewer)


def toolbar_with_open_button(
    toolbar: NavigationToolbar2QT,
    button: OpenFigureButton | None,
    parent: QWidget,
) -> QWidget:
    """Place the standard toolbar and shared pop-out action on one compact row."""

    row = QWidget(parent)
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(2)
    layout.addWidget(toolbar)
    if button is not None:
        layout.addWidget(button)
    layout.addStretch(1)
    return row
