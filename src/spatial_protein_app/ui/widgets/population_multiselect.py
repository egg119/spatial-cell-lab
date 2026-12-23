"""Large, searchable checkable popup with removable population tags.

The small QListWidget-compatible facade deliberately reuses the existing
    population helpers and raw item identities across CellType inputs.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class _CheckList(QListWidget):
    """Toggle anywhere on a row, not only its small checkbox indicator."""

    def mousePressEvent(self, event: QMouseEvent) -> None:
        item = self.itemAt(event.position().toPoint())
        if event.button() == Qt.MouseButton.LeftButton and item is not None:
            self.setCurrentItem(item)
            item.setCheckState(Qt.CheckState.Unchecked if item.checkState() == Qt.CheckState.Checked else Qt.CheckState.Checked)
            event.accept()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.currentItem() is not None:
            item = self.currentItem()
            item.setCheckState(Qt.CheckState.Unchecked if item.checkState() == Qt.CheckState.Checked else Qt.CheckState.Checked)
            event.accept()
            return
        super().keyPressEvent(event)


class PopulationMultiSelect(QWidget):
    """Compact tags above an independently sized, keyboard-accessible popup."""

    itemChanged = Signal(object)

    def __init__(self, parent: QWidget | None = None, *, selection_label: str = "CellType / 细胞类型") -> None:
        super().__init__(parent)
        self._updating = False
        self.selection_label = selection_label
        self.setAccessibleName(f"{selection_label} selection")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        self.tags = QWidget()
        self.tag_layout = QHBoxLayout(self.tags)
        self.tag_layout.setContentsMargins(4, 2, 4, 2)
        self.tag_layout.setSpacing(4)
        self._tag_buttons: list[QToolButton] = []
        self.empty_tag = QLabel("Select at least one / 请选择", self.tags)
        self.tag_layout.addWidget(self.empty_tag)
        self.tag_layout.addStretch(1)
        self.tag_scroll = QScrollArea()
        self.tag_scroll.setWidgetResizable(True)
        self.tag_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tag_scroll.setWidget(self.tags)
        self.tag_scroll.setFixedHeight(54)
        for surface in (self.tags, self.empty_tag, self.tag_scroll.viewport()):
            surface.installEventFilter(self)
        self.open_button = QToolButton()
        self.open_button.setText("选择类型 ▾")
        self.open_button.setMinimumHeight(36)
        self.open_button.setAccessibleName(f"Open {selection_label} selection")
        self.open_button.clicked.connect(self.show_popup)
        root.addWidget(self.tag_scroll, 1)
        root.addWidget(self.open_button)

        self.popup = QFrame(self, Qt.WindowType.Popup)
        self.popup.setFrameShape(QFrame.Shape.StyledPanel)
        popup_layout = QVBoxLayout(self.popup)
        self.search = QLineEdit()
        self.search.setPlaceholderText(f"Search / 搜索 {selection_label}")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        popup_layout.addWidget(self.search)
        actions = QHBoxLayout()
        self.all_button = QPushButton("All / 全选")
        self.clear_button = QPushButton("Clear / 清空")
        self.selection_count = QLabel()
        self.all_button.clicked.connect(lambda: self._check_all(Qt.CheckState.Checked))
        self.clear_button.clicked.connect(lambda: self._check_all(Qt.CheckState.Unchecked))
        actions.addWidget(self.all_button)
        actions.addWidget(self.clear_button)
        actions.addWidget(self.selection_count, 1)
        popup_layout.addLayout(actions)
        self.list_widget = _CheckList()
        self.list_widget.setSpacing(1)
        self.list_widget.itemChanged.connect(self._changed)
        popup_layout.addWidget(self.list_widget, 1)
        self._refresh_tags()

    def count(self) -> int:
        return self.list_widget.count()

    def item(self, index: int) -> QListWidgetItem:
        return self.list_widget.item(index)

    def clear(self) -> None:
        self.popup.hide()
        self._retire_tags()
        self.search.clear()
        self.list_widget.clear()
        self._refresh_tags()

    def addItem(self, item: QListWidgetItem) -> None:
        item.setSizeHint(QSize(0, 32))
        item.setToolTip(item.text())
        self.list_widget.addItem(item)
        self._filter(self.search.text())
        if not self._updating:
            self._refresh_tags()

    def begin_update(self) -> None:
        self._updating = True
        self.list_widget.blockSignals(True)

    def end_update(self) -> None:
        self.list_widget.blockSignals(False)
        self._updating = False
        self._filter(self.search.text())
        self._refresh_tags()

    def _changed(self, item: QListWidgetItem) -> None:
        self._refresh_tags()
        self.itemChanged.emit(item)

    def _check_all(self, state: Qt.CheckState) -> None:
        # Hidden search matches are not a second selection set: All/Clear apply
        # to the complete list, just like the former checkable list.
        changed = next((self.item(i) for i in range(self.count()) if self.item(i).checkState() != state), None)
        self.begin_update()
        for index in range(self.count()):
            self.item(index).setCheckState(state)
        self.end_update()
        if changed is not None:
            self.itemChanged.emit(changed)

    def _filter(self, text: str) -> None:
        for index in range(self.count()):
            self.item(index).setHidden(text.casefold() not in self.item(index).text().casefold())

    def _retire_tags(self) -> None:
        for button in self._tag_buttons:
            # A tag must not retain a QListWidgetItem after its model is reset.
            button.clicked.disconnect()
            self.tag_layout.removeWidget(button)
            button.hide()
            button.deleteLater()
        self._tag_buttons.clear()

    def _refresh_tags(self) -> None:
        self._retire_tags()
        selected = [self.item(i) for i in range(self.count()) if self.item(i).checkState() == Qt.CheckState.Checked]
        for item in selected:
            button = QToolButton(self.tags)
            label = item.text()
            button.setText((label if len(label) <= 38 else label[:35] + "…") + " ×")
            button.setToolTip(f"Remove / 取消: {label}")
            button.setAccessibleName(f"Remove {label}")
            button.setMinimumHeight(28)
            button.setStyleSheet("QToolButton { color: white; background: #ff4d55; border: 1px solid #ff4d55; "
                                "border-radius: 4px; padding: 2px 6px; }")
            button.clicked.connect(lambda checked=False, target=item: target.setCheckState(Qt.CheckState.Unchecked))
            self.tag_layout.insertWidget(self.tag_layout.count() - 2, button)
            self._tag_buttons.append(button)
        self.empty_tag.setVisible(not selected)
        self.selection_count.setText(f"{len(selected)} / {self.count()} selected")
        self.open_button.setText("选择类型 ▾")
        self.open_button.setToolTip(f"已选择 {len(selected)} / {self.count()} 项")
        self.tag_scroll.setToolTip("; ".join(item.text() for item in selected) or f"No selected {self.selection_label}")

    def show_popup(self) -> None:
        if not self.isEnabled():
            return
        anchor = self.mapToGlobal(QPoint(0, self.height()))
        screen = QApplication.screenAt(anchor) or QApplication.primaryScreen()
        available = screen.availableGeometry()
        width = min(max(440, self.width()), available.width() - 16)
        height = min(410, max(190, 112 + self.count() * 33), available.height() - 32)
        x = min(max(anchor.x(), available.left() + 8), available.right() - width - 8)
        y = anchor.y()
        if y + height > available.bottom() - 8:
            y = max(available.top() + 8, self.mapToGlobal(QPoint(0, 0)).y() - height)
        self.popup.setGeometry(x, y, width, height)
        self.popup.show()
        self.search.setFocus()

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            self.show_popup()
            return True
        return super().eventFilter(watched, event)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.EnabledChange and not self.isEnabled() and hasattr(self, "popup"):
            self.popup.hide()
        super().changeEvent(event)


class CellTypeSingleSelect(QComboBox):
    """Ordinary single dropdown, deliberately distinct from multi-select chips.

    QComboBox remains the authoritative model/API, preserving None=All cells and
    raw UserRole values, including distinct values with identical display labels.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("Single CellType / 单个细胞类型")
        self.setMinimumHeight(36)
        self.setMaxVisibleItems(16)
        self.view().setMinimumWidth(280)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.currentTextChanged.connect(self.setToolTip)
