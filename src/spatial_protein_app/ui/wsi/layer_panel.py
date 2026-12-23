"""Non-docking layer drawer anchored beside (not inside) the scrolling viewport."""

from dataclasses import dataclass

from PySide6.QtCore import QMimeData, QRect, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.ui.wsi.wheel_guard import install_wheel_guard
from spatial_protein_app.wsi.layer_manager import LayerKind

ICONS = dict(zip(LayerKind,('影','融','热','细','标','谱'),strict=True))
LAYER_MIME = 'application/x-spatial-protein-layer'


class DragHandle(QLabel):
    def __init__(self,key,icon,parent):
        super().__init__('☰ '+icon,parent)
        self.key = key
        self.start = None
        self.setToolTip('拖拽调整叠放顺序')
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mousePressEvent(self,event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.start = event.position().toPoint()
            event.accept()

    def mouseMoveEvent(self,event):
        if self.start is not None and (event.position().toPoint()-self.start).manhattanLength() >= QApplication.startDragDistance():
            self.start = None
            drag = QDrag(self)
            mime = QMimeData()
            mime.setData(LAYER_MIME,self.key.encode('utf-8'))
            drag.setMimeData(mime)
            drag.exec(Qt.DropAction.MoveAction)

    def mouseReleaseEvent(self,event):
        self.start = None
        event.accept()


class LayerList(QListWidget):
    dropped = Signal(str,int)

    def dragEnterEvent(self,event):
        if event.mimeData().hasFormat(LAYER_MIME):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self,event):
        if event.mimeData().hasFormat(LAYER_MIME):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self,event):
        if not event.mimeData().hasFormat(LAYER_MIME):
            super().dropEvent(event)
            return
        point = event.position().toPoint()
        item = self.itemAt(point)
        row = self.count() if item is None else self.row(item)+int(point.y()>self.visualItemRect(item).center().y())
        self.dropped.emit(bytes(event.mimeData().data(LAYER_MIME)).decode('utf-8'),row)
        event.acceptProposedAction()


class LayerListItem(QListWidgetItem):
    # QListWidget sorting moves its persistent model indexes along with the
    # rows. Unlike takeItem/reinsert, this keeps setItemWidget editors alive.
    rank = 0

    def __lt__(self, other):
        return self.rank < other.rank


@dataclass
class LayerRow:
    item: LayerListItem
    visibility: QCheckBox
    name: QLineEdit
    opacity: QSlider
    percent: QLabel
    delete: QPushButton


class LayerPanel(QFrame):
    settings_requested = Signal(str)
    delete_requested = Signal(str)
    display_changed = Signal(str)
    order_changed = Signal()
    merge_export_requested = Signal()

    def __init__(self, view, stack, add_round, add_region, add_atlas, link, add_heat, export_merge=None):
        super().__init__(view)
        self.view = view
        self.stack = stack
        self.controls = {}
        self._rows: dict[str, LayerRow] = {}
        self.setObjectName('wsiLayerDrawer')
        self.setStyleSheet(
            'QFrame#wsiLayerDrawer{background:rgba(29,33,39,248);border:1px solid #708093;border-radius:6px;}'
            'QListWidget{background:#181c22;color:#eef2f6;border:0;}'
            'QLineEdit{background:#252b34;color:#eff2f5;border:1px solid #4a5564;}'
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(8,8,8,8)
        header = QHBoxLayout()
        header.addWidget(QLabel('多图层叠加管理  ·  µm',self),1)
        fold = QPushButton('收起',self)
        fold.clicked.connect(self.hide)
        header.addWidget(fold)
        root.addLayout(header)
        self.items = LayerList(self)
        self.items.setAccessibleName('图层上下顺序（上层在上）')
        self.items.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.items.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.items.setDragEnabled(True)
        self.items.setDropIndicatorShown(True)
        self.items.model().rowsMoved.connect(self._rows_moved)
        self.items.dropped.connect(self._drop_row)
        root.addWidget(self.items,1)
        self.rebuild_timer = QTimer(self)
        self.rebuild_timer.setSingleShot(True)
        self.rebuild_timer.timeout.connect(self.rebuild)
        for entries in ((('+ 多轮扫描',add_round),('+ 标注',add_region),('+ 脑图谱',add_atlas),('+ 热图',add_heat)),):
            actions = QHBoxLayout()
            for label,callback in entries:
                button = QPushButton(label,self)
                button.clicked.connect(callback)
                actions.addWidget(button)
            root.addLayout(actions)
        merge_row = QHBoxLayout()
        self.merge_export_button = QPushButton('导出融合 OME-TIFF…',self)
        self.merge_export_button.setObjectName('wsiMergeExportButton')
        self.merge_export_button.setToolTip('将主切片与已配准的多轮扫描层流式合并导出为多通道金字塔 OME-TIFF')
        if export_merge is not None:
            self.merge_export_button.clicked.connect(export_merge)
        self.merge_export_button.clicked.connect(self.merge_export_requested.emit)
        merge_row.addWidget(self.merge_export_button)
        root.addLayout(merge_row)
        link_row = QHBoxLayout()
        link_button = QPushButton('确认共享微米坐标 / 同步细胞和 ROI',self)
        link_button.clicked.connect(link)
        link_row.addWidget(link_button)
        root.addLayout(link_row)
        self.setFixedWidth(410)
        self.resize(410,390)
        self.hide()

    def anchor(self):
        rect = self.view.viewport().geometry()
        wanted = QRect(rect.x()+max(0,rect.width()-self.width()-12),rect.y()+12,
                       self.width(),min(440,max(170,rect.height()-24)))
        if wanted != self.geometry():
            self.setGeometry(wanted)

    def show(self):
        self.anchor()
        super().show()
        self.raise_()

    def rebuild(self):
        layers = self.stack.layers()[::-1]
        for key in self._rows.keys()-{layer.key for layer in layers}:
            row = self._rows.pop(key)
            self.controls.pop(key)
            self.items.takeItem(self.items.row(row.item))
        reordered = False
        for rank,layer in enumerate(layers):
            row = self._rows.get(layer.key)
            if row is None:
                row = self._make_row(layer)
            reordered |= self.items.row(row.item) != rank
            row.item.rank = rank
            self._sync_row(row,layer)
        if reordered:
            self.items.sortItems()

    def _make_row(self,layer):
        key = layer.key
        item = LayerListItem(self.items)
        item.setData(Qt.ItemDataRole.UserRole,key)
        widget = QWidget(self.items)
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(2,2,2,2)
        layout.setSpacing(4)
        visibility = QCheckBox(widget)
        visibility.setToolTip('显示 / 隐藏')
        visibility.toggled.connect(lambda value:self._display(key,visible=value))
        layout.addWidget(visibility)
        layout.addWidget(DragHandle(key,ICONS[layer.kind],widget))
        name = QLineEdit(widget)
        name.editingFinished.connect(lambda:self._name(key,name))
        layout.addWidget(name,1)
        opacity = QSlider(Qt.Orientation.Horizontal,widget)
        opacity.setAccessibleName('透明度')
        opacity.setRange(0,100)
        opacity.setFixedWidth(80)
        install_wheel_guard(self,(opacity,))
        percent = QLabel(widget)
        percent.setFixedWidth(34)
        opacity.valueChanged.connect(lambda value:self._opacity(key,percent,value))
        layout.addWidget(opacity)
        layout.addWidget(percent)
        settings = QPushButton('⚙',widget)
        settings.setFixedWidth(27)
        settings.setToolTip('图层专属设置')
        settings.clicked.connect(lambda:self.settings_requested.emit(key))
        delete = QPushButton('×',widget)
        delete.setFixedWidth(27)
        delete.setToolTip('移除图层')
        delete.clicked.connect(lambda:self.delete_requested.emit(key))
        layout.addWidget(settings)
        layout.addWidget(delete)
        item.setSizeHint(widget.sizeHint())
        self.items.setItemWidget(item,widget)
        row = LayerRow(item,visibility,name,opacity,percent,delete)
        self._rows[key] = row
        self.controls[key] = visibility,opacity
        return row

    def _sync_row(self,row,layer):
        accessible = '显示 / 隐藏 '+layer.name
        if row.visibility.accessibleName() != accessible:
            row.visibility.setAccessibleName(accessible)
            row.name.setToolTip(layer.name+'\n名称可编辑；在行的空隙拖拽调整顺序')
            row.name.setText(layer.name)
            row.name.setCursorPosition(0)
        if row.visibility.isChecked() != layer.visible:
            with QSignalBlocker(row.visibility):
                row.visibility.setChecked(layer.visible)
        if row.opacity.value() != layer.opacity:
            with QSignalBlocker(row.opacity):
                row.opacity.setValue(layer.opacity)
        percent = f'{layer.opacity}%'
        if row.percent.text() != percent:
            row.percent.setText(percent)
        if row.delete.isEnabled() != layer.deletable:
            row.delete.setEnabled(layer.deletable)

    def _name(self,key,widget):
        if key not in self._rows:
            return
        self.stack.set(key,name=widget.text())
        self._sync_row(self._rows[key],self.stack[key])
        widget.setText(self.stack[key].name)
        widget.setCursorPosition(0)
        self.display_changed.emit(key)

    def _opacity(self,key,label,value):
        label.setText(f'{value}%')
        self._display(key,opacity=value)

    def _display(self,key,**values):
        self.stack.set(key,**values)
        self.display_changed.emit(key)

    def reorder_from_display(self, keys):
        self.stack.reorder(list(reversed(keys)))
        self.order_changed.emit()
        self.rebuild_timer.start(0)

    def _rows_moved(self,*_):
        self.reorder_from_display([self.items.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.items.count())])

    def _drop_row(self,key,row):
        keys = [self.items.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.items.count())]
        if key not in keys:
            return
        previous = keys.index(key)
        keys.remove(key)
        keys.insert(max(0,row-int(row>previous)),key)
        self.reorder_from_display(keys)
