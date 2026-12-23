"""Bounded secondary views and local-only WSI tools."""

from dataclasses import replace
from math import ceil, floor
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsItemGroup,
    QGraphicsPixmapItem,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from shapely.geometry import box as geometry_box

from spatial_protein_app.services.task_runner import CancellableTask
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.ui.wsi.annotation_options import paint_labels
from spatial_protein_app.ui.wsi_layers import add_annotation, clear_group, physical_project
from spatial_protein_app.ui.wsi_view import SlideView, TileEngine, apply_post_filter, pixmap
from spatial_protein_app.wsi.drawing_tools import clip_annotation
from spatial_protein_app.wsi.layer_manager import LayerKind
from spatial_protein_app.wsi.project_io import export_annotation_file
from spatial_protein_app.wsi.readers import TILE, open_slide
from spatial_protein_app.wsi.tiles import compose, fluorescence_tile, opening_display, subtract_fluorescence


class Magnifier(QFrame):
    """A draggable independent camera backed by the same read-only reader."""

    def __init__(self, main):
        super().__init__(main.view)
        self.main = main
        self.zoom_factor = 2.
        self.pointer = None
        self.drag = None
        self.resize_origin = None
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet('Magnifier {background:#20232B;border:1px solid #8698AB;}')
        self.resize(280,230)
        self.move(38,68)
        main.view.installEventFilter(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2,2,2,2)
        layout.setSpacing(1)
        bar = QHBoxLayout()
        self.title = QLabel('局部放大镜 · 2.0x', self)
        self.title.setCursor(Qt.CursorShape.SizeAllCursor)
        self.title.installEventFilter(self)
        bar.addWidget(self.title,1)
        self.follow = QToolButton(self)
        self.follow.setText('⌖')
        self.follow.setToolTip('图钉：跟随鼠标 / 固定窗口中心位置')
        self.follow.setCheckable(True)
        self.follow.toggled.connect(self.refresh)
        bar.addWidget(self.follow)
        layout.addLayout(bar)
        self.view = SlideView(self)
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view.viewport().installEventFilter(self)
        self.view._capture_decoration = (1.,False)
        layout.addWidget(self.view)
        self.grip = QLabel('◢', self)
        self.grip.setToolTip('拖动调整放大镜尺寸')
        self.grip.setCursor(Qt.CursorShape.SizeFDiagCursor)
        self.grip.setAccessibleName('调整放大镜大小')
        self.grip.installEventFilter(self)
        layout.addWidget(self.grip, 0, Qt.AlignmentFlag.AlignRight)
        self.engine = TileEngine(self.view,main.runner,0,12*1024**2)
        self.engine.error.connect(main._show_error)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(45)
        self.timer.timeout.connect(self.refresh)
        main.view.cursor_position.connect(self.move_pointer)
        main.view.camera_changed.connect(self.schedule)
        self.hide()

    def clamp(self):
        rect = self.main.view.viewport().geometry()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        w = min(self.width(),max(160,rect.width()))
        h = min(self.height(),max(130,rect.height()))
        if (w,h) != (self.width(),self.height()):
            self.resize(w,h)
        top = rect.y()+46 if rect.height() >= self.height()+46 else rect.y()
        max_x = max(rect.x(),rect.x()+rect.width()-self.width())
        max_y = max(top,rect.y()+rect.height()-self.height())
        x = max(rect.x(),min(self.x(),max_x))
        y = max(top,min(self.y(),max_y))
        if (x,y) != (self.x(),self.y()):
            self.move(x,y)

    def showEvent(self,event):
        self.clamp()
        super().showEvent(event)

    def eventFilter(self,obj,event):
        if obj is self.main.view and event.type() == QEvent.Type.Resize:
            if self.isVisible():
                self.clamp()
            return False
        if obj is self.grip:
            if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self.resize_origin = (event.globalPosition().toPoint(), self.size())
                return True
            if event.type() == QEvent.Type.MouseMove and self.resize_origin is not None:
                start, size = self.resize_origin
                delta = event.globalPosition().toPoint()-start
                rect = self.main.view.viewport().geometry()
                max_w = max(160,rect.x()+rect.width()-self.x())
                max_h = max(130,rect.y()+rect.height()-self.y())
                self.resize(max(160,min(max_w,size.width()+delta.x())),
                            max(130,min(max_h,size.height()+delta.y())))
                self.schedule()
                return True
            if event.type() == QEvent.Type.MouseButtonRelease:
                self.resize_origin = None
                return True
        if obj is self.title:
            if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self.drag = event.globalPosition().toPoint()-self.mapToGlobal(QPoint())
                return True
            if event.type() == QEvent.Type.MouseMove and self.drag is not None:
                rect = self.main.view.viewport().geometry()
                p = self.parentWidget().mapFromGlobal(event.globalPosition().toPoint()-self.drag)
                top = rect.y()+46 if rect.height() >= self.height()+46 else rect.y()
                max_x = max(rect.x(),rect.x()+rect.width()-self.width())
                max_y = max(top,rect.y()+rect.height()-self.height())
                self.move(max(rect.x(),min(p.x(),max_x)),max(top,min(p.y(),max_y)))
                self.schedule()
                return True
            if event.type() == QEvent.Type.MouseButtonRelease:
                self.drag = None
                return True
        if obj is self.view.viewport() and event.type() == QEvent.Type.Wheel:
            self.zoom_factor = max(1.25,min(16.,self.zoom_factor*1.2**(event.angleDelta().y()/120)))
            self.title.setText(f'局部放大镜 · {self.zoom_factor:.1f}x')
            self.refresh()
            return True
        return super().eventFilter(obj,event)

    def move_pointer(self, point):
        self.pointer = QPointF(point)
        if self.follow.isChecked():
            self.schedule()

    def schedule(self):
        if self.isVisible() and not self.timer.isActive():
            self.timer.start()

    def refresh(self):
        if not self.isVisible() or self.main.reader is None:
            return
        origin = self.main.view
        center = origin.viewport().mapFromParent(self.geometry().center())
        p = self.pointer if self.follow.isChecked() and self.pointer is not None else origin.mapToScene(center)
        self.view.set_camera(zoom=origin.zoom*self.zoom_factor,angle=origin.angle,center=p,
                             flips=(origin.flip_x,origin.flip_y))

    def attach(self):
        self.clamp()
        reader = self.main.reader
        if reader and self.engine.reader is not reader:
            self.engine.set_reader(reader,own=False)
            self.view.set_geometry(reader.info.sizes[0],self.main.view.coordinates)
        self.set_display()
        self.refresh()

    def set_display(self):
        if self.engine.reader:
            self.engine.gray_channel = self.main.gray_index
            self.engine.set_background(self.main.base.background_strength)
            self.engine.set_display(self.main.lut)

    def detach(self):
        self.timer.stop()
        self.engine.set_reader(None)


class Comparison(QWidget):
    view_synchronized = Signal(object,object)

    def __init__(self,main,filter_text):
        super().__init__(main)
        self.main = main
        self.filter_text = filter_text
        self.syncing = False
        self.clones = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(0,0,0,0)
        header = QHBoxLayout()
        for title, action in (('打开第二张…',self.open_other),('同一切片',self.open_same),('选择通道…',self.choose_channels)):
            button = QPushButton(title,self)
            button.clicked.connect(action)
            header.addWidget(button)
        self.annotations_button = QPushButton('目标标注 (0)',self)
        self.annotations_button.clicked.connect(self.show_annotations)
        header.addWidget(self.annotations_button)
        self.lock = QCheckBox('同步',self)
        self.lock.setToolTip('同步平移和倍率，不对不同切片自动配准')
        self.lock.toggled.connect(lambda on: self.sync(main.view,self.view) if on else None)
        header.addWidget(self.lock)
        header.addStretch()
        root.addLayout(header)
        self.view = SlideView(self)
        self.view.annotation_labels = self.paint_annotations
        self.view.calibrate_requested.connect(self.calibrate)
        root.addWidget(self.view,1)
        self.engine = TileEngine(self.view,main.runner,0,48*1024**2)
        self.annotation_group = QGraphicsItemGroup()
        self.annotation_group.setZValue(15)
        self.view.scene().addItem(self.annotation_group)
        self.engine.error.connect(main._show_error)
        main.view.camera_changed.connect(lambda: self.sync(main.view,self.view))
        self.view.camera_changed.connect(lambda: self.sync(self.view,main.view))
        self.hide()

    @property
    def active_slide(self):
        return self.main.reader

    @property
    def secondary_slide(self):
        return self.engine.reader

    def open_other(self):
        name,_ = QFileDialog.getOpenFileName(self,'打开右侧切片','',self.filter_text)
        if name:
            self.open_path(Path(name))

    def open_same(self):
        if self.main.reader is not None:
            self.open_path(self.main.reader.path)

    def open_path(self,path):
        embedded,auto = self.main.apply_embedded,self.main.auto_start
        def work(cancel,_progress):
            reader = open_slide(path)
            try:
                controls = opening_display(reader,embedded=embedded,best_fit=auto and not cancel.is_set())
                if cancel.is_set():
                    reader.close()
            except Exception:
                reader.close()
                raise
            return reader,controls
        def accept(result):
            reader,controls = result
            if not self.isVisible():
                reader.close()
                return
            self.set_slide(reader,controls)
        self.main._submit(work,accept)

    def set_slide(self,reader,controls=None):
        self.syncing = True
        try:
            self.engine.set_reader(reader)
            self.engine.set_display(controls if controls is not None else opening_display(reader,embedded=self.main.apply_embedded))
            self.view.set_geometry(reader.info.sizes[0],reader.info.coordinates,
                                   getattr(reader,'content_bounds',None),reader.path.stem)
        finally:
            self.syncing = False
        self.refresh_annotations()
        self.sync(self.main.view,self.view)

    def target_annotations(self):
        reader = self.engine.reader
        return self.clones.get(reader.path.resolve(),{}) if reader is not None else {}

    def refresh_annotations(self):
        clear_group(self.annotation_group)
        records = self.target_annotations()
        physical_project(self.annotation_group,self.view.coordinates)
        for record in records.values():
            if record.visible:
                item = add_annotation(self.annotation_group,record.geometry,record.role,record.color,kind=record.annotation_kind)
                color = QColor(record.color)
                color.setAlphaF(record.fill_opacity/100)
                if record.area_um2:
                    item.setBrush(color)
        self.annotations_button.setText(f'目标标注 ({len(records)})')
        self.view.viewport().update()

    def paint_annotations(self,painter):
        paint_labels(painter,self.view,self.target_annotations().values(),self.main.annotation_options,None)

    def clone_annotations(self,keys):
        target = self.engine.reader
        main = self.main
        if not self.isVisible() or target is None or main.reader is None:
            raise ValueError('请先打开 #17 双屏并加载右侧目标切片。')
        co = self.view.coordinates
        if not (main.view.coordinates.calibrated and co.calibrated):
            raise ValueError('左右切片需分别校准物理微米/像素。')
        if not keys:
            raise ValueError('请选择或勾选源切片标注。')
        registered = next((key for key in sorted(main.layer_controller.registered_scans)
                           if (engine := main.layer_controller.engines.get(key)) is not None and engine.reader is not None
                           and engine.reader.path.resolve() == target.path.resolve()),None)
        bounds = geometry_box(0,0,*co.pixel_to_um(*target.info.sizes[0]))
        additions = {}
        for key in dict.fromkeys(keys):
            source = main.annotation_state.to_target(key,registered) if registered else main.annotation_state.records[key]
            geometry = clip_annotation(source.geometry,bounds)
            if geometry is None:
                continue
            identifier = uuid4().hex
            additions[identifier] = replace(source,annotation_id=identifier,geometry=geometry,visible=True,
                                             source_slide_id=target.path.stem)
        if not additions:
            raise ValueError('没有标注落入目标切片。请核对标定、原点或已有多轮配准。')
        self.clones.setdefault(target.path.resolve(),{}).update(additions)
        self.refresh_annotations()
        # Centre the first clone without dragging the primary view's camera.
        point = next(iter(additions.values())).geometry.centroid
        self.syncing = True
        try:
            self.view.set_camera(center=QPointF(*co.um_to_pixel(point.x,point.y)))
        finally:
            self.syncing = False
        mode = '已有多轮配准逆仿射' if registered else '物理微米坐标'
        note = '（如需亚像素精确对齐请先在图层面板执行多轮配准）' if registered is None else ''
        skipped = len(set(keys))-len(additions)
        main.statusBar().showMessage(f'已按{mode}将 {len(additions)} 个标注映射到目标切片{note}'
                                     +(f'；{skipped} 个超出目标图像。' if skipped else '。'),14000)
        return tuple(additions.values())

    def show_annotations(self):
        records = self.target_annotations()
        dialog = QDialog(self)
        dialog.setWindowTitle('右侧目标切片标注')
        root = QVBoxLayout(dialog)
        rows = QListWidget(dialog)
        for record in records.values():
            row = QListWidgetItem(f'{record.name} · {record.annotation_id[:8]}',rows)
            row.setData(Qt.ItemDataRole.UserRole,record.annotation_id)
        root.addWidget(rows)
        def center(row):
            point = records[row.data(Qt.ItemDataRole.UserRole)].geometry.centroid
            self.view.set_camera(center=QPointF(*self.view.coordinates.um_to_pixel(point.x,point.y)))
        rows.itemDoubleClicked.connect(center)
        save = QPushButton('导出目标切片标注 GeoJSON…',dialog)
        save.setEnabled(bool(records))
        save.clicked.connect(lambda:self.main.annotation_dock._export(
            '导出目标切片标注','GeoJSON (*.geojson)',lambda p:export_annotation_file(p,records.values())))
        root.addWidget(save)
        dialog.resize(380,300)
        dialog.exec()
        dialog.deleteLater()

    def choose_channels(self):
        reader = self.engine.reader
        if reader is None or reader.info.composite:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('右侧视图通道组合')
        layout = QVBoxLayout(dialog)
        items = []
        for name,control in zip(reader.info.channels,self.engine.display,strict=True):
            item = QCheckBox(name,dialog)
            item.setChecked(control.enabled)
            items.append(item)
            layout.addWidget(item)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel,dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() and self.engine.reader is reader:
            self.engine.set_display([replace(c,enabled=i.isChecked()) for c,i in zip(self.engine.display,items,strict=True)])
        dialog.deleteLater()

    def calibrate(self):
        if self.engine.reader:
            self.main.calibrate(self.view)
            self.refresh_annotations()
            self.sync(self.view,self.main.view)

    def sync(self,source,target):
        if (self.syncing or not self.isVisible() or not self.lock.isChecked()
                or self.engine.reader is None or self.main.reader is None or self.main.closing):
            return
        a,b = source.fit_rect,target.fit_rect
        if a.isEmpty() or b.isEmpty():
            return
        center = source.mapToScene(source.viewport().rect().center())
        same = self.engine.reader.path == self.main.reader.path
        position = center if same else QPointF(
            b.x()+(center.x()-a.x())*b.width()/a.width(),b.y()+(center.y()-a.y())*b.height()/a.height())
        factor = (target.coordinates.x_um/source.coordinates.x_um
                  if source.coordinates.calibrated and target.coordinates.calibrated else a.width()/b.width())
        self.syncing = True
        try:
            target.set_camera(zoom=source.zoom*factor,center=position)
        finally:
            self.syncing = False
        self.view_synchronized.emit(source,target)


class SnapshotDialog(QDialog):
    def __init__(self,main):
        super().__init__(main)
        self.main = main
        self.pending = None
        self.defer = QTimer(self)
        self.defer.setSingleShot(True)
        self.defer.timeout.connect(self._capture_pending)
        self.finished.connect(self.defer.stop)
        self.setWindowTitle('Snapshot · 高清截图')
        root = QFormLayout(self)
        self.scale = QCheckBox('显示比例尺',self)
        self.annotations = QCheckBox('显示标注轮廓',self)
        self.data_layers = QCheckBox('显示细胞与热图层',self)
        self.overview = QCheckBox('显示鸟瞰导航图',self)
        for widget in (self.scale,self.annotations,self.data_layers,self.overview):
            widget.setChecked(True)
            root.addRow(widget)
        self.colorbar = QCheckBox('显示热图色标',self)
        self.colorbar.setChecked(True)
        self.data_layers.toggled.connect(self.colorbar.setEnabled)
        root.addRow(self.colorbar)
        self.scale_corner = QComboBox(self)
        self.overview_corner = QComboBox(self)
        for field in (self.scale_corner,self.overview_corner):
            field.addItems(['左上角','右上角','左下角','右下角'])
        self.overview_corner.setCurrentIndex(1)
        root.addRow('比例尺位置',self.scale_corner)
        root.addRow('鸟瞰图位置',self.overview_corner)
        self.dpi = QComboBox(self)
        self.dpi.addItem('屏幕分辨率',96)
        self.dpi.addItem('论文打印 · 300 DPI',300)
        root.addRow('分辨率',self.dpi)
        note = QLabel('300 DPI 会按打印像素尺寸读取可用的更细层级；输出细节不超过切片原始分辨率。',self)
        note.setWordWrap(True)
        root.addRow(note)
        actions = QHBoxLayout()
        for text,callback in (('复制到剪贴板',self.copy),('保存图片…',self.save),('关闭',self.close)):
            button = QPushButton(text,self)
            button.clicked.connect(callback)
            actions.addWidget(button)
        root.addRow(actions)

    def image(self, detail=None):
        main = self.main
        controller = main.layer_controller
        groups = [(group,self.annotations.isChecked()) for group in controller.typed_groups(LayerKind.REGION)]
        groups.append((main.marker_counter.group,self.annotations.isChecked()))
        groups.extend((group,self.data_layers.isChecked()) for group in controller.typed_groups(LayerKind.CELLS,LayerKind.HEAT))
        restore = [(group,group.isVisible()) for group,_ in groups]
        base_visible = main.base.group.isVisible()
        temporary = None
        for group,include in groups:
            if not include:
                group.setVisible(False)
        try:
            if detail and base_visible:
                sx,sy,tiles = detail
                main.base.group.setVisible(False)
                temporary = QGraphicsItemGroup()
                main.view.scene().addItem(temporary)
                temporary.setOpacity(main.base.group.opacity())
                temporary.setZValue(main.base.group.zValue())
                from PySide6.QtGui import QTransform

                for x,y,pixels in tiles:
                    item = QGraphicsPixmapItem(pixmap(pixels),temporary)
                    item.setPos(x*TILE*sx,y*TILE*sy)
                    item.setTransform(QTransform.fromScale(sx,sy))
            frame = main.view.capture(self.dpi.currentData(),self.scale.isChecked(),self.scale_corner.currentIndex(),
                                      show_colorbar=self.data_layers.isChecked() and self.colorbar.isChecked())
        finally:
            if temporary is not None:
                main.view.scene().removeItem(temporary)
                main.base.group.setVisible(base_visible)
            for group,visible in restore:
                group.setVisible(visible)
        if self.overview.isChecked() and main.minimap.isVisible():
            factor = frame.width()/main.view.viewport().width()
            corner = self.overview_corner.currentIndex()
            x = main.view.viewport().width()-main.minimap.width()-9 if corner % 2 else 9
            y = main.view.viewport().height()-main.minimap.height()-9 if corner >= 2 else 9
            with QPainter(frame) as painter:
                painter.scale(factor,factor)
                painter.drawPixmap(x,y,main.minimap.grab())
        return frame

    def _render(self, deliver):
        # Let any pending splitter/window layout finish before freezing the view.
        self.pending = deliver
        self.defer.start(0)

    def _capture_pending(self):
        deliver,self.pending = self.pending,None
        if deliver is None or not self.isVisible() or self.main.closing:
            return
        main = self.main
        reader,view = main.reader,main.view
        if reader is None:
            return
        def output(detail=None):
            try:
                deliver(self.image(detail))
            except (OSError,ValueError) as error:
                main._show_error(str(error))
        if self.dpi.currentData() != 300 or not main.base.group.isVisible():
            output()
            return
        width,height = view.viewport().width(),view.viewport().height()
        if width*height*(300/96)**2 > 32_000_000:
            main._show_error('截图超过 3200 万像素；请缩小窗口。')
            return
        info = reader.info
        limit = max(1.,1.3/(view.zoom*(300/96)))
        level = max((i for i,scales in enumerate(info.scales) if max(scales) <= limit),default=0)
        sx,sy = info.scales[level]
        w,h = info.sizes[level]
        box = view.mapToScene(view.viewport().rect()).boundingRect().intersected(view.base_rect)
        x0,x1 = max(0,floor(box.left()/sx/TILE)),min(ceil(w/TILE),ceil(box.right()/sx/TILE))
        y0,y1 = max(0,floor(box.top()/sy/TILE)),min(ceil(h/TILE),ceil(box.bottom()/sy/TILE))
        if (x1-x0)*(y1-y0) > 520:
            main._show_error('当前旋转视野超出截图瓦片预算；请缩小窗口或调整视野。')
            return
        request_transform = view.viewportTransform()
        size = view.viewport().size()
        controls,gray = tuple(main.lut),main.gray_index
        strength = main.base.background_strength
        tile_filter = main.base.post_filter
        def work(cancel,progress):
            planes = []
            for index,y in enumerate(range(y0,y1)):
                if cancel.is_set():
                    break
                for x in range(x0,x1):
                    if cancel.is_set():
                        break
                    if strength:
                        raw,bg = fluorescence_tile(reader,level,x,y)
                        raw = subtract_fluorescence(raw,bg,strength)
                    else:
                        raw = reader.read_tile(level,x,y)
                    data = compose(raw,info,controls,getattr(reader,'miniswhite',False),gray)
                    if tile_filter is not None:
                        data = apply_post_filter(data,tile_filter)
                    planes.append((x,y,data))
                progress(min(99,100*(index+1)//max(1,y1-y0)),f'高清截图：读取源第 {level} 层')
            return sx,sy,planes
        def accepted(detail):
            if not self.isVisible():
                return
            current = view.viewportTransform()
            if (main.reader is not reader or tuple(main.lut) != controls or main.gray_index != gray
                    or main.base.background_strength != strength or main.base.post_filter is not tile_filter):
                main._show_error('生成期间切片或通道发生变化，请重新截图。')
                return
            if view.viewport().size() != size:
                now = view.viewport().size()
                main._show_error(f'生成期间窗口尺寸由 {size.width()}×{size.height()} 变为 {now.width()}×{now.height()}，请重新截图。')
                return
            if current != request_transform:
                main._show_error('生成期间视野发生变化，请重新截图。')
                return
            self.last_capture_level = level
            output(detail)
        main._submit(work,accepted)

    def copy(self):
        def deliver(frame):
            QApplication.clipboard().setImage(frame)
            self.main.statusBar().showMessage('截图已复制。',4000)
        self._render(deliver)

    def save(self):
        path,kind = QFileDialog.getSaveFileName(self,'保存视野截图','viewport.png',
                                                'PNG (*.png);;TIFF (*.tiff *.tif);;JPEG (*.jpg *.jpeg)')
        if not path:
            return
        def deliver(frame):
            target = path
            suffix = Path(path).suffix.casefold()
            if suffix not in {'.png','.jpg','.jpeg','.tif','.tiff'}:
                target += '.tiff' if kind.startswith('TIFF') else '.jpg' if kind.startswith('JPEG') else '.png'
                suffix = Path(target).suffix
            image = frame.convertToFormat(frame.Format.Format_RGB888)
            buffer = np.frombuffer(image.constBits(),np.uint8).reshape(image.height(),image.bytesPerLine())
            rgb = buffer[:,:image.width()*3].reshape(image.height(),image.width(),3)
            kwargs = {'compression':'tiff_lzw'} if suffix in {'.tiff','.tif'} else {'quality':95} if suffix in {'.jpg','.jpeg'} else {}
            dpi = round(frame.dotsPerMeterX()*.0254)
            Image.fromarray(rgb).save(target,dpi=(dpi,dpi),**kwargs)
        self._render(deliver)


def thumbnail(reader,size=160):
    """Use a small rectangle at a suitable source level, never full-resolution data."""
    x,y,w,h = getattr(reader,'content_bounds',(0,0,*reader.info.sizes[0]))
    level = min(range(len(reader.info.scales)),key=lambda i: abs(max(w/reader.info.scales[i][0],
                                                                  h/reader.info.scales[i][1])-size))
    sx,sy = reader.info.scales[level]
    width,height = reader.info.sizes[level]
    left,top=min(width-1,floor(x/sx)),min(height-1,floor(y/sy))
    right,bottom=min(width,ceil((x+w)/sx)),min(height,ceil((y+h)/sy))
    if (right-left)*(bottom-top) > 400_000:
        return None
    raw=reader.read_region(level,left,top,right-left,bottom-top)
    return compose(raw,reader.info,opening_display(reader),getattr(reader,'miniswhite',False))


class SlideBrowser(QDialog):
    def __init__(self,main,folder):
        super().__init__(main)
        self.setWindowTitle(f'切片缩略图 · {folder.name}')
        self.resize(670,490)
        self.main = main
        self.task = None
        self.path = None
        root = QVBoxLayout(self)
        self.list = QListWidget(self)
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        from PySide6.QtCore import QSize

        self.list.setIconSize(QSize(124,100))
        self.list.setGridSize(QSize(150,135))
        self.list.setWordWrap(True)
        self.list.setMovement(QListWidget.Movement.Static)
        paths = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.casefold() in
                        {'.mrxs','.svs','.ndpi','.tif','.tiff','.png','.jpg','.jpeg'}),key=lambda p:p.name.casefold())
        self.paths = paths[:200]
        for path in self.paths:
            item = QListWidgetItem(path.name,self.list)
            item.setToolTip(path.name)
        root.addWidget(self.list)
        root.addWidget(QLabel(f'{len(self.paths)} 张 · 先生成前 48 张预览；双击可打开切片。',self))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open|QDialogButtonBox.StandardButton.Cancel,self)
        buttons.accepted.connect(self.accept_selected)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.list.itemDoubleClicked.connect(self.accept_selected)
        self.finished.connect(self._stop)
        self._populate()

    def _populate(self):
        paths = tuple(self.paths[:48])
        def work(cancel,_progress):
            imgs = []
            for i,path in enumerate(paths):
                if cancel.is_set():
                    break
                try:
                    with open_slide(path) as reader:
                        raster = thumbnail(reader)
                        if raster is not None:
                            pic = Image.fromarray(raster)
                            pic.thumbnail((124,100))
                            imgs.append((i,np.array(pic)))
                except (ValueError,RuntimeError,OSError):
                    continue
            return imgs
        task = CancellableTask(work)
        self.task = task
        task.signals.result.connect(self._show_images)
        task.signals.finished.connect(lambda: self._done(task))
        self.main.runner.pool.start(task)

    def _done(self,task):
        if self.task is task:
            self.task = None

    def _show_images(self,images):
        if self.task is not None:
            for i,raster in images:
                self.list.item(i).setIcon(QIcon(pixmap(raster)))

    def accept_selected(self,*_):
        i = self.list.currentRow()
        if 0 <= i < len(self.paths):
            self.path = self.paths[i]
            self.accept()

    def _stop(self,*_):
        retire_task(self.task)
        self.task = None


class OrientationDialog(QDialog):
    def __init__(self,main):
        super().__init__(main,Qt.WindowType.Tool)
        self.setWindowTitle('翻转与旋转')
        self.main = main
        form = QFormLayout(self)
        self.pin = QCheckBox('固定浮窗（Pin）',self)
        self.pin.setChecked(main.preferences.value('orientation-pinned',True,type=bool))
        self.pin.toggled.connect(lambda enabled: main.preferences.setValue('orientation-pinned',enabled))
        form.addRow(self.pin)
        self.x = QCheckBox('水平翻转',self)
        self.y = QCheckBox('垂直翻转',self)
        for box,checked in ((self.x,main.view.flip_x),(self.y,main.view.flip_y)):
            box.setChecked(checked)
            box.toggled.connect(self.apply)
            box.clicked.connect(self.maybe_close)
            form.addRow(box)
        self.angle = QSlider(Qt.Orientation.Horizontal,self)
        self.angle.setRange(0,360)
        self.angle.setValue(round(main.view.angle))
        self.number = QSpinBox(self)
        self.number.setRange(0,360)
        self.number.setSuffix('°')
        self.number.setValue(self.angle.value())
        self.angle.valueChanged.connect(self.number.setValue)
        self.number.valueChanged.connect(self.angle.setValue)
        self.number.valueChanged.connect(self.apply)
        self.angle.sliderReleased.connect(self.maybe_close)
        self.number.editingFinished.connect(self.maybe_close)
        row = QHBoxLayout()
        row.addWidget(self.angle,1)
        row.addWidget(self.number)
        form.addRow('旋转',row)
        reset = QPushButton('复位旋转和翻转',self)
        reset.clicked.connect(self.reset)
        form.addRow(reset)
        main.view.camera_changed.connect(self.sync)

    def apply(self,*_):
        self.main.view.set_camera(angle=self.number.value(),flips=(self.x.isChecked(),self.y.isChecked()))

    def sync(self):
        view = self.main.view
        with QSignalBlocker(self.x), QSignalBlocker(self.y), QSignalBlocker(self.angle), QSignalBlocker(self.number):
            self.x.setChecked(view.flip_x)
            self.y.setChecked(view.flip_y)
            self.angle.setValue(round(view.angle))
            self.number.setValue(round(view.angle))

    def reset(self):
        self.x.setChecked(False)
        self.y.setChecked(False)
        self.number.setValue(0)
        self.maybe_close()

    def maybe_close(self):
        if not self.pin.isChecked():
            self.close()


def slide_associations(path):
    """Use scanner-designated auxiliary pages, never a main pyramid image."""
    if path.suffix.casefold() not in {'.mrxs','.svs','.ndpi'}:
        return {}
    if path.suffix.casefold() == '.svs':
        from spatial_protein_app.wsi.svs_fl_reader import NotFluorescenceSvs, SvsFluorescenceReader

        try:
            with SvsFluorescenceReader(path) as reader:
                return reader.associated_images()
        except NotFluorescenceSvs:
            pass
    from openslide import OpenSlideError, lowlevel

    try:
        slide = lowlevel.open(str(path))
    except OpenSlideError:
        return {}
    try:
        result = {}
        for name in lowlevel.get_associated_image_names(slide):
            key = name.casefold()
            if key not in {'label','macro','thumbnail'}:
                continue
            try:
                w,h = lowlevel.get_associated_image_dimensions(slide,name)
                if 0 < w*h <= 8_000_000:
                    result[key] = lowlevel.read_associated_image(slide,name)
            except OpenSlideError:
                break
        return result
    finally:
        lowlevel.close(slide)


def show_associations(main, summary, images):
    dialog = QDialog(main,Qt.WindowType.Tool)
    dialog.setWindowTitle('切片标签与宏观扫描预览')
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.resize(560,450)
    root = QVBoxLayout(dialog)
    tabs = QTabWidget(dialog)
    root.addWidget(tabs,1)
    originals = []
    for key,title in (('label','标签'),('macro','宏观扫描'),('thumbnail','嵌入缩略图')):
        if key not in images:
            continue
        label = QLabel(tabs)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tabs.addTab(label,title)
        originals.append([key,label,images[key]])
    details = QLabel('无内嵌标签时，以下仅为元数据摘要。\n\n'+summary,tabs)
    details.setWordWrap(True)
    details.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    details.setTextFormat(Qt.TextFormat.PlainText)
    tabs.addTab(details,'元数据摘要')
    if 'label' not in images:
        tabs.setCurrentWidget(details)
    for _,label,source in originals:
        copy = source.copy()
        copy.thumbnail((512,355))
        label.setPixmap(pixmap(np.array(copy)))
    actions = QHBoxLayout()
    rotate = QPushButton('旋转标签 180°',dialog)
    save = QPushButton('保存预览图…',dialog)
    for button in (rotate,save):
        actions.addWidget(button)
    root.addLayout(actions)
    def refresh(i):
        save.setEnabled(i < len(originals))
        rotate.setEnabled(i < len(originals) and originals[i][0] == 'label')
    def flip():
        i = tabs.currentIndex()
        key,label,source = originals[i]
        source = source.transpose(Image.Transpose.ROTATE_180)
        originals[i] = [key,label,source]
        copy = source.copy()
        copy.thumbnail((512,355))
        label.setPixmap(pixmap(np.array(copy)))
    def export():
        i = tabs.currentIndex()
        if i < len(originals):
            name,_ = QFileDialog.getSaveFileName(dialog,'保存内嵌预览',originals[i][0]+'.png','PNG (*.png)')
            if name:
                try:
                    originals[i][2].save(name,'PNG')
                except OSError as error:
                    main._show_error(str(error))
    rotate.clicked.connect(flip)
    save.clicked.connect(export)
    tabs.currentChanged.connect(refresh)
    refresh(tabs.currentIndex())
    dialog.show()
    return dialog
