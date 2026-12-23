"""CaseViewer-style manual counter and isolated gesture routing for the left pane."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsItem,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRubberBand,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)
from scipy.spatial import cKDTree
from shapely.geometry import box

from spatial_protein_app.ui.wsi_layers import physical_project
from spatial_protein_app.wsi.extensions import PointMarkerCategory
from spatial_protein_app.wsi.marker_counter import MarkerCounterManager
from spatial_protein_app.wsi.project_io import csv_literal, load_markers, save_markers

LEFT = Qt.MouseButton.LeftButton
RIGHT = Qt.MouseButton.RightButton


def button(parent,layout,text,action,tip=''):
    item = QPushButton(text,parent)
    item.setToolTip(tip or text)
    item.clicked.connect(action)
    layout.addWidget(item)
    return item


class MarkerItem(QGraphicsItem):
    """A single scene item with an index in physical coordinates."""

    def __init__(self,panel,group):
        super().__init__(group)
        self.panel = panel
        self.bounds = QRectF()
        self.entries = ()
        self.xy = np.empty((0,2))
        self.tree = cKDTree(self.xy)
        self.radius = 0.
        self.setFlag(self.GraphicsItemFlag.ItemUsesExtendedStyleOption)

    def boundingRect(self):
        return self.bounds

    def reload(self):
        self.prepareGeometryChange()
        self.entries = tuple(self.panel.manager.records.values())
        self.xy = np.array([(r.x_um,r.y_um) for r in self.entries],dtype=float).reshape(-1,2)
        self.tree = cKDTree(self.xy)
        self.radius = max((r.category.diameter_um/2 for r in self.entries),default=0.)
        self.bounds = self.panel.extent().adjusted(-self.radius,-self.radius,self.radius,self.radius)
        self.update()

    def indices(self, rect):
        if not len(self.entries) or rect.isEmpty():
            return []
        lo = self.xy.min(axis=0) if len(self.xy) < 2 else self.tree.mins
        hi = self.tree.maxes
        x0,y0 = max(rect.left(),lo[0]),max(rect.top(),lo[1])
        x1,y1 = min(rect.right(),hi[0]),min(rect.bottom(),hi[1])
        if x1 < x0 or y1 < y0:
            return []
        ids = np.asarray(self.tree.query_ball_point(((x0+x1)/2,(y0+y1)/2),np.hypot(x1-x0,y1-y0)/2+1e-9),dtype=np.intp)
        points = self.xy[ids]
        return ids[(points[:,0] >= x0)&(points[:,0] <= x1)&(points[:,1] >= y0)&(points[:,1] <= y1)]

    def paint(self,painter,option,_widget=None):
        view = self.panel.view
        rect = self.mapFromScene(view.mapToScene(view.viewport().rect())).boundingRect()
        visible = rect.intersected(option.exposedRect).adjusted(-self.radius,-self.radius,self.radius,self.radius)
        paths = defaultdict(QPainterPath)
        for i in self.indices(visible):
            r = self.entries[i]
            xy = self.panel.preview if r.marker_id == self.panel.drag_id and self.panel.preview is not None else (r.x_um,r.y_um)
            rad = r.category.diameter_um/2
            paths[r.category,r.marker_id in self.panel.selection].addEllipse(QPointF(*xy),rad,rad)
        for (category,selected),path in paths.items():
            path.setFillRule(Qt.FillRule.WindingFill)
            color = QColor(category.color)
            pen = QPen(QColor('#F2FAFF') if selected else color,category.line_width_px)
            pen.setCosmetic(True)
            painter.setPen(pen if selected or not category.filled else Qt.PenStyle.NoPen)
            painter.setBrush(color if category.filled else Qt.BrushStyle.NoBrush)
            painter.drawPath(path)


class MarkerCounterPanel(QFrame):
    changed = Signal()

    def __init__(self,main):
        super().__init__(main.view.viewport())
        self.main,self.view = main,main.view
        self.manager = MarkerCounterManager()
        self.view.marker_counter = self
        self.active = self.mode = self.drag_id = self.preview = self.origin = None
        self.selection = set()
        self.offset = 0
        self.stats = None
        self.group = main._group(30)
        self.item = MarkerItem(self,self.group)
        self.band = QRubberBand(QRubberBand.Shape.Rectangle,self.view.viewport())
        self.setAcceptDrops(True)
        self.setObjectName('markerCounterStrip')
        self.setStyleSheet('QFrame#markerCounterStrip{background:#252931;border:1px solid #738092;border-radius:5px;}')
        root = QVBoxLayout(self)
        root.setContentsMargins(4,4,4,4)
        root.setSpacing(3)
        button(self,root,'×',self.hide,'关闭单点计数')
        button(self,root,'☷',self.manage,'Marker Categories · 类别管理')
        self.up = button(self,root,'▴',lambda:self.scroll_categories(-1),'上一类别')
        self.shortcuts = []
        for i in range(4):
            shortcut = button(self,root,'●',lambda _=False,i=i:self.select_visible(i))
            shortcut.setCheckable(True)
            self.shortcuts.append(shortcut)
        self.down = button(self,root,'▾',lambda:self.scroll_categories(1),'下一类别')
        self.edit = button(self,root,'⌖',lambda:self.set_mode('edit'),'编辑／框选')
        self.erase = button(self,root,'◇',lambda:self.set_mode('erase'),'橡皮擦')
        for action in (self.edit,self.erase):
            action.setCheckable(True)
        button(self,root,'Σ',self.statistics,'Marker Statistics · 单点计数统计')
        self.setFixedWidth(43)
        self.anchor()
        self.hide()

    def anchor(self):
        # QGraphicsView scrolls viewport children along with its canvas.
        # This tool strip belongs to the viewport, not to the slide.
        self.move(9,60)

    def extent(self):
        reader = self.main.reader
        if reader is None:
            return QRectF()
        w,h = self.view.coordinates.pixel_to_um(*reader.info.sizes[0])
        return QRectF(0,0,w,h)

    def reset(self,slide_id):
        if self.stats is not None:
            self.stats.close()
        self.hide()
        self.active,self.offset = None,0
        self.set_mode(None)
        self.manager = MarkerCounterManager(slide_id)
        self.refresh(notify=False)

    def refresh(self,*,notify=True):
        self.selection.intersection_update(self.manager.records)
        if self.active not in self.manager.used:
            self.active = None
            if self.mode == 'mark':
                self.set_mode(None)
        self.offset = min(self.offset,max(0,len(self.manager.used)-4))
        self.up.setEnabled(self.offset > 0)
        self.down.setEnabled(self.offset+4 < len(self.manager.used))
        for i,b in enumerate(self.shortcuts):
            idx = self.offset+i
            b.setVisible(idx < len(self.manager.used))
            if idx < len(self.manager.used):
                key = self.manager.used[idx]
                cat = self.manager.categories[key]
                b.setChecked(self.mode == 'mark' and key == self.active)
                b.setText('●' if cat.filled else '○')
                b.setStyleSheet(f'color:{cat.color};font-size:17px;')
                b.setToolTip(cat.name)
        self.reproject()
        self.changed.emit()
        if notify and self.main.marker_scope is not None:
            self.main.clear_marker_analysis()

    def reproject(self):
        self.group.setVisible(self.view.coordinates.calibrated)
        physical_project(self.group,self.view.coordinates)
        self.item.reload()

    def toggle(self):
        if self.main.reader is None or not self.view.coordinates.calibrated:
            self.main._show_error('请先打开并校准切片，再使用单点计数。')
            return
        if self.isVisible():
            self.hide()
        else:
            self.refresh(notify=False)
            self.anchor()
            self.show()
            self.raise_()

    def hideEvent(self,event):
        self.set_mode(None)
        super().hideEvent(event)

    def set_mode(self,mode):
        self.origin = self.drag_id = self.preview = None
        self.band.hide()
        if mode is not None:
            previous = self.mode
            self.mode = None
            self.view.set_mode('pan')
            if previous == mode and mode != 'mark':
                mode = None
        self.mode = mode
        self.edit.setChecked(mode == 'edit')
        self.erase.setChecked(mode == 'erase')
        for b,key in zip(self.shortcuts,self.manager.used[self.offset:],strict=False):
            b.setChecked(mode == 'mark' and key == self.active)
        if mode is not None:
            self.view.setDragMode(self.view.DragMode.NoDrag)
            self.view.viewport().setCursor(Qt.CursorShape.CrossCursor)
            self.view.setFocus()
        elif self.view.mode == 'pan' and (self.view.drawing is None or self.view.drawing.tool is None):
            self.view.setDragMode(self.view.DragMode.ScrollHandDrag)
            self.view.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
        self.item.update()

    def scroll_categories(self,delta):
        self.offset = max(0,self.offset+delta)
        self.refresh(notify=False)

    def select_visible(self,index):
        self.active = self.manager.used[self.offset+index]
        self.set_mode('mark')

    def physical(self,pos):
        p = self.view.mapToScene(pos)
        return self.view.coordinates.pixel_to_um(p.x(),p.y())

    def hit(self,pos):
        x,y = self.physical(pos)
        a,b = self.physical(pos+type(pos)(10,10))
        c,d = self.physical(pos+type(pos)(10,-10))
        rx,ry = max(abs(a-x),abs(c-x)),max(abs(b-y),abs(d-y))
        near = QRectF(x-rx-self.item.radius,y-ry-self.item.radius,2*(rx+self.item.radius),2*(ry+self.item.radius))
        candidates = []
        for i in self.item.indices(near):
            r = self.item.entries[i]
            s = self.view.mapFromScene(QPointF(*self.view.coordinates.um_to_pixel(r.x_um,r.y_um)))
            dist = (s.x()-pos.x())**2+(s.y()-pos.y())**2
            if dist <= 100 or (r.x_um-x)**2+(r.y_um-y)**2 <= (r.category.diameter_um/2)**2:
                candidates.append((dist,r.marker_id))
        return min(candidates)[1] if candidates else None

    def press(self,event):
        if self.mode is None or event.button() not in (LEFT,RIGHT):
            return False
        pos = event.position().toPoint()
        target = self.hit(pos)
        x,y = self.physical(pos)
        if self.mode == 'erase' or event.button() == RIGHT:
            if target:
                self.manager.delete([target])
                self.refresh()
        elif self.mode == 'mark':
            if self.active and self.extent().contains(QPointF(x,y)):
                try:
                    self.manager.add(self.active,x,y)
                    self.refresh()
                except ValueError as e:
                    self.main._show_error(str(e))
        else:
            self.origin = pos
            self.drag_id = target
            self.selection = {target} if target else set()
            self.item.update()
        return True

    def pointer_move(self,event):
        if self.mode != 'edit' or self.origin is None:
            return False
        pos = event.position().toPoint()
        if self.drag_id:
            self.preview = self.physical(pos)
            self.item.update()
        else:
            self.band.setGeometry(QRect(self.origin,pos).normalized())
            self.band.show()
        return True

    def release(self,event):
        if self.mode is None or event.button() not in (LEFT,RIGHT):
            return False
        if self.mode == 'edit' and self.origin is not None and event.button() == LEFT:
            pos = event.position().toPoint()
            if self.drag_id and pos != self.origin:
                bounds = self.extent()
                x,y = self.physical(pos)
                self.manager.move(self.drag_id,min(max(x,0),bounds.width()),min(max(y,0),bounds.height()))
                self.refresh()
            elif not self.drag_id and self.origin != pos:
                rect = QRect(self.origin,pos).normalized()
                scene = self.view.mapToScene(rect)
                physical = self.item.mapFromScene(scene).boundingRect()
                self.selection = {r.marker_id for i in self.item.indices(physical)
                                  if rect.contains(self.view.mapFromScene(QPointF(*self.view.coordinates.um_to_pixel(
                                      (r := self.item.entries[i]).x_um,r.y_um))))}
            self.origin = self.drag_id = self.preview = None
            self.band.hide()
            self.item.update()
        return True

    def key(self,event):
        if self.mode is None:
            return False
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.set_mode(None)
        elif key in (Qt.Key.Key_Z,Qt.Key.Key_Y) and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if self.manager.history(key == Qt.Key.Key_Y):
                self.refresh()
        elif key in (Qt.Key.Key_Delete,Qt.Key.Key_Backspace) and self.mode == 'edit':
            self.manager.delete(self.selection)
            self.refresh()
        else:
            return False
        return True

    def manage(self):
        dialog = CategoryManager(self)
        dialog.exec()
        dialog.deleteLater()

    def statistics(self):
        if self.stats is None:
            self.stats = MarkerStatistics(self)
        self.stats.show()
        self.stats.update_scopes()
        self.stats.raise_()

    def import_path(self,path):
        candidate = load_markers(path,self.manager.slide_id)
        if not all(self.extent().contains(QPointF(r.x_um,r.y_um)) for r in candidate.records.values()):
            raise ValueError('文件包含切片范围外的点位。')
        if self.manager.records and QMessageBox.question(self,'导入点位','替换当前切片上的手动点位？') != QMessageBox.StandardButton.Yes:
            return
        self.manager = candidate
        self.refresh()

    def dragEnterEvent(self,event):
        urls = event.mimeData().urls()
        if self.main.reader is not None and len(urls) == 1 and urls[0].isLocalFile() and urls[0].toLocalFile().lower().endswith('.json'):
            event.acceptProposedAction()

    def dropEvent(self,event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            try:
                self.import_path(Path(urls[0].toLocalFile()))
                event.acceptProposedAction()
            except (OSError,ValueError) as error:
                self.main._show_error(str(error))


class CategoryManager(QDialog):
    def __init__(self,panel):
        super().__init__(panel.main)
        self.panel = panel
        self.setWindowTitle('Marker Categories · 类别管理')
        root = QVBoxLayout(self)
        root.addWidget(QLabel('Used Categories · 当前启用',self))
        self.used = QListWidget(self)
        root.addWidget(self.used)
        actions = QHBoxLayout()
        root.addLayout(actions)
        button(self,actions,'↑ 启用',lambda:self.move_category(True))
        button(self,actions,'↓ 移出',lambda:self.move_category(False))
        button(self,actions,'+ 新建',lambda:self.options(None))
        button(self,actions,'编辑',lambda:self.options(self.current()))
        button(self,actions,'删除…',self.delete_category)
        root.addWidget(QLabel('Available Categories · 可用类别库',self))
        self.available = QListWidget(self)
        root.addWidget(self.available)
        self.last = self.used
        for w in (self.used,self.available):
            w.itemClicked.connect(lambda _,w=w:setattr(self,'last',w))
            w.itemDoubleClicked.connect(lambda item:self.options(item.data(Qt.ItemDataRole.UserRole)))
        self.resize(470,350)
        self.rebuild()

    def current(self):
        item = self.last.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def rebuild(self):
        manager = self.panel.manager
        for widget,keys in ((self.used,manager.used),(self.available,manager.categories)):
            widget.clear()
            for key in keys:
                cat = manager.categories[key]
                row = QListWidgetItem(('● ' if cat.filled else '○ ')+cat.name,widget)
                row.setForeground(QColor(cat.color))
                row.setData(Qt.ItemDataRole.UserRole,key)

    def move_category(self,enabled):
        item = (self.available if enabled else self.used).currentItem()
        if item is not None:
            self.panel.manager.set_used(item.data(Qt.ItemDataRole.UserRole),enabled)
            self.panel.refresh()
            self.rebuild()

    def delete_category(self):
        key = self.current()
        if key and QMessageBox.question(self,'删除类别','删除此类别和它的全部点位？可撤销。') == QMessageBox.StandardButton.Yes:
            self.panel.manager.delete_category(key)
            self.panel.refresh()
            self.rebuild()

    def options(self,key):
        manager = self.panel.manager
        original = manager.categories.get(key)
        dialog = QDialog(self)
        dialog.setWindowTitle('Category Options · 类别设置')
        root = QFormLayout(dialog)
        name = QLineEdit(original.name if original else '',dialog)
        name.setMaxLength(120)
        root.addRow('名称',name)
        color = QPushButton(original.color if original else '#FF2D2D',dialog)
        def choose():
            value = QColorDialog.getColor(QColor(color.text()),dialog)
            if value.isValid():
                color.setText(value.name())
        color.clicked.connect(choose)
        root.addRow('颜色（调色板 / RGB）',color)
        style = QComboBox(dialog)
        style.addItems(['实心 · Filled','空心 · Outline'])
        style.setCurrentIndex(1 if original and not original.filled else 0)
        root.addRow('点形',style)
        diameter = self.panel.main._spin(.1,10000,original.diameter_um if original else 6.,2,' µm')
        width = self.panel.main._spin(.2,30,original.line_width_px if original else 2.,1,' px')
        root.addRow('物理直径',diameter)
        root.addRow('线宽',width)
        used = QCheckBox('Add to Used · 加入启用类别',dialog)
        used.setChecked(key is None or key in manager.used)
        root.addRow(used)
        feedback = QLabel(dialog)
        root.addRow(feedback)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel,dialog)
        root.addRow(buttons)
        def save():
            try:
                manager.category(PointMarkerCategory(name.text(),color.text(),style.currentIndex()==0,
                                                     diameter.value(),width.value()),key=key,used=used.isChecked())
            except ValueError as e:
                feedback.setText(str(e))
            else:
                self.panel.refresh()
                self.rebuild()
                dialog.accept()
        buttons.accepted.connect(save)
        buttons.rejected.connect(dialog.reject)
        dialog.exec()
        dialog.deleteLater()


class MarkerStatistics(QDialog):
    def __init__(self,panel):
        super().__init__(panel.main,Qt.WindowType.Tool)
        self.panel = panel
        self.setWindowTitle('Σ Marker Statistics · 单点计数统计')
        root = QVBoxLayout(self)
        row = QHBoxLayout()
        root.addLayout(row)
        self.scope = QComboBox(self)
        row.addWidget(self.scope,1)
        self.units = QComboBox(self)
        self.units.addItems(['µm²','mm²'])
        row.addWidget(self.units)
        self.summary = QLabel(self)
        root.addWidget(self.summary)
        self.table = QTableWidget(0,4,self)
        self.table.setEditTriggers(self.table.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(self.table.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.table)
        for entries in ((('清除选中类别…',self.clear_category),('复制表格',self.copy_csv),('导出 CSV…',self.save_csv)),
                        (('导出 JSON…',self.export_json),('导入 JSON…',self.import_json),('送入五、六空间分析',self.send))):
            row = QHBoxLayout()
            root.addLayout(row)
            for title,action in entries:
                button(self,row,title,action)
        self.scope.currentIndexChanged.connect(self.refresh)
        self.units.currentIndexChanged.connect(self.refresh)
        panel.changed.connect(self.refresh)
        panel.main.annotation_state.changed.connect(self.update_scopes)
        self.resize(500,350)

    def showEvent(self,event):
        super().showEvent(event)
        self.update_scopes()

    def update_scopes(self):
        if not self.isVisible():
            return
        key = self.scope.currentData()
        self.scope.blockSignals(True)
        self.scope.clear()
        self.scope.addItem('全切片（图像矩形面积）',None)
        for r in self.panel.main.annotation_state.records.values():
            if r.area_um2 > 0:
                self.scope.addItem(f'{r.name}  ·  {r.annotation_id[:8]}',r.annotation_id)
        self.scope.setCurrentIndex(max(0,self.scope.findData(key)))
        self.scope.blockSignals(False)
        self.refresh()

    def geometry(self):
        key = self.scope.currentData()
        if key is not None:
            return self.panel.main.annotation_state.records[key].geometry
        bounds = self.panel.extent()
        return box(bounds.left(),bounds.top(),bounds.right(),bounds.bottom())

    def refresh(self):
        if not self.isVisible() or self.panel.main.reader is None:
            return
        unit = self.units.currentText()
        self.headers = ('类别','数量','相对占比 (%)',f'密度 (/{unit})')
        area,total,density,rows = self.panel.manager.statistics(self.geometry(),unit == 'mm²')
        self.result = rows
        self.summary.setText(f'ROI 面积 {area:.6g} {unit}    ·    总计 {total:,}    ·    总密度 {density:.6g} /{unit}')
        self.table.setHorizontalHeaderLabels(self.headers)
        self.table.setRowCount(len(rows))
        for i,(name,n,p,d) in enumerate(rows):
            for j,value in enumerate((name,str(n),f'{p:.4g}',f'{d:.8g}')):
                self.table.setItem(i,j,QTableWidgetItem(value))
        self.table.resizeColumnsToContents()

    def clear_category(self):
        row = self.table.currentRow()
        if row >= 0:
            name = self.result[row][0]
            if QMessageBox.question(self,'清除点位',f'清除当前范围内「{name}」的所有点位？可撤销。') == QMessageBox.StandardButton.Yes:
                self.panel.manager.delete(r.marker_id for r in self.panel.manager.within(self.geometry()) if r.category.name == name)
                self.panel.refresh()

    def copy_csv(self):
        rows = [self.headers,*self.result]
        from io import StringIO

        buffer = StringIO()
        csv.writer(buffer,delimiter='\t').writerows(tuple(map(csv_literal,r)) for r in rows)
        QApplication.clipboard().setText(buffer.getvalue())

    def file_action(self,caption,pattern,func,*,read=False):
        chooser = QFileDialog.getOpenFileName if read else QFileDialog.getSaveFileName
        name,_ = chooser(self,caption,'',pattern)
        if name:
            try:
                func(Path(name))
            except (OSError,ValueError) as e:
                QMessageBox.warning(self,caption,str(e))

    def save_csv(self):
        def save(path):
            with path.open('w',encoding='utf-8-sig',newline='') as stream:
                csv.writer(stream).writerows(tuple(map(csv_literal,r)) for r in [self.headers,*self.result])
        self.file_action('导出单点统计','CSV (*.csv)',save)

    def export_json(self):
        self.file_action('导出点位','JSON (*.json)',lambda path:save_markers(path,self.panel.manager))

    def import_json(self):
        self.file_action('导入点位','JSON (*.json)',self.panel.import_path,read=True)

    def send(self):
        try:
            self.panel.main.open_marker_analysis(self.geometry(),self.scope.currentText())
        except ValueError as e:
            QMessageBox.warning(self,'送入空间分析',str(e))
