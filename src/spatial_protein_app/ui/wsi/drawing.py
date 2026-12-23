"""Route Qt input to WSI annotation gestures without changing camera modes."""

from PySide6.QtCore import QObject, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainterPath, QPen
from PySide6.QtWidgets import QInputDialog

from spatial_protein_app.ui.wsi.linear_measurement import measurement_segment, paint_measurement
from spatial_protein_app.ui.wsi_layers import annotation_path, polygon_path
from spatial_protein_app.wsi.drawing_tools import annotation_arrow, brush_area, ellipse, fixed_area, polygon_outline, rectangle
from spatial_protein_app.wsi.extensions import LINEAR_MEASUREMENT

TOOLS = ('rectangle','circle',LINEAR_MEASUREMENT,'polygon','pen','lasso','arrow','fixed','target','grid')


class DrawingController(QObject):
    tool_changed = Signal(object)

    def __init__(self,main):
        super().__init__(main)
        self.main,self.view,self.state = main,main.view,main.annotation_state
        self.tool = None
        self.points = []
        self.pointer = None
        self.modifiers = Qt.KeyboardModifier.NoModifier
        self.keep_active = False
        self.brush_um = 20.
        self.fixed_shape = 'rectangle'
        self.target_power = 20
        self.tma_mm = 1.5
        self.erasing = None
        self.erase_requested = False
        self.preview = None
        self.hover_key = None
        self.linear_press = None
        self.linear_pending = False
        self.active_path_key = None
        self.active_path = None
        self.view.drawing = self

    def choose(self,tool):
        if tool is not None and (self.main.reader is None or not self.view.coordinates.calibrated):
            self.main._show_error('绘图前请打开切片，并校准微米/像素。')
            self.tool_changed.emit(self.tool)
            return
        if tool is not None:
            if self.main.tma is not None:
                self.main.tma.end_preview()
            self.view.set_mode('pan')
        self.tool = tool
        self.cancel()
        self.view.setDragMode(self.view.DragMode.NoDrag if tool else self.view.DragMode.ScrollHandDrag)
        self.view.viewport().setCursor(Qt.CursorShape.CrossCursor if tool else Qt.CursorShape.OpenHandCursor)
        self.tool_changed.emit(tool)

    def leave_tool(self):
        if self.tool is not None:
            self.choose(None)

    def cancel(self):
        self.points.clear()
        self.pointer = self.erasing = self.preview = self.hover_key = None
        self.linear_press = None
        self.linear_pending = False
        self.erase_requested = False
        self.view.viewport().update()

    def physical(self,pos):
        point = (self.view.viewportTransform().inverted()[0].map(pos) if self.tool == LINEAR_MEASUREMENT
                 else self.view.mapToScene(pos.toPoint()))
        return self.view.coordinates.pixel_to_um(point.x(),point.y())

    def _near_start(self,pos):
        start = self.view.mapFromScene(QPointF(*self.view.coordinates.um_to_pixel(*self.points[0])))
        return (start-pos.toPoint()).manhattanLength() <= 9

    def press(self,event):
        if self.main.tma is not None and self.main.tma.press(event):
            return True
        if self.tool is None or event.button() != Qt.MouseButton.LeftButton:
            return False
        p = self.physical(event.position())
        self.pointer,self.modifiers = p,event.modifiers()
        if self.tool == LINEAR_MEASUREMENT:
            self.linear_press = event.position()
            if not self.linear_pending:
                self.points = [p]
        elif self.tool == 'polygon':
            if len(self.points) >= 3 and self._near_start(event.position()):
                self.finish(polygon_outline(self.points))
                return True
            if not self.points or self.points[-1] != p:
                self.points.append(p)
        else:
            self.points = [p]
            self.erase_requested = self.tool == 'pen' and self.has_alt
            if self.erase_requested:
                self.erasing = self.main.annotation_dock.key()
                selected = self.state.records.get(self.erasing)
                if selected is None or selected.area_um2 <= 0:
                    self.erasing = self.state.active_analysis_annotation_id or self.state.hit(*p)
                if self.erasing is None:
                    self.main._show_error('橡皮擦需要先选择一个面标注。')
        self.rebuild_preview()
        return True

    @property
    def has_alt(self):
        return bool(self.modifiers & Qt.KeyboardModifier.AltModifier)

    def move(self,event):
        if self.main.tma is not None and self.main.tma.drag(event):
            return True
        if self.tool is None:
            if self.main.annotation_dock.isVisible() and self.main.reader and self.view.coordinates.calibrated:
                hit = self.state.hit(*self.physical(event.position()))
                if hit != self.hover_key:
                    self.hover_key = hit
                    self.main.annotation_dock.show_stats(hit or self.main.annotation_dock.key())
            return False
        self.pointer,self.modifiers = self.physical(event.position()),event.modifiers()
        if self.points and self.tool in ('lasso','pen') and self.points[-1] != self.pointer:
            # Bound interactive preview cost without losing the full slide coordinates.
            if len(self.points) < 12000:
                self.points.append(self.pointer)
            else:
                self.points[-1] = self.pointer
        self.rebuild_preview()
        return True

    def geometry(self):
        if not self.points or self.pointer is None:
            return None
        if self.tool == 'rectangle':
            return rectangle(self.points[0],self.pointer,square=bool(self.modifiers & Qt.KeyboardModifier.ShiftModifier))
        if self.tool == 'circle':
            return ellipse(self.points[0],self.pointer,free_aspect=self.has_alt)
        if self.tool == 'pen':
            return brush_area(self.points,self.brush_um)
        if self.tool == 'lasso':
            co = self.view.coordinates
            return polygon_outline(self.points,tolerance_um=.5*min(co.x_um,co.y_um))
        if self.tool == 'arrow':
            return annotation_arrow(self.points[0],self.pointer)
        if self.tool == LINEAR_MEASUREMENT:
            return measurement_segment(self.points[0],self.pointer,
                                       snap=bool(self.modifiers & Qt.KeyboardModifier.ShiftModifier))
        options = self.main.annotation_options
        if self.tool == 'fixed':
            return (fixed_area(self.pointer,options.width,options.height) if self.fixed_shape == 'rectangle'
                    else fixed_area(self.pointer,options.diameter))
        if self.tool == 'target':
            return fixed_area(self.pointer,options.fov20 if self.target_power == 20 else options.fov40)
        if self.tool == 'grid':
            return fixed_area(self.pointer,self.tma_mm*1000)
        return None

    def release(self,event):
        if self.main.tma is not None and self.main.tma.drag(event,finish=True):
            return True
        if self.tool is None or event.button() != Qt.MouseButton.LeftButton:
            return False
        if self.tool == 'polygon' or not self.points:
            return True
        self.pointer,self.modifiers = self.physical(event.position()),event.modifiers()
        if self.tool == LINEAR_MEASUREMENT:
            if self.linear_press is None:
                return True
            moved = (event.position()-self.linear_press).manhattanLength() > 3
            self.linear_press = None
            if not self.linear_pending and not moved:
                self.linear_pending = True
                self.rebuild_preview()
            else:
                segment = self.geometry()
                if segment is not None:
                    self.finish(segment)
            return True
        if self.tool in ('lasso','pen') and self.points[-1] != self.pointer:
            self.points.append(self.pointer)
        self.finish(self.geometry())
        return True

    def double_click(self,event):
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        if self.tool == 'polygon':
            point = self.physical(event.position())
            if not self.points or self.points[-1] != point:
                self.points.append(point)
            self.finish(polygon_outline(self.points))
            return True
        if self.tool is not None:
            return True
        if (self.view.mode == 'pan' and self.view.overlay_drag is None and self.main.reader
                and self.view.coordinates.calibrated):
            key = self.state.hit_line(event.position()) or self.state.hit(*self.physical(event.position()))
            if key:
                self.state.activate(key)
                self.main.annotation_dock.select_record(key)
                return True
        return False

    def key(self,event):
        key = event.key()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if key == Qt.Key.Key_A:
                self.main.annotation_dock.show()
                self.main.annotation_dock.check_matches(True)
                return True
            if key in (Qt.Key.Key_Z,Qt.Key.Key_Y):
                self.cancel()
                (self.state.undo if key == Qt.Key.Key_Z else self.state.redo)()
                return True
        if self.tool is None:
            return False
        if key == Qt.Key.Key_Escape:
            self.leave_tool()
            return True
        if self.tool == 'polygon' and key == Qt.Key.Key_Backspace:
            if self.points:
                self.points.pop()
                self.rebuild_preview()
            return True
        return False

    def finish(self,geometry):
        if geometry is None:
            self.cancel()
            self.main._show_error('轮廓没有形成有效面积，请重新绘制。')
            return
        key = None
        if self.erase_requested:
            if self.erasing is not None:
                self.state.erase(self.erasing,geometry)
        else:
            if self.tool == 'grid':
                name = self.state.next_name(self.main.annotation_options.tma_prefix or 'TMA [NUM]')
                key = self.state.add_drawn(geometry,role='TMA',name=name,kind='tma_core')
            elif self.tool == 'arrow':
                title = self.state.next_name('Arrow [NUM]')
                text,ok = QInputDialog.getText(self.main,'箭头注释','注释短文（可留空）',text=title)
                if ok:
                    key = self.state.add_drawn(geometry,name=title,note=text.strip(),kind='arrow')
            else:
                kind = {'fixed':f'fixed_{self.fixed_shape}','target':f'fov_{self.target_power}x',
                        LINEAR_MEASUREMENT:LINEAR_MEASUREMENT}.get(self.tool,'')
                key = self.state.add_drawn(geometry,kind=kind)
        linear = self.tool == LINEAR_MEASUREMENT
        self.cancel()
        if not self.keep_active:
            self.leave_tool()
        if key is not None:
            self.main.annotation_dock.select_record(key)
            self.main.statusBar().showMessage('已保存线性测距标注。' if linear else
                                             '已新建箭头注释。' if geometry.area == 0 else
                                             '已新建标注。回到浏览态后双击可锁定分析范围。',4500)

    def rebuild_preview(self):
        if self.tool == 'pen' and len(self.points) > 120:
            self.preview = brush_area([*self.points[::max(2,len(self.points)//120)],self.points[-1]],self.brush_um)
        elif self.tool not in ('lasso','polygon'):
            self.preview = self.geometry()
        else:
            self.preview = None
        self.view.viewport().update()

    def paint(self,painter):
        if self.main.tma is not None:
            self.main.tma.paint(painter)
        active = self.state.active_roi
        if active is not None and self.main.region_group.isVisible():
            # Keep the locked border legible above opaque or reordered raster layers.
            painter.save()
            yellow = QPen(QColor('#FFD600'),3.)
            yellow.setCosmetic(True)
            painter.setPen(yellow)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            key = (id(active.geometry),self.view.coordinates)
            if self.active_path_key != key:
                self.active_path_key = key
                self.active_path = polygon_path(active.geometry,self.view.coordinates)
            painter.drawPath(self.active_path)
            painter.restore()
        else:
            self.active_path_key = self.active_path = None
        if not self.points or self.tool == LINEAR_MEASUREMENT:
            return
        path = QPainterPath()
        if self.preview is not None:
            path = annotation_path(self.preview,self.view.coordinates,'arrow' if self.tool == 'arrow' else '')
        elif self.tool in ('polygon','lasso'):
            co = self.view.coordinates
            path.moveTo(*co.um_to_pixel(*self.points[0]))
            for point in self.points[1:]:
                path.lineTo(*co.um_to_pixel(*point))
            if self.pointer is not None:
                path.lineTo(*co.um_to_pixel(*self.pointer))
        painter.save()
        color = QColor('#FFF09A' if self.erase_requested else '#FF3B30')
        pen = QPen(color,1.8,Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        color.setAlphaF(.13)
        painter.setBrush(color)
        painter.drawPath(path)
        painter.restore()

    def paint_screen(self,painter):
        if self.tool == LINEAR_MEASUREMENT and self.preview is not None:
            paint_measurement(painter,self.view,self.preview,self.main.annotation_options.stroke,preview=True)
