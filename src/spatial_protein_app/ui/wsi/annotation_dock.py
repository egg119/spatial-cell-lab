"""Physical slide annotations and UUID-keyed batch operations."""

from dataclasses import replace
from math import pi
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QItemSelectionModel, QObject, QPointF, QRectF, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QGraphicsItemGroup,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from shapely import force_2d
from shapely.geometry import Point
from shapely.strtree import STRtree

from spatial_protein_app.models.dataset_scoping import MICROMETRE_UNITS
from spatial_protein_app.ui.wsi.drawing import TOOLS
from spatial_protein_app.ui.wsi.linear_measurement import label_rect, length_label, near_segment, paint_measurement, screen_points
from spatial_protein_app.ui.wsi.wheel_guard import install_wheel_guard
from spatial_protein_app.ui.wsi_chrome import icon
from spatial_protein_app.ui.wsi_layers import ROI_PALETTE, add_annotation, clear_group, physical_project
from spatial_protein_app.wsi.drawing_tools import merge_adjacent
from spatial_protein_app.wsi.extensions import ANNOTATION_ROLES, LINEAR_MEASUREMENT, AnnotationRecord, map_annotation_geometry
from spatial_protein_app.wsi.project_io import annotation_stats, export_annotation_file, export_annotation_stats, export_roi_assignments

DRAW_TOOLS = (
    ('rectangle','自由矩形'), ('circle','正圆'), (LINEAR_MEASUREMENT,'线性测距标注（持久保存至标注列表）'),
    ('polygon','不规则多边形'),
    ('pen','手绘画笔 / 折线'), ('lasso','自由套索 / 区域'), ('arrow','箭头注释'),
    ('fixed','固定尺寸矩形 / 圆'), ('target','20× / 40× 标准视野圈'), ('grid','TMA 快捷点位'),
)
DRAW_STROKE = '#FF3B30'
ACTIVE_STROKE = '#FFD600'
ROLE_COLORS = {**ROI_PALETTE,'normal':'#82CF7B','vessel':'#87BFFF','necrosis':'#C890FF','atlas':'#68D8D6'}
ROLE_LABELS = {
    'Tumor': '肿瘤实质区',
    'ECM': '间质细胞外基质区',
    'Tissue': '组织区域',
    'Stroma': '间质区',
    'Normal': '正常组织区',
    'Vessel': '血管组织',
    'Necrosis': '坏死病灶区',
    'TMA': 'TMA 组织芯',
    'Custom': '自定义',
    'Atlas': '脑图谱分区',
}


class AnnotationState(QObject):
    changed = Signal()
    active_analysis_roi_changed = Signal(object)

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.records = {}
        self.items = {}
        self.imported = set()
        self.dataset = None
        self.xy = None
        self.active_analysis_annotation_id = None
        self.role_colors = False
        self._last_scope = None
        self.undo_stack = []
        self.redo_stack = []
        self._last_edit_group = None

    def reset(self):
        self.set_records(())

    def set_records(self, records, *, dataset=None, imported=(), active=None):
        self.records = {r.annotation_id:r for r in records}
        self.imported = set(imported)
        self.dataset = dataset
        self.xy = self._points(dataset)
        self.active_analysis_annotation_id = active
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._last_edit_group = None
        self.rebuild()

    @staticmethod
    def _points(dataset):
        return None if dataset is None else dataset.frame[[dataset.x_column,dataset.y_column]].to_numpy(dtype=float)

    def sync_dataset(self, dataset):
        if dataset is self.dataset:
            return
        records = [r for key,r in self.records.items() if key not in self.imported]
        added = []
        if dataset is not None:
            for name,region in dataset.regions.items():
                identifier = f'dataset-{name}'
                added.append(AnnotationRecord(identifier,region.source_filename or str(name),region.role.display_name
                                              if region.role.display_name in ANNOTATION_ROLES else 'Custom',
                                              force_2d(region.geometry),ROI_PALETTE.get(name,'#A5C9FF'),
                                              source_slide_id=self.main.reader.path.stem))
        self.set_records([*records,*added],dataset=dataset,imported=[r.annotation_id for r in added],
                         active=self.active_analysis_annotation_id)

    @property
    def active_roi(self):
        return self.records.get(self.active_analysis_annotation_id)

    def _scope_changed(self):
        if self.active_roi is not None and (not self.active_roi.visible or self.active_roi.area_um2 <= 0):
            self.active_analysis_annotation_id = None
        if self.active_roi is None:
            self.active_analysis_annotation_id = None
        active = self.active_roi
        fingerprint = None if active is None else (active.annotation_id,active.name,active.geometry,tuple(
            (r.annotation_id,r.role,r.geometry) for r in self.records.values()
            if r.drawn and r.area_um2 > 0 and r.role in ('Tumor','ECM')))
        if fingerprint != self._last_scope:
            self._last_scope = fingerprint
            self.active_analysis_roi_changed.emit(active)

    def toggle_active(self,key):
        record = self.records.get(key)
        if not self.main.reader or not self.main.view.coordinates.calibrated:
            return False
        if record is None or record.area_um2 <= 0 or not record.visible:
            self.main.statusBar().showMessage('仅可锁定可见的面标注。',4500)
            return False
        self.set_active(None if key == self.active_analysis_annotation_id else key)
        return True

    def set_active(self,key):
        record = self.records.get(key)
        self.active_analysis_annotation_id = key if record and record.visible and record.area_um2 > 0 else None
        self.restyle()
        self._scope_changed()

    def activate(self,key,*,center_area=False):
        record = self.records[key]
        if record.area_um2 > 0:
            self.toggle_active(key)
            if center_area:
                self.center(key)
            return
        self.center(key)
        if record.annotation_kind == LINEAR_MEASUREMENT:
            self.main.statusBar().showMessage('线性测距标注仅用于距离记录，不作为面状分析区域',4500)

    def hit_line(self,pos):
        if not self.main.region_group.isVisible():
            return None
        view = self.main.view
        for key,record in reversed(self.records.items()):
            if record.visible and record.geometry.geom_type == 'LineString':
                points = screen_points(view,record.geometry)
                if record.annotation_kind == LINEAR_MEASUREMENT:
                    rect = label_rect(view.viewport().fontMetrics(),QRectF(view.viewport().rect()),
                                      (points[0]+points[1])/2,length_label(record.length_um))
                    if rect.contains(pos):
                        return key
                if any(near_segment(pos,a,b) for a,b in zip(points,points[1:],strict=False)):
                    return key
        return None

    def paint_measurements(self,painter):
        for record in self.records.values():
            if record.visible and record.annotation_kind == LINEAR_MEASUREMENT:
                paint_measurement(painter,self.main.view,record.geometry,record.color)

    def hit(self,x,y):
        if not self.main.region_group.isVisible():
            return None
        point = Point(x,y)
        found = []
        for order,record in enumerate(self.records.values()):
            if not record.visible or record.area_um2 <= 0:
                continue
            x0,y0,x1,y1 = record.geometry.bounds
            if x0 <= x <= x1 and y0 <= y <= y1 and record.geometry.covers(point):
                found.append((record.area_um2,-order,record.annotation_id))
        return min(found)[2] if found else None

    def _snapshot(self):
        return dict(self.records),set(self.imported),self.active_analysis_annotation_id

    def _remember(self):
        self._last_edit_group = None
        self.undo_stack.append(self._snapshot())
        self.undo_stack[:] = self.undo_stack[-40:]
        self.redo_stack.clear()

    def undo(self):
        self._restore_history(self.undo_stack,self.redo_stack)

    def redo(self):
        self._restore_history(self.redo_stack,self.undo_stack)

    def _restore_history(self,source,target):
        if source:
            self._last_edit_group = None
            target.append(self._snapshot())
            self.records,self.imported,self.active_analysis_annotation_id = source.pop()
            self.rebuild()

    def next_name(self,template=None):
        options = self.main.annotation_options
        if template is None and not options.auto_name:
            return '未命名标注'
        template = (template or options.prefix).strip() or 'Annotation [NUM]'
        if not options.auto_number and not template.startswith('Arrow') and template != options.tma_prefix:
            return template.replace('[NUM]','').strip() or '未命名标注'
        if '[NUM]' not in template:
            template += ' [NUM]'
        names = {r.name for r in self.records.values()}
        number = next(i for i in range(1,len(names)+2) if template.replace('[NUM]',str(i)) not in names)
        return template.replace('[NUM]',str(number))

    def add_drawn(self,geometry,role='Custom',name=None,*,note='',kind=''):
        key = uuid4().hex
        record = AnnotationRecord(key,name or self.next_name(),role,geometry,self.main.annotation_options.stroke,
                                  note=note,source_slide_id=self.main.reader.path.stem,drawn=True,annotation_kind=kind)
        self.add_batch((record,))
        return key

    def add_batch(self, records):
        if not records:
            return
        self._remember()
        self.records.update((r.annotation_id,r) for r in records)
        self.main.layer_controller.ensure_dataset_layers()
        self.main.layer_controller.stack.set('regions',visible=True)
        self.main.layer_controller.display('regions')
        self.main.layer_controller.panel.rebuild()
        self.rebuild()

    def add_segmentation_ecm(self,roi,geometry):
        # Only replace our own generated annotation for this scope. Imported
        # and manually drawn ECM are separate and remain untouched.
        key = f'module3-ecm:{roi.annotation_id}'
        previous = self.records.get(key)
        if previous is not None and previous.annotation_kind != 'module3_ecm':
            key = uuid4().hex
        self._remember()
        self.records[key] = AnnotationRecord(key,f'ECM 间隙估算 · {roi.name}','ECM',geometry,'#35E7D4',
                                             note='模块三光学间隙代理；不是病理鉴定。',source_slide_id=roi.source_slide_id,
                                             annotation_kind='module3_ecm')
        layers = self.main.layer_controller
        layers.ensure_dataset_layers()
        layers.stack.set('regions',visible=True)
        layers.display('regions')
        layers.panel.rebuild()
        self.rebuild()

    def erase(self,key,stroke):
        from spatial_protein_app.wsi.drawing_tools import polygonal

        record = self.records[key]
        if not record.geometry.intersects(stroke):
            return
        result = polygonal(record.geometry.difference(stroke))
        self._remember()
        if result is None:
            del self.records[key]
        else:
            self.records[key] = replace(record,geometry=result)
        self.rebuild()

    def merge(self,keys):
        selected = [r for key,r in self.records.items() if key in keys]
        combined = merge_adjacent([r.geometry for r in selected])
        roles = {r.role for r in selected}
        key = uuid4().hex
        self._remember()
        for r in selected:
            del self.records[r.annotation_id]
        self.records[key] = AnnotationRecord(key,f'{selected[0].name}（合并）',roles.pop() if len(roles) == 1 else 'Custom',
                                             combined,DRAW_STROKE,source_slide_id=self.main.reader.path.stem,drawn=True)
        if self.active_analysis_annotation_id in keys:
            self.active_analysis_annotation_id = key
        self.rebuild()
        return key

    def append(self, records):
        for record in records:
            key = record.annotation_id
            if key in self.records:
                key = uuid4().hex
            self.records[key] = replace(record,annotation_id=key)
        self.rebuild()

    def rebuild(self):
        group = self.main.region_group
        clear_group(group)
        self.items.clear()
        if self.main.reader is not None and self.main.view.coordinates.calibrated:
            physical_project(group,self.main.view.coordinates)
            for key,r in self.records.items():
                item = add_annotation(group,r.geometry,r.role,r.color,kind=r.annotation_kind)
                self._apply_style(item,r)
                self.items[key] = item
        self._scope_changed()
        self.changed.emit()
        self.main.view.viewport().update()

    def restyle(self):
        for key,item in self.items.items():
            self._apply_style(item,self.records[key])

    def update(self,key,*,notify=True,remember=False,coalesce=None,**changes):
        old = self.records[key]
        if all(getattr(old,field) == value for field,value in changes.items()):
            return
        record = replace(old,**changes)
        if remember:
            group = (key,coalesce) if coalesce is not None else None
            if group is None or self._last_edit_group != group or not self.undo_stack:
                self._remember()
                self._last_edit_group = group
            else:
                self.redo_stack.clear()
        self.records[key] = record
        before = self.active_analysis_annotation_id
        self._scope_changed()
        item = self.items.get(key)
        if item is not None:
            self._apply_style(item,record)
        if notify:
            self.changed.emit()
        elif before != self.active_analysis_annotation_id:
            self.restyle()

    def _apply_style(self,item,record,*,preview=False):
        active = not preview and record.annotation_id == self.active_analysis_annotation_id and record.visible
        item.setVisible(record.visible)
        stroke = (ACTIVE_STROKE if active else ROLE_COLORS.get(record.role.lower(),record.color)
                  if self.role_colors and not preview and record.annotation_kind != LINEAR_MEASUREMENT else record.color)
        color = QColor(stroke)
        pen = item.pen()
        pen.setColor(color)
        pen.setCosmetic(True)
        pen.setWidthF(3 if active else 2 if record.drawn and record.annotation_kind != LINEAR_MEASUREMENT else 1.5)
        item.setPen(pen)
        item.setZValue(1 if active else 0)
        item.setData(0,record.role)
        color.setAlphaF(.08 if active else record.fill_opacity/100)
        item.setBrush(color if record.area_um2 else Qt.BrushStyle.NoBrush)

    def all_visible(self, visible):
        if not any(r.visible != visible for r in self.records.values()):
            return
        self._remember()
        for key,r in self.records.items():
            self.records[key] = replace(r,visible=visible)
        self._scope_changed()
        self.restyle()
        self.changed.emit()

    def remove(self,key):
        self.remove_many([key])

    def remove_many(self,keys):
        self._remember()
        for key in keys:
            self.records.pop(key,None)
        self.rebuild()

    def center(self,key):
        point = self.records[key].geometry.centroid
        view = self.main.view
        if view.coordinates.calibrated:
            view.set_camera(center=QPointF(*view.coordinates.um_to_pixel(point.x,point.y)))

    def to_target(self,key,scan_key):
        controller = self.main.layer_controller
        engine = controller.engines.get(scan_key)
        fixed = self.main.view.coordinates
        if (scan_key not in controller.registered_scans or engine is None or engine.reader is None
                or not fixed.calibrated or not engine.reader.info.coordinates.calibrated):
            raise ValueError('须有主片与目标片的物理标定及已确认的多轮配准；双屏同步视口不是配准。')
        target = engine.reader.info.coordinates
        inv,ok = engine.group.sceneTransform().inverted()
        if not ok or not inv.isAffine():
            raise ValueError('配准矩阵不可逆。')
        transform = (inv.m11()*target.x_um/fixed.x_um,inv.m21()*target.x_um/fixed.y_um,
                     inv.m12()*target.y_um/fixed.x_um,inv.m22()*target.y_um/fixed.y_um,
                     inv.dx()*target.x_um,inv.dy()*target.y_um)
        record = self.records[key]
        return replace(record,geometry=map_annotation_geometry(record.geometry,transform),
                       source_slide_id=engine.reader.path.stem)


class ElidedAnnotationLabel(QLabel):
    def __init__(self,parent,color='#F1F5F9'):
        super().__init__(parent)
        self.color = QColor(color)
        self.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self,event):
        with QPainter(self) as painter:
            painter.setPen(self.color)
            text = self.fontMetrics().elidedText(self.text(),Qt.TextElideMode.ElideRight,self.width())
            painter.drawText(self.rect(),Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,text)


class AnnotationListItem(QListWidgetItem):
    # Preserve the programmatic visibility handle without giving the Qt item
    # delegate a CheckStateRole (which would paint a second checkbox).
    VISIBILITY = Qt.ItemDataRole.UserRole + 1

    def setCheckState(self,state):
        self.setData(self.VISIBILITY,state == Qt.CheckState.Checked)

    def checkState(self):
        return Qt.CheckState.Checked if self.data(self.VISIBILITY) else Qt.CheckState.Unchecked


class AnnotationDock(QDockWidget):
    NARROW_WIDTH = 260
    DEFAULT_WIDTH = 320

    def __init__(self, main, state):
        super().__init__('Annotations · 标注管理',main)
        self.main,self.state = main,state
        self.setObjectName('wsiAnnotations')
        self._sized = False
        self._width_before_filters = None
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        shell = QWidget(self)
        shell.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        shell.setMinimumWidth(self.NARROW_WIDTH)
        root = QVBoxLayout(shell)
        root.setContentsMargins(6,6,6,6)
        root.setSpacing(4)
        self.lock_bar = QWidget(shell)
        self.lock_bar.setObjectName('annotationLockBar')
        self.lock_bar.setFixedHeight(25)
        self.lock_bar.setStyleSheet('#annotationLockBar{background:#523f05;border-radius:5px;}'
                                    'QLabel{color:#ffe879;}')
        self.badge = ElidedAnnotationLabel(self.lock_bar,'#ffe879')
        self.unlock = QPushButton('×',self.lock_bar)
        self.unlock.setFixedSize(20,20)
        self.unlock.setAccessibleName('取消当前分析区域锁定')
        self.unlock.clicked.connect(lambda:self.state.set_active(None))
        lock_row = QHBoxLayout(self.lock_bar)
        lock_row.setContentsMargins(5,0,3,0)
        lock_row.addWidget(self.badge,1)
        lock_row.addWidget(self.unlock)
        root.addWidget(self.lock_bar)
        toolbar = QWidget(shell)
        toolbar.setObjectName('annotationCommands')
        toolbar.setFixedHeight(30)
        toolbar.setStyleSheet('#annotationCommands QToolButton{padding:0 1px;}')
        tools = QHBoxLayout(toolbar)
        tools.setContentsMargins(0,0,0,0)
        tools.setSpacing(1)

        def command(text,hint,callback=None,width=39,symbol=None):
            b = QToolButton(toolbar)
            b.setText(text)
            b.setFixedSize(width,28)
            b.setToolTip(hint)
            b.setAccessibleName(hint)
            if symbol:
                b.setIcon(icon(symbol))
                b.setIconSize(QSize(15,15))
            else:
                b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            if callback is not None:
                b.clicked.connect(callback)
            tools.addWidget(b)
            return b

        def menu_button(text,hint,entries,width=42,symbol=None):
            b = command(text,hint,width=width,symbol=symbol)
            menu = QMenu(b)
            for title,callback in entries:
                action = menu.addAction(title,callback)
                if callback == self.export_assignments:
                    self.assignment = action
            b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            b.setMenu(menu)
            return b

        menu_button('导出','导出标注或选中 ROI 的归属统计',(
            ('批量导出视野/标注通道图与数据…',lambda:main.choose_fov(annotations=True)),
            ('导出标注 GeoJSON',self.export_geojson),('导出标注统计 CSV',self.export_csv),
            ('导出选中 ROI 细胞 / 单点归属汇总 CSV',self.export_assignments)))
        menu_button('映射','映射标注到其它切片',(
            ('多轮配准映射…',self.map_to_slide),('双屏克隆 / 映射到另一切片',self.clone_to_comparison)))
        command('合并','合并所选相邻面标注',self.merge_selected)
        self.filter_button = command('筛选','按面积、圆度或角色筛选')
        self.filter_button.setCheckable(True)
        for title,delta in (('‹',-1),('›',1)):
            command(title,'上一个标注并居中' if delta < 0 else '下一个标注并居中',
                    lambda checked=False,step=delta:self.step(step),width=17)
        menu_button('','显示或隐藏全部标注',(('全显',lambda:self.show_all(True)),
                                              ('全隐',lambda:self.show_all(False))),width=25,symbol='eye')
        command('','删除选中标注',self.delete_current,width=20,symbol='trash')
        tools.addStretch()
        root.addWidget(toolbar)

        self.filters = QWidget(shell)
        options = QGridLayout(self.filters)
        options.setContentsMargins(0,0,0,0)
        options.setHorizontalSpacing(4)
        options.setColumnStretch(1,1)
        options.setColumnStretch(3,1)
        for row,label in enumerate(('面积','圆度')):
            options.addWidget(QLabel(label,self.filters),row,0)
            options.addWidget(QLabel('～',self.filters),row,2)
        self.min_area,self.max_area,self.min_roundness,self.max_roundness = (QDoubleSpinBox(self.filters) for _ in range(4))
        for i,(control,title,limit) in enumerate(((self.min_area,'最小面积',1e14),(self.max_area,'最大面积',1e14),
                                                 (self.min_roundness,'最小圆度',1),(self.max_roundness,'最大圆度',1))):
            control.setRange(0,limit)
            control.setDecimals(3)
            # A spin box measures its maximum as text, not the value shown.
            # Keep the numeric limits while excluding that hint from dock sizing.
            control.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
            control.setMinimumWidth(56)
            control.setAccessibleName(title)
            control.setToolTip(title+(' µm²（最大面积 0 表示不限）' if i < 2 else ''))
            options.addWidget(control,i//2,2*(i%2)+1)
            control.valueChanged.connect(self.apply_filter)
        self.max_roundness.setValue(1)
        self.filter_role = QComboBox(self.filters)
        self.filter_role.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.filter_role.setMinimumContentsLength(6)
        self.filter_role.setMinimumWidth(60)
        self.filter_role.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.filter_role.addItem('全部角色',None)
        for role in ANNOTATION_ROLES:
            self.filter_role.addItem(role,role)
        self.filter_role.currentIndexChanged.connect(self.apply_filter)
        options.addWidget(self.filter_role,2,0,1,2)
        choose_matching = QPushButton('选中筛选结果',self.filters)
        choose_matching.clicked.connect(self.select_matches)
        options.addWidget(choose_matching,2,2,1,2)
        self.filters.hide()
        self.filter_button.toggled.connect(self.toggle_filters)
        root.addWidget(self.filters)
        self.entries = QListWidget(shell)
        self.entries.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Expanding)
        self.entries.setMinimumWidth(0)
        self.entries.setUniformItemSizes(True)
        self.entries.setMinimumHeight(240)
        self.entries.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.entries.setMouseTracking(True)
        self.entries.installEventFilter(self)
        self.entries.setStyleSheet('QListWidget{background:#171c24;border:1px solid #394350;color:#f0f3f7;}'
                                   'QListWidget::item:selected{background:#314766;}'
                                   'QListWidget::item:hover:!selected{background:#253146;}')
        self.checked = set()
        self.member_widgets = {}
        self._rows = {}
        self.eye_icons = {True:icon('eye'),False:icon('eye_off')}
        self._stats_cache = None
        search_bar = QWidget(shell)
        search_bar.setObjectName('annotationSearchBar')
        search_bar.setFixedHeight(28)
        search_bar.setStyleSheet('#annotationSearchBar QLineEdit{background:#252d39;color:#f1f5f9;'
                                 'border:1px solid #48566a;border-radius:4px;padding:2px 5px;}')
        search_row = QHBoxLayout(search_bar)
        search_row.setContentsMargins(0,0,0,0)
        search_row.setSpacing(4)
        self.search = QLineEdit(shell)
        self.search.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.search.setPlaceholderText('搜索名称 / 角色 / UUID…')
        self.search.textChanged.connect(self.apply_filter)
        search_row.addWidget(self.search,1)
        self.select_all = QToolButton(search_bar)
        self.select_all.setText('全选')
        self.select_all.setToolTip('全选当前筛选结果；再次点击可清空勾选')
        self.select_all.clicked.connect(self.toggle_matches)
        search_row.addWidget(self.select_all)
        self.area_unit = QComboBox(shell)
        self.area_unit.addItems(['µm²','mm²'])
        self.area_unit.setCurrentIndex(int(main.annotation_options.area_mm))
        self.area_unit.currentIndexChanged.connect(self.change_units)
        self.area_unit.setFixedWidth(66)
        search_row.addWidget(self.area_unit)
        root.addWidget(search_bar)

        self.splitter = QSplitter(Qt.Orientation.Vertical,shell)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(6)
        self.splitter.setStyleSheet('QSplitter::handle:vertical{background:#353e4b;margin:2px 0;}'
                                    'QSplitter::handle:vertical:hover{background:#6f87a5;}')
        self.splitter.addWidget(self.entries)
        detail = QWidget(self.splitter)
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(0,0,0,0)
        detail_layout.setSpacing(4)
        self.stats = QLabel(detail)
        self.stats.setTextFormat(Qt.TextFormat.PlainText)
        self.stats.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.stats.setWordWrap(True)
        self.stats.setMinimumHeight(46)
        self.stats.setStyleSheet('QLabel{background:#171c24;padding:5px;border:1px solid #394350;}')
        detail_layout.addWidget(self.stats)
        self.properties_button = QToolButton(detail)
        self.properties_button.setText('属性与备注')
        self.properties_button.setCheckable(True)
        self.properties_button.setArrowType(Qt.ArrowType.RightArrow)
        self.properties_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        detail_layout.addWidget(self.properties_button)
        self.properties = QWidget(detail)
        form = QGridLayout(self.properties)
        form.setContentsMargins(0,0,0,0)
        form.setSpacing(4)
        form.setHorizontalSpacing(3)
        self.name = QLineEdit(shell)
        self.name.setMaxLength(120)
        self.name.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.name.setMinimumWidth(52)
        self.role = QComboBox(shell)
        self.role.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.role.setMinimumContentsLength(6)
        self.role.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.role.setMinimumWidth(60)
        for role in ANNOTATION_ROLES:
            self.role.addItem(role,role)
            i = self.role.count()-1
            self.role.setItemData(i,ROLE_LABELS.get(role,role),Qt.ItemDataRole.ToolTipRole)
        self.role_colors = QCheckBox('按分区配色',shell)
        self.role_colors.setToolTip('黄色锁定与测距轮廓色优先')
        self.role_colors.toggled.connect(self.change_palette)
        self.color = QPushButton('轮廓色…',shell)
        self.fill = QSlider(Qt.Orientation.Horizontal,shell)
        self.fill.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.fill.setMinimumWidth(60)
        self.fill.setRange(0,100)
        self.fill.setToolTip('仅改变视图里的区域填充，不修改统计。')
        self.note = QPlainTextEdit(shell)
        self.note.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.note.setPlaceholderText('备注')
        self.note.setFixedHeight(51)
        self.note.setStyleSheet('QPlainTextEdit{background:#22262e;color:#eef3fa;}')
        for row,(left,title,right) in enumerate(((self.name,'角色',self.role),(self.color,'填充',self.fill))):
            form.addWidget(QLabel('名称',self.properties) if row == 0 else left,row,0)
            if row == 0:
                form.addWidget(left,row,1)
            form.addWidget(QLabel(title,self.properties),row,2)
            form.addWidget(right,row,3)
        form.addWidget(self.role_colors,1,1)
        form.addWidget(QLabel('备注',self.properties),2,0)
        form.addWidget(self.note,2,1,1,3)
        form.setColumnStretch(1,2)
        form.setColumnStretch(3,1)
        self.properties.hide()
        self.properties_button.toggled.connect(self.toggle_properties)
        detail_layout.addWidget(self.properties)
        detail_layout.addStretch()
        self.splitter.addWidget(detail)
        self.splitter.setStretchFactor(0,1)
        self.splitter.setStretchFactor(1,0)
        root.addWidget(self.splitter,1)
        self.setWidget(shell)
        self.setMinimumWidth(self.NARROW_WIDTH)
        self.entries.currentItemChanged.connect(self.selection)
        self.entries.itemChanged.connect(self.visibility)
        self.entries.itemDoubleClicked.connect(self.activate_row)
        self.entries.itemEntered.connect(lambda item:self.show_stats(self.row_key(item)))
        self.name.editingFinished.connect(self.edit_name)
        self.role.currentTextChanged.connect(lambda value:self.edit_field(role=value))
        self.note.textChanged.connect(lambda:self.edit_field(coalesce='note',note=self.note.toPlainText()))
        self.color.clicked.connect(self.choose_color)
        self.fill.valueChanged.connect(self.set_fill)
        install_wheel_guard(self)
        self.state.changed.connect(self.refresh)
        self.state.active_analysis_roi_changed.connect(self.lock_changed)
        self.refresh()
        self.lock_changed(self.state.active_roi)

    def key(self):
        item = self.entries.currentItem()
        return self.row_key(item) if item is not None and not item.isHidden() else None

    @staticmethod
    def row_key(item):
        return item.data(Qt.ItemDataRole.UserRole)

    def selected_keys(self):
        return [self.row_key(item) for item in self.entries.selectedItems() if not item.isHidden()]

    def batch_keys(self):
        return [key for key in self.state.records if key in self.checked] or self.selected_keys()

    def check_matches(self,state):
        if not state:
            self.checked.clear()
            self.entries.clearSelection()
        else:
            self.select_matches()
        for i in range(self.entries.count()):
            row = self.entries.item(i)
            key = self.row_key(row)
            if not state or not row.isHidden():
                self.member_widgets[key][0].setChecked(state)
        self.refresh_assignment()

    def toggle_matches(self):
        visible = [self.row_key(item) for item in self._rows.values() if not item.isHidden()]
        self.check_matches(not visible or not self.checked.issuperset(visible))

    def refresh_fold_geometry(self,section,shown):
        section.setVisible(shown)
        section.layout().invalidate()
        parent = section.parentWidget()
        parent.layout().invalidate()
        parent.updateGeometry()
        self.widget().layout().invalidate()
        self.widget().updateGeometry()
        self.layout().invalidate()
        self.updateGeometry()

    def toggle_filters(self,shown):
        if shown:
            self._width_before_filters = self.width()
        previous = self._width_before_filters
        required = max(self.minimumWidth(),self.widget().layout().minimumSize().width())
        forced_growth = (not shown and previous is not None and previous < self.width()
                         and self.width() <= required)
        self.refresh_fold_geometry(self.filters,shown)
        if not shown:
            self._width_before_filters = None
            # Restore only space claimed by the layout, not user drag changes.
            if forced_growth and not self.isFloating():
                self.main.resizeDocks([self],[previous],Qt.Orientation.Horizontal)

    def toggle_properties(self,shown):
        self.properties_button.setArrowType(Qt.ArrowType.DownArrow if shown else Qt.ArrowType.RightArrow)
        self.refresh_fold_geometry(self.properties,shown)
        height = self.splitter.height()
        detail = self.splitter.widget(1).minimumSizeHint().height()
        self.splitter.setSizes([max(240,height-detail),detail])

    def showEvent(self,event):
        super().showEvent(event)
        if not self._sized and self.main.isVisible():
            self._sized = True
            self.main.resizeDocks([self],[self.DEFAULT_WIDTH],Qt.Orientation.Horizontal)

    def activate_row(self,item):
        self.state.activate(self.row_key(item),center_area=True)

    def lock_changed(self,record):
        self.lock_bar.setVisible(record is not None)
        if record is not None:
            title = f'● 锁定：{record.name}（{record.area_um2/1e6:,.2f} mm²）'
            self.badge.setText(title)
            self.lock_bar.setToolTip(title)
        self.paint_rows()

    def paint_rows(self):
        with QSignalBlocker(self.entries):
            for key,item in self._rows.items():
                if (record := self.state.records.get(key)) is not None:
                    self.sync_row(item,record)

    @staticmethod
    def kind_label(record):
        return ('线性测距标注' if record.annotation_kind == LINEAR_MEASUREMENT else
                '箭头注释' if record.annotation_kind == 'arrow' else
                '脑图谱分区' if record.annotation_kind == 'atlas_region' else record.geometry.geom_type)

    def sync_row(self,item,record):
        batch,label,visible,dot,role = self.member_widgets[record.annotation_id]
        active = record.annotation_id == self.state.active_analysis_annotation_id
        linear = record.annotation_kind == LINEAR_MEASUREMENT
        color = (ACTIVE_STROKE if active else ROLE_COLORS.get(record.role.lower(),record.color)
                 if self.state.role_colors and not linear else record.color)
        if dot.property('stroke') != color:
            dot.setProperty('stroke',color)
            dot.setStyleSheet(f'background:{color};border-radius:5px;')
        if label.text() != record.name:
            label.setText(record.name)
            batch.setAccessibleName('批量勾选 '+record.name)
        tooltip = f'{record.name}\n{self.kind_label(record)} · {record.role}\nUUID: {record.annotation_id}'
        if item.toolTip() != tooltip:
            item.setToolTip(tooltip)
            host = self.entries.itemWidget(item)
            host.setToolTip(tooltip)
        role.setText('测距' if linear else record.role)
        item.setCheckState(Qt.CheckState.Checked if record.visible else Qt.CheckState.Unchecked)
        self.sync_visibility(visible,record.visible)

    def sync_visibility(self,button,shown):
        if button.property('shown') != shown:
            button.setProperty('shown',shown)
            button.setIcon(self.eye_icons[shown])
            hint = '隐藏标注' if shown else '显示标注'
            button.setToolTip(hint)
            button.setAccessibleName(hint)

    def change_palette(self,enabled):
        self.state.role_colors = enabled
        self.state.restyle()
        self.paint_rows()

    def apply_filter(self,*_):
        if not hasattr(self,'entries'):
            return
        role = self.filter_role.currentData()
        query = self.search.text().strip().casefold() if hasattr(self,'search') else ''
        selected = self.selected_keys()
        with QSignalBlocker(self.entries):
            for i in range(self.entries.count()):
                item = self.entries.item(i)
                r = self.state.records[self.row_key(item)]
                circularity = 4*pi*r.area_um2/r.perimeter_um**2 if r.perimeter_um else 0.
                hidden = (query not in f'{r.name} {r.role} {r.annotation_id}'.casefold()
                          or role is not None and r.role != role or r.area_um2 < self.min_area.value()
                          or 0 < self.max_area.value() < r.area_um2
                          or not self.min_roundness.value() <= circularity <= self.max_roundness.value()+1e-12)
                item.setHidden(hidden)
                item.setSelected(not hidden and self.row_key(item) in selected)
            if self.key() is None:
                self.entries.setCurrentItem(next((self.entries.item(i) for i in range(self.entries.count())
                                                  if not self.entries.item(i).isHidden()),None))
        self.selection()

    def select_matches(self):
        for i in range(self.entries.count()):
            item = self.entries.item(i)
            item.setSelected(not item.isHidden())

    def eventFilter(self,obj,event):
        from PySide6.QtCore import QEvent

        if obj is self.entries and event.type() == QEvent.Type.KeyPress:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                if event.key() == Qt.Key.Key_A:
                    self.check_matches(True)
                    return True
                if event.key() in (Qt.Key.Key_Z,Qt.Key.Key_Y):
                    (self.state.undo if event.key() == Qt.Key.Key_Z else self.state.redo)()
                    return True
        return super().eventFilter(obj,event)

    def refresh(self):
        key = self.key()
        selected = set(self.selected_keys())
        self.checked.intersection_update(self.state.records)
        records = self.state.records
        with QSignalBlocker(self.entries):
            for removed in self._rows.keys()-records.keys():
                self.member_widgets.pop(removed)
                self.entries.takeItem(self.entries.row(self._rows.pop(removed)))
            existing = [self.row_key(self.entries.item(i)) for i in range(self.entries.count())]
            # Undoing a merge can change relative order. Normal edits/adds reuse
            # the item widgets and maintain the current scroll and selection.
            if existing != [k for k in records if k in self._rows]:
                self.entries.clear()
                self._rows.clear()
                self.member_widgets.clear()
            for index,(record_key,record) in enumerate(records.items()):
                if record_key not in self._rows:
                    self.add_row(index,record)
                item = self._rows[record_key]
                self.sync_row(item,record)
            if (current := self._rows.get(key)) is not None and current is not self.entries.currentItem():
                self.entries.setCurrentItem(current)
            for k in selected:
                if k in self._rows:
                    self._rows[k].setSelected(True)
        self.apply_filter()
        self.refresh_assignment()

    def add_row(self,index,record):
        key = record.annotation_id
        item = AnnotationListItem()
        item.setData(Qt.ItemDataRole.UserRole,key)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
        item.setSizeHint(QSize(0,31))
        self.entries.insertItem(index,item)
        host = QWidget(self.entries)
        host.setFixedHeight(31)
        host.setMinimumWidth(0)
        line = QHBoxLayout(host)
        line.setContentsMargins(6,0,5,0)
        line.setSpacing(6)
        batch = QCheckBox(host)
        batch.setFixedWidth(16)
        batch.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        batch.setToolTip('勾选此 UUID 用于批量统计、导出或映射')
        batch.setChecked(key in self.checked)
        batch.toggled.connect(lambda on:self.check_key(key,on))
        line.addWidget(batch)
        dot = QWidget(host)
        dot.setFixedSize(10,10)
        dot.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        line.addWidget(dot)
        label = ElidedAnnotationLabel(host)
        label.setObjectName('annotationRowName')
        line.addWidget(label,1)
        role = QLabel(host)
        role.setAlignment(Qt.AlignmentFlag.AlignCenter)
        role.setFixedSize(55,19)
        role.setStyleSheet('background:rgba(153,177,210,38);color:#D0DBEB;border-radius:6px;font-size:10px;')
        role.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        line.addWidget(role)
        visible = QToolButton(host)
        visible.setFixedSize(22,22)
        visible.setIconSize(QSize(14,14))
        visible.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        visible.setAutoRaise(True)
        visible.setStyleSheet('QToolButton{padding:0;border:1px solid transparent;background:transparent;}'
                              'QToolButton:hover{border-color:#5b6e86;background:#344256;}')
        visible.clicked.connect(lambda:self.toggle_visibility(key))
        line.addWidget(visible)
        self._rows[key] = item
        self.member_widgets[key] = batch,label,visible,dot,role
        self.entries.setItemWidget(item,host)

    def selection(self,*_):
        self.refresh_assignment()
        record = self.state.records.get(self.key())
        for field in (self.name,self.role,self.color,self.fill,self.note):
            field.setEnabled(record is not None)
        with QSignalBlocker(self.name),QSignalBlocker(self.note):
            if self.name.text() != (name := record.name if record else ''):
                self.name.setText(name)
            if self.note.toPlainText() != (note := record.note if record else ''):
                self.note.setPlainText(note)
        if record is None:
            self.stats.setText('暂无标注。可从图层管理面板导入已对齐的微米 GeoJSON。')
            return
        with QSignalBlocker(self.role):
            self.role.setCurrentText(record.role)
        with QSignalBlocker(self.fill):
            self.fill.setValue(record.fill_opacity)
        self.fill.setEnabled(record.area_um2 > 0)
        self.color.setStyleSheet(f'QPushButton{{border-left:9px solid {record.color};}}')
        self.show_stats(record.annotation_id)

    def show_stats(self,key):
        record = self.state.records.get(key)
        if record is None:
            self.stats.setText('暂无选中标注。')
            return
        if record.geometry.geom_type == 'LineString':
            self.stats.setText(f'长度：{length_label(record.length_um)}  |  类型：{self.kind_label(record)}')
            return
        cached = self._stats_cache
        xy = self.state.xy
        if cached is None or cached[0] is not record.geometry or cached[1] is not xy:
            stat = annotation_stats(record,xy)
            self._stats_cache = record.geometry,xy,stat
        else:
            stat = cached[2]
        count = '—' if stat.cell_count is None else f'{stat.cell_count:,}'
        millimetres = self.main.annotation_options.area_mm
        unit = 'mm²' if millimetres else 'µm²'
        area = stat.area_um2/(1e6 if millimetres else 1)
        area_text = f'{area:,.6g}' if millimetres else f'{area:,.2f}'
        density = '—' if stat.density_per_mm2 is None else f'{stat.density_per_mm2:,.1f}'
        self.stats.setText(f'面积：{area_text} {unit}  |  周长：{stat.perimeter_um:,.2f} µm\n'
                           f'等效直径：{stat.equivalent_diameter_um:,.1f} µm  |  细胞数量：{count} ({density}/mm²)')

    def visibility(self,item):
        key = item.data(Qt.ItemDataRole.UserRole)
        visible = item.checkState() == Qt.CheckState.Checked
        if key not in self.member_widgets:
            return
        self.sync_visibility(self.member_widgets[key][2],visible)
        self.state.update(key,notify=False,remember=True,visible=visible)
        self.main.view.viewport().update()

    def toggle_visibility(self,key):
        if (item := self._rows.get(key)) is not None:
            item.setCheckState(Qt.CheckState.Unchecked if item.checkState() == Qt.CheckState.Checked
                               else Qt.CheckState.Checked)

    def change_units(self,index):
        self.main.annotation_options.area_mm = bool(index)
        self.main.annotation_options.save(self.main.preferences)
        self.show_stats(self.key())
        self.main.view.viewport().update()

    def check_key(self,key,on):
        (self.checked.add if on else self.checked.discard)(key)
        self.refresh_assignment()

    def refresh_assignment(self):
        if not hasattr(self,'assignment'):
            return
        counter = getattr(self.main,'marker_counter',None)
        self.assignment.setEnabled(sum(self.state.records[k].area_um2 > 0 for k in self.batch_keys()) >= 2
                                   and (self.state.xy is not None or counter is not None and bool(counter.manager.records)))

    def show_all(self,shown):
        self.state.all_visible(shown)

    def set_fill(self,amount):
        self.edit_field(coalesce='fill_opacity',fill_opacity=amount)

    def edit_name(self):
        key = self.key()
        if key is not None:
            name = self.name.text().strip() or self.state.records[key].name
            self.name.setText(name)
            self.edit_field(name=name)

    def edit_field(self,*,remember=True,coalesce=None,**changes):
        key = self.key()
        if key is None:
            return
        notify = 'name' in changes or 'role' in changes
        try:
            self.state.update(key,notify=notify,remember=remember,coalesce=coalesce,**changes)
        except ValueError as error:
            self.main._show_error(str(error))
            return
        record = self.state.records[key]
        if not notify:
            with QSignalBlocker(self.entries):
                self.sync_row(self._rows[key],record)
        if 'color' in changes:
            self.color.setStyleSheet(f'QPushButton{{border-left:9px solid {record.color};}}')
        self.main.view.viewport().update()

    def apply_metadata(self,color=None):
        key = self.key()
        if key is None:
            return
        self.edit_field(name=self.name.text().strip() or self.state.records[key].name,role=self.role.currentText(),
                        note=self.note.toPlainText(),color=color or self.state.records[key].color)

    def choose_color(self):
        key = self.key()
        if key is not None:
            picked = QColorDialog.getColor(QColor(self.state.records[key].color),self)
            if picked.isValid():
                if key in self.state.records and self.key() == key:
                    self.edit_field(color=picked.name())

    def step(self,delta):
        rows = [i for i in range(self.entries.count()) if not self.entries.item(i).isHidden()]
        if rows:
            row = self.entries.currentRow()
            self.entries.setCurrentRow(rows[(rows.index(row)+delta)%len(rows)] if row in rows else rows[0])
            self.state.center(self.key())

    def delete_current(self):
        keys = self.batch_keys() or ([self.key()] if self.key() else [])
        if keys:
            confirmed = QMessageBox.question(self,'删除标注',f'删除 {len(keys)} 个标注？仅影响工作台，不修改源文件。')
            if confirmed == QMessageBox.StandardButton.Yes:
                self.state.remove_many(keys)

    def merge_selected(self):
        try:
            key = self.state.merge(self.batch_keys())
        except ValueError as error:
            self.main._show_error(str(error))
            return
        self.select_record(key)

    def select_record(self,key):
        if (item := self._rows.get(key)) is not None and not item.isHidden():
            self.entries.setCurrentItem(item,QItemSelectionModel.SelectionFlag.ClearAndSelect)

    def _export(self,caption,pattern,writer):
        path,_ = QFileDialog.getSaveFileName(self,caption,'',pattern)
        if path:
            output = Path(path)
            suffix = '.geojson' if '*.geojson' in pattern else '.csv'
            if output.suffix.casefold() != suffix:
                output = output.with_name(output.name + suffix)
                if output.exists():
                    self.main._show_error('追加扩展名后的文件已存在，请明确选定输出路径。')
                    return
            try:
                writer(output)
            except (OSError,ValueError) as error:
                self.main._show_error(str(error))
            else:
                self.main.statusBar().showMessage(f'已导出：{output.name}',5000)

    def export_geojson(self):
        records = [self.state.records[key] for key in self.batch_keys()] if self.checked else self.state.records.values()
        self._export('导出标注','GeoJSON (*.geojson)',lambda p:export_annotation_file(p,records))

    def export_csv(self):
        records = [self.state.records[key] for key in self.batch_keys()] if self.checked else self.state.records.values()
        self._export('导出标注统计','CSV (*.csv)',lambda p:export_annotation_stats(p,records,self.state.xy))

    def object_rows(self):
        segmentation = self.main.segmentation_result()
        if segmentation is not None:
            dataset = segmentation.dataset
        elif self.main._auto_roi_enabled():
            dataset = self.main.roi_extractor.dataset
        else:
            dataset = self.state.dataset
        if dataset is not None and dataset.coordinate_unit.casefold() in MICROMETRE_UNITS:
            frame,mapping = dataset.frame,dataset.field_mapping
            ids = frame[mapping['cell_id']] if 'cell_id' in mapping else frame.index
            classes = frame[mapping['classification_raw']] if 'classification_raw' in mapping else ['']*len(frame)
            samples = frame[mapping['sample_id']] if 'sample_id' in mapping else ['']*len(frame)
            for oid,x,y,category,sample in zip(ids,frame[dataset.x_column],frame[dataset.y_column],classes,samples,strict=True):
                yield 'Cell',str(oid),float(x),float(y),str(category),str(sample)
        for r in self.main.marker_counter.manager.records.values():
            yield 'Marker',r.marker_id,r.x_um,r.y_um,r.category.name,r.source_slide_id

    def export_assignments(self):
        records = [self.state.records[k] for k in self.batch_keys() if self.state.records[k].area_um2 > 0]
        if len(records) < 2:
            return
        shapes = [r.geometry for r in records]
        tree = STRtree(shapes)
        if any(shape.intersection(shapes[j]).area > 0 for i,shape in enumerate(shapes)
               for j in tree.query(shape,predicate='intersects') if j > i):
            QMessageBox.information(self,'选区有重叠','每个点只归入包含它且面积最小的勾选区域；等面积按 UUID 确定。')
        self._export('导出 ROI 归属','CSV (*.csv)',lambda p:export_roi_assignments(p,records,self.object_rows()))

    def clone_to_comparison(self):
        keys = self.batch_keys() or ([self.key()] if self.key() is not None else [])
        try:
            self.main.comparison.clone_annotations(keys)
        except ValueError as error:
            self.main._show_error(str(error))

    def map_to_slide(self):
        key = self.key()
        if key is None:
            return
        controller = self.main.layer_controller
        targets = [layer for layer in controller.stack.layers() if layer.key in controller.registered_scans]
        if not targets:
            self.main._show_error('请先在图层管理中确认目标切片的多轮配准。#17 双屏只同步视口，不会自动配准。')
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('映射标注 · 目标切片微米坐标')
        root = QVBoxLayout(dialog)
        choice = QComboBox(dialog)
        for layer in targets:
            choice.addItem(layer.name,layer.key)
        root.addWidget(choice)
        preview = QGraphicsView(dialog)
        scene = QGraphicsScene(preview)
        preview.setScene(scene)
        preview.setMinimumSize(430,280)
        root.addWidget(preview)
        hint = QLabel(dialog)
        hint.setWordWrap(True)
        root.addWidget(hint)
        export = QPushButton('导出映射标注 GeoJSON…',dialog)
        root.addWidget(export)
        record = None

        def update(*_):
            nonlocal record
            scene.clear()
            record = None
            try:
                record = self.state.to_target(key,choice.currentData())
                group = QGraphicsItemGroup()
                scene.addItem(group)
                item = add_annotation(group,record.geometry,record.role,record.color,kind=record.annotation_kind)
                self.state._apply_style(item,replace(record,visible=True),preview=True)
                extent = item.boundingRect()
                pad = max(extent.width(),extent.height(),2)*.1
                preview.fitInView(extent.adjusted(-pad,-pad,pad,pad),Qt.AspectRatioMode.KeepAspectRatio)
                hint.setText(f'{record.source_slide_id} · 轮廓预览（目标 µm，不修改原标注）')
            except ValueError as error:
                hint.setText(str(error))
            export.setEnabled(record is not None)

        def save():
            if record is not None:
                self._export('导出目标切片标注','GeoJSON (*.geojson)',lambda p:export_annotation_file(p,[record]))

        choice.currentIndexChanged.connect(update)
        export.clicked.connect(save)
        dialog.resize(505,390)
        update()
        dialog.exec()
        dialog.deleteLater()


class AnnotationToolbar(QToolBar):
    def __init__(self,main,dock):
        super().__init__('区域标注工具',main)
        self.setObjectName('wsiAnnotationTools')
        self.setMovable(False)
        self.setIconSize(QSize(17,17))
        self.setStyleSheet('QToolBar{background:#252930;border-bottom:1px solid #111;padding:3px 6px;}')
        self.tools = []
        self.usable = {}
        help_text = dict(zip(TOOLS,('拖拽；Shift 正方形','拖拽；Alt 椭圆','拖拽或两点单击；Shift 吸附 45° 方向',
                                   '逐点添加；双击或点起点闭合',
                                   '拖动画笔；Alt 擦除选中面','沿组织边界拖动；松手闭合','拖到箭头末端',
                                   '单击，以设定尺寸居中','单击，放置标准视野圈','单击放置圆芯，下拉选择芯径'),strict=True))
        for symbol,title in DRAW_TOOLS:
            action = QAction(icon(symbol),title,self)
            if symbol in TOOLS:
                self.usable[symbol] = action
                action.setCheckable(True)
                action.setToolTip(f'{title} · {help_text[symbol]}')
                action.triggered.connect(lambda on,tool=symbol,name=title:self.choose(tool,on,name,help_text[tool]))
            else:
                action.setToolTip(f'{title} · 后续开放')
                action.triggered.connect(lambda _=False,name=title:main.statusBar().showMessage(
                    f'{name}：后续开放；当前未创建任何标注。',6500))
            self.addAction(action)
            self.tools.append(action)
            if symbol in ('fixed','target','grid'):
                settings = QToolButton(self)
                settings.setText('▾')
                settings.setToolTip(title+' · 类型选择')
                settings.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
                menu = QMenu(settings)
                choices = (('固定矩形','rectangle'),('固定正圆','circle')) if symbol == 'fixed' else (('20× FOV',20),('40× FOV',40))
                if symbol == 'grid':
                    from spatial_protein_app.wsi.tma import DIAMETERS
                    choices = [(f'{size:.1f} mm',size) for size in DIAMETERS]
                    self.tma_menu = menu
                    settings.setText('1.5 mm ▾')
                    self.tma_size = settings
                for label,value in choices:
                    menu.addAction(label,lambda _=False,s=symbol,m=value,c=label:self.variant(s,m,c))
                settings.setMenu(menu)
                self.addWidget(settings)
        self.main = main
        main.drawing.tool_changed.connect(self.sync_tool)
        self.addSeparator()
        self.keep = QToolButton(self)
        self.keep.setText('连续绘制')
        self.keep.setCheckable(True)
        self.keep.setToolTip('连续绘制锁定：开启后保留当前工具；默认完成后回到浏览态。')
        self.keep.toggled.connect(lambda checked:setattr(main.drawing,'keep_active',checked))
        self.addWidget(self.keep)
        self.brush = QDoubleSpinBox(self)
        self.brush.setRange(.1,10000.)
        self.brush.setDecimals(1)
        self.brush.setSuffix(' µm')
        self.brush.setPrefix('画笔 ')
        self.brush.setValue(main.drawing.brush_um)
        self.brush.setToolTip('画笔的物理直径（也用于 Alt 橡皮擦）')
        self.brush.valueChanged.connect(lambda value:setattr(main.drawing,'brush_um',value))
        self.addWidget(self.brush)
        presets = QToolButton(self)
        presets.setText('直径预设')
        presets.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(presets)
        for size in (5,10,20,50,100):
            menu.addAction(f'{size} µm',lambda value=size:self.brush.setValue(value))
        presets.setMenu(menu)
        self.addWidget(presets)
        self.addAction('撤销',main.annotation_state.undo).setToolTip('撤销标注操作 (Ctrl+Z)')
        self.addAction('重做',main.annotation_state.redo).setToolTip('重做标注操作 (Ctrl+Y)')
        self.addSeparator()
        show = dock.toggleViewAction()
        show.setIcon(icon('list'))
        show.setToolTip('Annotations · 标注列表')
        self.addAction(show)
        spacer = QWidget(self)
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Preferred)
        self.addWidget(spacer)
        self.pin = QToolButton(self)
        self.pin.setText('固定')
        self.pin.setIcon(icon('pin'))
        self.pin.setCheckable(True)
        self.pin.setToolTip('固定标注工具栏；再次点击 #7 时不会收起')
        self.addWidget(self.pin)
        install_wheel_guard(self,(self.brush,))
        self.hide()

    def choose(self,tool,on,name,hint):
        self.main.drawing.choose(tool if on else None)
        if self.main.drawing.tool == tool:
            self.main.view.setFocus()
            self.main.statusBar().showMessage(f'第二阶段开放工具 · {name}已启用：{hint}；Esc 退出。',5500)

    def variant(self,tool,value,label):
        if tool == 'grid':
            self.main.drawing.tma_mm = value
            self.tma_size.setText(label+' ▾')
        else:
            setattr(self.main.drawing,'fixed_shape' if tool == 'fixed' else 'target_power',value)
        self.choose(tool,True,label,'单击时以光标为中心')

    def sync_tool(self,selected):
        for tool,action in self.usable.items():
            action.setChecked(tool == selected)

    def toggle(self):
        if self.isHidden():
            self.show()
        elif not self.pin.isChecked():
            self.hide()
            self.main.drawing.leave_tool()
