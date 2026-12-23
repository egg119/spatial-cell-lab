"""CaseViewer-style application shell; the accepted analysis window stays intact."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib import import_module
from math import ceil, floor, isclose, isfinite
from os import environ
from pathlib import Path
from threading import Lock, Thread
from time import perf_counter

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, QSettings, QSize, Qt, QThreadPool, QTimer
from PySide6.QtGui import QAction, QActionGroup, QColor, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsItemGroup,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from spatial_protein_app.models.dataset_scoping import MICROMETRE_UNITS, scope_dataset_to_roi
from spatial_protein_app.services.task_runner import CancellableTask, TaskRunner
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.ui.wsi.annotation_dock import AnnotationDock, AnnotationState, AnnotationToolbar
from spatial_protein_app.ui.wsi.annotation_options import AnnotationOptions, AnnotationSettings, paint_labels
from spatial_protein_app.ui.wsi.drawing import DrawingController
from spatial_protein_app.ui.wsi.layer_controller import LayerController
from spatial_protein_app.ui.wsi.marker_counter_panel import MarkerCounterPanel
from spatial_protein_app.ui.wsi.plugin_menu import builtin_plugins, render_plugins
from spatial_protein_app.ui.wsi.project_session import prepare_session, restore_session, save_session
from spatial_protein_app.ui.wsi.roi_extraction import RoiExtraction
from spatial_protein_app.ui.wsi_browser import LocalSlides, QuickSlides, folders
from spatial_protein_app.ui.wsi_chrome import CHROME, icon
from spatial_protein_app.ui.wsi_color import ColorAdjust, PseudoColor, visible_samples, visible_series
from spatial_protein_app.ui.wsi_conversion_dialog import conversion_mode
from spatial_protein_app.ui.wsi_layers import render_spatial_overlay_layer, set_dataset_items
from spatial_protein_app.ui.wsi_tools import (
    Comparison,
    Magnifier,
    OrientationDialog,
    SnapshotDialog,
    show_associations,
    slide_associations,
)
from spatial_protein_app.ui.wsi_view import SlideView, TileEngine, pixmap
from spatial_protein_app.wsi.color_profile import PROFILE_SUFFIX, read_color_profile, write_color_profile
from spatial_protein_app.wsi.converter import SlideConverterService
from spatial_protein_app.wsi.project_io import PROJECT_SUFFIX
from spatial_protein_app.wsi.readers import SlideCoordinateSystem, open_slide
from spatial_protein_app.wsi.tiles import automatic_display, color_for, compose, has_adjustments, initial_display, opening_display

SLIDE_FILTER = '切片/图像 (*.mrxs *.svs *.ndpi *.qptiff *.kfb *.tif *.tiff *.png *.jpg *.jpeg)'


def _release_segmentation_model_cache() -> None:
    try:
        from spatial_protein_app.wsi.segmentation import release_model_cache

        release_model_cache()
    except Exception:
        pass


DARK = '''
QMainWindow, QToolBar, QDockWidget, QDockWidget > QWidget, QWidget#channels, QStatusBar {background:#202329;color:#ECEFF4;}
QToolBar {spacing:3px;border:0;padding:4px;}
QToolButton, QPushButton {background:#30353D;color:#ECEFF4;border:1px solid #4A5361;border-radius:4px;padding:4px 7px;}
QToolButton:hover, QPushButton:hover {background:#404A58;}
QToolButton:checked, QPushButton:checked {background:#3B6090;border-color:#74ACFA;}
QToolButton:disabled, QPushButton:disabled {color:#858B95;}
QLabel, QCheckBox {color:#E0E4E9;}
QComboBox, QDoubleSpinBox, QSpinBox {background:#2D323A;color:#EDF0F4;padding:3px;}
QTabBar::tab {background:#262C34;color:#BDC7D5;border:1px solid #46505D;padding:5px 10px;}
QTabBar::tab:selected {background:#385D88;color:white;}
QDockWidget::title {background:#2C323B;color:white;padding:5px;}
QMenu {background:#242931;color:#F0F2F5;border:1px solid #586477;}
QMenu::item:selected {background:#3C5C86;} QMenu::item:disabled {color:#9AA2AD;}
QDialog {background:#202329;color:#ECEFF4;}
QComboBox QAbstractItemView {background:#252A32;color:#EDF0F4;selection-background-color:#385D88;selection-color:white;}
QDialog QListWidget, QDialog QLineEdit, QDockWidget QLineEdit {background:#181A1F;color:#ECEFF4;border:1px solid #4A5361;border-radius:4px;}
QTableWidget {background:#181A1F;alternate-background-color:#20252E;color:#ECEFF4;gridline-color:#3A4350;
              border:1px solid #4A5361;selection-background-color:#385D88;selection-color:white;}
QTableWidget QTableCornerButton::section {background:#262C34;border:1px solid #46505D;}
QHeaderView {background:#202329;}
QHeaderView::section {background:#262C34;color:#ECEFF4;border:1px solid #46505D;padding:4px 6px;}
QScrollBar {background:#202329;border:0;} QScrollBar::handle {background:#56616F;border-radius:3px;min-width:14px;min-height:14px;}
QScrollBar::add-page, QScrollBar::sub-page {background:#202329;}
QScrollBar::add-line, QScrollBar::sub-line {width:0;height:0;}
'''


class MiniMap(QLabel):
    def __init__(self, view):
        super().__init__(view.viewport())
        self.view = view
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet('background: #202329; border: 1px solid #77808b;')
        self.setFixedSize(128,106)
        self.history = []
        self.history_color = QColor(63,164,255,55)
        self.world = QRectF()
        self.tracking = QToolButton(self)
        self.tracking.setText('↝')
        self.tracking.setToolTip('浏览轨迹记录（仅本次会话）')
        self.tracking.setCheckable(True)
        self.tracking.setFixedSize(24,20)
        self.tracking.move(3,self.height()-23)
        self.tracking.toggled.connect(self.track)
        tint = QToolButton(self)
        tint.setText('●')
        tint.setToolTip('浏览轨迹颜色')
        tint.setFixedSize(24,20)
        tint.move(29,self.height()-23)
        tint.clicked.connect(self.pick_color)
        clear = QToolButton(self)
        clear.setText('×')
        clear.setToolTip('清除本次浏览轨迹')
        clear.setFixedSize(24,20)
        clear.move(55,self.height()-23)
        clear.clicked.connect(self.clear_history)
        self.hide()

    def pick_color(self):
        value = QColorDialog.getColor(self.history_color,self,'浏览轨迹颜色')
        if value.isValid():
            value.setAlpha(55)
            self.history_color = value
            self.update()

    def clear_history(self):
        self.history.clear()
        self.update()

    def _target(self):
        image = self.pixmap()
        return QRectF((self.width()-image.width())/2,(self.height()-image.height())/2,image.width(),image.height())

    def track(self,*_):
        if self.tracking.isChecked() and self.isVisible():
            visible = self.view.mapToScene(self.view.viewport().rect()).boundingRect().intersected(self.world)
            if not visible.isEmpty() and (not self.history or
                    (self.history[-1].center()-visible.center()).manhattanLength() > min(visible.width(),visible.height())*.15
                    or abs(self.history[-1].width()-visible.width()) > visible.width()*.1):
                self.history.append(visible)
                self.history = self.history[-512:]
        self.update()

    def mousePressEvent(self, event):
        target = self._target()
        point = event.position()
        scene = self.world
        if target.contains(point) and target.width() and target.height():
            self.view.set_camera(center=QPointF(scene.x()+(point.x()-target.x())/target.width()*scene.width(),
                                                scene.y()+(point.y()-target.y())/target.height()*scene.height()))

    def paintEvent(self, event):
        super().paintEvent(event)
        rect, world = self._target(), self.world
        if rect.isEmpty() or world.isEmpty():
            return
        scene = self.view.mapToScene(self.view.viewport().rect()).boundingRect().intersected(world)
        def location(r):
            return QRectF(rect.x()+rect.width()*(r.x()-world.x())/world.width(),
                          rect.y()+rect.height()*(r.y()-world.y())/world.height(),
                          rect.width()*r.width()/world.width(),rect.height()*r.height()/world.height())
        with QPainter(self) as p:
            if self.tracking.isChecked():
                for observed in self.history:
                    p.fillRect(location(observed),self.history_color)
            p.setPen(QPen(QColor('#FF6666'),1.5))
            if not scene.isEmpty():
                p.drawRect(location(scene))


class WsiWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle('Spatial Protein & Cell Analysis — 全切片工作台 · 仅供科研')
        self.resize(1320, 880)
        self.setMinimumSize(980, 650)
        self.setStyleSheet(DARK + CHROME)
        self.runner = TaskRunner(self)
        self.runner.pool = QThreadPool(self)
        self.analysis = None
        self.task = self.thumbnail_task = None
        self.thumbnail_raw = None
        self.followup = None
        self.closing = False
        self.linked = False
        self.roi_suspended = False
        self.roi_scope_token = None
        self.roi_last_id = None
        self.prefer_auto_roi = False
        self.pushed = None
        self.slide_token = 0
        self.project_extensions = {}
        self.marker_scope = None
        self.segmentation = None
        self.tma = None
        settings_file = environ.get('SPATIAL_WSI_SETTINGS')
        self.preferences = (QSettings(settings_file,QSettings.Format.IniFormat) if settings_file
                            else QSettings('SpatialProteinCellAnalysis','WSI'))
        self.auto_start = self.preferences.value('auto-start',True,type=bool)
        self.apply_embedded = self.preferences.value('embedded-color-adjust',True,type=bool)
        self.gray_index = None
        self.color_popup = None
        self.view = SlideView(self)
        self.annotation_options = AnnotationOptions.read(self.preferences)
        self.view.slide_font_size = self.annotation_options.slide_font
        self.splitter = QSplitter(Qt.Orientation.Horizontal,self)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self.view)
        shell = QWidget(self)
        layout = QVBoxLayout(shell)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(0)
        layout.addWidget(self.splitter,1)
        self.quick_drawer = QuickSlides(self)
        layout.addWidget(self.quick_drawer)
        self.setCentralWidget(shell)
        self.base = TileEngine(self.view,self.runner,0,256*1024**2)
        self.round = TileEngine(self.view,self.runner,1,32*1024**2)
        self.atlas = TileEngine(self.view,self.runner,2,16*1024**2)
        for engine in (self.base,self.round,self.atlas):
            engine.error.connect(self._show_error)
        self.region_group, self.cells_group, self.heat_group = (self._group(z) for z in (4,5,3))
        self.view.can_composite_motion = lambda: (self.base._plan is not None and self.base._covered_plan == self.base._plan
                                                 and self.base._desired_plan == self.base._plan
                                                 and all(self.base._current(k) for k in self.base.desired)
                                                 and any(g.isVisible() and g.childItems() for g in (self.cells_group,self.heat_group)))
        self._make_toolbar()
        self._make_layers()
        self.annotation_state = AnnotationState(self)
        self.view.annotation_labels = lambda painter: self.paint_labels(painter)
        self.roi_extractor = RoiExtraction(self)
        self.annotation_dock = AnnotationDock(self,self.annotation_state)
        self.drawing = DrawingController(self)
        self.marker_counter = MarkerCounterPanel(self)
        self.marker_counter.changed.connect(self.annotation_dock.refresh_assignment)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea,self.annotation_dock)
        self.annotation_dock.hide()
        self.annotation_tools = AnnotationToolbar(self,self.annotation_dock)
        self.addToolBarBreak(Qt.ToolBarArea.TopToolBarArea)
        self.addToolBar(self.annotation_tools)
        self.annotation_tools.hide()
        self._make_channels()
        self.comparison = Comparison(self,SLIDE_FILTER)
        self.splitter.addWidget(self.comparison)
        self.lens = Magnifier(self)
        self.orientation = self.snapshot_dialog = self.preview_dialog = None
        self.probe_dialog = None
        self.probe_task = None
        self.probe_timer = QTimer(self)
        self.probe_timer.setSingleShot(True)
        self.probe_timer.setInterval(90)
        self.probe_timer.timeout.connect(self._sample_probe)
        self.progress = QProgressBar(self)
        self.progress.setMaximumWidth(190)
        self.progress.setFixedHeight(17)
        self.progress.hide()
        self.statusBar().addWidget(self.progress)
        self.cancel_button = QPushButton('取消',self)
        self.cancel_button.setFixedHeight(23)
        self.cancel_button.clicked.connect(self.cancel_work)
        self.cancel_button.hide()
        self.statusBar().addWidget(self.cancel_button)
        # Progress visibility must not change the captured viewport geometry.
        self.statusBar().setFixedHeight(30)
        self.roi_badge = QLabel(self)
        self.roi_badge.setTextFormat(Qt.TextFormat.PlainText)
        self.roi_badge.setStyleSheet('color:#ffe781;background:#473900;padding:2px 6px;border-radius:3px;')
        self.roi_unlock = QPushButton('×',self)
        self.roi_unlock.setAccessibleName('取消分析区域锁定')
        self.roi_unlock.setFixedSize(23,22)
        self.roi_unlock.clicked.connect(lambda:self.annotation_state.set_active(None))
        for badge in (self.roi_badge,self.roi_unlock):
            self.statusBar().addPermanentWidget(badge)
            badge.hide()
        self.annotation_state.active_analysis_roi_changed.connect(self._roi_changed)
        self.roi_extractor.changed.connect(self._auto_roi_changed)
        self.roi_extractor.progress_changed.connect(self._auto_roi_progress)
        self._warm_timer = QTimer(self)
        self._warm_timer.setSingleShot(True)
        self._warm_timer.timeout.connect(self._prewarm_analysis)
        self._warm_started = False
        self.minimap = MiniMap(self.view)
        self.last_point = QPointF()
        self._last_camera_ui = self._last_cursor_ui = 0.
        self.view.camera_changed.connect(self.refresh_camera)
        self.view.interaction_changed.connect(self._navigation_state_changed)
        self.view.cursor_position.connect(self.refresh_status)
        self.view.calibrate_requested.connect(self.calibrate)
        self.view.native_zoom_reached.connect(self._show_native_zoom_notice)
        self.view.measurement.connect(self._show_measurement)
        self.view.measurement_cleared.connect(self._clear_measurement_status)
        self.followup_timer = QTimer(self)
        self.followup_timer.setSingleShot(True)
        self.followup_timer.timeout.connect(self._followup)
        self.lut_timer = QTimer(self)
        self.lut_timer.setSingleShot(True)
        self.lut_timer.setInterval(35)
        self.lut_timer.timeout.connect(self._apply_lut)
        self.hist_timer = QTimer(self)
        self.hist_timer.setSingleShot(True)
        self.hist_timer.setInterval(150)
        self.hist_timer.timeout.connect(self._refresh_histogram)
        self.base.tiles_changed.connect(self._schedule_histogram)
        self.view.camera_changed.connect(self._schedule_histogram)
        self.lut = []
        self._rebuild_channels()
        self._read_view_settings()

    @property
    def reader(self):
        return self.base.reader

    @property
    def objective(self):
        return self.reader.info.objective if self.reader is not None else None

    def _group(self,z):
        group = QGraphicsItemGroup()
        self.view.scene().addItem(group)
        group.setZValue(z)
        return group

    def _make_toolbar(self):
        bar = QToolBar('切片工具',self)
        bar.setObjectName('wsiTools')
        bar.setFixedHeight(42)
        bar.setIconSize(QSize(22,22))
        bar.setMovable(False)
        self.addToolBar(bar)
        self.toolbar = bar

        def pin(action, text_only=False):
            bar.addAction(action)
            button = bar.widgetForAction(action)
            button.setFixedSize(34,30)
            button.setAccessibleName(action.text())
            if text_only:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            return button

        def tool(symbol, title, callback, number=None):
            action = QAction(icon(symbol),title,bar)
            action.triggered.connect(callback)
            if number is not None:
                action.setObjectName(f'wsi-tool-{number}')
            return action

        def menu_button(symbol, title, number):
            button = QToolButton(bar)
            button.setObjectName(f'wsi-tool-{number}')
            button.setIcon(icon(symbol))
            button.setIconSize(QSize(22,22))
            button.setFixedSize(34,30)
            button.setToolTip(title)
            button.setAccessibleName(title)
            button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            return button

        modes = QActionGroup(bar)
        modes.setExclusionPolicy(QActionGroup.ExclusionPolicy.ExclusiveOptional)
        mode_actions = {}

        def sync_mode(kind):
            for key,action in mode_actions.items():
                action.setChecked(key == kind)

        self.view.mode_changed.connect(sync_mode)

        def mode(symbol, title, kind, number):
            def choose(checked):
                self.drawing.leave_tool()
                self.view.set_mode(kind if checked else 'pan')
                sync_mode(self.view.mode)
                self.view.setFocus()
            action = tool(symbol,title,choose,number)
            action.setCheckable(True)
            action.setChecked(kind == 'pan')
            modes.addAction(action)
            mode_actions[kind] = action
            return pin(action)

        files = menu_button('monitor','打开切片 / 切片浏览器',1)
        file_menu = QMenu(files)
        file_menu.addAction('打开切片文件…',self.choose_slide)
        file_menu.addAction('浏览切片文件夹…',self.browse_folder)
        files.setMenu(file_menu)
        bar.addWidget(files)
        details = menu_button('slide','切片操作与信息',2)
        commands = QMenu(details)
        commands.addAction('切片信息（可复制）',self.slide_details)
        commands.addAction('导入细胞表 / GeoJSON ROI',self.import_table)
        commands.addAction('切片格式转换…',self.choose_conversion)
        commands.addAction('像素坐标与通道强度探针',self.show_probe)
        commands.addSeparator()
        commands.addAction('保存工程（.spca.json）…',self.save_project)
        commands.addAction('打开工程（.spca.json）…',self.open_project)
        details.setMenu(commands)
        bar.addWidget(details)
        self.overview_action = tool('target','鸟瞰导航与轨迹',self.toggle_minimap,3)
        self.overview_action.setCheckable(True)
        self.overview_action.setChecked(True)
        pin(self.overview_action)
        self.lens_action = tool('zoom','悬浮局部放大镜',self.toggle_lens,4)
        self.lens_action.setCheckable(True)
        lens_button = pin(self.lens_action)
        lens_menu = QMenu(lens_button)
        lens_menu.addAction('框选放大',lambda: self.view.set_mode('zoom'))
        lens_button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        lens_button.customContextMenuRequested.connect(lambda p: lens_menu.popup(lens_button.mapToGlobal(p)))
        pin(tool('barcode','切片标签与宏观扫描图',self.slide_preview,5))
        bar.addSeparator()
        mode('hand','平移拖动','pan',6)
        pin(tool('pen','区域标注工具',self.annotation_notice,7))
        pin(tool('rotate','翻转及旋转',self.show_orientation,8))
        ruler = mode('ruler','物理微米测距（右键校准）','ruler',9)
        ruler_menu = QMenu(ruler)
        ruler_menu.addAction('校准物理分辨率…',self.calibrate)
        ruler.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        ruler.customContextMenuRequested.connect(lambda pos: ruler_menu.popup(ruler.mapToGlobal(pos)))
        camera = pin(tool('camera','高清截图面板',self.save_snapshot,10))
        export_menu = QMenu(camera)
        export_menu.addAction('高清截图…',self.save_snapshot)
        export_menu.addAction('批量导出视野/标注通道图与数据…',lambda:self.choose_fov())
        camera.setMenu(export_menu)
        camera.setFixedWidth(46)
        camera.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        bar.addSeparator()
        pin(tool('fit','适应窗口',lambda:self.view.fit_slide(animate=True),11))
        self.quick_actions = {}
        for power in (2,5,10,20,40,63):
            action = QAction(f'{power}x',bar)
            action.setToolTip(f'跳转到 {power} 倍')
            action.triggered.connect(lambda _checked=False, power=power: self.set_magnification(power))
            action.setCheckable(True)
            self.quick_actions[power] = action
            pin(action,True)
        self.one_to_one = QAction('1:1',bar)
        self.one_to_one.setCheckable(True)
        self.one_to_one.setToolTip('一个原图像素对应一个物理屏幕像素')
        self.one_to_one.triggered.connect(lambda:self.view.navigate_to(1/self.view.devicePixelRatioF()))
        pin(self.one_to_one,True)
        capsule = QWidget(bar)
        capsule.setObjectName('zoomCapsule')
        capsule.setFixedSize(91,29)
        capsule_row = QHBoxLayout(capsule)
        capsule_row.setContentsMargins(5,3,4,3)
        capsule_row.setSpacing(4)
        zoom_label = QLabel(capsule)
        zoom_label.setPixmap(icon('zoom').pixmap(QSize(15,15)))
        capsule_row.addWidget(zoom_label)
        self.magnification = QLineEdit('1.0x',capsule)
        self.magnification.setObjectName('wsiZoom')
        self.magnification.setAccessibleName('当前倍率')
        self.magnification.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.magnification.setMaxLength(14)
        self.magnification.setToolTip('输入倍率并按回车；无物镜元数据时显示像素倍率。')
        self.magnification.returnPressed.connect(self._commit_magnification)
        capsule_row.addWidget(self.magnification,1)
        bar.addWidget(capsule)
        bar.addSeparator()
        self.histogram = pin(tool('histogram','色彩与直方图调节',lambda: self._open_lut(),12))
        self.puzzle = menu_button('puzzle','插件与空间分析',13)
        self.puzzle_menu = QMenu(self.puzzle)
        self.plugins = builtin_plugins(self)
        self.plugin_actions = render_plugins(self.puzzle_menu,self.plugins,self._reserved_plugin)
        self.analysis_action = self.plugin_actions['spatial-analysis']
        self.puzzle.setMenu(self.puzzle_menu)
        bar.addWidget(self.puzzle)
        spacer = QWidget(bar)
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        pin(tool('help','快捷键与使用帮助',self.show_help,14))
        pin(tool('gear','界面与校准设置',self.show_settings,15))
        for key,scale in (('+',1.1),('=',1.1),('-',1/1.1),('Shift+=',1.3),('Shift+-',1/1.3)):
            self._shortcut(key,lambda scale=scale: self.view.set_camera(self.view.zoom*scale))
        self._shortcut('0',lambda:self.view.fit_slide(animate=True))
        for index,power in enumerate(self.quick_actions,1):
            self._shortcut(str(index),lambda power=power:self.set_magnification(power))
        self._shortcut('7',self.one_to_one.trigger)
        self._shortcut('N',self.overview_action.trigger)
        self._shortcut('M',self.lens_action.trigger)
        self._shortcut('L',self.slide_preview)
        self._shortcut('C',self._open_lut)
        for key,delta in (('Ctrl+R',1),('Ctrl+L',-1),('Ctrl+Shift+R',10),('Ctrl+Shift+L',-10)):
            self._shortcut(key,lambda delta=delta:self.view.set_camera(angle=self.view.angle+delta))
        self._shortcut('Shift+Q',lambda:self.view.set_camera(angle=0))
        self._shortcut('Ctrl+H',lambda:self.view.set_camera(flips=(not self.view.flip_x,self.view.flip_y)))
        self._shortcut('Ctrl+U',lambda:self.view.set_camera(flips=(self.view.flip_x,not self.view.flip_y)))
        self._shortcut('F11',lambda:self.showNormal() if self.isFullScreen() else self.showFullScreen())

    def _shortcut(self,key,callback):
        shortcut = QShortcut(QKeySequence(key),self)
        shortcut.setObjectName('wsi-shortcut-'+key)
        shortcut.activated.connect(callback)

    def _slide_summary(self):
        if self.reader is None:
            self.statusBar().showMessage('请先打开切片。',4000)
            return
        info = self.reader.info
        w,h = info.sizes[0]
        objective = f'{info.objective:g}x' if info.objective else '未记录'
        coordinates = self.view.coordinates
        scale = (f'{coordinates.x_um:.6g} × {coordinates.y_um:.6g} µm/px'
                 if coordinates.calibrated else '未校准')
        summary = (f'{self.reader.path.name}\n\n尺寸：{w:,} × {h:,} px\n'
                   f'物镜：{objective}\n分辨率：{scale}\n金字塔：{len(info.sizes)} 层\n'
                   f'通道：{"、".join(info.channels)}\n显示白电平上限：{info.white}')
        extra = getattr(self.reader,'scan_properties',lambda: {})()
        scan = '\n'.join(f'{k}: {v[:170]}' for k,v in extra.items()
                         if any(word in k.lower() for word in ('scan','vendor','camera','objective','mpp')))
        return summary + ('\n\n扫描参数\n'+scan[:2200] if scan else '')

    def slide_details(self):
        summary = self._slide_summary()
        if not summary:
            return
        msg = QMessageBox(self)
        msg.setWindowTitle('切片信息')
        msg.setTextFormat(Qt.TextFormat.PlainText)
        msg.setText(summary)
        copy = msg.addButton('复制',QMessageBox.ButtonRole.ActionRole)
        copy.clicked.connect(lambda: QApplication.clipboard().setText(summary))
        msg.addButton(QMessageBox.StandardButton.Close)
        msg.exec()

    def browse_folder(self):
        recent = folders(self.preferences,'recent-slide-folders')
        here = self.reader.path.parent if self.reader else next((Path(p) for p in recent if Path(p).is_dir()),Path.home())
        dialog = LocalSlides(self,here)
        if dialog.exec() and dialog.path:
            self.load_slide(dialog.path,ask_convert=True)
        dialog.deleteLater()

    def slide_preview(self):
        if not self.reader:
            return
        if self.preview_dialog is not None:
            self.preview_dialog.close()
            return
        reader = self.reader
        summary = self._slide_summary()
        def accept(result):
            if self.reader is reader:
                self.preview_dialog = show_associations(self,summary,result)
                self.preview_dialog.finished.connect(lambda: setattr(self,'preview_dialog',None))
        self._submit(lambda _c,_p: slide_associations(reader.path),accept)

    def annotation_notice(self):
        self.view.leave_ruler()
        self.annotation_tools.toggle()

    def toggle_layer_manager(self):
        self.puzzle_menu.hide()
        if self.layers.isVisible():
            self.layers.hide()
        else:
            self.layers.show()

    def _show_measurement(self,value):
        self.statusBar().showMessage('测量：'+self.view.measurement_label(value))

    def _clear_measurement_status(self):
        if self.statusBar().currentMessage().startswith('测量：'):
            self.statusBar().clearMessage()

    def _show_native_zoom_notice(self):
        if not self.view.ruler_text:
            self.statusBar().showMessage('1:1 · 一个切片像素对应一个屏幕像素',1800)

    def show_phase_notice(self,title,phase,description):
        box = QMessageBox(self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.setWindowTitle(title)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(f'{title}\n{phase}')
        box.setInformativeText(description)
        box.show()
        return box

    def _reserved_plugin(self,plugin):
        self.show_phase_notice(plugin.title,plugin.phase_label,plugin.tooltip)

    def toggle_lens(self,enabled):
        if self.reader is None:
            self.lens_action.setChecked(False)
            return
        if enabled:
            self.view.leave_ruler()
            self.lens.show()
            self.lens.raise_()
            self.lens.attach()
        else:
            self.lens.hide()
            self.lens.detach()

    def toggle_compare(self,on):
        self.comparison.setVisible(on)
        if on:
            self.splitter.setSizes([self.splitter.width()//2]*2)
            if self.comparison.engine.reader is None and self.reader:
                self.comparison.open_same()
            elif self.comparison.engine.reader:
                self.comparison.engine.refresh()
        else:
            self.splitter.setSizes([self.splitter.width(),0])
            if self.comparison.engine.reader:
                self.comparison.engine.set_reader(None)

    def show_orientation(self):
        if self.reader is None:
            return
        if self.orientation is not None and self.orientation.isVisible():
            self.orientation.close()
            return
        self.orientation = OrientationDialog(self)
        self.orientation.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.orientation.finished.connect(lambda: setattr(self,'orientation',None))
        self.orientation.show()

    def show_probe(self):
        if self.probe_dialog is None:
            self.probe_dialog = QDialog(self,Qt.WindowType.Tool)
            self.probe_dialog.setWindowTitle('Pixel Information · 原始强度')
            form = QVBoxLayout(self.probe_dialog)
            self.probe_label = QLabel('移动光标读取最细层的原始像素。',self.probe_dialog)
            self.probe_label.setTextFormat(Qt.TextFormat.PlainText)
            self.probe_label.setMinimumWidth(290)
            form.addWidget(self.probe_label)
            self.probe_dialog.finished.connect(lambda: self.view.set_nearest_pixels(False))
        self.probe_dialog.setVisible(not self.probe_dialog.isVisible())
        self._update_probe_sampling()
        self._schedule_probe()

    def _update_probe_sampling(self):
        active = self.probe_dialog is not None and self.probe_dialog.isVisible()
        self.view.set_nearest_pixels(bool(active and self.reader and self.view.zoom*self.view.devicePixelRatioF() >= 1))

    def _schedule_probe(self):
        if (self.probe_dialog is not None and self.probe_dialog.isVisible()
                and not self.probe_timer.isActive() and not self.closing):
            self.probe_timer.start()

    def _sample_probe(self):
        reader = self.reader
        if (reader is None or self.probe_dialog is None or not self.probe_dialog.isVisible()
                or self.probe_task is not None or self.closing):
            return
        x,y = floor(self.last_point.x()),floor(self.last_point.y())
        w,h = reader.info.sizes[0]
        if not (0 <= x < w and 0 <= y < h):
            self.probe_label.setText('光标在切片像素范围外。')
            return
        task = CancellableTask(lambda _c,_p: reader.read_region(0,x,y,1,1)[0,0].tolist())
        self.probe_task = task
        task.signals.result.connect(lambda values: self._accept_probe(reader,x,y,values))
        task.signals.error.connect(lambda *_: self._accept_probe(reader,x,y,None))
        task.signals.finished.connect(lambda: self._probe_finished(task,x,y))
        self.runner.pool.start(task)

    def _accept_probe(self,reader,x,y,values):
        if self.reader is reader and not self.closing and self.probe_dialog.isVisible():
            um = self.view.coordinates.pixel_to_um(x,y)
            calibrated = '' if self.view.coordinates.calibrated else '（估计）'
            levels = '\n'.join(f'{name}  {val}' for name,val in zip(reader.info.channels,values,strict=True)) if values else '不可读取'
            zoom = self.view.zoom*(self.objective or 1)*self.view.devicePixelRatioF()
            self.probe_label.setText(f'原始层 X {x} · Y {y} px\nX {um[0]:.3f} · Y {um[1]:.3f} µm{calibrated}'
                                     f'\n当前倍率 {zoom:.2f}x\n\n{levels}')

    def _probe_finished(self,task,x,y):
        if self.probe_task is task:
            self.probe_task = None
            if (x,y) != (floor(self.last_point.x()),floor(self.last_point.y())):
                self._schedule_probe()

    def _read_view_settings(self):
        self.view.wheel_direction = -1 if self.preferences.value('wheel-reversed',False,type=bool) else 1
        self.view.scale_color = QColor(self.preferences.value('scale-color','#F5F6F7'))
        self.view.scale_background = QColor(self.preferences.value('scale-background','#BE0D0F12'))
        if self.preferences.value('scale-opaque',False,type=bool):
            self.view.scale_background.setAlpha(255)
        self.base.set_budget(max(128,min(1024,self.preferences.value('tile-cache-mib',256,type=int)))*1024**2)
        self.runner.pool.setMaxThreadCount(max(1,min(16,self.preferences.value('decode-threads',4,type=int))))
        self.view.zoom_limit = self.preferences.value('apply-zoom-limit',False,type=bool)
        self.view.smooth_navigation = self.preferences.value('smooth-navigation',True,type=bool)
        if self.view.zoom > self.view.maximum_zoom():
            self.view.set_camera(self.view.maximum_zoom())
        self.view.viewport().update()

    def show_settings(self):
        from PySide6.QtWidgets import QTabWidget

        dialog = QDialog(self)
        dialog.setWindowTitle('切片浏览设置')
        layout = QFormLayout(dialog)
        tabs = QTabWidget(dialog)
        tabs.setStyleSheet('QTabWidget::pane{background:#202329;border:1px solid #4c5a6c;}'
                           'QWidget#annotationOptionsPage{background:#202329;}')
        browsing = QWidget(tabs)
        browsing.setObjectName('annotationOptionsPage')
        tabs.addTab(browsing,'切片浏览')
        annotation = AnnotationSettings(self,tabs)
        layout.addRow(tabs)
        form = QFormLayout(browsing)
        embedded = QCheckBox('打开切片时优先应用内嵌色彩参数（默认开启）',dialog)
        embedded.setChecked(self.apply_embedded)
        auto = QCheckBox('无内嵌设置时自动应用组织感知最佳适配',dialog)
        auto.setChecked(self.auto_start)
        reverse = QCheckBox('反转鼠标滚轮缩放方向',dialog)
        reverse.setChecked(self.view.wheel_direction < 0)
        budget = QSpinBox(dialog)
        budget.setRange(128,1024)
        budget.setValue(self.base.cache.limit//1024**2)
        budget.setSuffix(' MiB')
        form.addRow(embedded)
        form.addRow(auto)
        form.addRow(reverse)
        form.addRow('主视图瓦片缓存',budget)
        threads = QSpinBox(dialog)
        threads.setRange(1,16)
        threads.setValue(self.runner.pool.maxThreadCount())
        form.addRow('后台解码线程数',threads)
        display_flags = {}
        for key,title in (('apply-zoom-limit','限制最大超采样倍率（4× 原始像素）'),
                          ('smooth-navigation','平滑缩放过渡'),('scale-opaque','比例尺使用不透明背景')):
            check = QCheckBox(title,dialog)
            check.setChecked(self.preferences.value(key,key == 'smooth-navigation',type=bool))
            display_flags[key] = check
            form.addRow(check)
        colors = {'scale-color':self.view.scale_color,'scale-background':self.view.scale_background}
        def choose(key,button):
            selected = QColorDialog.getColor(colors[key],dialog,options=QColorDialog.ColorDialogOption.ShowAlphaChannel)
            if selected.isValid():
                colors[key]=selected
                button.setText(selected.name(QColor.NameFormat.HexArgb))
        for key,title in (('scale-color','比例尺颜色'),('scale-background','比例尺背景')):
            button = QPushButton(colors[key].name(QColor.NameFormat.HexArgb),dialog)
            button.clicked.connect(lambda _=False,key=key,b=button: choose(key,b))
            form.addRow(title,button)
        help_button = QPushButton('快捷键速查',dialog)
        help_button.clicked.connect(self.show_help)
        form.addRow(help_button)
        projects = QHBoxLayout()
        for text,callback in (('保存工程（.spca.json）…',self.save_project),('打开工程（.spca.json）…',self.open_project)):
            button = QPushButton(text,dialog)
            button.clicked.connect(callback)
            projects.addWidget(button)
        form.addRow(projects)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel,dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if dialog.exec():
            annotation.accept()
            self.auto_start = auto.isChecked()
            self.apply_embedded = embedded.isChecked()
            self.preferences.setValue('auto-start',self.auto_start)
            self.preferences.setValue('embedded-color-adjust',self.apply_embedded)
            self.preferences.setValue('wheel-reversed',reverse.isChecked())
            self.preferences.setValue('tile-cache-mib',budget.value())
            self.preferences.setValue('decode-threads',threads.value())
            for key,check in display_flags.items():
                self.preferences.setValue(key,check.isChecked())
            for key,color in colors.items():
                self.preferences.setValue(key,color.name(QColor.NameFormat.HexArgb))
            self._read_view_settings()
        dialog.deleteLater()

    def paint_labels(self,painter):
        if self.region_group.isVisible():
            paint_labels(painter,self.view,self.annotation_state.records.values(),self.annotation_options,
                         self.annotation_state.active_analysis_annotation_id)
            if self.view.coordinates.calibrated:
                self.annotation_state.paint_measurements(painter)
        if self.view._capture_decoration is None and self.view.drawing is not None:
            self.view.drawing.paint_screen(painter)

    def show_help(self):
        QMessageBox.information(self,'切片浏览 · 快捷键',
            '滚轮：鼠标锚点缩放（Shift 加速）\n+ / −：微调倍率（Shift 加速）\n'
            '0 适应窗口；1–7：2× / 5× / 10× / 20× / 40× / 63× / 1:1\n'
            'N 鸟瞰图 · M 放大镜 · L 标签 · C 色彩 · F11 全屏\n'
            'Ctrl+R / Ctrl+L 顺 / 逆时针旋转 1°（Shift 为 10°）；Shift+Q 复位\n'
            'Ctrl+H / Ctrl+U 水平 / 垂直翻转\n数字倍率框：输入后按 Enter\n'
            '测距：两次单击或拖线，右键清除；单击左上标尺校准\n'
            '彩色通道单击切换，右键选伪彩；左端圆环切换单通道灰度。')

    def _spin(self, low, high, default, places, suffix):
        field = QDoubleSpinBox(self)
        field.setDecimals(places)
        field.setRange(low,high)
        field.setValue(default)
        field.setSuffix(suffix)
        field.setKeyboardTracking(False)
        return field

    def _make_layers(self):
        self.layer_controller = LayerController(self)
        self.layers = self.layer_controller.panel
        self.round_x = self._spin(-1_000_000,1_000_000,0,2,' px')
        self.round_y = self._spin(-1_000_000,1_000_000,0,2,' px')
        for spin in (self.round_x,self.round_y):
            spin.hide()
            spin.setSingleStep(.5)
            spin.valueChanged.connect(self._align_round)
        self.atlas_x = self._spin(-1_000_000,1_000_000,0,2,' px')
        self.atlas_y = self._spin(-1_000_000,1_000_000,0,2,' px')
        self.atlas_scale = self._spin(.0001,1000,1,4,'×')
        for field in (self.atlas_x,self.atlas_y,self.atlas_scale):
            field.hide()

    @property
    def layer_controls(self):
        aliases = {'原始图像':'base','标注 / ROI':'regions','细胞质心':'cells','细胞分割层':'cells','多轮扫描':'round'}
        return {alias:self.layers.controls[key] for alias,key in aliases.items() if key in self.layers.controls}

    def _make_channels(self):
        box = QWidget(self)
        box.setObjectName('channels')
        root = QHBoxLayout(box)
        root.setContentsMargins(6,3,6,3)
        root.setSpacing(5)
        self.channel_reset = QToolButton(box)
        self.channel_reset.setIcon(icon('rainbow'))
        self.channel_reset.setIconSize(QSize(20,20))
        self.channel_reset.setFixedSize(34,28)
        self.channel_reset.setToolTip('切换多通道彩色 / 单通道灰度')
        self.channel_reset.setAccessibleName('多通道彩色 / 单通道灰度')
        self.channel_reset.setCheckable(True)
        self.channel_reset.toggled.connect(self._set_gray)
        root.addWidget(self.channel_reset)
        buttons_view = QScrollArea(box)
        self.buttons_view = buttons_view
        buttons_view.setWidgetResizable(True)
        buttons_view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        buttons = QWidget(buttons_view)
        buttons.setObjectName('channelButtons')
        buttons_view.setStyleSheet('QScrollArea, QWidget#channelButtons {background:#141619;border:0;}')
        self.channel_row = QHBoxLayout(buttons)
        self.channel_row.setContentsMargins(1,0,1,0)
        self.channel_row.setSpacing(4)
        buttons_view.setWidget(buttons)
        root.addWidget(buttons_view,1)
        self.quick_slides = QToolButton(box)
        self.quick_slides.setIcon(icon('slide'))
        self.quick_slides.setObjectName('wsi-tool-18')
        self.quick_slides.setAccessibleName('快捷切片访问')
        self.quick_slides.setToolTip('快捷切片访问 · 最近打开目录与缩略图')
        self.quick_slides.setCheckable(True)
        self.quick_slides.setFixedSize(31,28)
        self.quick_slides.toggled.connect(self.quick_drawer.toggle)
        root.addWidget(self.quick_slides)
        self.meta = QLabel('未打开切片',box)
        self.meta.setObjectName('wsiCoordinates')
        root.addWidget(self.meta,1,Qt.AlignmentFlag.AlignRight)
        self.multi_button = QToolButton(box)
        self.multi_button.setIcon(icon('split'))
        self.multi_button.setFixedSize(31,28)
        self.multi_button.setCheckable(True)
        self.multi_button.setToolTip('MultiView · 左右双屏同步对比')
        self.multi_button.toggled.connect(self.toggle_compare)
        root.addWidget(self.multi_button)
        fold = QToolButton(box)
        fold.setText('‹')
        fold.setFixedSize(24,28)
        fold.setCheckable(True)
        fold.setToolTip('折叠或展开通道快捷键')
        fold.setAccessibleName('折叠或展开通道快捷键')
        fold.toggled.connect(lambda collapsed: (
            buttons_view.setVisible(not collapsed), self.channel_reset.setVisible(not collapsed),
            fold.setText('›' if collapsed else '‹')))
        root.addWidget(fold)

        self.lut_menu = ColorAdjust(self)
        self.focus_channel = self.lut_menu.tabs
        self.focus_channel.currentChanged.connect(self._focus_changed)
        self.sliders = self.lut_menu.extra
        self.gamma_slider = self.lut_menu.slider['gamma']
        self.lut_menu.changed.connect(self._adjust_lut)
        self.lut_menu.actions['fit'].clicked.connect(lambda: self.optimize_contrast('fit'))
        self.lut_menu.actions['contrast'].clicked.connect(lambda: self.optimize_contrast('contrast'))
        self.lut_menu.actions['filter'].toggled.connect(self._queue_background)
        self.lut_menu.background.valueChanged.connect(self._queue_background)
        self.lut_menu.current_area.toggled.connect(self._histogram_source)
        self.lut_menu.actions['reset'].clicked.connect(self._reset_channels)
        self.lut_menu.actions['save'].clicked.connect(self.save_color_adjust)
        self.lut_menu.actions['load'].clicked.connect(self.restore_color_adjust)
        bar = QToolBar('通道',self)
        bar.setObjectName('wsiChannels')
        bar.setMovable(False)
        bar.setFixedHeight(40)
        bar.addWidget(box)
        self.addToolBar(Qt.ToolBarArea.BottomToolBarArea,bar)

    def _open_lut(self, index=None, anchor=None):
        if not self.reader:
            self.statusBar().showMessage('请先打开切片。',3500)
            return
        if self.lut_menu.isVisible() and index is None:
            self.lut_menu.hide()
            return
        if index is not None:
            self.focus_channel.setCurrentIndex(index)
        if anchor is None:
            anchor = self.histogram.mapToGlobal(QPoint(0,self.histogram.height()))
        self.lut_menu.move(anchor)
        self.lut_menu.show()
        self.lut_menu.raise_()
        self._refresh_histogram()

    def _rebuild_channels(self):
        while self.channel_row.count():
            item = self.channel_row.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()
        self.focus_channel.blockSignals(True)
        self.focus_channel.clear()
        self.channel_buttons = []
        self.lut = list(self.base.display)
        self.lut_menu.histogram.set_series((),-1,255,())
        if self.reader is None or self.reader.info.composite:
            note = ('当前为复合视图格式，独立通道切换请使用 OME-TIFF / 多通道 TIFF' if self.reader else '未打开切片')
            self.channel_row.addWidget(QLabel(note,self.buttons_view.widget()))
            if self.reader:
                self.focus_channel.addItem('总体')
        else:
            for i,name in enumerate(self.reader.info.channels):
                button = QPushButton(name,self.buttons_view.widget())
                button.setFixedHeight(28)
                button.setCheckable(True)
                button.setChecked(True)
                self._skin_channel(button,self.lut[i].color or color_for(name,i))
                button.setToolTip(f'{name}：单击开关，右键选择伪彩')
                button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                button.customContextMenuRequested.connect(
                    lambda pos,index=i,widget=button: self._open_color(index,widget.mapToGlobal(pos)))
                button.toggled.connect(lambda state,index=i: self._channel_toggle(index,state))
                self.channel_row.addWidget(button)
                self.channel_buttons.append(button)
                self.focus_channel.addItem(name)
        self.channel_row.addStretch()
        self.focus_channel.blockSignals(False)
        self._focus_changed(self.focus_channel.currentIndex())
        self.channel_reset.setEnabled(bool(self.channel_buttons))
        self.lut_menu.actions['filter'].setEnabled(bool(self.channel_buttons))
        self._show_active_lut()

    def _focus_changed(self, i):
        if self.reader and 0 <= i < len(self.lut):
            self.lut_menu.sync(self.lut[i],self.reader.info.white,tuple(self.lut),i,
                               preserve_black=not self.reader.info.composite)

    def _show_active_lut(self):
        nondefault = has_adjustments(tuple(self.lut)) or bool(self._background_strength())
        if self.histogram.property('activeLut') != nondefault:
            self.histogram.setProperty('activeLut',nondefault)
            self.histogram.style().unpolish(self.histogram)
            self.histogram.style().polish(self.histogram)
            self.histogram.update()
        self.histogram.setToolTip('色彩与直方图调节 · 正在应用色彩调整' if nondefault else '色彩与直方图调节')

    @staticmethod
    def _skin_channel(button,color):
        c = QColor(color)
        fg = '#0C151B' if .2126*c.red()+.7152*c.green()+.0722*c.blue() > 133 else '#FFF'
        button.setStyleSheet(
            'QPushButton {background:#23262C;color:#AAB2BD;border:1px solid #454A54;'
            'padding:0 11px;border-radius:5px;font-weight:600;}'
            f'QPushButton:checked {{background:{color};color:{fg};border-color:{color};}}'
            'QPushButton:hover {border:1px solid #EAEEF6;}')

    def _open_color(self,index,anchor):
        if self.color_popup is not None:
            self.color_popup.close()
        token = self.slide_token
        default = self.default_lut[index].color
        popup = PseudoColor(self,self.reader.info.channels[index],self.lut[index].color or default,default)
        self.color_popup = popup
        popup.finished.connect(lambda: self._clear_color(popup))
        popup.selected.connect(lambda color: self._set_color(token,index,color))
        popup.save_requested.connect(self.save_color_adjust)
        screen = self.screen().availableGeometry()
        popup.adjustSize()
        popup.move(min(anchor.x(),screen.right()-popup.width()),min(anchor.y(),screen.bottom()-popup.height()))
        popup.show()

    def _clear_color(self,popup):
        if self.color_popup is popup:
            self.color_popup = None

    def _set_color(self,token,index,color):
        if token == self.slide_token and not self.closing:
            self.lut[index] = replace(self.lut[index],color=color)
            self._skin_channel(self.channel_buttons[index],color)
            self._focus_changed(self.focus_channel.currentIndex())
            self.lut_timer.start()

    def _schedule_histogram(self):
        if not self.closing and not self.view.is_interacting and self.lut_menu.isVisible():
            self.hist_timer.start()

    def _refresh_histogram(self):
        if self.view.is_interacting and self.lut_menu.current_area.isChecked():
            return
        i = self.focus_channel.currentIndex()
        if not self.closing and self.reader and 0 <= i < len(self.lut):
            if self.lut_menu.current_area.isChecked():
                samples = visible_series(self.view,self.base)
            elif self.thumbnail_raw is not None:
                scan = self.thumbnail_raw[::2,::2]
                if getattr(self.reader,'miniswhite',False):
                    scan = self.reader.info.white-np.minimum(self.reader.info.white,scan)
                samples = (scan[...,:3].reshape(-1),) if self.reader.info.composite else tuple(
                    scan[...,j].reshape(-1) for j in range(scan.shape[-1]))
            else:
                samples = ()
            self.lut_menu.sync(self.lut[i],self.reader.info.white,tuple(self.lut),i,samples,
                               preserve_black=not self.reader.info.composite)

    def _histogram_source(self,*_):
        if not self.lut_menu.current_area.isChecked():
            self._request_overview(force=True)
        self._schedule_histogram()

    def _background_strength(self):
        return self.lut_menu.background.value() if self.lut_menu.actions['filter'].isChecked() else 0

    def _queue_background(self,*_):
        if not self.closing:
            self.lut_timer.start()

    def _sync_channel_buttons(self):
        for i,button in enumerate(self.channel_buttons):
            button.blockSignals(True)
            button.setChecked(i == self.gray_index if self.gray_index is not None else self.lut[i].enabled)
            button.blockSignals(False)

    def _set_gray(self,enabled):
        if self.channel_buttons:
            self.gray_index = max(self.focus_channel.currentIndex(),0) if enabled else None
            self._sync_channel_buttons()
            self._apply_lut()

    def _channel_toggle(self,index,enabled):
        if self.gray_index is not None:
            self.gray_index = index
            self._sync_channel_buttons()
        else:
            self.lut[index] = replace(self.lut[index],enabled=enabled)
        self.focus_channel.setCurrentIndex(index)
        self.lut_timer.start()

    def _adjust_lut(self):
        i = self.focus_channel.currentIndex()
        if 0 <= i < len(self.lut):
            self.lut[i] = self.lut_menu.values(self.lut[i],self.reader.info.white)
            self._focus_changed(i)
            self.lut_timer.start()

    def _apply_lut(self):
        if not self.closing and self.reader:
            self._show_active_lut()
            self.base.gray_channel = self.gray_index
            self.base.set_background(self._background_strength())
            self.base.set_display(self.lut)
            self.lens.set_display()
            self._paint_minimap()
            self._request_auto_roi()
            if self.segmentation is not None:
                self.segmentation.refresh_detections_thumbnails()

    def _reset_channels(self):
        if self.reader is None:
            return
        self.lut_menu.actions['filter'].setChecked(False)
        self._replace_display(self.default_lut,None)

    def _replace_display(self,controls,gray):
        self.lut = list(controls)
        self.gray_index = gray
        self.channel_reset.blockSignals(True)
        self.channel_reset.setChecked(gray is not None)
        self.channel_reset.blockSignals(False)
        if gray is not None:
            self.focus_channel.setCurrentIndex(gray)
        for i,(control,button) in enumerate(zip(self.lut,self.channel_buttons,strict=False)):
            self._skin_channel(button,control.color or color_for(button.text(),i))
        self._sync_channel_buttons()
        self._focus_changed(self.focus_channel.currentIndex())
        self.lut_timer.stop()
        self._apply_lut()

    def save_color_adjust(self):
        reader = self.reader
        if reader is None:
            return
        default = reader.path.with_name(reader.path.name+PROFILE_SUFFIX)
        path,_ = QFileDialog.getSaveFileName(self,'保存当前色彩配置',str(default),f'色彩配置 (*{PROFILE_SUFFIX})')
        if not path or self.reader is not reader:
            return
        if not path.casefold().endswith(PROFILE_SUFFIX):
            path += PROFILE_SUFFIX
        try:
            write_color_profile(Path(path),reader,tuple(self.lut),self.gray_index)
        except (OSError,ValueError) as error:
            self._show_error(str(error))
        else:
            self.statusBar().showMessage('已保存独立 JSON；源切片未改写。',5000)

    def restore_color_adjust(self):
        reader = self.reader
        if reader is None:
            return
        default = reader.path.with_name(reader.path.name+PROFILE_SUFFIX)
        path,_ = QFileDialog.getOpenFileName(self,'恢复当前切片色彩配置',str(default),f'色彩配置 (*{PROFILE_SUFFIX})')
        if not path or self.reader is not reader:
            return
        try:
            settings,gray = read_color_profile(Path(path),reader)
        except (OSError,ValueError) as error:
            self._show_error(str(error))
        else:
            self._replace_display(settings,gray)
            self.statusBar().showMessage('已恢复当前切片的色彩配置。',5000)

    def optimize_contrast(self, method='contrast'):
        i = self.focus_channel.currentIndex()
        reader = self.reader
        if i < 0 or reader is None:
            return
        if method == 'fit':
            previous = self.lut[i]
            def accept(levels):
                if self.reader is reader and self.lut[i] == previous:
                    fit = levels[i]
                    self.lut[i] = replace(previous,low=fit.low,high=fit.high,gamma=fit.gamma,brightness=100,contrast=100)
                    self._refresh_histogram()
                    self._apply_lut()
            self._submit(lambda _cancel,_progress: automatic_display(reader),accept)
            return
        sample = visible_samples(self.view,self.base,i)
        v = sample[sample > 0] if not self.reader.info.composite else sample
        if len(v) < 16:
            self.statusBar().showMessage('当前视野有效像素不足，未调整。',4000)
            return
        ceiling = self.reader.info.white
        c = self.lut[i]
        a,b = np.percentile(v,(2,98))
        if a < b:
            low,high = round(float(a)),round(float(b))
            if low < high:
                self.lut[i] = replace(c,low=low/ceiling,high=high/ceiling,contrast=100,brightness=100,gamma=1.)
        self._refresh_histogram()
        self._apply_lut()

    def _show_error(self,message):
        self.statusBar().showMessage(f'无法完成：{message}',15000)

    def _submit(self, work, acceptance):
        if self.task is not None or self.closing:
            self.statusBar().showMessage('已有切片读取/转换任务运行中。',3000)
            return
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_button.show()
        task = CancellableTask(work)
        self.task = task
        task.signals.result.connect(lambda result: acceptance(result) if not self.closing else None)
        task.signals.progress.connect(self._on_progress)
        task.signals.error.connect(lambda message,_trace: self._show_error(message) if not self.closing else None)
        task.signals.cancelled.connect(lambda: self.statusBar().showMessage('已取消。',3000) if not self.closing else None)
        task.signals.finished.connect(lambda: self._finished(task))
        self.runner.pool.start(task)

    def _on_progress(self, percent, message):
        if not self.closing:
            self.progress.setValue(percent)
            self.statusBar().showMessage(message)

    def _finished(self, task):
        if not self.closing and self.task is task:
            self.task = None
            self.progress.hide()
            self.cancel_button.hide()
            if self.followup is not None:
                self.followup_timer.start(0)

    def _followup(self):
        action, self.followup = self.followup, None
        if action is not None and not self.closing:
            action()

    def cancel_work(self):
        if self.task is not None:
            self.task.cancel()

    def choose_slide(self):
        name,_ = QFileDialog.getOpenFileName(self,'打开切片','',SLIDE_FILTER)
        if name:
            self.load_slide(Path(name),ask_convert=True)

    def load_slide(self,path,*,ask_convert=False):
        auto,embedded = self.auto_start,self.apply_embedded
        def work(cancel,progress):
            progress(20,'正在读取切片索引…')
            reader = open_slide(path)
            try:
                if cancel.is_set():
                    reader.close()
                    return None
                controls = opening_display(reader,embedded=embedded,best_fit=auto)
                if cancel.is_set():
                    reader.close()
                    return None
            except Exception:
                reader.close()
                raise
            return reader, controls

        def accept(result):
            reader, controls = result
            self.set_slide(reader, controls)
            if ask_convert and reader.info.conversion_recommended:
                self.followup = self._offer_conversion
        self._submit(work,accept)

    def _offer_conversion(self):
        if self.closing or not self.reader:
            return
        source = self.reader.path
        choice = QMessageBox.question(self,'转换为分块金字塔',
            '该大 TIFF 没有原生金字塔。是否转换为无损分块 OME-TIFF，保留原始通道、位深和已知物理像素尺寸？')
        if choice == QMessageBox.StandardButton.Yes:
            name,_ = QFileDialog.getSaveFileName(self,'保存金字塔 OME-TIFF',str(source.with_suffix('.pyramid.ome.tiff')),
                                                'OME TIFF (*.ome.tiff)')
            if name:
                self.convert_many([(source,Path(name))],auto_open=True)

    def choose_fov(self, *, annotations=False):
        if self.reader is None:
            self.statusBar().showMessage('请先打开切片。',3000)
            return
        from spatial_protein_app.ui.wsi.fov_dialog import FovDialog

        dialog = FovDialog(self,annotations)
        if dialog.exec():
            dialog.start()
        dialog.deleteLater()

    def choose_conversion(self, *, prefill=()):
        from spatial_protein_app.ui.wsi_conversion_dialog import SlideConversionDialog

        dialog = SlideConversionDialog(self)
        dialog.add_paths(prefill)
        if prefill and all(path.suffix.casefold() == '.mrxs' for path in prefill):
            dialog.mode.setCurrentIndex(dialog.mode.findData('color'))
        elif any(path.suffix.casefold() == '.mrxs' for path in prefill):
            dialog.mode.setCurrentIndex(dialog.mode.findData('mixed'))
        if dialog.exec():
            self.convert_many(dialog.pairs(), **dialog.values())
        dialog.deleteLater()

    def convert_many(self,pairs,auto_open=False,compression='zstd',*,mode='ome',level=0,coordinates=None,workers=1,
                     quality=80,mask_threshold=0,auto_display_adjust: bool = True,bit_depth_mode: str = 'linear',
                     skip=False):
        if not pairs:
            return
        def work(cancel,progress):
            results = []
            errors = []
            start = perf_counter()
            skipped,notes = [],[]
            def size(path):
                folder = path.with_suffix('') if path.suffix.lower()=='.mrxs' else path
                return ((path.stat().st_size if path.is_file() else 0)
                        + (sum(p.stat().st_size for p in folder.iterdir() if p.is_file()) if folder.is_dir() else 0))
            percentages = [0]*len(pairs)
            guard = Lock()
            def convert(entry):
                index,(src,dst) = entry
                if cancel.is_set():
                    return None, None
                def update(n,msg):
                    with guard:
                        if not n and ('满量程' in msg or '未知' in msg or '8-bit' in msg):
                            notes.append(f'{src.name}：{msg}')
                        percentages[index] = n
                        progress(sum(percentages)//len(pairs),f'{src.name} · {msg}')
                service = SlideConverterService()
                try:
                    entry_mode = conversion_mode(src,mode)
                    if skip and (dst.exists() or entry_mode=='mrxs' and dst.with_suffix('').exists()):
                        skipped.append(dst)
                        update(100,'跳过已有目标')
                        return None,None
                    if entry_mode in ('ome','jpeg','mrxs'):
                        path = service.convert(
                            src,
                            dst,
                            cancel,
                            update,
                            compression,
                            coordinates,
                            quality=quality,
                            mask_threshold=mask_threshold,
                            auto_display_adjust=auto_display_adjust,
                            bit_depth_mode=bit_depth_mode,
                        )
                    else:
                        path = service.convert_mrxs(src,dst,cancel,update,mode=entry_mode,level=level,
                                                    compression=compression,coordinates=coordinates)
                    return (path,size(src),size(path)),None
                except Exception as error:
                    update(100,'未完成')
                    return None,f'{src.name}：{error}'
            with ThreadPoolExecutor(max_workers=max(1,min(2,workers)),thread_name_prefix='slide-convert') as pool:
                for path,error in pool.map(convert,enumerate(pairs)):
                    if path is not None:
                        results.append(path)
                    if error:
                        errors.append(error)
            return results,errors,notes,len(skipped),perf_counter()-start

        def accept(payload):
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            completed,errors,notes,skipped,elapsed = payload
            results = [item[0] for item in completed]
            before,after = (sum(item[i] for item in completed) for i in (1,2))
            summary = f'转换成功 {len(results)} 份，跳过 {skipped} 份，失败 {len(errors)} 份 · {elapsed:.1f} 秒'
            self.statusBar().showMessage(summary,8000)
            if not auto_open or errors:
                box = QMessageBox(self)
                box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
                box.setWindowTitle('切片转换报告')
                box.setTextFormat(Qt.TextFormat.PlainText)
                box.setText(summary)
                if before:
                    box.setInformativeText(f'成功项：{before/2**20:.2f} → {after/2**20:.2f} MiB（{after/before-1:+.1%}）')
                if errors or notes:
                    box.setDetailedText('\n'.join(errors+notes))
                folder = QUrl.fromLocalFile(str(pairs[0][1].parent))
                box.addButton('打开输出目录',QMessageBox.ButtonRole.ActionRole).clicked.connect(lambda: QDesktopServices.openUrl(folder))
                if len(results)==1 and results[0].is_file():
                    box.addButton('立即打开',QMessageBox.ButtonRole.ActionRole).clicked.connect(lambda:self.load_slide(results[0]))
                box.addButton(QMessageBox.StandardButton.Close)
                box.show()
            if auto_open and results:
                path = results[-1]
                self.followup = lambda: self.load_slide(path)
        self._submit(work,accept)

    def set_slide(self,reader,controls=None):
        self.slide_token += 1
        if self.tma is not None:
            self.tma.reset()
        if self.segmentation is not None:
            self.segmentation.update_scope()
        self.roi_extractor.cancel(notify=False)
        self.drawing.leave_tool()
        self.clear_marker_analysis()
        self.project_extensions = {}
        self.linked = False
        self.pushed = None
        self.lut_timer.stop()
        self.hist_timer.stop()
        self.lens.detach()
        self.probe_timer.stop()
        retire_task(self.probe_task)
        self.probe_task = None
        if self.orientation is not None:
            self.orientation.close()
        if self.preview_dialog is not None:
            self.preview_dialog.close()
        self.lut_menu.hide()
        self.lut_menu.actions['filter'].setChecked(False)
        if self.color_popup is not None:
            self.color_popup.close()
        self.gray_index = None
        self.channel_reset.blockSignals(True)
        self.channel_reset.setChecked(False)
        self.channel_reset.blockSignals(False)
        self.round.set_reader(None)
        self.atlas.set_reader(None)
        self.layer_controller.reset(restore_base=False)
        self.annotation_state.reset()
        for control in (self.round_x,self.round_y,self.atlas_x,self.atlas_y):
            control.setValue(0)
        self.atlas_scale.setValue(1)
        retire_task(self.thumbnail_task)
        self.thumbnail_task = None
        self.thumbnail_raw = None
        self.minimap.clear()
        self.minimap.history.clear()
        self.minimap.world = QRectF()
        self.minimap.hide()
        self.base.set_reader(reader)
        self.default_lut = initial_display(reader)
        self.base.display = opening_display(reader,embedded=self.apply_embedded) if controls is None else controls
        self.view.set_geometry(reader.info.sizes[0],reader.info.coordinates,
                               getattr(reader,'content_bounds', None),reader.path.stem)
        if self.segmentation is not None:
            self.segmentation.update_scope()
        self.marker_counter.reset(reader.path.stem)
        self.quick_drawer.remember(reader.path.parent)
        self.refresh_dataset()
        self._rebuild_channels()
        if self.lens_action.isChecked():
            self.lens.attach()
        self._schedule_probe()
        self.refresh_camera()
        self._request_overview()
        self.statusBar().showMessage('切片已打开；源图只读。',4000)

    def choose_overlay(self,engine):
        if engine is self.round:
            self.layer_controller.choose_scan()
        else:
            self.layer_controller.choose_atlas()

    def _align_round(self):
        self.layer_controller.apply_scan('round',(self.round_x.value(),self.round_y.value(),0.,1.),registered=True)

    def toggle_minimap(self):
        self.minimap.setVisible(self.overview_action.isChecked() and not self.minimap.pixmap().isNull())
        if self.overview_action.isChecked():
            if self.thumbnail_raw is not None:
                self._paint_minimap()
            else:
                self._request_overview()

    def _request_overview(self,force=False):
        reader = self.reader
        if (reader is None or self.thumbnail_task is not None
                or not (force or self.overview_action.isChecked())):
            return
        def work(_cancel,_progress):
            level = len(reader.info.sizes)-1
            width,height = reader.info.sizes[level]
            bounds = getattr(reader,'content_bounds',None)
            if bounds is None:
                extent = (0.,0.,*reader.info.sizes[0])
                left,top,right,bottom = 0,0,width,height
            else:
                x,y,w,h = bounds
                sx,sy = reader.info.scales[level]
                left,top = floor(x/sx),floor(y/sy)
                right,bottom = min(width,ceil((x+w)/sx)),min(height,ceil((y+h)/sy))
                extent = (left*sx,top*sy,(right-left)*sx,(bottom-top)*sy)
            if (right-left)*(bottom-top) > 512**2 and hasattr(reader,'sampled_overview'):
                return reader.sampled_overview(_cancel),extent
            if (right-left)*(bottom-top) > 512**2 or right <= left or bottom <= top:
                return None
            return reader.read_region(level,left,top,right-left,bottom-top),extent

        task = CancellableTask(work)
        self.thumbnail_task = task

        def accept(result):
            if not self.closing and self.reader is reader and result is not None:
                self.thumbnail_raw, extent = result
                self.minimap.world = QRectF(*extent)
                self._paint_minimap()
                self._schedule_histogram()
        task.signals.result.connect(accept)
        task.signals.finished.connect(lambda: self._thumb_finished(task))
        self.runner.pool.start(task)

    def _thumb_finished(self, task):
        if not self.closing and self.thumbnail_task is task:
            self.thumbnail_task = None

    def _paint_minimap(self):
        if self.reader is None or self.thumbnail_raw is None or not self.overview_action.isChecked():
            return
        pixels = compose(self.thumbnail_raw,self.reader.info,tuple(self.lut),
                         getattr(self.reader,'miniswhite',False),self.gray_index)
        self.minimap.setPixmap(pixmap(pixels).scaled(self.minimap.width()-6,self.minimap.height()-6,
                       Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
        self.minimap.move(max(0,self.view.viewport().width()-self.minimap.width()-9),9)
        self.minimap.show()
        self.minimap.track()

    def set_magnification(self, power):
        self.view.navigate_to(power/((self.objective or 1)*self.view.devicePixelRatioF()))

    def focus_cell_um(self, x_um: float, y_um: float, *, span_um: float = 160.0) -> bool:
        if self.reader is None or not self.view.coordinates.calibrated:
            return False
        if not (isfinite(x_um) and isfinite(y_um)):
            return False
        px, py = self.view.coordinates.um_to_pixel(x_um, y_um)
        min_dim = max(200, min(self.view.viewport().width(), self.view.viewport().height()))
        span_px = max(1.0, span_um / max(self.view.coordinates.x_um, 1e-6))
        target_zoom = min(self.view.maximum_zoom(), max(self.view.zoom, min_dim / span_px))
        self.view.navigate_to(target_zoom, center=QPointF(px, py))
        self.statusBar().showMessage(f'已定位至细胞：X {x_um:.1f} · Y {y_um:.1f} µm', 5000)
        return True

    def _commit_magnification(self):
        text = self.magnification.text().strip().lower().rstrip('x×').strip()
        self.magnification.setModified(False)
        try:
            power = float(text)
            if not isfinite(power) or power <= 0:
                raise ValueError
        except ValueError:
            self.statusBar().showMessage('请输入有效的正数倍率，例如 1.4。',3500)
        else:
            self.set_magnification(power)
        self.refresh_camera()

    def refresh_camera(self):
        # Qt scrolls viewport child widgets; keep the visible chrome anchored
        # on every move, but coalesce its informational updates.
        if self.minimap.isVisible():
            self.minimap.move(max(0,self.view.viewport().width()-self.minimap.width()-9),9)
        if self.layers.isVisible():
            self.layers.anchor()
        if self.marker_counter.isVisible():
            self.marker_counter.anchor()
        if self.lens.isVisible():
            self.lens.clamp()
        now = perf_counter()
        if self.view.is_interacting and now-self._last_camera_ui < .055:
            return
        self._last_camera_ui = now
        factor = self.view.zoom*(self.objective or 1)*self.view.devicePixelRatioF()
        if not self.magnification.hasFocus() or not self.magnification.isModified():
            self.magnification.setText(f'{factor:.1f}x' if factor >= .1 else '<0.1x')
        for power, action in self.quick_actions.items():
            action.setChecked(self.reader is not None and isclose(factor,power,rel_tol=.015))
        self.one_to_one.setChecked(self.reader is not None and isclose(
            self.view.zoom*self.view.devicePixelRatioF(),1.,rel_tol=.015))
        self.minimap.track()
        self._update_probe_sampling()
        self.refresh_status(self.last_point)

    def _navigation_state_changed(self,moving):
        if moving:
            self.hist_timer.stop()
        elif not self.closing:
            self.refresh_camera()
            self.view.viewport().update()
            self._schedule_histogram()

    def refresh_status(self, point):
        self.last_point = point
        if self.reader is None:
            return
        now = perf_counter()
        if self.view.is_interacting and now-self._last_cursor_ui < .055:
            return
        self._last_cursor_ui = now
        coords = self.view.coordinates
        x,y = coords.pixel_to_um(point.x(),point.y())
        note = ('（手动校准）' if self.view.manually_calibrated else '（待校准）'
                if not coords.calibrated or max(coords.x_um,coords.y_um)>2 else '')
        self.meta.setText(f'X {x:.1f} · Y {y:.1f} µm{note}  |  '
                          f'{coords.x_um:.5g} × {coords.y_um:.5g} µm/px')
        self.meta.setToolTip(f'切片像素：X {point.x():.1f}，Y {point.y():.1f} px')
        self._schedule_probe()

    def custom_rotation(self):
        from PySide6.QtWidgets import QInputDialog
        val,ok = QInputDialog.getDouble(self,'旋转角度','角度（°）',self.view.angle,-360,360,2)
        if ok:
            self.view.set_camera(angle=val)

    def calibrate(self,view=None):
        if not self.reader:
            return
        view = view if isinstance(view,SlideView) else self.view
        dialog = QDialog(self)
        dialog.setWindowTitle('修改像素物理分辨率 (µm/px)')
        form = QFormLayout(dialog)
        current = view.coordinates
        x,y = (self._spin(.000001,10_000,v,6,' µm/px') for v in (current.x_um,current.y_um))
        form.addRow('X 轴像素尺寸',x)
        form.addRow('Y 轴像素尺寸',y)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel,dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec():
            view.coordinates = SlideCoordinateSystem(x.value(),y.value(),True)
            view.manually_calibrated = True
            view.clear_measurement()
            view.viewport().update()
            if view is self.view:
                if self.tma is not None:
                    self.tma.reset()
                self.layer_controller.reproject(current)
                self.marker_counter.reproject()
                if self.lens.engine.reader is self.reader:
                    self.lens.view.coordinates = view.coordinates
                if self.segmentation is not None:
                    if self.segmentation.update_scope():
                        self.refresh_dataset()
                    self._request_auto_roi()
                    self._sync_analysis_scope()
                self.refresh_camera()
        dialog.deleteLater()

    def save_snapshot(self):
        if not self.reader:
            return
        if self.snapshot_dialog is None:
            self.snapshot_dialog = SnapshotDialog(self)
        self.snapshot_dialog.show()
        self.snapshot_dialog.raise_()

    def save_project(self):
        if self.reader is None:
            self._show_error('请先打开切片再保存工程。')
            return
        default = self.reader.path.with_name(self.reader.path.stem+PROJECT_SUFFIX)
        name,_ = QFileDialog.getSaveFileName(self,'保存工程',str(default),'SPCA 工程 (*.spca.json)')
        if not name:
            return
        path = Path(name)
        if not path.name.lower().endswith(PROJECT_SUFFIX):
            path = path.with_name(path.name + PROJECT_SUFFIX)
            if path.exists() and QMessageBox.question(self,'覆盖已有工程',f'是否覆盖 {path.name}？') != QMessageBox.StandardButton.Yes:
                return
        try:
            save_session(self,path)
        except (OSError,ValueError,RuntimeError) as error:
            self._show_error(str(error))
        else:
            self.statusBar().showMessage(f'已保存工程：{path.name}。切片和细胞表只保留引用。',7000)

    def open_project(self):
        path,_ = QFileDialog.getOpenFileName(self,'打开工程','','SPCA 工程 (*.spca.json)')
        if path:
            self.load_project(Path(path))

    def load_project(self,path):
        def accept(prepared):
            try:
                warnings = restore_session(self,prepared)
            except (ValueError,OSError,RuntimeError) as error:
                self._show_error(str(error))
                return
            self.statusBar().showMessage(f'已打开工程：{path.name}；{len(warnings)} 条恢复提示。',8500)
            if warnings:
                box = self.show_phase_notice('工程已打开','部分引用无法恢复','原数据未修改；请检查详细路径。')
                box.setDetailedText('\n'.join(warnings))
        self._submit(lambda cancel,progress:prepare_session(path,cancel,progress),accept)

    def showEvent(self,event):
        super().showEvent(event)
        if not self._warm_started and not self._warm_timer.isActive():
            self._warm_timer.start(300)

    def _prewarm_analysis(self):
        if self._warm_started or self.closing:
            return
        self._warm_started = True

        def load(cancel,_progress):
            # Import only Python modules; every QWidget is still born on the GUI thread.
            for name in ('matplotlib.backends.backend_qtagg','scipy.spatial','sklearn.cluster',
                         'spatial_protein_app.ui.wsi_analysis_window','spatial_protein_app.ui.batch_analysis_panel'):
                if cancel.is_set():
                    return
                import_module(name)

        self._warm_task = self.runner.submit(load)

    def analysis_window(self,*,ensure_cards=True):
        if self.analysis is None:
            from spatial_protein_app.ui.wsi_analysis_window import AnalysisWindow

            self.analysis = AnalysisWindow()
            self.analysis.dataset_changed.connect(self._dataset_changed)
            self.analysis.cards_ready.connect(self._mount_analysis_actions)
            self.analysis.workspace.scope_switch.clicked.connect(self.toggle_analysis_scope)
            self.analysis.workspace.source_switch.clicked.connect(self.toggle_roi_source)
            self.analysis.workspace.push_to_slide.connect(self.receive_heat_request)
        if ensure_cards:
            self.analysis.ensure_cards()
        return self.analysis

    def _mount_analysis_actions(self):
        if self.analysis is None:
            return
        workspace = self.analysis.workspace
        workspace.enable_slide_push()
        overlay = workspace.image_overlay_panel
        button = QPushButton('推送到切片图层叠加',overlay)
        button.clicked.connect(self.push_current_result)
        overlay.layout().insertWidget(overlay.layout().count()-1,button)
        overlay.registry.changed.connect(self._registry_changed)

    @property
    def state(self):
        return self.analysis_window(ensure_cards=False).state

    def open_analysis(self):
        analysis = self.analysis_window(ensure_cards=False)
        if not analysis.isVisible():
            analysis.workspace.show_page(0)
        analysis.show()
        analysis.raise_()
        analysis.activateWindow()
        if self.reader is None:
            # The standalone table-analysis entry exposes its controllers
            # immediately; ROI startup can keep its home shell lightweight.
            analysis.ensure_cards()
        self._request_auto_roi()
        self._sync_analysis_scope()

    def open_brain_atlas(self):
        self.layer_controller.choose_atlas()

    def open_tma(self):
        from spatial_protein_app.ui.wsi.tma_dialog import TMADialog

        if self.tma is None:
            self.tma = TMADialog(self)
            self.tma.adjustSize()
            self.tma.move(self.mapToGlobal(QPoint(max(0,self.width()-self.tma.width()-18),60)))
        self.tma.show()
        self.tma.raise_()

    def open_segmentation(self):
        from spatial_protein_app.ui.wsi.segmentation_dialog import SegmentationDialog

        if self.segmentation is None:
            self.segmentation = SegmentationDialog(self)
            self.segmentation.adjustSize()
            x = max(0,self.width()-self.segmentation.width()-24)
            self.segmentation.move(self.mapToGlobal(QPoint(x,68)))
        self.segmentation.update_scope()
        self.segmentation.show()
        self.segmentation.raise_()
        self.segmentation.check_device()

    def segmentation_result(self):
        return self.segmentation.current() if self.segmentation is not None and not self.roi_suspended else None

    def toggle_markers(self):
        if not self.marker_counter.isVisible():
            self.view.leave_ruler()
        self.marker_counter.toggle()

    def open_marker_analysis(self,geometry,label):
        if self.reader is None or not self.view.coordinates.calibrated:
            raise ValueError('单点分析需要已校准的切片。')
        self.marker_scope = self.marker_counter.manager.dataset(self.reader.path,geometry),label
        self.open_analysis()

    def clear_marker_analysis(self):
        if self.marker_scope is not None:
            self.marker_scope = None
            self._sync_analysis_scope(force=True)

    def import_table(self):
        self.analysis_window(ensure_cards=False).open_import()

    def _dataset_changed(self,dataset):
        self.marker_scope = None
        self.linked = False
        self.prefer_auto_roi = False
        self.layer_controller.discard_heat()
        self.pushed = None
        self.refresh_dataset()
        if self.reader:
            self.statusBar().showMessage('细胞/ROI 已同步至分析工作台。确认与当前切片同坐标后才会叠加。',12000)
        else:
            self.statusBar().showMessage(f'已导入 {len(dataset.frame):,} 行细胞数据，可从拼图打开分析。',12000)
        self._request_auto_roi()
        self._sync_analysis_scope(force=self.annotation_state.active_roi is not None)

    @property
    def active_analysis_annotation_id(self):
        return self.annotation_state.active_analysis_annotation_id

    def _roi_changed(self,record):
        self.marker_scope = None
        before = self.roi_last_id
        self.roi_last_id = None if record is None else record.annotation_id
        if self.roi_last_id != before:
            self.roi_suspended = False
            if record is None:
                self.prefer_auto_roi = False
        self.roi_badge.setVisible(record is not None)
        self.roi_unlock.setVisible(record is not None)
        if record is not None:
            name = self.roi_badge.fontMetrics().elidedText(record.name,Qt.TextElideMode.ElideRight,160)
            self.roi_badge.setText(f'🟡 当前锁定分析区域：{name}（{record.area_um2/1e6:,.6g} mm²）')
        else:
            self.statusBar().showMessage('已取消区域锁定 · 全切片分析',4500)
        if self.analysis is None:
            self.layer_controller.discard_heat()
        if self.segmentation is not None and self.segmentation.update_scope():
            self.refresh_dataset()
        self._request_auto_roi()
        self._sync_analysis_scope()

    def _auto_roi_enabled(self):
        return (self.annotation_state.active_roi is not None and not self.roi_suspended and self.segmentation_result() is None
                and (self.prefer_auto_roi or self.analysis is None or self.analysis.state.dataset is None))

    def _request_auto_roi(self):
        if self.closing:
            return
        if self._auto_roi_enabled():
            self.roi_extractor.request(self.reader,self.view.coordinates,self.annotation_state.active_roi,
                                       self.annotation_state.records.values(),tuple(self.lut))
        elif self.roi_extractor.key is not None:
            self.roi_extractor.cancel(notify=False)
            self.refresh_dataset()

    def _auto_roi_progress(self,percent,message):
        if self.analysis is not None and self.marker_scope is None and self._auto_roi_enabled():
            self.analysis.workspace.show_extraction('正在自动提取当前选中区域的细胞与蛋白表达数据… '+message,percent)

    def _auto_roi_changed(self):
        if self.closing or not self._auto_roi_enabled():
            return
        job = self.roi_extractor
        self.refresh_dataset()
        if job.dataset is not None:
            n = len(job.dataset.frame)
            labels = job.dataset.frame['CellType'].nunique()
            message = (f'已提取 {n:,} 个候选细胞（{labels} 类）· 可直接打开空间分析' if n
                       else '本区域未识别到候选细胞；可改选区域或导入外部表。')
        else:
            message = f'图像提取未完成：{job.error}' if job.error else '正在提取选中区域细胞数据…'
        self.statusBar().showMessage(message,20000)
        self._sync_analysis_scope()

    def toggle_roi_source(self):
        if self.analysis is None or self.annotation_state.active_roi is None:
            return
        if self._auto_roi_enabled() and self.analysis.state.dataset is None:
            self.analysis.open_import()
            return
        self.prefer_auto_roi = not self._auto_roi_enabled()
        self.roi_suspended = False
        self._request_auto_roi()
        self._sync_analysis_scope()

    def toggle_analysis_scope(self):
        if self.marker_scope is not None:
            self.clear_marker_analysis()
            return
        if self.annotation_state.active_roi is not None:
            self.roi_suspended = not self.roi_suspended
            if self.segmentation is not None and self.segmentation.current() is not None:
                self.refresh_dataset()
            self._request_auto_roi()
            self._sync_analysis_scope()

    def _sync_analysis_scope(self,*,force=False):
        if self.analysis is None or self.closing:
            return
        workspace = self.analysis.workspace
        if self.marker_scope is not None:
            dataset,label = self.marker_scope
            self.analysis.set_analysis_scope(dataset)
            workspace.show_analysis_scope(f'手动单点标记 · {label}（{len(dataset.frame):,} 点）',can_switch=True)
            workspace.show_extraction('手动点位不含蛋白表达列；返回切片编辑后须重新送入。')
            workspace.source_switch.hide()
            workspace.scope_switch.setText('返回原分析数据')
            return
        record = self.annotation_state.active_roi
        source = self.analysis.state.dataset
        segmentation = self.segmentation_result()
        use_auto = self._auto_roi_enabled()
        job = self.roi_extractor
        token = (id(self.analysis),id(source),self.annotation_state._last_scope,self.roi_suspended,use_auto,
                 id(job.dataset) if use_auto else None,job.key if use_auto else None,job.error if use_auto else '',
                 id(segmentation) if segmentation is not None else None)
        if not force and token == self.roi_scope_token:
            return
        previous_token,self.roi_scope_token = self.roi_scope_token,token
        if previous_token is not None and (previous_token[2] is not None or token[2] is not None):
            self.layer_controller.discard_heat()
            self.pushed = None
        if segmentation is not None:
            dataset = segmentation.dataset
            n = len(dataset.frame)
            name = dataset.metadata['active_roi_name']
            self.analysis.set_analysis_scope(dataset)
            workspace.show_analysis_scope(f'模块三分割 · {name}（{n:,} 个细胞）',blocked=not n,can_switch=record is not None)
            workspace.show_extraction('Tissue：当前取样范围 · ECM：'+('已载入有效间隙估算。' if dataset.get_region('ecm')
                                     else '无有效间隙区域或未启用。'))
            workspace.source_switch.hide()
            return
        if record is None:
            self.analysis.set_analysis_scope(None)
            self.annotation_state.xy = self.annotation_state._points(source if self.linked else None)
            self.annotation_dock.selection()
            workspace.show_analysis_scope()
            workspace.show_extraction()
            workspace.source_switch.hide()
            return
        name = f'「{record.name}」'
        workspace.source_switch.setText('使用外部导入表' if use_auto else '使用图像自动提取数据')
        workspace.source_switch.show()
        if use_auto:
            result = job.dataset
            self.analysis.set_analysis_scope(result,unavailable=result is None)
            if result is None:
                workspace.show_analysis_scope(f'🟡 已锁定切片区域{name}，正在自动提取并导入数据。',blocked=True,can_switch=False)
                if job.error:
                    workspace.scope_text.setText(f'🟡 已锁定切片区域{name}，自动导入未完成。')
                    workspace.show_extraction(job.error+' 可重新圈选或导入外部表。')
                else:
                    self._auto_roi_progress(job.percent,job.message)
                return
            n = len(result.frame)
            workspace.show_analysis_scope(
                f'🟡 当前分析作用域：切片选中区域{name}（面积 {record.area_um2/1e6:,.6g} mm² · 已自动提取并导入 {n:,} 个细胞）',
                blocked=not n,can_switch=False)
            workspace.show_extraction(
                '自动分型来自通道强度，不是病理鉴定；未自动生成 ECM。' if n else
                '未识别到候选细胞；请检查核通道、黑电平或改选区域，也可导入外部表。')
            return
        workspace.show_extraction()
        if source is None:
            self.analysis.set_analysis_scope(None)
            workspace.show_analysis_scope(f'🟡 已锁定切片区域{name}，导入同坐标系细胞表后自动应用。',blocked=True,can_switch=False)
            return
        coordinates_match = source.coordinate_unit.casefold() in MICROMETRE_UNITS and self.view.coordinates.calibrated
        if coordinates_match:
            self.annotation_state.xy = self.annotation_state._points(source)
        else:
            self.annotation_state.xy = None
        self.annotation_dock.selection()
        if self.roi_suspended:
            self.analysis.set_analysis_scope(None)
            workspace.show_analysis_scope(f'当前使用全切片数据（{len(source.frame):,} 个细胞）。黄色区域{name}仍保留。',suspended=True)
            return
        if not coordinates_match:
            self.analysis.set_analysis_scope(None,force=True)
            message = '锁定区域需要同原点的微米坐标。请核对导入单位与像素标定，或切换为全切片分析。'
            workspace.show_analysis_scope(f'🟡 {message}',blocked=True)
            self.statusBar().showMessage(message,10000)
            return
        scoped = scope_dataset_to_roi(source,record,drawn_regions=self.annotation_state.records.values())
        self.analysis.set_analysis_scope(scoped)
        if scoped.frame.empty:
            message = '当前黄色区域未匹配到细胞（0 个细胞）。请核对微米坐标与原点，或重新圈选 / 切换为全切片分析。'
            workspace.show_analysis_scope(f'🟡 {name}：{message}',blocked=True)
            self.statusBar().showMessage(message,12000)
            return
        message = (f'🟡 当前分析作用域：仅限切片选中区域{name}（面积 {record.area_um2/1e6:,.6g} mm²，'
                   f'区域内细胞 {len(scoped.frame):,} / 全切片 {len(source.frame):,}）')
        if not self.linked:
            message += ' · 按同原点微米坐标筛选，请核对坐标一致。'
        dropped = scoped.metadata['active_roi_dropped_region_roles']
        if dropped:
            message += f" · 无面交集的分区已移除：{', '.join(dropped)}。"
        if 'tissue' in dropped:
            message += ' 当前区域没有合法的组织观测窗口；请改选区域或切换全切片。'
        workspace.show_analysis_scope(message,blocked='tissue' in dropped)

    def confirm_link(self):
        dataset = self.analysis.state.dataset if self.analysis else None
        if not self.reader or dataset is None or not self.view.coordinates.calibrated:
            self._show_error('叠加前须打开切片、校准像素尺寸并导入细胞/ROI。')
            return False
        if dataset.coordinate_unit.casefold() not in {'um','µm','μm'}:
            self._show_error('细胞表必须为微米坐标；不会自动猜测数据单位。')
            return False
        if QMessageBox.question(self,'确认共同坐标系',
            '请确认细胞/ROI 与当前整张切片使用相同左上原点、X 向右、Y 向下的微米坐标。局部 ROI 坐标须先换算；不会拉伸或猜测配准。'
        ) != QMessageBox.StandardButton.Yes:
            return False
        self.linked = True
        self.layer_controller.ensure_dataset_layers()
        self.refresh_dataset()
        return True

    def refresh_dataset(self):
        dataset = self.analysis.state.dataset if self.linked and self.analysis else None
        controller = self.layer_controller
        for key in ('cells','regions'):
            dialog = controller.dialogs.pop(key,None)
            if dialog is not None:
                dialog.close()
                dialog.deleteLater()
        automatic = self.roi_extractor.dataset if self._auto_roi_enabled() else None
        segmentation = self.segmentation_result()
        if segmentation is not None:
            child = controller.cell_item()
            if child is None or child.data_layer is not segmentation.layer_data:
                controller.mount_cell_segmentation(segmentation.layer_data)
            self.annotation_state.sync_dataset(dataset)
            self.annotation_state.xy = self.annotation_state._points(segmentation.dataset)
            self.annotation_dock.selection()
            return
        shown = automatic if automatic is not None else dataset
        count = set_dataset_items(shown,self.view.coordinates,self.region_group,self.cells_group,include_regions=False)
        controller.sync_cell_style()
        self.annotation_state.sync_dataset(dataset)
        if automatic is not None:
            self.annotation_state.xy = self.annotation_state._points(automatic)
            self.annotation_dock.selection()
        elif dataset is None and self.annotation_state.xy is not None:
            self.annotation_state.xy = None
            self.annotation_dock.selection()
        if self.linked:
            self.statusBar().showMessage(f'已载入 {count:,} 个细胞；低倍率仅做显示抽样。',6000)

    def push_current_result(self):
        if not self.analysis or not self.reader:
            self._show_error('请先打开切片。')
            return
        registry = self.analysis.workspace.image_overlay_panel.registry
        card = self.analysis.workspace.image_overlay_panel
        key = card.source.currentData()
        entries = registry.entries.get(key,())
        idx = card.sublayer.currentIndex()
        if not 0 <= idx < len(entries) or not registry.valid(key,entries[idx]):
            self._show_error('请选择已经完成且仍有效的空间结果。')
            return
        self.receive_heat_request(key,entries[idx])

    def receive_heat_request(self,key,layer):
        from spatial_protein_app.analysis.heatmap import GridAggregationResult
        from spatial_protein_app.models.kernel_density_results import KernelDensityResult
        from spatial_protein_app.wsi.heatmap_sources import density_grid_layer, expression_grid_layer

        if not self.analysis or not self.reader:
            self._show_error('请先打开切片。')
            return
        registry = self.analysis.workspace.image_overlay_panel.registry
        if not registry.is_current(key,layer):
            self._show_error('结果已失效；请先重新确认该模块。')
            return
        effective = self.analysis.analysis_dataset
        manual = self.marker_scope is not None and self.marker_scope[0] is effective
        scoped = effective is not None and 'active_roi_id' in effective.metadata
        if not manual and not scoped and not self.linked and not self.confirm_link():
            return
        try:
            active = self.annotation_state.active_roi if scoped else None
            module3 = effective is not None and effective.metadata.get('source_format')=='MODULE3_SEGMENTATION'
            clip = (effective.regions['tissue'].geometry if manual or module3
                    else active.geometry if active is not None else None)
            scope = f'第五、六模块 · {active.name}' if active is not None else '第五、六模块 · 当前分析样本'
            numeric = None
            if key == 'protein_expression' and isinstance(layer.numeric_grid,GridAggregationResult):
                numeric = expression_grid_layer(layer.numeric_grid,'蛋白表达 ('+layer.title+')',scope,clip,source='module_push')
            elif key == 'cell_density' and isinstance(layer.result,KernelDensityResult):
                numeric = density_grid_layer(layer.result,layer.title,scope,clip,source='module_push')
            if numeric is not None:
                self.layer_controller.add_numeric_heat(numeric,(key,layer))
            else:
                raster = render_spatial_overlay_layer(layer,key,clip=clip)
                extent = raster.extent_um
                p0 = self.view.coordinates.um_to_pixel(*extent[:2])
                p1 = self.view.coordinates.um_to_pixel(*extent[2:])
                w,h = self.reader.info.sizes[0]
                if p1[0] <= 0 or p1[1] <= 0 or p0[0] >= w or p0[1] >= h:
                    raise ValueError('结果范围不与切片相交，请核对原点与单位。')
                self.layer_controller.add_heat(layer.title,raster,(key,layer))
            self.pushed = (key,layer)
            self.layers.show()
            self.statusBar().showMessage('已叠加现有结果，未重新计算。',5000)
            self.raise_()
            self.activateWindow()
        except (ArithmeticError,ValueError,RuntimeError) as error:
            self._show_error(str(error))

    def _registry_changed(self,key):
        if self.analysis is None:
            return
        registry = self.analysis.workspace.image_overlay_panel.registry
        self.layer_controller.discard_live_heat(lambda kind,layer: bool(key) and (key!=kind or registry.is_current(kind,layer)))
        if self.pushed is not None and (not key or key == self.pushed[0]) and not registry.is_current(*self.pushed):
            self.pushed = None

    def closeEvent(self,event):
        if not self.closing:
            self.closing = True
            self.view.stop_navigation()
            self.comparison.view.stop_navigation()
            self._warm_timer.stop()
            retire_task(getattr(self,'_warm_task',None))
            self.roi_extractor.cancel(notify=False)
            if self.segmentation is not None:
                self.segmentation.shutdown()
            if self.tma is not None:
                self.tma.reset()
            self.drawing.leave_tool()
            self.layer_controller.reset()
            self.lut_menu.hide()
            self.hist_timer.stop()
            self.probe_timer.stop()
            self.quick_drawer.cards.stop()
            retire_task(self.probe_task)
            self.probe_task = None
            self.lens.detach()
            self.comparison.engine.set_reader(None)
            self.thumbnail_raw = None
            self.lut_timer.stop()
            self.followup_timer.stop()
            self.followup = None
            for task in (self.task,self.thumbnail_task):
                retire_task(task)
            Thread(target=_release_segmentation_model_cache, name='release-model-cache', daemon=True).start()
            for engine in (self.base,self.round,self.atlas):
                engine.set_reader(None)
            if self.analysis is not None:
                self.analysis.shutdown = True
                self.analysis.close()
                self.analysis.deleteLater()
                self.analysis = None
        super().closeEvent(event)
