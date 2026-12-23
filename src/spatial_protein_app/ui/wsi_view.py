"""Qt-only viewport and bounded asynchronous visible-tile scheduling."""

from __future__ import annotations

import math
import os
from collections import Counter, OrderedDict, deque
from threading import Event

import numpy as np
from PySide6.QtCore import QElapsedTimer, QObject, QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPainterPath, QPen, QPixmap, QTransform
from PySide6.QtWidgets import QGraphicsItemGroup, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QRubberBand

from spatial_protein_app.services.task_runner import CancellableTask
from spatial_protein_app.ui.lifecycle import retire_task
from spatial_protein_app.wsi.extensions import TilePostFilter
from spatial_protein_app.wsi.readers import TILE, SlideCoordinateSystem
from spatial_protein_app.wsi.tiles import ChannelDisplay, TileCache, compose, fluorescence_tile, subtract_fluorescence


def image_for_pixels(pixels):
    image = np.ascontiguousarray(pixels)
    fmt = QImage.Format.Format_RGBA8888 if image.shape[-1] == 4 else QImage.Format.Format_RGB888
    return QImage(image.data,image.shape[1],image.shape[0],image.strides[0],fmt).copy()


def pixmap(pixels):
    return QPixmap.fromImage(image_for_pixels(pixels))


def apply_post_filter(pixels, post_filter):
    filtered = post_filter(pixels)
    if not isinstance(filtered,np.ndarray) or filtered.shape != pixels.shape or filtered.dtype != pixels.dtype:
        raise ValueError('瓦片滤镜必须保持像素尺寸和数据类型。')
    return filtered


class SlideTile(QGraphicsPixmapItem):
    def __init__(self, bitmap, engine):
        super().__init__(bitmap,engine.group)
        self.engine = engine

    def paint(self,painter,option,widget=None):
        engine = self.engine
        view = engine.view
        side = 'right' if view.curtain_engine is engine else 'left' if view.curtain_engine and engine.is_base else None
        if not side and engine.blend_mode != 'additive':
            super().paint(painter,option,widget)
            return
        painter.save()
        try:
            if side:
                viewport = view.viewport().rect()
                viewport.setLeft(int(viewport.width()*view.curtain_fraction)) if side == 'right' else viewport.setRight(
                    int(viewport.width()*view.curtain_fraction)-1)
                if viewport.isEmpty():
                    return
                path = QPainterPath()
                path.addPolygon(self.mapFromScene(view.mapToScene(viewport)))
                path.closeSubpath()
                painter.setClipPath(path,Qt.ClipOperation.IntersectClip)
            if engine.blend_mode == 'additive' and not side:
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
            super().paint(painter,option,widget)
        finally:
            painter.restore()


class TileUploadBatcher(QObject):
    """One GUI-thread pixmap budget shared by the views on this task runner."""

    def __init__(self,parent):
        super().__init__(parent)
        self.engines = OrderedDict()
        self.drivers = {}
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.pump)

    def add(self,engine):
        self.engines[engine] = None
        self.arm()

    def arm(self):
        if self.engines and not self.drivers and not self.timer.isActive():
            self.timer.start(16)

    def remove(self,engine):
        self.engines.pop(engine,None)
        if not self.engines:
            self.timer.stop()

    def drive(self,view,moving):
        if moving:
            self.drivers[view] = None
            self.timer.stop()
        else:
            self.drivers.pop(view,None)
            self.arm()

    def frame(self,view):
        if self.engines and next(iter(self.drivers),None) is view:
            self.pump()

    def pump(self):
        changed = set()
        for _ in range(5):
            if not self.engines:
                break
            engine,_ = self.engines.popitem(last=False)
            if engine.upload_one():
                changed.add(engine)
            if engine.ready:
                self.engines[engine] = None
        for engine in changed:
            engine.after_upload()
        self.arm()


class TileEngine(QObject):
    error = Signal(str)
    tiles_changed = Signal()

    def __init__(self, view, runner, z, budget):
        super().__init__(view)
        self.post_filter: TilePostFilter | None = None
        self.view, self.runner = view, runner
        self.reader = self.task = None
        self.owns_reader = False
        self.group = QGraphicsItemGroup()
        view.scene().addItem(self.group)
        self.group.setZValue(z)
        self.cache = TileCache(budget)
        self.budget = budget
        self.background_cache = TileCache(0)
        self.background_strength = 0
        self.is_base = False
        self.blend_mode = 'alpha'
        self.max_tiles = 192
        self.generation = 0
        self.render_generation = 0
        self._plan = None
        self._desired_plan = None
        self._covered_plan = None
        self.stats = Counter()
        self.ready = deque()
        self.queued = set()
        self.rendered = OrderedDict()
        self.rendered_bytes = 0
        self.overview = None
        self.overview_raw = None
        self.overview_style = None
        self.overview_attempted = False
        if not hasattr(runner,'tile_uploads'):
            runner.tile_uploads = TileUploadBatcher(runner)
        self.uploads = runner.tile_uploads
        view.tile_uploads = self.uploads
        self.items = {}
        self.desired = []
        self.level = self.fallback_level = None
        self.display = ()
        self.gray_channel = None
        self.failed = False
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.update_tiles)
        view.camera_changed.connect(self.refresh)
        view.sampling_changed.connect(self._sampling)
        view.interaction_changed.connect(self._interaction)

    def refresh(self):
        if self.reader is not None and not self.failed:
            self._publish_plan()
            if not self.timer.isActive():
                self.timer.start(50 if self.view.is_interacting else 6)

    def _interaction(self,moving):
        if self.reader is not None:
            self._publish_plan()
            self.timer.start(50 if moving else 0)

    def set_reader(self, reader, *, own=True):
        self.view.motion_frame = None
        self.timer.stop()
        self.generation += 1
        self.render_generation += 1
        self._plan = None
        self._desired_plan = self._covered_plan = None
        retire_task(self.task)
        self.task = None
        old, self.reader = self.reader, reader
        if old is not None and old is not reader and self.owns_reader:
            old.close()
        self.owns_reader = own
        self._remove_items(set())
        if self.overview is not None:
            self.view.scene().removeItem(self.overview)
        self.overview = self.overview_raw = self.overview_style = None
        self.overview_attempted = False
        self._clear_ready()
        self.rendered.clear()
        self.rendered_bytes = 0
        self.stats.clear()
        self.cache.clear()
        self.background_cache.clear()
        self.background_strength = 0
        self.set_budget(self.budget)
        self.desired = []
        self.level = self.fallback_level = None
        self.failed = False
        self.gray_channel = None
        self.display = tuple(ChannelDisplay() for _ in range(1 if reader and reader.info.composite else
                                                           len(reader.info.channels) if reader else 0))
        self.refresh()

    def set_display(self, values):
        self.view.motion_frame = None
        self.display = tuple(values)
        self.generation += 1
        if self.overview_raw is None:
            self.overview_attempted = False
        self._clear_ready()
        self.rendered.clear()
        self.rendered_bytes = 0
        self.refresh()

    def _clear_ready(self):
        self.uploads.remove(self)
        self.ready.clear()
        self.queued.clear()

    def set_budget(self, budget):
        self.budget = budget
        background = min(32*1024**2,budget//3) if self.background_strength else 0
        for cache, limit in ((self.cache,budget-background),(self.background_cache,background)):
            cache.limit = limit
            while cache.bytes > limit:
                _, raw = cache.items.popitem(last=False)
                cache.bytes -= raw.nbytes

    def set_background(self, strength):
        strength = strength if self.reader is not None and not self.reader.info.composite else 0
        if strength != self.background_strength:
            self.background_strength = strength
            self.set_budget(self.budget)
            self.set_display(self.display)

    def set_post_filter(self, post_filter: TilePostFilter | None):
        self.post_filter = post_filter
        self.set_display(self.display)

    def _remove_items(self, keep):
        for key in set(self.items) - keep:
            item = self.items.pop(key)
            self.view.scene().removeItem(item)

    def _put(self,key,image):
        item = self.items.get(key)
        bitmap = QPixmap.fromImage(image)
        if item is None:
            level,x,y = key
            sx,sy = self.reader.info.scales[level]
            item = SlideTile(bitmap,self)
            item.setShapeMode(QGraphicsPixmapItem.ShapeMode.BoundingRectShape)
            item.setPos(x*TILE*sx,y*TILE*sy)
            item.setTransform(QTransform.fromScale(sx,sy))
            self.items[key] = item
        else:
            item.setPixmap(bitmap)
        item.render_style = self.generation
        item.setZValue(1 if key[0] == self.level else -key[0])
        self._sample_item(item)

    def _sample_item(self, item):
        item.setTransformationMode(Qt.TransformationMode.FastTransformation if self.view.nearest_pixels
                                   else Qt.TransformationMode.SmoothTransformation)

    def _sampling(self):
        for item in self.items.values():
            self._sample_item(item)
        if self.overview is not None:
            self._sample_item(self.overview)

    def _publish_plan(self):
        if self.reader is None or self.failed:
            return None,None
        if not self.group.isVisible():
            self.desired = []
            if self._plan is not None:
                self.render_generation += 1
            self._plan = None
            return None,None
        t = self.group.sceneTransform()
        scale = self.view.zoom * self.view.devicePixelRatioF() * max(math.hypot(t.m11(),t.m12()),math.hypot(t.m21(),t.m22()))
        info = self.reader.info
        target = max(1, 1/max(scale, 1e-12))
        level = max((i for i,(x, y) in enumerate(info.scales) if max(x,y) <= target*1.3), default=0)
        box = self.group.mapFromScene(self.view.mapToScene(self.view.viewport().rect())).boundingRect()
        w, h = info.sizes[level]
        sx, sy = info.scales[level]
        x0, y0 = max(0, math.floor(box.left()/sx/TILE)-1), max(0, math.floor(box.top()/sy/TILE)-1)
        x1, y1 = min(math.ceil(w/TILE), math.ceil(box.right()/sx/TILE)+1), min(math.ceil(h/TILE), math.ceil(box.bottom()/sy/TILE)+1)
        plan = level,x0,y0,x1,y1
        if self._plan != plan:
            self.render_generation += 1
            self._plan = plan
            if self.overview is not None and self._covered_plan != plan:
                self.overview.show()
        return plan,box

    def _wanted(self,key):
        plan = self._plan
        if plan is None:
            return False
        level,x0,y0,x1,y1 = plan
        return key[0] == level and x0 <= key[1] < x1 and y0 <= key[2] < y1

    def update_tiles(self):
        plan,box = self._publish_plan()
        if plan is None:
            return
        level,x0,y0,x1,y1 = plan
        sx,sy = self.reader.info.scales[level]
        center = box.center()
        keys = [(level,x,y) for y in range(y0,y1) for x in range(x0,x1)]
        keys.sort(key=lambda t: ((t[1]+.5)*TILE*sx-center.x())**2 + ((t[2]+.5)*TILE*sy-center.y())**2)
        # Bound screen-sized pixmaps separately from the raw cache.
        self.desired = keys[:self.max_tiles]
        self._desired_plan = plan
        if level != self.level:
            if any(key[0] == self.level for key in self.items):
                self.fallback_level = self.level
            self.level = level
        keep = set(self.desired)
        # Prefer already resident parent tiles, with a bounded previous-level
        # safety net when zooming out. Preview remains below every resolution.
        fallback = [key for key,item in self.items.items() if key[0] != level
                    and (key[0] > level and self.is_base or key[0] == self.fallback_level)
                    and item.mapRectToParent(item.boundingRect()).intersects(box)]
        keep.update(sorted(fallback,key=lambda key:abs(level-key[0]))[:self.max_tiles])
        self._remove_items(keep)
        for key,item in self.items.items():
            item.setZValue(1 if key[0] == level else -key[0])
        missing = []
        active_keys = self.desired[:10] if self.view.is_interacting else self.desired
        ready_limit = 11 if self.task is not None else 16
        for key in active_keys:
            if self._current(key) or key in self.queued:
                continue
            cached = self.rendered.get(key)
            if cached is not None and len(self.ready) < ready_limit:
                self.rendered.move_to_end(key)
                self._queue(key,cached,None,None)
            else:
                missing.append(key)
        if self.task is None and len(self.ready) < 12 and (missing or self._needs_overview()):
            self._request(missing[:4])
        self._finish_coverage()

    def _current(self,key):
        item = self.items.get(key)
        return item is not None and item.render_style == self.generation

    def _finish_coverage(self):
        ready = self._plan is not None and self._plan == self._desired_plan and all(self._current(k) for k in self.desired)
        if ready and self.overview is not None:
            _,x0,y0,x1,y1 = self._plan
            if len(self.desired) == max(0,x1-x0)*max(0,y1-y0):
                self._covered_plan = self._plan
                self.overview.hide()
        if ready and not self.view.is_interacting:
            if len(self.items) != len(self.desired):
                self._remove_items(set(self.desired))
            self.fallback_level = None

    def _request(self, keys):
        reader = self.reader
        generation = self.generation
        display,strength,gray,post = self.display,self.background_strength,self.gray_channel,self.post_filter
        cached = [(key,self.cache.get(key),self.background_cache.get(key) if strength else None) for key in keys]
        overview = self._needs_overview()
        preview_raw = self.overview_raw
        if overview:
            self.overview_attempted = True

        def render(raw,bg=None):
            pixels = compose(subtract_fluorescence(raw,bg,strength) if bg is not None and strength else raw,
                             reader.info,display,getattr(reader,'miniswhite',False),gray)
            # NumPy releases the GIL during composition. A filter can be
            # detached after the pre-LUT check but before its callback.
            if generation != self.generation or post is not self.post_filter:
                return None
            return image_for_pixels(apply_post_filter(pixels,post) if post is not None else pixels)

        def work(cancel: Event, _progress):
            out, counts = [],Counter()
            if overview and not cancel.is_set() and generation == self.generation:
                raw = preview_raw
                if raw is None:
                    w,h = reader.info.sizes[-1]
                    if max(w,h) <= 1536 and w*h*len(reader.info.channels)*reader.info.dtype.itemsize <= 8*1024**2:
                        raw = reader.read_region(len(reader.info.sizes)-1,0,0,w,h)
                        stride = max(1,math.ceil(max(w,h)/768))
                        raw = np.ascontiguousarray(raw[::stride,::stride])
                if raw is not None and generation == self.generation and not cancel.is_set():
                    out.append((None,render(raw),raw,None))
            for key,raw,bg in cached:
                if cancel.is_set() or generation != self.generation or not self._wanted(key):
                    counts['stale_before_read'] += 1
                    continue
                if raw is None or strength and bg is None:
                    counts['decoded'] += 1
                    raw,bg = fluorescence_tile(reader,*key) if strength else (reader.read_tile(*key),None)
                if cancel.is_set() or generation != self.generation or not self._wanted(key):
                    counts['stale_before_lut'] += 1
                    out.append((key,None,raw,bg))
                    continue
                counts['composed'] += 1
                out.append((key,render(raw,bg),raw,bg))
            return out,counts

        # Sparse native tiles may finish before Python gets to the next line.
        # Connect and retain the task before it can emit its first signal.
        task = self.task = CancellableTask(work)
        task.signals.result.connect(lambda payload:self._accept(reader,generation,payload))
        task.signals.error.connect(lambda message,_trace:self._error(reader,generation,message))
        task.signals.finished.connect(lambda:self._finish(task))
        self.runner.pool.start(task)

    def _needs_overview(self):
        return (self.is_base and self.overview_style != self.generation
                and (self.overview_raw is not None or not self.overview_attempted))

    def _queue(self,key,image,raw,bg):
        if len(self.ready) >= 16:
            self.stats['ready_backpressure'] += 1
            if key is not None:
                return
            discarded,*_ = self.ready.pop()
            self.queued.discard(discarded)
        (self.ready.appendleft if key is None else self.ready.append)((key,image,raw,bg))
        self.queued.add(key)
        self.stats['peak_ready'] = max(self.stats['peak_ready'],len(self.ready))
        self.uploads.add(self)

    def _accept(self,reader,generation,payload):
        if self.reader is not reader:
            return
        entries,counts = payload
        self.stats.update(counts)
        for key,image,raw,bg in entries:
            if key is None:
                self.overview_raw = raw
                if generation == self.generation:
                    self.overview_style = generation
                    self._queue(key,image,raw,bg)
                continue
            self.cache.put(key,raw)
            if bg is not None:
                self.background_cache.put(key,bg)
            if image is not None and generation == self.generation and self._wanted(key):
                self._queue(key,image,raw,bg)
            elif image is not None:
                self.stats['stale_after_lut'] += 1

    def upload_one(self):
        key,image,_,_ = self.ready.popleft()
        self.queued.discard(key)
        if key is None:
            pending = QPixmap.fromImage(image)
            if self.overview is None:
                self.overview = SlideTile(pending,self)
                self.overview.setZValue(-10000)
            else:
                self.overview.setPixmap(pending)
            w,h = self.reader.info.sizes[0]
            self.overview.setTransform(QTransform.fromScale(w/image.width(),h/image.height()))
            self._sample_item(self.overview)
        elif self._wanted(key):
            self._put(key,image)
            if key not in self.rendered:
                limit = min(32*1024**2,self.budget//5)
                while self.rendered and self.rendered_bytes+image.sizeInBytes() > limit:
                    _,old = self.rendered.popitem(last=False)
                    self.rendered_bytes -= old.sizeInBytes()
                if image.sizeInBytes() <= limit:
                    self.rendered[key] = image
                    self.rendered_bytes += image.sizeInBytes()
        else:
            self.stats['stale_before_upload'] += 1
            return False
        self.stats['uploaded'] += 1
        return True

    def after_upload(self):
        self._finish_coverage()
        self.tiles_changed.emit()
        self.refresh()

    def _error(self,reader,generation,message):
        if self.reader is reader and generation == self.generation:
            self.failed = True
            self.error.emit(message)

    def _finish(self,task):
        if self.task is task:
            self.task = None
            self.refresh()

    def set_visible(self, visible):
        self.group.setVisible(visible)
        self.refresh()


class SlideView(QGraphicsView):
    camera_changed = Signal()
    interaction_changed = Signal(bool)
    cursor_position = Signal(QPointF)
    measurement = Signal(float)
    measurement_cleared = Signal()
    mode_changed = Signal(str)
    calibrate_requested = Signal()
    sampling_changed = Signal()
    native_zoom_reached = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.drawing = None
        self.marker_counter = None
        self.annotation_labels = None
        self.slide_font_size = None
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor('#000000'))
        # Keep the default compatible with low-end/remote Windows and headless Qt.
        # Native deployments can opt into Qt's GPU-backed viewport.
        if os.environ.get('SPATIAL_WSI_OPENGL') == '1' and QGuiApplication.platformName() == 'windows':
            from PySide6.QtOpenGLWidgets import QOpenGLWidget

            self.setViewport(QOpenGLWidget(self))
            self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        # Keep the viewport geometry fixed while the scene changes scale.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self._applying_camera = False
        self.tile_uploads = None
        self._scene_padding = 0.
        self.horizontalScrollBar().valueChanged.connect(self._scroll_changed)
        self.verticalScrollBar().valueChanged.connect(self._scroll_changed)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.BoundingRectViewportUpdate
                                   if not self.viewport().inherits('QOpenGLWidget')
                                   else QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.zoom = 1.
        self.angle = 0.
        self.flip_x = self.flip_y = False
        self.wheel_direction = 1
        self.zoom_limit = False
        self._smooth_navigation = True
        self.nearest_pixels = False
        self.curtain_engine = None
        self.curtain_fraction = .5
        self.curtain_drag = False
        self.overlay_drag = None
        self.overlay_drag_point = None
        self.is_interacting = False
        self.motion_frame = None
        self.can_composite_motion = None
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.timeout.connect(self._release_motion_frame)
        self._panning = False
        self._anchor_pos = QPointF()
        self._anchor_scene = QPointF()
        self._preset = None
        self._elapsed = QElapsedTimer()
        self._target_log_zoom = 0.
        self.wheel_animation = QTimer(self)
        self.wheel_animation.setTimerType(Qt.TimerType.PreciseTimer)
        self.wheel_animation.setInterval(16)
        self.wheel_animation.timeout.connect(self._advance_navigation)
        self.scale_color = QColor('#F5F6F7')
        self.scale_background = QColor(13,15,18,190)
        self.manually_calibrated = False
        self.scale_hit = QRectF()
        self._capture_decoration = None
        self._capture_colorbar = False
        self.paint_colorbar = None
        self.atlas_controller = None
        self._capture_corner = 0
        self.coordinates = SlideCoordinateSystem()
        self.base_rect = QRectF()
        self.fit_rect = QRectF()
        self.slide_title = ''
        self.mode = 'pan'
        self.drag_start = None
        self.ruler_start = self.ruler_end = None
        self.ruler_text = ''
        self.lines = []
        self.waiting_endpoint = False
        self.rubber_band = QRubberBand(QRubberBand.Shape.Rectangle, self.viewport())

    def set_geometry(self, size, coordinates, content_bounds=None, title=''):
        self.stop_navigation()
        self.base_rect = QRectF(0,0,*size)
        self.fit_rect = QRectF(*content_bounds).intersected(self.base_rect) if content_bounds else self.base_rect
        self.slide_title = title
        self.setSceneRect(self.base_rect)
        self._scene_padding = 0.
        self.coordinates = coordinates
        self.clear_measurement()
        self.manually_calibrated = False
        self.flip_x = self.flip_y = False
        self.angle = 0.
        self.fit_slide()

    def fit_slide(self, *, animate=False):
        if not self.fit_rect.isEmpty():
            rotated = QTransform().rotate(self.angle).mapRect(self.fit_rect)
            zoom = min((self.viewport().width()-20)/rotated.width(), (self.viewport().height()-20)/rotated.height())
            (self.navigate_to if animate else self.set_camera)(zoom, center=self.fit_rect.center())

    def set_camera(self, zoom=None, angle=None, cursor=None, center=None, flips=None):
        if self.base_rect.isEmpty():
            return
        self.stop_navigation()
        position = QPointF(cursor) if cursor is not None else QPointF(self.viewport().rect().center())
        anchor = self.viewportTransform().inverted()[0].map(position) if cursor is not None or center is None else center
        if zoom is not None:
            self.zoom = self._clamp_zoom(zoom)
        if angle is not None:
            self.angle = angle % 360
        if flips is not None:
            self.flip_x,self.flip_y = flips
        self._apply_camera(position,QPointF(anchor))

    def _clamp_zoom(self, zoom):
        return min(self.maximum_zoom(),max(.000001,zoom))

    def _scroll_changed(self):
        if not self._applying_camera:
            self.camera_changed.emit()

    def _apply_camera(self, position, anchor):
        # Qt scrollbars provide integer offsets. Keep their fractional
        # remainder in the transform so the exact anchor survives each frame.
        matrix = QTransform().rotate(self.angle).scale(-self.zoom if self.flip_x else self.zoom,
                                                       -self.zoom if self.flip_y else self.zoom)
        offset = position-matrix.map(anchor)
        ix,iy = round(offset.x()),round(offset.y())
        camera = QTransform(matrix.m11(),matrix.m12(),matrix.m21(),matrix.m22(),offset.x()-ix,offset.y()-iy)
        self._applying_camera = True
        try:
            # Reserve off-slide scroll room even when the image fits or the
            # anchor is close to its edge. Only pixels in base_rect are data.
            margin = max(self.viewport().width(),self.viewport().height())/self.zoom*1.5
            if margin > self._scene_padding:
                self._scene_padding = margin*1.3
                p = self._scene_padding
                self.setSceneRect(self.base_rect.adjusted(-p,-p,p,p))
            self.setTransform(camera)
            self.horizontalScrollBar().setValue(-ix)
            self.verticalScrollBar().setValue(-iy)
        finally:
            self._applying_camera = False
        self.camera_changed.emit()
        self.viewport().update()

    def maximum_zoom(self):
        return 4.0/self.devicePixelRatioF() if self.zoom_limit else 64.

    def set_nearest_pixels(self, enabled):
        if self.nearest_pixels != enabled:
            self.nearest_pixels = enabled
            self.sampling_changed.emit()

    @property
    def smooth_navigation(self):
        return self._smooth_navigation

    @smooth_navigation.setter
    def smooth_navigation(self,value):
        self._smooth_navigation = bool(value)
        if not value:
            self.stop_navigation()

    def _interacting(self, value):
        if self.is_interacting != value:
            self.is_interacting = value
            self.interaction_changed.emit(value)

    def _release_motion_frame(self):
        self._settle.stop()
        if self.motion_frame is not None:
            self.motion_frame = None
            self.viewport().update()

    def stop_navigation(self, *, settle=False):
        if settle and self.motion_frame is not None and not self.can_composite_motion():
            # Keep the last complete preview during staggered tile uploads.
            # Show live detail as soon as covered, with a hard latency bound.
            self._settle.start(180)
        else:
            self._release_motion_frame()
        if self.wheel_animation.isActive():
            self.wheel_animation.stop()
            if self.tile_uploads is not None:
                self.tile_uploads.drive(self,False)
        self._preset = None
        self._interacting(self._panning)

    def _start_navigation(self):
        self._settle.stop()
        self._elapsed.start()
        self._interacting(True)
        if not self.wheel_animation.isActive():
            self._cache_motion_frame()
        if self.tile_uploads is not None:
            self.tile_uploads.drive(self,True)
        if not self.wheel_animation.isActive():
            self.wheel_animation.start()

    def _cache_motion_frame(self):
        """Flatten a fully covered multi-layer scene once for a wheel gesture.

        The bounded preview is never a data source or a screenshot. Live
        tiles keep loading and are displayed whenever coverage is insufficient.
        """
        self.motion_frame = None
        if (self._preset is not None or self.nearest_pixels or self.curtain_engine
                or self.angle or self.flip_x or self.flip_y or self._panning
                or not self.can_composite_motion or not self.can_composite_motion()):
            return
        area = QRectF(self.viewport().rect())
        if area.isEmpty() or area.width()*area.height()>4_000_000:
            return
        scene_rect = self.viewportTransform().inverted()[0].mapRect(area)
        bitmap = QPixmap(area.size().toSize())
        bitmap.fill(Qt.GlobalColor.black)
        with QPainter(bitmap) as painter:
            self.scene().render(painter,area,scene_rect,Qt.AspectRatioMode.IgnoreAspectRatio)
        self.motion_frame = scene_rect,bitmap,self.zoom

    def paintEvent(self,event):
        frame = self.motion_frame
        if frame is not None and self._settle.isActive() and self.can_composite_motion():
            self._release_motion_frame()
            frame = None
        if (frame is not None and (self.wheel_animation.isActive() or self._settle.isActive()) and not self._panning
                and not self.nearest_pixels and not self.curtain_engine and self._capture_decoration is None):
            extent,bitmap,zoom = frame
            transform = self.viewportTransform()
            area = transform.inverted()[0].mapRect(QRectF(self.viewport().rect()))
            if self.zoom <= 3*zoom and extent.contains(area):
                with QPainter(self.viewport()) as painter:
                    painter.setWorldTransform(transform)
                    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                    painter.drawPixmap(extent,bitmap,QRectF(bitmap.rect()))
                    self.drawForeground(painter,area)
                return
        super().paintEvent(event)

    def navigate_to(self,zoom,*,center=None):
        if self.base_rect.isEmpty():
            return
        zoom = self._clamp_zoom(zoom)
        if not self.smooth_navigation:
            self.set_camera(zoom,center=center)
            return
        self._anchor_pos = QPointF(self.viewport().rect().center())
        start = self.viewportTransform().inverted()[0].map(self._anchor_pos)
        self._anchor_scene = start
        self._target_log_zoom = math.log(zoom)
        self._preset = (math.log(self.zoom),start,QPointF(center) if center is not None else start,0.)
        self._start_navigation()

    def _advance_navigation(self):
        dt = min(.05,max(.004,self._elapsed.nsecsElapsed()/1e9))
        self._elapsed.restart()
        current = math.log(self.zoom)
        if self._preset is not None:
            beginning,start,end,t = self._preset
            t = min(.2,t+dt)
            phase = t/.2
            eased = phase*phase*(3-2*phase)
            value = beginning+(self._target_log_zoom-beginning)*eased
            self._anchor_scene = start+(end-start)*eased
            self._preset = (beginning,start,end,t)
            done = t >= .2
        else:
            value = current+(self._target_log_zoom-current)*(-math.expm1(-dt/.065))
            done = abs(self._target_log_zoom-value) < .0001
        native = math.log(1/self.devicePixelRatioF())
        reached = current != value and min(current,value) <= native <= max(current,value)
        self.zoom = math.exp(self._target_log_zoom if done else value)
        self._apply_camera(self._anchor_pos,self._anchor_scene)
        if self.tile_uploads is not None:
            self.tile_uploads.frame(self)
        if reached:
            self.native_zoom_reached.emit()
        if done:
            self.stop_navigation(settle=True)

    def set_mode(self, mode):
        previous = self.mode
        if self.marker_counter is not None and self.marker_counter.mode is not None:
            self.marker_counter.set_mode(None)
        if self.drawing is not None and mode != 'pan':
            self.drawing.leave_tool()
        if previous == 'ruler' and mode != 'ruler':
            self.clear_measurement()
        if previous == 'zoom' and mode != 'zoom':
            self.drag_start = None
            self.rubber_band.hide()
        self.mode = mode
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag if mode == 'pan' else QGraphicsView.DragMode.NoDrag)
        self.viewport().setCursor(Qt.CursorShape.OpenHandCursor if mode == 'pan' else Qt.CursorShape.CrossCursor)
        if mode != previous:
            self.mode_changed.emit(mode)

    def leave_ruler(self):
        if self.mode == 'ruler':
            self.set_mode('pan')

    def clear_measurement(self):
        if self.mode == 'ruler':
            self.drag_start = None
        self.ruler_start = self.ruler_end = None
        self.waiting_endpoint = False
        self.ruler_text = ''
        self.lines.clear()
        self.measurement_cleared.emit()
        self.viewport().update()

    def capture(self, dpi=96, show_scale=True, scale_corner=0, *, show_colorbar=False):
        """Render at physical screen size or 300 dpi, including vector decorations."""
        size = self.viewport().size()
        factor = self.devicePixelRatioF() if dpi == 96 else dpi/96
        if size.width()*size.height()*factor**2 > 32_000_000 or size.isEmpty():
            raise ValueError('截图超过 3200 万像素；请缩小窗口。')
        frame = QImage(round(size.width()*factor),round(size.height()*factor),QImage.Format.Format_RGB32)
        if frame.isNull():
            raise ValueError('无法分配截图内存。')
        frame.fill(QColor('black'))
        frame.setDotsPerMeterX(round(dpi/.0254))
        frame.setDotsPerMeterY(round(dpi/.0254))
        self._capture_decoration = (factor, show_scale)
        self._capture_colorbar = show_colorbar
        self._capture_corner = scale_corner
        try:
            with QPainter(frame) as painter:
                self.render(painter,QRectF(frame.rect()),self.viewport().rect(),Qt.AspectRatioMode.IgnoreAspectRatio)
        finally:
            self._capture_decoration = None
            self._capture_colorbar = False
            self._capture_corner = 0
        return frame

    def snapshot(self):
        """Render the viewport to a PNG-ready pixmap, including on OpenGL."""
        size = self.viewport().size()
        ratio = self.devicePixelRatioF()
        frame = QPixmap(size * ratio)
        frame.setDevicePixelRatio(ratio)
        frame.fill(QColor('#181A1F'))
        painter = QPainter(frame)
        try:
            self.render(painter, QRectF(0, 0, size.width(), size.height()), self.viewport().rect())
        finally:
            painter.end()
        return frame

    def wheelEvent(self, event):
        pixels = event.pixelDelta().y()
        delta = pixels if pixels else event.angleDelta().y()
        if delta and not self.base_rect.isEmpty():
            rate = 2.5 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.
            active = self.wheel_animation.isActive()
            origin = self._target_log_zoom if active and self._preset is None else math.log(self.zoom)
            ln = origin+self.wheel_direction*rate*max(-600,min(600,delta))/(480 if pixels else 600)
            target = max(math.log(.000001),min(math.log(self.maximum_zoom()),ln))
            pos = event.position()
            if self.smooth_navigation:
                if not active or self._preset is not None or pos != self._anchor_pos:
                    self._anchor_scene = self.viewportTransform().inverted()[0].map(pos)
                    self._anchor_pos = pos
                self._preset = None
                self._target_log_zoom = target
                if not active and target != origin:
                    self._start_navigation()
            else:
                native = math.log(1/self.devicePixelRatioF())
                self.set_camera(math.exp(target),cursor=pos)
                if min(origin,target) <= native <= max(origin,target):
                    self.native_zoom_reached.emit()
            event.accept()
        else:
            event.ignore()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._applying_camera:
            if self.wheel_animation.isActive():
                self._apply_camera(self._anchor_pos,self._anchor_scene)
            else:
                self.camera_changed.emit()

    def mousePressEvent(self, event):
        if self.atlas_controller and self.atlas_controller.atlas_dialog and self.atlas_controller.atlas_dialog.press(event):
            event.accept()
            return
        if self.marker_counter is not None and self.marker_counter.press(event):
            event.accept()
            return
        if self.drawing is not None and self.drawing.press(event):
            event.accept()
            return
        if (not self.base_rect.isEmpty() and event.button() == Qt.MouseButton.LeftButton
                and self.scale_hit.contains(event.position())):
            self.calibrate_requested.emit()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.curtain_engine is not None:
            if abs(event.position().x()-self.viewport().width()*self.curtain_fraction) < 10:
                self.curtain_drag = True
                event.accept()
                return
        if self.overlay_drag is not None and self.mode == 'pan' and event.button() == Qt.MouseButton.LeftButton:
            self.overlay_drag_point = self.mapToScene(event.position().toPoint())
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton and self.mode == 'ruler':
            self.clear_measurement()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.mode != 'pan':
            if self.mode == 'ruler' and not self.waiting_endpoint:
                self.clear_measurement()
                self.ruler_start = self.viewportTransform().inverted()[0].map(event.position())
                self.ruler_end = self.ruler_start
            self.drag_start = event.position().toPoint()
            if self.mode != 'ruler':
                from PySide6.QtCore import QRect
                self.rubber_band.setGeometry(QRect(self.drag_start,self.drag_start))
                self.rubber_band.show()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.stop_navigation()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.atlas_controller and self.atlas_controller.atlas_dialog and self.atlas_controller.atlas_dialog.move_point(event):
            event.accept()
            return
        if self.marker_counter is not None and self.marker_counter.pointer_move(event):
            event.accept()
            return
        pos = event.position().toPoint()
        point = self.mapToScene(pos)
        self.cursor_position.emit(point)
        if self.drawing is not None and self.drawing.move(event):
            event.accept()
            return
        if self.curtain_drag:
            self.curtain_fraction = max(0.,min(1.,pos.x()/max(1,self.viewport().width())))
            self.viewport().update()
            event.accept()
            return
        if self.overlay_drag is not None and self.overlay_drag_point is not None:
            delta = point-self.overlay_drag_point
            self.overlay_drag_point = point
            self.overlay_drag(delta.x(),delta.y())
            event.accept()
            return
        if self.mode == 'ruler' and self.ruler_start is not None:
            self._measure(self.viewportTransform().inverted()[0].map(event.position()))
            event.accept()
            return
        if self.drag_start is not None:
            if self.mode == 'zoom':
                from PySide6.QtCore import QRect
                self.rubber_band.setGeometry(QRect(self.drag_start,pos).normalized())
        if self.dragMode() == self.DragMode.ScrollHandDrag and event.buttons() & Qt.MouseButton.LeftButton:
            self._panning = True
            self._interacting(True)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.atlas_controller and self.atlas_controller.atlas_dialog and self.atlas_controller.atlas_dialog.move_point(event,True):
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._panning:
            self._panning = False
            self._interacting(self.wheel_animation.isActive())
        if self.marker_counter is not None and self.marker_counter.release(event):
            event.accept()
            return
        if self.drawing is not None and self.drawing.release(event):
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and (self.curtain_drag or self.overlay_drag_point is not None):
            self.curtain_drag = False
            self.overlay_drag_point = None
            event.accept()
            return
        if self.drag_start is not None and event.button() == Qt.MouseButton.LeftButton:
            end = event.position().toPoint()
            if self.mode == 'ruler':
                if self.waiting_endpoint or (end-self.drag_start).manhattanLength() > 3:
                    self._measure(self.viewportTransform().inverted()[0].map(event.position()))
                    self.lines[:] = [(self.ruler_start,self.ruler_end)]
                    self.ruler_start = self.ruler_end = None
                    self.waiting_endpoint = False
                else:
                    self.waiting_endpoint = True
            elif self.mode == 'zoom':
                self.rubber_band.hide()
                width, height = abs(end.x()-self.drag_start.x()), abs(end.y()-self.drag_start.y())
                if min(width,height) > 5:
                    factor = min(self.viewport().width()/width,self.viewport().height()/height)
                    center = self.mapToScene(QPoint((end.x()+self.drag_start.x())//2, (end.y()+self.drag_start.y())//2))
                    self.set_camera(self.zoom*factor, center=center)
            self.drag_start = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self,event):
        if self.marker_counter is not None and self.marker_counter.mode is not None:
            event.accept()
            return
        if self.drawing is not None and self.drawing.double_click(event):
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self,event):
        if event.key() == Qt.Key.Key_Escape and self.mode == 'ruler':
            self.leave_ruler()
            event.accept()
            return
        if self.marker_counter is not None and self.marker_counter.key(event):
            event.accept()
            return
        if self.drawing is not None and self.drawing.key(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def measurement_label(self, distance_um):
        return f'{distance_um:.1f} µm' + ('' if self.coordinates.calibrated else '（未校准）')

    def _measure(self, point):
        self.ruler_end = point
        d = point - self.ruler_start
        microns = self.coordinates.distance_um(d.x(),d.y())
        self.ruler_text = self.measurement_label(microns)
        self.measurement.emit(microns)
        self.viewport().update()

    def _paint_measurement(self, painter):
        if self.ruler_start is not None and self.ruler_end is not None:
            start,end = self.ruler_start,self.ruler_end
        elif self.lines:
            start,end = self.lines[-1]
        else:
            return
        mapping = self.viewportTransform()
        a,b = mapping.map(start),mapping.map(end)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # drawForeground already uses viewport units (also at 300 dpi).
        pen = QPen(QColor('#E4E8ED'),1.3)
        pen.setCosmetic(self._capture_decoration is None)
        painter.setPen(pen)
        painter.drawLine(a,b)
        for point in (a,b):
            painter.drawLine(point-QPointF(6,0),point+QPointF(6,0))
            painter.drawLine(point-QPointF(0,6),point+QPointF(0,6))
        if self.ruler_text:
            center = (a+b)/2
            metrics = painter.fontMetrics()
            width,height = metrics.horizontalAdvance(self.ruler_text)+16,metrics.height()+8
            rect = QRectF(center.x()-width/2,center.y()-height/2,width,height)
            painter.setPen(QPen(QColor('#303841'),1))
            painter.setBrush(QColor('#00E5FF'))
            painter.drawRoundedRect(rect,4,4)
            painter.setPen(QColor('#080B0E'))
            painter.drawText(rect,Qt.AlignmentFlag.AlignCenter,self.ruler_text)
        painter.restore()

    def drawForeground(self, painter, exposed):
        super().drawForeground(painter, exposed)
        if self.base_rect.isEmpty():
            return
        if self.drawing is not None and self._capture_decoration is None:
            self.drawing.paint(painter)
        # Reuse the active scene painter. A second viewport painter would
        # start another OpenGL frame and clear the image already drawn.
        painter.save()
        painter.resetTransform()
        factor, show_scale = self._capture_decoration or (1., True)
        painter.scale(factor,factor)
        if self._capture_decoration is not None:
            # A print QImage resolves a point-sized font at its own DPI.
            # Decorations already use scaled viewport units; size the text at
            # the viewport DPI first to avoid applying print scaling twice.
            font = painter.font()
            if font.pixelSize() < 0 and font.pointSizeF() > 0:
                font.setPixelSize(max(1,round(font.pointSizeF()*self.viewport().logicalDpiY()/72)))
                painter.setFont(font)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.slide_title:
            painter.save()
            if self.slide_font_size is not None:
                font = painter.font()
                font.setPixelSize(self.slide_font_size)
                painter.setFont(font)
            width = self.viewport().width()
            margin = min(170,width//4)
            title = painter.fontMetrics().elidedText(self.slide_title,Qt.TextElideMode.ElideMiddle,width-2*margin)
            title_rect = QRectF(margin,10,width-2*margin,max(23,(self.slide_font_size or 0)+5))
            painter.setPen(QColor('#08090A'))
            painter.drawText(title_rect.translated(1,1),Qt.AlignmentFlag.AlignCenter,title)
            painter.setPen(QColor('#F1F3F6'))
            painter.drawText(title_rect,Qt.AlignmentFlag.AlignCenter,title)
            painter.restore()
        a,b = self.mapToScene(QPoint()),self.mapToScene(QPoint(100,0))
        delta = b-a
        per_pixel = self.coordinates.distance_um(delta.x(),delta.y())/100
        if per_pixel > 0 and show_scale:
            ideal = per_pixel*120
            unit = 10**math.floor(math.log10(ideal))
            distance = max(unit*m for m in (1,2,5) if unit*m <= ideal)
            length = distance/per_pixel
            valid = self.coordinates.calibrated and max(self.coordinates.x_um, self.coordinates.y_um) <= 2
            warning = '' if self.manually_calibrated or valid else ' · 待校准'
            caption = f'{distance:g} µm' + warning
            width = max(77,length+18,painter.fontMetrics().horizontalAdvance(caption)+14)
            shell = QRectF(10,12,width,34)
            if self._capture_decoration is None:
                self.scale_hit = shell
            painter.save()
            if self._capture_decoration is not None:
                if self._capture_corner % 2:
                    painter.translate(self.viewport().width()-shell.width()-20, 0)
                if self._capture_corner >= 2:
                    painter.translate(0, self.viewport().height()-shell.height()-22)
            painter.setPen(QPen(QColor(180,188,199,105),1))
            painter.setBrush(self.scale_background)
            painter.drawRoundedRect(shell,4,4)
            painter.setPen(QColor('#050609'))
            painter.drawText(QRectF(11,13,width,18),Qt.AlignmentFlag.AlignCenter,caption)
            color = QColor('#8CD2FF') if self.manually_calibrated else self.scale_color if valid else QColor('#FF6464')
            painter.setPen(QPen(color,1))
            painter.drawText(QRectF(10,12,width,18),Qt.AlignmentFlag.AlignCenter,caption)
            x, y = shell.center().x()-length/2, 34
            painter.drawLine(QPointF(x,y),QPointF(x+length,y))
            for i in range(5):
                dx = x+length*i/4
                painter.drawLine(QPointF(dx,y),QPointF(dx,y+(7 if i%2 == 0 else 4)))
            painter.restore()
        if self.atlas_controller and self.atlas_controller.builtin:
            from spatial_protein_app.ui.wsi.atlas_dialog import paint_atlases
            paint_atlases(self.atlas_controller,painter,self._capture_decoration is None)
        self._paint_measurement(painter)
        if self.curtain_engine is not None:
            x = self.viewport().width()*self.curtain_fraction
            top,bottom = 38,self.viewport().height()-18
            painter.setPen(QPen(QColor('#EEF5FF'),2))
            painter.drawLine(QPointF(x,top),QPointF(x,bottom))
            painter.setBrush(QColor('#283E59'))
            handle = QRectF(x-15,(top+bottom)/2-13,30,26)
            painter.drawRoundedRect(handle,4,4)
            painter.drawText(handle,Qt.AlignmentFlag.AlignCenter,'↔')
        if self.paint_colorbar is not None and (self._capture_decoration is None or self._capture_colorbar):
            self.paint_colorbar(painter,self.viewport().size())
        if self.annotation_labels is not None:
            self.annotation_labels(painter)
        painter.restore()
