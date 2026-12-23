"""Presentation-only overlays, gated on a confirmed common slide coordinate frame."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem
from scipy.spatial import cKDTree
from shapely.geometry import box
from shapely.strtree import STRtree

from spatial_protein_app.ui.wsi_view import pixmap
from spatial_protein_app.wsi.extensions import CellSegmentationLayerData
from spatial_protein_app.wsi.layer_manager import SpatialRaster
from spatial_protein_app.wsi.tiles import color_for


def clear_group(group):
    for item in group.childItems():
        group.scene().removeItem(item)


def polygon_path(geometry, coordinates):
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    polygons = [geometry] if geometry.geom_type == 'Polygon' else geometry.geoms if geometry.geom_type == 'MultiPolygon' else []
    for poly in polygons:
        for ring in (poly.exterior, *poly.interiors):
            first, *rest = ring.coords
            path.moveTo(*(coordinates.um_to_pixel(*first[:2]) if coordinates is not None else first[:2]))
            for xy in rest:
                path.lineTo(*(coordinates.um_to_pixel(*xy[:2]) if coordinates is not None else xy[:2]))
            path.closeSubpath()
    return path


class CellOverlayGraphicsItem(QGraphicsItem):
    """One KD-tree-backed render node for every cell, stored in µm."""

    def __init__(self, points, labels=None, parent=None):
        super().__init__(parent)
        self.data_layer = (points if isinstance(points,CellSegmentationLayerData)
                           else CellSegmentationLayerData(points,labels,{}))
        self.points = self.data_layer.centroids_um
        self.labels, self.codes = np.unique(self.data_layer.class_labels,return_inverse=True)
        self.colors = tuple(self.data_layer.class_colors.get(str(label),color_for(str(label),i))
                            for i,label in enumerate(self.labels))
        self.tree = cKDTree(self.points)
        self.visible_codes = set(range(len(self.labels)))
        self.point_size = 2.4
        self.outline_width = 1.
        self.show_nucleus = self.show_membrane = True
        self.render_mode = 'points'
        self.last_detail_count = 0
        self.last_outline_count = 0
        self.outlines = [(i,g,nucleus) for nucleus,contours in
                         ((False,self.data_layer.cell_polygons_um),(True,self.data_layer.nucleus_polygons_um))
                         if contours is not None for i,g in enumerate(contours) if g is not None]
        self.outline_tree = STRtree([g for _,g,_ in self.outlines]) if self.outlines else None
        self.outline_bounds = np.asarray([g.bounds for _,g,_ in self.outlines])
        self.path_cache = {}
        self.motion = None
        self.idle_points = None
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemUsesExtendedStyleOption, True)
        if len(self.points):
            low,high = self.points.min(axis=0),self.points.max(axis=0)
            if self.outlines:
                low = np.minimum(low,self.outline_bounds[:,:2].min(axis=0))
                high = np.maximum(high,self.outline_bounds[:,2:].max(axis=0))
            self.bounds = QRectF(float(low[0]-.1),float(low[1]-.1),float(high[0]-low[0]+.2),float(high[1]-low[1]+.2))
        else:
            self.bounds = QRectF()

    def _outline_path(self,index):
        path = self.path_cache.get(index)
        if path is None:
            path = polygon_path(self.outlines[index][1],None)
            if len(self.path_cache) >= 4096:
                self.path_cache.pop(next(iter(self.path_cache)))
            self.path_cache[index] = path
        return path

    def boundingRect(self):
        return self.bounds

    def indices(self, visible, *, detailed):
        center = visible.center()
        candidates = np.asarray(self.tree.query_ball_point((center.x(),center.y()),
                                math.hypot(visible.width(),visible.height())/2),dtype=np.intp)
        p = self.points[candidates]
        keep = (p[:,0] >= visible.left()) & (p[:,0] <= visible.right()) & (p[:,1] >= visible.top()) & (p[:,1] <= visible.bottom())
        candidates = candidates[keep & np.isin(self.codes[candidates],list(self.visible_codes))]
        if detailed or len(candidates) <= 6000:
            return candidates
        # Stable spatially spread sampling after viewport cropping, never
        # mutating the source population or constraining high-magnification detail.
        p = self.points[candidates]
        ordered = candidates[np.lexsort((p[:,1],p[:,0]))]
        return ordered[np.linspace(0,len(ordered)-1,6000,dtype=np.intp)]

    def paint(self,painter,option,_widget=None):
        transform = self.sceneTransform()
        scale = painter.worldTransform()
        scene_pixels = math.hypot(scale.m11(),scale.m12())/max(1e-12,math.hypot(transform.m11(),transform.m12()))
        visible = option.exposedRect.intersected(self.bounds)
        frame = None
        # QGraphicsView.render() (print/capture) may expose the whole item's
        # bounds. Also intersect the actual transformed viewport in slide µm.
        views = self.scene().views() if self.scene() is not None else ()
        if len(views) == 1:
            view = views[0]
            frame = self.mapFromScene(view.mapToScene(view.viewport().rect())).boundingRect()
            visible = visible.intersected(frame)
            if getattr(view,'is_interacting',False) and view._capture_decoration is None:
                if self.motion is not None:
                    _,_,extent,image = self.motion
                    painter.drawImage(extent,image)
                return
            if getattr(view,'_capture_decoration',None) is None:
                self._prepare_motion(frame,scene_pixels)
            else:
                frame = None
        self.last_outline_count = 0
        if visible.isEmpty():
            self.last_detail_count = 0
            return
        if self.render_mode != 'points' and self.outline_tree is not None:
            pixels_per_um = min(math.hypot(scale.m11(),scale.m12()),math.hypot(scale.m21(),scale.m22()))
            self.paint_outlines(painter,visible,pixels_per_um)
            if self.last_outline_count:
                self.last_detail_count = 0
                return
        if frame is None:
            indices = self.indices(visible,detailed=scene_pixels >= .8)
            self.last_detail_count = len(indices)
            self._draw_points(painter,indices)
        else:
            signature = frame,scene_pixels >= .8,frozenset(self.visible_codes)
            if self.idle_points is None or self.idle_points[0] != signature:
                indices = self.indices(frame.intersected(self.bounds),detailed=scene_pixels >= .8)
                self.idle_points = signature,len(indices),self._point_paths(indices)
            _,self.last_detail_count,paths = self.idle_points
            self._paint_points(painter,paths)

    def _draw_points(self,painter,indices):
        self._paint_points(painter,self._point_paths(indices))

    def _point_paths(self,indices):
        paths = []
        for i in self.visible_codes:
            points = self.points[indices[self.codes[indices] == i]]
            if len(points):
                paths.append((i,QPolygonF([QPointF(x,y) for x,y in points])))
        return paths

    def _paint_points(self,painter,paths):
        for code,points in paths:
            pen = QPen(QColor(self.colors[code]),self.point_size)
            pen.setCosmetic(True)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawPoints(points)

    def _prepare_motion(self,frame,zoom):
        style = self.point_size,self.outline_width,self.render_mode,frozenset(self.visible_codes),self.show_nucleus,self.show_membrane
        if self.motion is not None:
            old,scale,extent,_ = self.motion
            if old == style and .55 <= zoom/scale <= 1.8 and extent.contains(frame.intersected(self.bounds)):
                return
        dx,dy = frame.width()*.45,frame.height()*.45
        rect = frame.adjusted(-dx,-dy,dx,dy).intersected(self.bounds)
        if rect.isEmpty():
            return
        step = min(1100/max(rect.width(),rect.height()),1.4*zoom*math.hypot(
            self.sceneTransform().m11(),self.sceneTransform().m12()))
        w,h = max(1,round(rect.width()*step)),max(1,round(rect.height()*step))
        image = QImage(w,h,QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        with QPainter(image) as painter:
            painter.scale(w/rect.width(),h/rect.height())
            painter.translate(-rect.left(),-rect.top())
            # Outlines are kept if present; the current screen pixel size is
            # exact again as soon as the high-detail stationary paint resumes.
            if self.render_mode != 'points' and self.outline_tree is not None:
                self.last_outline_count = 0
                self.paint_outlines(painter,rect,min(w/rect.width(),h/rect.height()))
            if self.render_mode == 'points' or not self.last_outline_count:
                self._draw_points(painter,self.indices(rect,detailed=False))
        self.motion = style,zoom,QRectF(rect),image

    def paint_outlines(self,painter,visible,pixels_per_um):
        ids = self.outline_tree.query(box(visible.left(),visible.top(),visible.right(),visible.bottom()))
        dims = self.outline_bounds[ids,2:] - self.outline_bounds[ids,:2]
        ids = ids[np.max(dims,axis=1)*pixels_per_um >= 2]
        ids = sorted((int(j) for j in ids if self.codes[self.outlines[j][0]] in self.visible_codes
                      and (self.show_nucleus if self.outlines[j][2] else self.show_membrane)),
                     key=lambda j:(self.outlines[j][2],j))
        # Bound low-magnification vertex work; render centroids until zoomed in.
        if len(ids) > 4000:
            return
        painter.save()
        painter.setClipRect(visible,Qt.ClipOperation.IntersectClip)
        for index in ids:
            i,_,nucleus = self.outlines[index]
            color = QColor(self.colors[self.codes[i]])
            if nucleus:
                color = color.lighter(145)
            pen = QPen(color,self.outline_width,Qt.PenStyle.DashLine if nucleus else Qt.PenStyle.SolidLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            color.setAlpha(60 if nucleus else 48)
            painter.setBrush(color if self.render_mode == 'filled' else Qt.BrushStyle.NoBrush)
            painter.drawPath(self._outline_path(index))
        painter.restore()
        self.last_outline_count = len(ids)


ROI_PALETTE = {'tumor':'#FF7159','ecm':'#35E7D4','stroma':'#FFC857','tissue':'#FFFFFF','atlas':'#68D8D6'}


def annotation_path(geometry,coordinates=None,kind=''):
    path = polygon_path(geometry,coordinates)
    def project(xy):
        return QPointF(*(coordinates.um_to_pixel(*xy[:2]) if coordinates is not None else xy[:2]))
    if geometry.geom_type == 'Point':
        path.addEllipse(project((geometry.x,geometry.y)),1,1)
    elif geometry.geom_type == 'LineString':
        origin,*points = geometry.coords
        path.moveTo(project(origin))
        for point in points:
            path.lineTo(project(point))
        if kind == 'arrow':
            end = points[-1]
            last = points[-2] if len(points) > 1 else origin
            dx,dy = end[0]-last[0],end[1]-last[1]
            length = math.hypot(dx,dy)
            if length:
                ratio = min(.28,160/length)
                for sign in (-1,1):
                    path.moveTo(project(end))
                    path.lineTo(project((end[0]-ratio*(dx+sign*.55*dy),end[1]-ratio*(dy-sign*.55*dx))))
    return path


def add_annotation(group, geometry, role, color=None, *, kind=''):
    pen = QPen(QColor(color or ROI_PALETTE.get(str(role).casefold(), '#A5C9FF')),1.5)
    pen.setCosmetic(True)
    path = annotation_path(geometry,kind=kind)
    item = QGraphicsPathItem(path,group)
    item.setPen(pen)
    item.setData(0,str(role))
    return item


def physical_project(group, coordinates):
    group.setTransform(QTransform.fromScale(1/coordinates.x_um,1/coordinates.y_um))


def set_dataset_items(dataset, coordinates, regions, cells, *, include_regions=True):
    if include_regions:
        clear_group(regions)
    clear_group(cells)
    if dataset is None:
        return 0
    physical_project(regions,coordinates)
    physical_project(cells,coordinates)
    if include_regions:
        for name, annotation in dataset.regions.items():
            add_annotation(regions,annotation.geometry,name)
    xy = dataset.frame[[dataset.x_column,dataset.y_column]].to_numpy(dtype=float)
    valid = np.flatnonzero(np.isfinite(xy).all(axis=1))
    source = dataset.field_mapping.get('classification_raw','CellType')
    labels = dataset.frame[source].astype(str).to_numpy()[valid] if source in dataset.frame else np.full(len(valid),'细胞')
    if len(valid):
        data = CellSegmentationLayerData(xy[valid],labels,{},
            source_kind='roi_auto_extract' if dataset.metadata.get('auto_extracted_from_slide') else 'imported_table')
        CellOverlayGraphicsItem(data,parent=cells)
    return len(valid)


def render_spatial_overlay_layer(layer, key, *, clip=None):
    """Rasterize only the accepted XY axes, with a transparent background."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from spatial_protein_app.ui.figure_viewer import clone_figure
    from spatial_protein_app.ui.overlay_render import analysis_bounds

    extent = analysis_bounds(layer)
    x0,y0,x1,y1 = extent
    if clip is not None:
        x0,y0,x1,y1 = max(x0,clip.bounds[0]),max(y0,clip.bounds[1]),min(x1,clip.bounds[2]),min(y1,clip.bounds[3])
        extent = x0,y0,x1,y1
    if not all(map(math.isfinite, extent)) or x1 <= x0 or y1 <= y0:
        raise ValueError('结果图没有有效的 XY 物理范围。')
    clone = clone_figure(layer.figure)
    clone.set_layout_engine(None)
    ax = clone.axes[layer.axes_index]
    for other in list(clone.axes):
        if other is not ax:
            clone.delaxes(other)
    for text in list(clone.texts):
        text.remove()
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    ax.set_axes_locator(None)
    ax.set_position((0,0,1,1))
    ax.set_aspect('auto')
    ax.set_axis_off()
    ax.set_title('')
    clone.patch.set_alpha(0.)
    ax.patch.set_alpha(0.)
    if key == 'local_pair_mixing':
        for item in list(ax.images):
            if item.get_array().ndim == 3:
                item.remove()
    ax.set_xlim(x0,x1)
    ax.set_ylim(y1,y0)
    dx,dy = x1-x0,y1-y0
    clone.set_dpi(120)
    clone.set_size_inches(max(.15,12*dx/max(dx,dy)),max(.15,12*dy/max(dx,dy)))
    canvas = FigureCanvasAgg(clone)
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba()).copy()
    clone.clear()
    if clip is not None:
        from shapely import intersects_xy

        h,w = pixels.shape[:2]
        x = x0+(np.arange(w)+.5)*(x1-x0)/w
        y = y0+(np.arange(h)+.5)*(y1-y0)/h
        pixels[...,3][~intersects_xy(clip,x[None,:],y[:,None])] = 0
    return SpatialRaster(pixels,extent)


def result_raster(layer,key):
    raster = render_spatial_overlay_layer(layer,key)
    return raster.rgba,raster.extent_um


def place_raster(group, pixels, extent, coords, *, y_down=True):
    clear_group(group)
    x,y = coords.um_to_pixel(*extent[:2])
    right,bottom = coords.um_to_pixel(*extent[2:])
    item = group.scene().addPixmap(pixmap(pixels if y_down else pixels[::-1]))
    item.setParentItem(group)
    item.setPos(x,y)
    item.setTransform(QTransform.fromScale((right-x)/pixels.shape[1],(bottom-y)/pixels.shape[0]))
    return QRectF(x,y,right-x,bottom-y)
