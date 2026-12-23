"""Connecting layer state, presentation groups, and independent slide readers."""

import re
from dataclasses import dataclass, replace
from math import cos, radians, sin
from pathlib import Path
from typing import Any
from uuid import uuid4

from PySide6.QtCore import QSignalBlocker, QSize, Qt
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter, QPen, QPixmap, QTransform
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QWidget,
)
from shiboken6 import isValid

from spatial_protein_app.io.geojson_importer import load_geojson_region
from spatial_protein_app.models.regions import RegionRole
from spatial_protein_app.ui.wsi.heatmap_dialogs import CreateHeatmapDialog, HeatmapSettings, draw_colorbar
from spatial_protein_app.ui.wsi.layer_panel import LayerPanel
from spatial_protein_app.ui.wsi.merge_export_dialog import MergeExportDialog
from spatial_protein_app.ui.wsi.wheel_guard import install_wheel_guard
from spatial_protein_app.ui.wsi_layers import (
    ROI_PALETTE,
    CellOverlayGraphicsItem,
    add_annotation,
    clear_group,
    physical_project,
    place_raster,
    polygon_path,
)
from spatial_protein_app.ui.wsi_view import TileEngine, pixmap
from spatial_protein_app.wsi.extensions import ANNOTATION_ROLES, CELL_RENDER_MODES
from spatial_protein_app.wsi.heatmap_layer import render_heatmap_frame
from spatial_protein_app.wsi.layer_manager import Layer, LayerKind, LayerStack, SpatialRaster
from spatial_protein_app.wsi.project_io import load_overlay_annotations
from spatial_protein_app.wsi.readers import open_slide
from spatial_protein_app.wsi.registration import common_channel, physical_ratio, register_slides
from spatial_protein_app.wsi.tiles import opening_display

MAX_ROUNDS = 3

DAPI_QC_PALETTES: tuple[tuple[str, str, str, str], ...] = (
    ('cyan_magenta', '青 / 品红（Cyan / Magenta，推荐）', '#00FFFF', '#FF00FF'),
    ('cyan_red', '青 / 红（Cyan / Red）', '#00FFFF', '#FF3B30'),
)
_DAPI_QC_COLORS: dict[str, tuple[str, str]] = {
    tag: (base_hex, round_hex) for tag, _caption, base_hex, round_hex in DAPI_QC_PALETTES
}
_ROUND_PREFIX_RE = re.compile(r'^r\d+[_\-\s]+', re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r'[^a-z0-9]+')


@dataclass(frozen=True, slots=True)
class _DapiQcSnapshot:
    key: str
    palette: str
    base_reader: object
    base_display: tuple[Any, ...]
    base_gray_index: int | None
    base_visible: bool
    base_opacity: int
    round_reader: object
    round_display: tuple[Any, ...]
    round_gray_channel: int | None
    round_visible: bool
    round_opacity: int
    round_blend_mode: str
    base_channel: int
    round_channel: int


def _normalize_channel_name(name: str) -> str:
    stripped = _ROUND_PREFIX_RE.sub('', name.strip())
    return _NON_ALNUM_RE.sub('', stripped.casefold())


def _is_valid_channel_index(index: int | None, count: int) -> bool:
    return isinstance(index, int) and not isinstance(index, bool) and 0 <= index < count


def resolve_common_dapi_channels(
    base_reader,
    round_reader,
    *,
    preferred_base: int | None = None,
    preferred_round: int | None = None,
) -> tuple[int, int] | None:
    """Resolve matching (base_channel, round_channel): preferred common pair, then DAPI, then any common channel."""
    if base_reader is None or round_reader is None:
        return None
    if base_reader.info.composite or round_reader.info.composite:
        return None
    base_names = base_reader.info.channels
    round_names = round_reader.info.channels
    if not base_names or not round_names:
        return None

    # 1. Honor explicit preferred channels when both are valid and match by normalized name
    if _is_valid_channel_index(preferred_base, len(base_names)) and _is_valid_channel_index(
        preferred_round, len(round_names)
    ):
        nb = _normalize_channel_name(base_names[preferred_base])
        nr = _normalize_channel_name(round_names[preferred_round])
        if nb and nb == nr:
            return preferred_base, preferred_round

    # 2. Otherwise prefer DAPI in both readers
    b_dapi = (
        preferred_base
        if _is_valid_channel_index(preferred_base, len(base_names))
        and 'dapi' in base_names[preferred_base].casefold()
        else next((i for i, n in enumerate(base_names) if 'dapi' in n.casefold()), None)
    )
    r_dapi = (
        preferred_round
        if _is_valid_channel_index(preferred_round, len(round_names))
        and 'dapi' in round_names[preferred_round].casefold()
        else next((i for i, n in enumerate(round_names) if 'dapi' in n.casefold()), None)
    )
    if b_dapi is not None and r_dapi is not None:
        return b_dapi, r_dapi

    # 3. Match any common channel by normalized name
    round_lookup: dict[str, int] = {}
    for ri, rname in enumerate(round_names):
        norm = _normalize_channel_name(rname)
        if norm and norm not in round_lookup:
            round_lookup[norm] = ri
    for bi, bname in enumerate(base_names):
        norm = _normalize_channel_name(bname)
        if norm and norm in round_lookup:
            return bi, round_lookup[norm]
    return None


class LayerController:
    def __init__(self, main):
        self.main = main
        self.stack = LayerStack()
        self.groups = {}
        self.engines = {}
        self.dialogs = {}
        self.heat = {}
        self.heat_data = {}
        self.heat_items = {}
        self.atlas = {}
        self.atlas_paths = {}
        self.builtin = {}
        self.atlas_dialog = None
        self.merge_dialog = None
        self._dapi_qc: _DapiQcSnapshot | None = None
        main.view.atlas_controller = self
        self.scan_offsets = {}
        self.registered_scans = set()
        self.first_heat = None
        self.cell_mode = 'points'
        self.cell_point_size = 2.4
        self.cell_outline_width = 1.
        self.cell_show_nucleus = self.cell_show_membrane = True
        self.hidden_cell_types = set()
        main.base.is_base = True
        main.round.max_tiles = 80
        self.panel = LayerPanel(main.view,self.stack,self.choose_scan,self.choose_region,
                                self.choose_atlas,main.confirm_link,self.choose_heat,self.open_merge_export)
        main.view.paint_colorbar = self.paint_colorbar
        self.panel.display_changed.connect(self.display)
        self.panel.order_changed.connect(self.reorder)
        self.panel.delete_requested.connect(self.remove)
        self.panel.settings_requested.connect(self.settings)
        for key,kind,label,group in (
            ('base',LayerKind.BASE,'原始图像',main.base.group),
            ('round',LayerKind.ROUND,'多轮扫描',main.round.group),
            ('regions',LayerKind.REGION,'标注 / ROI',main.region_group),
            ('cells',LayerKind.CELLS,'细胞分割层',main.cells_group),
        ):
            self.add(key,kind,label,group,opacity=65 if key=='round' else 100)
        self.engines.update(base=main.base,round=main.round)

    def add(self,key,kind,name,group,*,opacity=100):
        self.groups[key] = group
        previous = self.stack.layers()
        self.stack.add(Layer(key,kind,name,opacity=opacity,deletable=key!='base'))
        if kind == LayerKind.HEAT and previous and previous[-1].key == 'cells':
            self.stack.reorder([layer.key for layer in previous[:-1]] + [key,'cells'])
        self.reorder()
        self.display(key)
        self.panel.rebuild()

    def reorder(self):
        for z,layer in enumerate(self.stack.layers()):
            self.groups[layer.key].setZValue(z)
        self.main.view.viewport().update()

    def display(self,key):
        layer = self.stack[key]
        group = self.groups[key]
        group.setOpacity(layer.opacity/100)
        if key in self.engines:
            engine = self.engines[key]
            engine.set_visible(layer.visible)
            if engine.blend_mode == 'curtain':
                self.blend(key,'curtain' if layer.visible else 'alpha')
        else:
            group.setVisible(layer.visible)
        if layer.kind == LayerKind.HEAT:
            self.main.view.viewport().update()

    def typed_groups(self,*kinds):
        return [self.groups[layer.key] for layer in self.stack.layers() if layer.kind in kinds]

    def remove(self,key):
        if key == 'base':
            return
        self.restore_dapi_qc_preview(key)
        dialog = self.dialogs.pop(key,None)
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()
        engine = self.engines.pop(key,None)
        if engine is not None:
            if self.main.view.curtain_engine is engine:
                self.main.view.curtain_engine = None
            engine.blend_mode = 'alpha'
            engine.set_reader(None)
        self.scan_offsets.pop(key,None)
        self.registered_scans.discard(key)
        self.heat.pop(key,None)
        self.heat_data.pop(key,None)
        self.heat_items.pop(key,None)
        self.atlas.pop(key,None)
        self.atlas_paths.pop(key,None)
        if key in self.builtin:
            self.builtin.pop(key)
            if self.atlas_dialog is not None and self.atlas_dialog.key == key:
                self.atlas_dialog.detach()
        if self.first_heat == key:
            self.first_heat = None
        group = self.groups.pop(key)
        clear_group(group)
        if key not in {'round','regions','cells'} and group is not self.main.heat_group:
            group.scene().removeItem(group)
        else:
            group.setVisible(False)
        if engine is not None and key != 'round':
            engine.deleteLater()
        self.stack.remove(key)
        self.reorder()
        self.panel.rebuild()

    def reset(self, *, restore_base: bool = True):
        self.restore_dapi_qc_preview(restore_base=restore_base)
        if self.merge_dialog is not None:
            dialog = self.merge_dialog
            self.merge_dialog = None
            if isValid(dialog):
                dialog.shutdown()
                dialog.deleteLater()
        if self.atlas_dialog is not None:
            self.atlas_dialog.detach()
        self.main.view.curtain_engine = None
        self.main.view.overlay_drag = None
        self.cell_mode = 'points'
        self.cell_point_size = 2.4
        self.cell_outline_width = 1.
        self.cell_show_nucleus = self.cell_show_membrane = True
        self.hidden_cell_types.clear()
        for layer in self.stack.layers():
            if layer.key != 'base':
                self.remove(layer.key)
        for key,kind,label,group in (
            ('round',LayerKind.ROUND,'多轮扫描',self.main.round.group),
            ('regions',LayerKind.REGION,'标注 / ROI',self.main.region_group),
            ('cells',LayerKind.CELLS,'细胞分割层',self.main.cells_group),
        ):
            self.add(key,kind,label,group,opacity=65 if key=='round' else 100)
        self.engines['round'] = self.main.round

    def choose_scan(self):
        if not self.main.reader:
            self.main._show_error('请先打开主切片。')
            return
        if sum(key!='base' and e.reader is not None for key,e in self.engines.items()) >= MAX_ROUNDS:
            self.main._show_error(f'为限制内存，同时最多保留 {MAX_ROUNDS} 个额外原始扫描层。')
            return
        name,_ = QFileDialog.getOpenFileName(self.main,'添加多轮扫描切片','','切片 (*.mrxs *.svs *.ome.tiff *.tiff *.tif *.png)')
        if name:
            self.open_scan(Path(name))

    def open_scan(self,path):
        main = self.main
        base = main.reader
        if base is None:
            return

        def work(cancel,_progress):
            reader = open_slide(path)
            try:
                display = opening_display(reader,embedded=main.apply_embedded)
                if cancel.is_set():
                    reader.close()
                    return None
                return reader,display
            except BaseException:
                reader.close()
                raise

        def accept(result):
            if result is not None:
                reader,display = result
                if main.reader is base:
                    self.mount_scan(reader,display)
                else:
                    reader.close()

        main._submit(work,accept)

    def mount_scan(self,reader,display=None):
        main = self.main
        if sum(key!='base' and e.reader is not None for key,e in self.engines.items()) >= MAX_ROUNDS:
            reader.close()
            raise ValueError('多轮扫描层数超出内存预算。')
        if 'round' not in self.groups or main.round.reader is None:
            key,engine = 'round',main.round
        else:
            key = 'scan-'+uuid4().hex[:10]
            engine = TileEngine(main.view,main.runner,1,12*1024**2)
            engine.max_tiles = 80
            engine.error.connect(main._show_error)
        engine.set_budget(12*1024**2)
        engine.set_reader(reader)
        engine.display = display if display is not None else opening_display(reader)
        self.engines[key] = engine
        self.scan_offsets[key] = (0.,0.,0.,1.)
        if key not in self.groups:
            self.add(key,LayerKind.ROUND,reader.path.stem,engine.group,opacity=65)
        else:
            self.stack.set(key,name=reader.path.stem,visible=True)
            self.display(key)
            self.panel.rebuild()
        self.apply_scan(key)
        self.panel.show()
        return key

    def apply_scan(self,key, values=None, *, registered=False):
        main = self.main
        engine = self.engines.get(key)
        if engine is None or engine.reader is None or main.reader is None:
            return
        dx,dy,angle,zoom = values or self.scan_offsets.get(key,(0.,0.,0.,1.))
        self.scan_offsets[key] = dx,dy,angle,zoom
        if registered:
            self.registered_scans.add(key)
        c,s = cos(radians(angle)),sin(radians(angle))
        co = main.view.coordinates
        rx,ry = physical_ratio(main.reader,engine.reader,x_um=co.x_um if co.calibrated else None,y_um=co.y_um)
        rx,ry = rx*zoom,ry*zoom
        engine.group.setTransform(QTransform(c*rx,s*rx,-s*ry,c*ry,0,0))
        engine.group.setPos(dx,dy)
        engine.refresh()

    @property
    def active_dapi_qc_key(self) -> str | None:
        return None if self._dapi_qc is None else self._dapi_qc.key

    @property
    def active_dapi_qc_palette(self) -> str | None:
        return None if self._dapi_qc is None else self._dapi_qc.palette

    def open_merge_export(self, *, reader_factory=None, open_slide_callback=None):
        if self.main.reader is None:
            self.main._show_error('请先打开主切片。')
            return None
        if self.merge_dialog is not None and isValid(self.merge_dialog):
            if self.merge_dialog.is_exporting:
                self.merge_dialog.show()
                self.merge_dialog.raise_()
                self.merge_dialog.activateWindow()
                return self.merge_dialog
            self.merge_dialog.shutdown()
            self.merge_dialog.deleteLater()
            self.merge_dialog = None
        dialog = MergeExportDialog(
            self,
            reader_factory=reader_factory,
            open_slide_callback=open_slide_callback,
        )
        self.merge_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def set_dapi_qc_preview(
        self,
        key: str,
        enabled: bool,
        *,
        palette: str = 'cyan_magenta',
        preferred_base: int | None = None,
        preferred_round: int | None = None,
    ) -> bool:
        if not enabled:
            self.restore_dapi_qc_preview(key)
            return False
        if palette not in _DAPI_QC_COLORS:
            palette = 'cyan_magenta'

        if self._dapi_qc is not None:
            if self._dapi_qc.key == key:
                # Never overwrite the original backup when switching palette or matched QC channels!
                base_ch = self._dapi_qc.base_channel
                round_ch = self._dapi_qc.round_channel
                if preferred_base is not None and preferred_round is not None:
                    base_info = getattr(self._dapi_qc.base_reader, 'info', None)
                    round_info = getattr(self._dapi_qc.round_reader, 'info', None)
                    base_names = () if base_info is None or base_info.composite else base_info.channels
                    round_names = () if round_info is None or round_info.composite else round_info.channels
                    if _is_valid_channel_index(preferred_base, len(base_names)) and _is_valid_channel_index(
                        preferred_round, len(round_names)
                    ):
                        nb = _normalize_channel_name(base_names[preferred_base])
                        nr = _normalize_channel_name(round_names[preferred_round])
                        if nb and nb == nr:
                            base_ch, round_ch = preferred_base, preferred_round
                self._dapi_qc = replace(
                    self._dapi_qc,
                    palette=palette,
                    base_channel=base_ch,
                    round_channel=round_ch,
                )
                self._apply_dapi_qc_visuals(self._dapi_qc)
                return True
            # Mutual exclusion: completely restore previous round & main.base first.
            self.restore_dapi_qc_preview()

        main = self.main
        engine = self.engines.get(key)
        if (
            main.reader is None
            or engine is None
            or engine.reader is None
            or 'base' not in self.groups
            or key not in self.groups
        ):
            self._sync_scan_dialog_qc(key, active=False)
            return False

        matched = resolve_common_dapi_channels(
            main.reader,
            engine.reader,
            preferred_base=preferred_base,
            preferred_round=preferred_round,
        )
        if matched is None:
            main._show_error('主切片与本轮未找到可匹配的公共 DAPI / 荧光通道，无法开启双轮高对比质控预览。')
            self._sync_scan_dialog_qc(key, active=False)
            return False

        base_ch, round_ch = matched
        base_lut = getattr(main, 'lut', None)
        if base_lut and len(base_lut) == len(main.reader.info.channels):
            base_display = tuple(base_lut)
        else:
            base_display = tuple(main.base.display)
        round_display = tuple(engine.display)
        if len(base_display) != len(main.reader.info.channels) or len(round_display) != len(engine.reader.info.channels):
            main._show_error('通道显示状态与切片通道数不一致，无法开启双轮高对比质控预览。')
            self._sync_scan_dialog_qc(key, active=False)
            return False

        base_layer = self.stack['base']
        round_layer = self.stack[key]
        self._dapi_qc = _DapiQcSnapshot(
            key=key,
            palette=palette,
            base_reader=main.reader,
            base_display=base_display,
            base_gray_index=getattr(main, 'gray_index', None),
            base_visible=base_layer.visible,
            base_opacity=base_layer.opacity,
            round_reader=engine.reader,
            round_display=round_display,
            round_gray_channel=getattr(engine, 'gray_channel', None),
            round_visible=round_layer.visible,
            round_opacity=round_layer.opacity,
            round_blend_mode=engine.blend_mode,
            base_channel=base_ch,
            round_channel=round_ch,
        )
        self._apply_dapi_qc_visuals(self._dapi_qc)
        return True

    def _apply_dapi_qc_visuals(self, snap: _DapiQcSnapshot) -> None:
        base_hex, round_hex = _DAPI_QC_COLORS[snap.palette]
        qc_base = tuple(
            replace(ch, enabled=(i == snap.base_channel), color=base_hex if i == snap.base_channel else ch.color)
            for i, ch in enumerate(snap.base_display)
        )
        qc_round = tuple(
            replace(ch, enabled=(i == snap.round_channel), color=round_hex if i == snap.round_channel else ch.color)
            for i, ch in enumerate(snap.round_display)
        )
        main = self.main
        if 'base' in self.groups:
            self.stack.set('base', visible=True, opacity=100)
            self.display('base')
        if hasattr(main, '_replace_display'):
            main._replace_display(qc_base, None)
        else:
            main.base.gray_channel = None
            main.base.set_display(qc_base)

        engine = self.engines.get(snap.key)
        if engine is not None and engine.reader is snap.round_reader and snap.key in self.groups:
            engine.gray_channel = None
            engine.set_display(qc_round)
            self.blend(snap.key, 'additive')
            self.stack.set(snap.key, visible=True, opacity=100)
            self.display(snap.key)
        self._sync_scan_dialog_qc(snap.key, active=True, palette=snap.palette)
        self.panel.rebuild()
        main.view.viewport().update()

    def restore_dapi_qc_preview(self, key: str | None = None, *, restore_base: bool = True) -> bool:
        if self._dapi_qc is None:
            return False
        if key is not None and self._dapi_qc.key != key:
            return False
        snap, self._dapi_qc = self._dapi_qc, None
        main = self.main
        if 'base' in self.groups:
            self.stack.set('base', visible=snap.base_visible, opacity=snap.base_opacity)
            self.display('base')
        if restore_base and main.reader is snap.base_reader and len(snap.base_display) == len(main.reader.info.channels):
            if hasattr(main, '_replace_display'):
                main._replace_display(snap.base_display, snap.base_gray_index)
            else:
                main.base.gray_channel = snap.base_gray_index
                main.base.set_display(snap.base_display)

        engine = self.engines.get(snap.key)
        if engine is not None and engine.reader is snap.round_reader and snap.key in self.groups:
            engine.gray_channel = snap.round_gray_channel
            engine.set_display(snap.round_display)
            self.blend(snap.key, snap.round_blend_mode)
            self.stack.set(snap.key, visible=snap.round_visible, opacity=snap.round_opacity)
            self.display(snap.key)

        self._sync_scan_dialog_qc(snap.key, active=False)
        self.panel.rebuild()
        main.view.viewport().update()
        return True

    def _sync_scan_dialog_qc(self, key: str, *, active: bool, palette: str | None = None) -> None:
        dialog = self.dialogs.get(key)
        if dialog is not None and isinstance(dialog, ScanSettings) and isValid(dialog):
            dialog.sync_dapi_qc_ui(active=active, palette=palette)

    def blend(self,key,mode):
        engine = self.engines[key]
        view = self.main.view
        engine.blend_mode = mode
        if mode == 'curtain':
            if view.curtain_engine is not None and view.curtain_engine is not engine:
                view.curtain_engine.blend_mode = 'alpha'
            view.curtain_engine = engine
        elif view.curtain_engine is engine:
            view.curtain_engine = None
        view.viewport().update()

    def autorun(self,key,fixed_channel,moving_channel,angles,receive):
        main = self.main
        fixed = main.reader
        moving = self.engines[key].reader
        if fixed is None or moving is None:
            return
        c = main.view.coordinates
        ratio = physical_ratio(fixed,moving,x_um=c.x_um if c.calibrated else None,y_um=c.y_um)
        units = (c.x_um,c.y_um) if c.calibrated else None
        def work(cancel,progress):
            return register_slides(fixed,moving,fixed_channel=fixed_channel,moving_channel=moving_channel,
                                   angle_search=angles,ratio=ratio,pixel_um=units,cancel=cancel,progress=progress)
        def accept(result):
            if (key in self.engines and self.engines[key].reader is moving and main.reader is fixed
                    and self.dialogs.get(key) is not None):
                receive(result)
        main._submit(work,accept)

    def add_heat(self,name,raster,result):
        key = 'heat-'+uuid4().hex[:10]
        group = self._heat_group(key)
        self.heat[key] = (raster,result)
        place_raster(group,raster.rgba,raster.extent_um,self.main.view.coordinates,y_down=raster.y_down)
        self.add(key,LayerKind.HEAT,name,group,opacity=60)
        return key

    def _heat_group(self,key):
        use_reserved = self.first_heat is None
        group = self.main.heat_group if use_reserved else self.main._group(0)
        if use_reserved:
            self.first_heat = key
        return group

    def choose_heat(self):
        if self.main.reader is None or not self.main.view.coordinates.calibrated:
            self.main._show_error('请先打开切片并校准物理微米坐标。')
            return
        dialog = CreateHeatmapDialog(self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()

    def add_numeric_heat(self,data,result=None):
        co = self.main.view.coordinates
        if self.main.reader is None or not co.calibrated:
            raise ValueError('热图叠加需要已校准的主切片。')
        w,h = co.pixel_to_um(*self.main.reader.info.sizes[0])
        x0,y0,x1,y1 = data.bounds_um
        if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
            raise ValueError('热图范围不与切片相交，请核对原点与单位。')
        frame = render_heatmap_frame(data)
        key = 'heat-'+data.layer_id
        if key in self.heat:
            raise ValueError('热图标识已存在。')
        group = self._heat_group(key)
        self.heat_data[key] = data
        self._mount_numeric(key,group,frame,result)
        self.add(key,LayerKind.HEAT,'热 · '+data.title,group,opacity=60)
        return key

    def _mount_numeric(self,key,group,frame,result):
        data = self.heat_data[key]
        image,_ = frame
        co = self.main.view.coordinates
        clear_group(group)
        parent = group
        if data.clip_geometry is not None:
            parent = QGraphicsPathItem(polygon_path(data.clip_geometry,co),group)
            parent.setPen(QPen(Qt.PenStyle.NoPen))
            parent.setFlag(QGraphicsItem.GraphicsItemFlag.ItemClipsChildrenToShape)
        item = QGraphicsPixmapItem(parent)
        self.heat_items[key] = item
        x,y = co.um_to_pixel(*data.bounds_um[:2])
        right,bottom = co.um_to_pixel(*data.bounds_um[2:])
        item.setPos(x,y)
        item.setTransform(QTransform.fromScale((right-x)/image.width(),(bottom-y)/image.height()))
        self._set_heat_pixels(key,frame,result)

    def _set_heat_pixels(self,key,frame,result):
        data = self.heat_data[key]
        image,pixels = frame
        # Keep the legacy raster handle in native row order; flip only at scene mount.
        self.heat[key] = (SpatialRaster(pixels,data.bounds_um,data.y_axis_down),result)
        # The mapper writes either full alpha or zero RGBA, so it is already
        # premultiplied. Avoid a per-pixel alpha multiplication before mounting.
        image.reinterpretAsFormat(QImage.Format.Format_RGBA8888_Premultiplied)
        self.heat_items[key].setPixmap(QPixmap.fromImage(image) if data.y_axis_down else pixmap(pixels[::-1]))

    def update_heat(self,key,**settings):
        data = self.heat_data[key].with_style(**settings)
        frame = render_heatmap_frame(data)
        self.heat_data[key] = data
        self._set_heat_pixels(key,frame,self.heat[key][1])
        self.main.view.viewport().update()

    def top_numeric_heat(self):
        for layer in reversed(self.stack.layers()):
            if (layer.key in self.heat_data and layer.visible and layer.opacity
                    and self.groups[layer.key].isVisible()):
                return layer.name,self.heat_data[layer.key]
        return None

    def paint_colorbar(self,painter,size):
        top = self.top_numeric_heat()
        if top is not None:
            draw_colorbar(painter,size,top)

    def discard_heat(self,valid=lambda _key,_value:False):
        for key,(_,item) in tuple(self.heat.items()):
            if item is None or not valid(*item):
                self.remove(key)

    def discard_live_heat(self,valid):
        for key,(_,item) in tuple(self.heat.items()):
            if item is not None and not valid(*item):
                self.remove(key)

    def reproject(self, previous=None):
        co = self.main.view.coordinates
        for key in ('cells','regions'):
            if key in self.groups:
                physical_project(self.groups[key],co)
        for key,(raster,_) in self.heat.items():
            if key in self.heat_data:
                self._mount_numeric(key,self.groups[key],render_heatmap_frame(self.heat_data[key]),self.heat[key][1])
            else:
                place_raster(self.groups[key],raster.rgba,raster.extent_um,co,y_down=raster.y_down)
        for key in tuple(self.scan_offsets):
            dx,dy,angle,zoom = self.scan_offsets[key]
            if previous is not None:
                dx,dy = dx*previous.x_um/co.x_um,dy*previous.y_um/co.y_um
            self.apply_scan(key,(dx,dy,angle,zoom))
        for key in self.atlas:
            self.apply_atlas(key)
        for key,(_,frame) in self.builtin.items():
            place_raster(self.groups[key],frame.rgba,frame.extent_um,co)
        if self.atlas_dialog is not None:
            self.atlas_dialog.controls()

    def ensure_dataset_layers(self):
        for key,kind,label,group in (
            ('regions',LayerKind.REGION,'标注 / ROI',self.main.region_group),
            ('cells',LayerKind.CELLS,'细胞分割层',self.main.cells_group),
        ):
            if key not in self.groups:
                self.add(key,kind,label,group)

    def cell_item(self):
        return next((item for item in self.main.cells_group.childItems()
                     if isinstance(item,CellOverlayGraphicsItem)),None)

    def sync_cell_style(self):
        child = self.cell_item()
        if child is not None:
            child.render_mode = self.cell_mode if child.outlines else 'points'
            child.point_size = self.cell_point_size
            child.outline_width = self.cell_outline_width
            child.show_nucleus = self.cell_show_nucleus
            child.show_membrane = self.cell_show_membrane
            child.motion = None
            child.visible_codes = {i for i,label in enumerate(child.labels) if str(label) not in self.hidden_cell_types}
            child.update()

    def mount_cell_segmentation(self,data):
        """Module 3 UI hook: accept externally computed µm contours, not an estimator."""
        main = self.main
        if main.reader is None or not main.view.coordinates.calibrated:
            raise ValueError('细胞分割轮廓需要已校准的主切片。')
        self.ensure_dataset_layers()
        dialog = self.dialogs.pop('cells',None)
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()
        clear_group(main.cells_group)
        physical_project(main.cells_group,main.view.coordinates)
        child = CellOverlayGraphicsItem(data,parent=main.cells_group)
        self.sync_cell_style()
        return child

    def choose_region(self):
        if not self.main.reader or not self.main.view.coordinates.calibrated:
            self.main._show_error('请先打开并校准主切片。')
            return
        path,_ = QFileDialog.getOpenFileName(self.main,'导入同一微米坐标的标注','','GeoJSON (*.geojson)')
        if not path:
            return
        role,ok = QInputDialog.getItem(self.main,'标注类型','选择区域角色（须已在同一 µm 坐标系）',
                                      ANNOTATION_ROLES,0,False)
        if ok:
            source = Path(path)
            slide_id = self.main.reader.path.stem
            def work(_cancel,_progress):
                return load_overlay_annotations(source,role,ROI_PALETTE.get(role.casefold(),'#A5C9FF'),slide_id)
            def accept(records):
                self.ensure_dataset_layers()
                self.main.annotation_state.append(records)
                self.main.annotation_dock.show()
            self.main._submit(work,accept)

    def mount_builtin(self,registration,frame,key=None):
        title = registration.view.pack.manifest["display_name"]
        if key not in self.builtin:
            key = 'builtin-'+uuid4().hex[:10]
            group = self.main._group(0)
            self.add(key,LayerKind.ATLAS,title,group,opacity=85)
            order = [layer.key for layer in self.stack.layers() if layer.key != key]
            order.insert(order.index('regions') if 'regions' in order else len(order),key)
            self.stack.reorder(order)
            self.reorder()
            self.panel.rebuild()
        elif self.builtin[key][0].view.pack is not registration.view.pack:
            self.stack.set(key,name=title)
            self.panel.rebuild()
        self.builtin[key] = registration,frame
        place_raster(self.groups[key],frame.rgba,frame.extent_um,self.main.view.coordinates)
        self.main.view.viewport().update()
        return key

    def choose_atlas(self,key=None):
        from spatial_protein_app.ui.wsi.atlas_dialog import AtlasDialog

        if self.atlas_dialog is None:
            self.atlas_dialog = AtlasDialog(self)
        dialog = self.atlas_dialog
        if key not in self.builtin:
            key = dialog.key if dialog.key in self.builtin else next(reversed(self.builtin),None)
        dialog.open_layer(key)

    def import_atlas(self):
        if not self.main.reader or not self.main.view.coordinates.calibrated:
            self.main._show_error('请先打开并校准主切片。')
            return
        path,_ = QFileDialog.getOpenFileName(self.main,'脑图谱参考模板','','参考 (*.png *.svg *.geojson)')
        if not path:
            return
        try:
            self.mount_atlas(Path(path))
        except (ValueError,OSError) as error:
            self.main._show_error(str(error))

    def mount_atlas(self,path):
        suffix = path.suffix.casefold()
        template_scale = (1.,1.)
        if path.stat().st_size > 32*1024**2:
            raise ValueError('图谱模板超过 32 MiB。')
        if suffix == '.geojson':
            source = load_geojson_region(path,RegionRole.OTHER).geometry
        elif suffix == '.svg':
            renderer = QSvgRenderer(str(path))
            if not renderer.isValid():
                raise ValueError('无法读取 SVG 模板。')
            size = renderer.defaultSize()
            intrinsic = QSize(size)
            if max(size.width(),size.height()) > 2048:
                size.scale(QSize(2048,2048),Qt.AspectRatioMode.KeepAspectRatio)
            frame = QImage(size,QImage.Format.Format_ARGB32_Premultiplied)
            if frame.isNull():
                raise ValueError('型号 SVG 无有效像素范围。')
            frame.fill(Qt.GlobalColor.transparent)
            with QPainter(frame) as painter:
                renderer.render(painter)
            source = QPixmap.fromImage(frame)
            template_scale = intrinsic.width()/size.width(),intrinsic.height()/size.height()
        elif suffix == '.png':
            reader = QImageReader(str(path))
            if not reader.size().isValid() or reader.size().width()*reader.size().height() > 8_000_000:
                raise ValueError('PNG 模板尺寸无效或超过 800 万像素。')
            frame = reader.read()
            if frame.isNull():
                raise ValueError('无法读取 PNG 模板。')
            source = QPixmap.fromImage(frame)
        else:
            raise ValueError('脑图谱参考只支持 PNG、SVG 或 GeoJSON。')
        key = 'atlas-'+uuid4().hex[:10]
        group = self.main._group(0)
        if isinstance(source,QPixmap):
            QGraphicsPixmapItem(source,group).setTransform(QTransform.fromScale(*template_scale))
        else:
            add_annotation(group,source,'other')
        self.atlas[key] = (0.,0.,0.,1.,1.)
        self.atlas_paths[key] = path
        self.add(key,LayerKind.ATLAS,path.stem,group,opacity=65)
        self.apply_atlas(key)
        return key

    def apply_atlas(self,key,values=None):
        x,y,angle,sx,sy = values or self.atlas[key]
        self.atlas[key] = x,y,angle,sx,sy
        c = self.main.view.coordinates
        # Template units are µm by default; manual scale is explicit.
        matrix = QTransform.fromScale(1/c.x_um,1/c.y_um).translate(x,y).rotate(angle).scale(sx,sy)
        self.groups[key].setTransform(matrix)

    def settings(self,key):
        layer = self.stack[key]
        if key in self.builtin:
            self.choose_atlas(key)
            return
        if key == 'regions':
            self.main.annotation_dock.show()
            self.main.annotation_dock.raise_()
            return
        if layer.kind == LayerKind.ROUND and self.engines.get(key) and self.engines[key].reader:
            dialog = self.dialogs.get(key)
            if dialog is None:
                dialog = ScanSettings(self,key)
                self.dialogs[key] = dialog
        elif layer.kind in {LayerKind.CELLS,LayerKind.ATLAS,LayerKind.HEAT}:
            old = self.dialogs.pop(key,None)
            if old is not None:
                old.close()
                old.deleteLater()
            dialog = self._layer_options(layer)
            self.dialogs[key] = dialog
        elif layer.kind == LayerKind.BASE:
            self.main._open_lut()
            return
        else:
            self.choose_scan()
            return
        dialog.show()
        dialog.raise_()

    def _layer_options(self,layer):
        key = layer.key
        if key in self.heat_data:
            return HeatmapSettings(self,key)
        dialog = QDialog(self.main,Qt.WindowType.Tool)
        dialog.setWindowTitle(layer.name+' · 图层设置')
        root = QFormLayout(dialog)
        if layer.kind == LayerKind.ATLAS:
            fields = []
            linked = QCheckBox('等比缩放',dialog)
            linked.setChecked(self.atlas[key][3] == self.atlas[key][4])
            root.addRow(linked)
            for i,label in enumerate(('X 平移 (µm)','Y 平移 (µm)','旋转 (°)','X 缩放','Y 缩放')):
                f = self.main._spin(-1000000 if i < 3 else .0001,1000000 if i < 3 else 1000,self.atlas[key][i],4,'')
                fields.append(f)
                root.addRow(label,f)
            def update():
                if linked.isChecked():
                    with QSignalBlocker(fields[4]):
                        fields[4].setValue(fields[3].value())
                fields[4].setEnabled(not linked.isChecked())
                self.apply_atlas(key,tuple(f.value() for f in fields))
            for f in fields:
                f.valueChanged.connect(update)
            linked.toggled.connect(update)
            update()
        elif layer.kind == LayerKind.CELLS:
            run = QPushButton('运行细胞 / 核分割…',dialog)
            run.clicked.connect(self.main.open_segmentation)
            root.addRow(run)
            child = self.cell_item()
            has_outlines = child is not None and bool(child.outlines)
            modes = QComboBox(dialog)
            modes.setObjectName('cellRenderMode')
            modes.addItems(['质心点位','细胞轮廓线','轮廓 + 填充'])
            for index in (1,2):
                item = modes.model().item(index)
                item.setEnabled(has_outlines)
                if not has_outlines:
                    item.setToolTip('待模块三分割轮廓接入')
            modes.setCurrentIndex(CELL_RENDER_MODES.index(self.cell_mode) if has_outlines else 0)
            modes.currentIndexChanged.connect(lambda i:self._cell_option(cell_mode=CELL_RENDER_MODES[i]))
            root.addRow('渲染模式',modes)
            for title,attribute,nucleus in (('显示细胞核轮廓','cell_show_nucleus',True),
                                             ('显示细胞膜轮廓','cell_show_membrane',False)):
                check = QCheckBox(title,dialog)
                check.setChecked(getattr(self,attribute))
                check.setEnabled(has_outlines and any(v[2]==nucleus for v in child.outlines))
                check.toggled.connect(lambda value,key=attribute:self._cell_option(**{key:value}))
                root.addRow(check)
            size = self.main._spin(.2,20,self.cell_point_size,1,' px')
            size.valueChanged.connect(lambda n:self._cell_option(cell_point_size=n))
            width = self.main._spin(.2,12,self.cell_outline_width,1,' px')
            width.valueChanged.connect(lambda n:self._cell_option(cell_outline_width=n))
            width.setEnabled(has_outlines)
            root.addRow('质心点大小',size)
            root.addRow('轮廓线宽',width)
            scroll = QScrollArea(dialog)
            scroll.setWidgetResizable(True)
            scroll.setMinimumSize(215,120)
            scroll.setMaximumHeight(330)
            host = QWidget(scroll)
            host.setObjectName('segCellTypes')
            scroll.setStyleSheet('QScrollArea, QWidget#segCellTypes{background:#252a32;}'
                                 'QScrollArea{border:1px solid #495361;border-radius:4px;}')
            options = QFormLayout(host)
            if child is not None and len(child.labels):
                for i,label in enumerate(child.labels):
                    swatch = QLabel('●',host)
                    swatch.setStyleSheet(f'color:{child.colors[i]};')
                    check = QCheckBox(str(label),host)
                    check.setChecked(i in child.visible_codes)
                    check.toggled.connect(lambda active,label=str(label):self._show_cell_type(label,active))
                    options.addRow(swatch,check)
                scroll.setWidget(host)
                root.addRow('CellType',scroll)
            else:
                scroll.hide()
                root.addRow(QLabel('尚无可显示细胞。',dialog))
            note = QLabel(('显示已有微米轮廓；虚线为细胞核，低倍率回退到质心。' if has_outlines else
                           '当前仅支持质心点位。待模块三细胞核／膜或电镜分割轮廓接入后，将自动启用轮廓模式。'),dialog)
            note.setWordWrap(True)
            note.setMinimumWidth(225)
            root.addRow(note)
        elif layer.kind == LayerKind.HEAT:
            raster,_ = self.heat[key]
            root.addRow(QLabel(f'XY 物理边界 (µm)\n{raster.bbox_um}\nY 轴：向下',dialog))
        else:
            root.addRow(QLabel('请先导入并确认同一坐标系。',dialog))
        return dialog

    def _cell_option(self,**changes):
        for field,value in changes.items():
            setattr(self,field,value)
        self.sync_cell_style()

    def _show_cell_type(self,label,shown):
        if shown:
            self.hidden_cell_types.discard(label)
        else:
            self.hidden_cell_types.add(label)
        self.sync_cell_style()

class ScanSettings(QDialog):
    def __init__(self,controller,key):
        main = controller.main
        super().__init__(main,Qt.WindowType.Tool)
        self.controller,self.key = controller,key
        self.engine = controller.engines[key]
        self.setWindowTitle('多轮扫描 · 自动配准与精细微调')
        root = QFormLayout(self)
        self.values = []
        for i,label in enumerate(('X 偏移 (px)','Y 偏移 (px)','旋转 (°)','缩放')):
            lower,upper = (0.01,100) if i==3 else (-1000000,1000000)
            field = main._spin(lower,upper,controller.scan_offsets[key][i],(3,3,6,8)[i],'')
            field.setSingleStep((.5,.5,.05,.001)[i])
            field.valueChanged.connect(self.update_transform)
            self.values.append(field)
            if i < 2:
                row = QHBoxLayout()
                row.addWidget(field)
                for amount in (.1,.5,5.):
                    for sign in (-1,1):
                        step = QPushButton(f'{amount*sign:+g}',self)
                        step.clicked.connect(lambda _,s=field,a=amount*sign:s.setValue(s.value()+a))
                        row.addWidget(step)
                root.addRow(label,row)
            else:
                root.addRow(label,field)
        self.mode = QComboBox(self)
        for tag,caption in (('alpha','透明度叠加'),('additive','荧光加色融合'),('curtain','卷帘对比')):
            self.mode.addItem(caption,tag)
        self.mode.setCurrentIndex(max(0,self.mode.findData(self.engine.blend_mode)))
        self.mode.currentIndexChanged.connect(lambda _:controller.blend(key,self.mode.currentData()))
        root.addRow('比对方式',self.mode)
        # Construct palette QComboBox before channel_fields so findChildren(QComboBox)[-2:] remains channel_fields.
        self.dapi_qc_palette = QComboBox(self)
        for tag,caption,_base_hex,_round_hex in DAPI_QC_PALETTES:
            self.dapi_qc_palette.addItem(caption,tag)
        self.dapi_qc_palette.currentIndexChanged.connect(self._on_dapi_qc_palette_changed)
        self.drag = QCheckBox('在画布直接拖拽本图层',self)
        self.drag.toggled.connect(self.toggle_drag)
        root.addRow(self.drag)
        channel_fields = []
        for title,reader in (('主切片公共通道',main.reader),('本轮公共通道',self.engine.reader)):
            field = QComboBox(self)
            if reader.info.composite:
                field.addItem('RGB 转灰度',None)
            else:
                for index,name in enumerate(reader.info.channels):
                    field.addItem(name,index)
                field.setCurrentIndex(common_channel(reader))
            channel_fields.append(field)
            root.addRow(title,field)
        self.channel_fields = channel_fields
        search = QCheckBox('搜索 ±10° 并微调尺度（关闭时只配平移）',self)
        search.setChecked(True)
        root.addRow(search)
        auto = QPushButton('一键自动配准',self)
        auto.clicked.connect(lambda:controller.autorun(key,channel_fields[0].currentData(),channel_fields[1].currentData(),
                                                       search.isChecked(),self.accept_registration))
        root.addRow(auto)
        self.residual = QLabel('局部块残差：尚未测量',self)
        self.residual.setWordWrap(True)
        root.addRow(self.residual)
        self.confirm_preview = QPushButton('已核对当前叠加，确认用于标注映射',self)
        self.confirm_preview.clicked.connect(self.confirm_transform)
        self.confirm_preview.hide()
        self.measurement = ''
        root.addRow(self.confirm_preview)
        self.dapi_qc_btn = QPushButton('双轮 DAPI 高对比质控预览',self)
        self.dapi_qc_btn.setCheckable(True)
        self.dapi_qc_btn.setToolTip('仅开启双方公共通道并设为高对比双色加色叠加（重合呈高亮白，错位呈双影）；退出时无损恢复原显示。')
        self.dapi_qc_btn.toggled.connect(self._on_dapi_qc_toggled)
        for field in self.channel_fields:
            field.currentIndexChanged.connect(self._on_dapi_qc_channels_changed)
        root.addRow(self.dapi_qc_btn)
        root.addRow('质控双色方案',self.dapi_qc_palette)
        self.merge_export_btn = QPushButton('导出融合 OME-TIFF…',self)
        self.merge_export_btn.setToolTip('将主切片与已配准的多轮扫描层流式合并导出为多通道金字塔 OME-TIFF')
        self.merge_export_btn.clicked.connect(lambda: controller.open_merge_export())
        root.addRow(self.merge_export_btn)
        self.channel_checks: list[QCheckBox] = []
        if not self.engine.reader.info.composite:
            for i,label in enumerate(self.engine.reader.info.channels):
                row = QHBoxLayout()
                enabled = QCheckBox(label,self)
                enabled.setChecked(self.engine.display[i].enabled)
                enabled.toggled.connect(lambda state,index=i:self.color(index,enabled=state))
                self.channel_checks.append(enabled)
                row.addWidget(enabled,1)
                color = QPushButton('伪彩…',self)
                color.clicked.connect(lambda _,index=i:self.pick_color(index))
                row.addWidget(color)
                root.addRow(row)
        install_wheel_guard(self)
        self.finished.connect(self._on_dialog_finished)

    def _on_dialog_finished(self, *_args):
        self.toggle_drag(False)
        self._exit_dapi_qc()

    def _on_dapi_qc_toggled(self, checked: bool):
        if checked:
            palette = str(self.dapi_qc_palette.currentData() or 'cyan_magenta')
            ok = self.controller.set_dapi_qc_preview(
                self.key,
                True,
                palette=palette,
                preferred_base=self.channel_fields[0].currentData(),
                preferred_round=self.channel_fields[1].currentData(),
            )
            if not ok and self.dapi_qc_btn.isChecked():
                with QSignalBlocker(self.dapi_qc_btn):
                    self.dapi_qc_btn.setChecked(False)
        else:
            self.controller.set_dapi_qc_preview(self.key, False)

    def _on_dapi_qc_palette_changed(self, *_args):
        if self.dapi_qc_btn.isChecked() and self.controller.active_dapi_qc_key == self.key:
            palette = str(self.dapi_qc_palette.currentData() or 'cyan_magenta')
            self.controller.set_dapi_qc_preview(self.key, True, palette=palette)

    def _on_dapi_qc_channels_changed(self, *_args):
        if not (self.dapi_qc_btn.isChecked() and self.controller.active_dapi_qc_key == self.key):
            return
        main_reader = self.controller.main.reader
        round_reader = self.engine.reader
        if main_reader is None or round_reader is None or main_reader.info.composite or round_reader.info.composite:
            return
        b_idx = self.channel_fields[0].currentData()
        r_idx = self.channel_fields[1].currentData()
        base_names = main_reader.info.channels
        round_names = round_reader.info.channels
        if _is_valid_channel_index(b_idx, len(base_names)) and _is_valid_channel_index(r_idx, len(round_names)):
            nb = _normalize_channel_name(base_names[b_idx])
            nr = _normalize_channel_name(round_names[r_idx])
            if nb and nb == nr:
                palette = str(self.dapi_qc_palette.currentData() or 'cyan_magenta')
                self.controller.set_dapi_qc_preview(
                    self.key,
                    True,
                    palette=palette,
                    preferred_base=b_idx,
                    preferred_round=r_idx,
                )

    def sync_dapi_qc_ui(self, *, active: bool, palette: str | None = None):
        with QSignalBlocker(self.dapi_qc_btn):
            self.dapi_qc_btn.setChecked(active)
        if palette is not None:
            idx = self.dapi_qc_palette.findData(palette)
            if idx >= 0:
                with QSignalBlocker(self.dapi_qc_palette):
                    self.dapi_qc_palette.setCurrentIndex(idx)
        mode_idx = self.mode.findData(self.engine.blend_mode)
        if mode_idx >= 0:
            with QSignalBlocker(self.mode):
                self.mode.setCurrentIndex(mode_idx)
        for i, check in enumerate(self.channel_checks):
            if i < len(self.engine.display):
                with QSignalBlocker(check):
                    check.setChecked(self.engine.display[i].enabled)

    def _exit_dapi_qc(self):
        if self.controller.active_dapi_qc_key == self.key:
            self.controller.restore_dapi_qc_preview(self.key)
        elif self.dapi_qc_btn.isChecked():
            with QSignalBlocker(self.dapi_qc_btn):
                self.dapi_qc_btn.setChecked(False)

    def color(self,index,**changes):
        values = list(self.engine.display)
        values[index] = replace(values[index],**changes)
        self.engine.set_display(values)

    def pick_color(self,index):
        initial = self.engine.display[index].color or '#FFFFFF'
        col = QColorDialog.getColor(QColor(initial),self,'本轮独立通道伪彩')
        if col.isValid():
            self.color(index,color=col.name())

    def update_transform(self):
        self.measurement = '已手动微调，当前变换未测量残差。'
        if not self.confirm_preview.isHidden():
            self.residual.setText(self.measurement + '请核对后确认。')
        else:
            self.residual.setText(self.measurement)
        self.controller.apply_scan(self.key,tuple(field.value() for field in self.values),registered=self.confirm_preview.isHidden())

    def confirm_transform(self):
        self.controller.registered_scans.add(self.key)
        self.confirm_preview.hide()
        self.residual.setText(self.measurement + '已手动确认映射。')

    def reject(self):
        self.toggle_drag(False)
        self._exit_dapi_qc()
        super().reject()

    def closeEvent(self,event):
        self.toggle_drag(False)
        self._exit_dapi_qc()
        super().closeEvent(event)

    def hideEvent(self,event):
        self.toggle_drag(False)
        self._exit_dapi_qc()
        super().hideEvent(event)

    def toggle_drag(self,enabled):
        view = self.controller.main.view
        if enabled:
            for other in self.controller.dialogs.values():
                if isinstance(other,ScanSettings) and other is not self and other.drag.isChecked():
                    with QSignalBlocker(other.drag):
                        other.drag.setChecked(False)
            view.overlay_drag = self.translate
        else:
            if self.drag.isChecked():
                with QSignalBlocker(self.drag):
                    self.drag.setChecked(False)
            if view.overlay_drag == self.translate:
                view.overlay_drag = None
                view.overlay_drag_point = None

    def translate(self,dx,dy):
        for field,n in zip(self.values[:2],(dx,dy),strict=True):
            field.setValue(field.value()+n)

    def accept_registration(self,result):
        values = result.dx_px,result.dy_px,result.angle_deg,result.scale
        if result.residual_px is None or result.patches < 3:
            self.residual.setText('未应用：无有效块间残差或内点不足，请手调或换通道。')
            return
        for f,n in zip(self.values,values,strict=True):
            with QSignalBlocker(f):
                f.setValue(n)
        preview = result.residual_px > .5
        self.confirm_preview.setVisible(preview)
        if preview:
            self.controller.registered_scans.discard(self.key)
        self.controller.apply_scan(self.key,values,registered=not preview)
        um = f' / {result.residual_um:.4f} µm' if result.residual_um is not None else ''
        notice = '仅预览：超过 0.5 px，请检查局部偏差并手动微调。' if preview else '已应用 · 残差仅反映采样块一致性。'
        self.measurement = f'{result.patches} 个内点窗口 · 中位残差 {result.residual_px:.3f} px{um}\n'
        self.residual.setText(self.measurement + notice)
