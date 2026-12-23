"""Versioned, portable WSI projects: local data only, no executable content."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image
from shapely import force_2d, intersects_xy
from shapely.errors import ShapelyError
from shapely.geometry import mapping, shape

from spatial_protein_app.wsi.brain_atlas import MODES, AtlasLibrary, AtlasRegistration, AtlasTransform, extract_coronal_slice
from spatial_protein_app.wsi.extensions import CELL_RENDER_MODES, AnnotationRecord, CellSegmentationLayerData, valid_color
from spatial_protein_app.wsi.heatmap_layer import MAX_HEAT_PIXELS, HeatmapLayerData
from spatial_protein_app.wsi.layer_manager import LayerKind, SpatialRaster
from spatial_protein_app.wsi.marker_counter import MarkerCounterManager
from spatial_protein_app.wsi.tiles import ChannelDisplay

PROJECT_SUFFIX = '.spca.json'
SCHEMA_VERSION = '1.0'
MAX_PROJECT_BYTES = 32 * 1024**2


def relative_reference(project: Path, source: Path) -> str:
    """Use relative references on the same drive; never copy inputs into a project."""
    source = source.resolve()
    try:
        return Path(os.path.relpath(source, project.resolve().parent)).as_posix()
    except ValueError:
        return source.as_posix()


def resolve_reference(project: Path, value: str) -> Path:
    reference = project.parent / value
    # A local, extended-length project path can prefix relative assets.
    # Do not accept UNC shares, devices or namespace overrides in the file.
    drive = reference.drive
    extended_local = (len(drive) == 6 and drive.startswith('\\\\?\\') and drive[4].isascii()
                      and drive[4].isalpha() and drive[5] == ':' and not Path(value).drive)
    if not value or '\x00' in value or '://' in value or (drive.startswith('\\\\') and not extended_local):
        raise ValueError('工程只接受有效的本地文件路径。')
    return reference.resolve()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open('rb') as stream:
        data = stream.read(MAX_PROJECT_BYTES + 1)
    if len(data) > MAX_PROJECT_BYTES:
        raise ValueError('JSON 超出 32 MiB 大小限制。')
    try:
        value = json.loads(data.decode('utf-8-sig'))
    except (ValueError, RecursionError) as error:
        raise ValueError('不能读取 UTF-8 JSON。') from error
    if not isinstance(value, dict):
        raise ValueError('JSON 顶层须为对象。')
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    if len(payload) > MAX_PROJECT_BYTES:
        raise ValueError('JSON 超出 32 MiB 大小限制。')
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.spca-', suffix='.partial', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def annotation_geojson(records: Iterable[AnnotationRecord]) -> dict[str, Any]:
    # Local physical XY is not WGS84: the foreign member makes that explicit.
    return {'type': 'FeatureCollection', 'coordinate_units': 'µm', 'features': [
        {'type': 'Feature', 'id': entry.annotation_id, 'geometry': mapping(entry.geometry),
         'properties': {'name': entry.name, 'role': entry.role, 'color': entry.color, 'visible': entry.visible,
                        'note': entry.note, 'source_slide_id': entry.source_slide_id, 'fill_opacity': entry.fill_opacity,
                        'drawn': entry.drawn, 'annotation_kind':entry.annotation_kind,
                        **({'length_um':entry.length_um} if entry.geometry.geom_type == 'LineString' else {})}}
        for entry in records
    ]}


def annotations_from_geojson(value: dict[str, Any]) -> tuple[AnnotationRecord, ...]:
    if (value.get('type') != 'FeatureCollection' or value.get('coordinate_units') not in ('µm','μm','um')
            or not isinstance(value.get('features'), list)):
        raise ValueError('工程标注须为带微米单位的 GeoJSON FeatureCollection。')
    records = []
    seen = set()
    for item in value['features']:
        try:
            props = item['properties']
            if (item['type'] != 'Feature' or not isinstance(props, dict)
                    or any(type(props.get(key,default)) is not bool for key,default in (('visible',True),('drawn',False)))):
                raise ValueError
            identifier = item['id']
            fields = (identifier, props['name'], props['role'], props['color'],
                      props.get('note',''), props.get('source_slide_id',''))
            if not all(isinstance(field,str) for field in fields) or identifier in seen:
                raise ValueError
            records.append(AnnotationRecord(identifier,props['name'],props['role'],shape(item['geometry']),
                                            props['color'],props.get('visible',True),fields[4],fields[5],
                                            props.get('fill_opacity',0),props.get('drawn',False),
                                            props.get('annotation_kind','')))
            seen.add(identifier)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, ShapelyError) as error:
            raise ValueError('工程中存在无效或重复的标注。') from error
    return tuple(records)


def load_annotation_file(path: Path) -> tuple[AnnotationRecord, ...]:
    return annotations_from_geojson(_read_json(path))


def load_overlay_annotations(path: Path, role: str, color: str, slide_id: str) -> tuple[AnnotationRecord, ...]:
    """Load staged features after the user has confirmed a common local XY frame."""
    value = _read_json(path)
    if 'coordinate_units' in value and value['coordinate_units'] not in ('µm','μm','um'):
        raise ValueError('当前标注不是微米坐标；请先转换，软件不会自动缩放。')
    if (value.get('type') == 'FeatureCollection' and 'coordinate_units' in value
            and isinstance(value.get('features'),list) and value['features']
            and all(isinstance(f,dict) and isinstance(f.get('properties'),dict)
                    and 'source_slide_id' in f['properties'] for f in value['features'])):
        return annotations_from_geojson(value)
    features = [value] if value.get('type') == 'Feature' else value.get('features')
    if not isinstance(features,list) or not features:
        raise ValueError('标注文件须包含 GeoJSON Feature。')
    records = []
    for i,feature in enumerate(features,1):
        try:
            if feature['type'] != 'Feature':
                raise ValueError('不是 Feature。')
            properties = feature.get('properties') or {}
            name = str(properties.get('name') or (path.stem if len(features) == 1 else f'{path.stem} · {i}'))
            records.append(AnnotationRecord(uuid4().hex,name,role,force_2d(shape(feature['geometry'])),color,
                                            note=str(properties.get('note') or ''),source_slide_id=slide_id))
        except (AttributeError, KeyError, TypeError, ValueError, ShapelyError) as error:
            raise ValueError(f'第 {i} 个 GeoJSON 标注不是受支持的有效 XY 几何。') from error
    return tuple(records)


def export_annotation_file(path: Path, records: Iterable[AnnotationRecord]) -> None:
    _write_json(path, annotation_geojson(records))


def save_markers(path: Path, manager: MarkerCounterManager) -> None:
    _write_json(path,manager.to_json())


def load_markers(path: Path, slide_id: str) -> MarkerCounterManager:
    return MarkerCounterManager.from_json(_read_json(path),slide_id)


@dataclass(frozen=True, slots=True)
class AnnotationStats:
    perimeter_um: float
    area_um2: float
    equivalent_diameter_um: float
    cell_count: int | None
    density_per_mm2: float | None


def annotation_stats(record: AnnotationRecord, xy: np.ndarray[Any, Any] | None) -> AnnotationStats:
    """Count finite cell centroids covered by polygons, including their boundaries."""
    area = record.area_um2
    count = None
    if xy is not None and area > 0:
        x0,y0,x1,y1 = record.geometry.bounds
        mask = (xy[:,0] >= x0) & (xy[:,0] <= x1) & (xy[:,1] >= y0) & (xy[:,1] <= y1)
        count = int(np.count_nonzero(intersects_xy(record.geometry, xy[mask,0], xy[mask,1])))
    return AnnotationStats(record.perimeter_um, area, record.equivalent_diameter_um, count,
                           None if count is None else count * 1_000_000 / area)


def export_annotation_stats(path: Path, records: Iterable[AnnotationRecord], xy: np.ndarray[Any, Any] | None) -> None:
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id','name','role','perimeter_um','area_um2','area_mm2','equivalent_diameter_um',
                         'cell_count','density_cells_per_mm2','length_um'])
        def text(s: str) -> str:
            return "'"+s if s.lstrip().startswith(('=','+','-','@')) else s
        for r in records:
            s = annotation_stats(r, xy)
            writer.writerow([text(r.annotation_id),text(r.name),text(r.role),s.perimeter_um,s.area_um2,s.area_um2/1e6,
                             s.equivalent_diameter_um,s.cell_count,s.density_per_mm2,
                             r.length_um if r.geometry.geom_type == 'LineString' else None])


def csv_literal(text: Any) -> Any:
    return "'"+text if isinstance(text,str) and text.lstrip().startswith(('=','+','-','@')) else text


def assign_roi_indices(records: Iterable[AnnotationRecord], xy: np.ndarray[Any, Any]
                       ) -> tuple[tuple[AnnotationRecord,...],np.ndarray[Any,Any]]:
    """Smallest covering selected area wins; equal areas tie by UUID, never by name."""
    selected = tuple(sorted((r for r in records if r.area_um2 > 0),key=lambda r:(r.area_um2,r.annotation_id)))
    indices = np.full(len(xy),-1,dtype=np.intp)
    x,y = xy[:,0],xy[:,1]
    for i,r in enumerate(selected):
        x0,y0,x1,y1 = r.geometry.bounds
        eligible = np.flatnonzero((indices < 0)&(x >= x0)&(x <= x1)&(y >= y0)&(y <= y1))
        indices[eligible[intersects_xy(r.geometry,x[eligible],y[eligible])]] = i
    return selected,indices


def export_roi_assignments(path: Path, records: Iterable[AnnotationRecord],
                           rows: Iterable[tuple[str,str,float,float,str,str]]) -> int:
    """Rows describe source, object ID, physical XY, cell type, and sample ID."""
    objects = tuple(rows)
    xy = np.asarray([(r[2],r[3]) for r in objects],dtype=float).reshape(-1,2)
    selected,indices = assign_roi_indices(records,xy)
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['Source','Object_ID','X_um','Y_um','CellType','Sample_ID','Assigned_ROI_ID','Assigned_ROI_Name'])
        for j,row in zip(indices,objects,strict=True):
            if j >= 0:
                record = selected[j]
                writer.writerow([csv_literal(v) for v in (*row,record.annotation_id,record.name)])
    return int(np.count_nonzero(indices >= 0))


def numbers(value: object, count: int, *, limit: float = 1e10) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError('工程坐标或变换参数数量错误。')
    if not all(type(n) in (int,float) and abs(n) <= limit and isfinite(n) for n in value):
        raise ValueError('工程坐标或变换参数须为有限数值。')
    return tuple(float(n) for n in value)


def encode_atlas(reg: AtlasRegistration) -> dict[str, Any]:
    view, t = reg.view, reg.transform
    return dict(atlas_id=view.pack.manifest["atlas_id"], slice_index=view.slice_index, hemisphere=view.hemisphere,
                granularity=view.granularity, render_mode=reg.render_mode, show_labels=reg.show_labels,
                show_template=reg.show_template, transform_um=[t.tx_um,t.ty_um,t.angle_deg,t.scale_x,t.scale_y],
                flip_x=t.flip_x, flip_y=t.flip_y, control_points=t.control_points, tps_smoothing=t.tps_smoothing)


def decode_atlas(value: Any, library: AtlasLibrary) -> AtlasRegistration:
    if not isinstance(value,dict):
        raise ValueError("缺少内置图谱设置。")
    name, index = value.get("atlas_id"), value.get("slice_index")
    mode = value.get("render_mode")
    flags = [value.get(k,False) for k in ("flip_x","flip_y","show_labels","show_template")]
    pairs = value.get("control_points", [])
    if (not isinstance(name,str) or type(index) is not int or mode not in MODES or not all(type(v) is bool for v in flags)
            or not isinstance(pairs,(tuple,list)) or len(pairs)>128):
        raise ValueError("内置脑图谱参数无效。")
    points = []
    for pair in pairs:
        if not isinstance(pair,(list,tuple)) or len(pair)!=2:
            raise ValueError("图谱控制点须成对。")
        x,y = numbers(pair[0],2)
        u,v = numbers(pair[1],2)
        points.append(((x,y),(u,v)))
    x,y,a,sx,sy = numbers(value.get("transform_um"),5)
    smoothing, = numbers([value.get("tps_smoothing",0)],1,limit=1e12)
    t = AtlasTransform(x,y,a,sx,sy,flags[0],flags[1],tuple(points),smoothing)
    view = extract_coronal_slice(library.load(name),index,hemisphere=value.get("hemisphere","bilateral"),
                                  granularity=value.get("granularity","fine"))
    return AtlasRegistration(view,t,mode,flags[2],flags[3])


def encode_display(controls: Iterable[ChannelDisplay], white: int, gray: int | None,
                   background: float = 0.) -> dict[str, Any]:
    return {'gray_channel': gray, 'background_strength': background, 'channels': [
        {'visible': c.enabled, 'black': c.low * white, 'gamma': c.gamma, 'white': c.high * white,
         'color': c.color, 'brightness': c.brightness, 'contrast': c.contrast} for c in controls
    ]}


def decode_display(value: dict[str, Any], white: int, count: int) -> tuple[tuple[ChannelDisplay,...], int | None, float]:
    entries = value.get('channels')
    gray = value.get('gray_channel')
    strength, = numbers([value.get('background_strength',0)],1)
    if (not isinstance(entries,list) or len(entries) != count or not 0 <= strength <= 100
            or gray is not None and (type(gray) is not int or not 0 <= gray < count)):
        raise ValueError('工程保存的通道设置与当前切片不匹配。')
    controls = []
    for c in entries:
        if not isinstance(c,dict):
            raise ValueError('工程中的通道格式无效。')
        black,gamma,upper = numbers([c.get('black'),c.get('gamma'),c.get('white')],3)
        color,visible = c.get('color'),c.get('visible')
        brightness,contrast = c.get('brightness',100),c.get('contrast',100)
        if (not 0 <= black < upper <= white or not .05 <= gamma <= 100 or type(visible) is not bool
                or color is not None and (not isinstance(color,str) or not valid_color(color))
                or any(type(k) is not int or not 0 <= k <= 1000 for k in (brightness,contrast))):
            raise ValueError('工程保存的 Black / Gamma / White 或通道颜色无效。')
        controls.append(ChannelDisplay(visible,brightness,contrast,black/white,upper/white,gamma,color))
    return tuple(controls),gray,strength


def _validate(value: dict[str, Any]) -> None:
    if value.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('不支持此工程版本；当前支持 1.0。')
    slide = value.get('primary_slide')
    if not isinstance(slide,dict) or not isinstance(slide.get('path'),str):
        raise ValueError('工程缺少主切片路径。')
    if any(not .000001 <= n <= 10_000 for n in numbers(slide.get('pixel_size_um'),2)):
        raise ValueError('工程像素尺寸超出标定范围。')
    numbers(slide.get('center_px'),2)
    zoom,_angle = numbers([slide.get('zoom'),slide.get('rotation_deg')],2)
    if (not 0 < zoom <= 10000 or not isinstance(slide.get('flips'),list) or len(slide['flips']) != 2
            or any(type(b) is not bool for b in [*slide['flips'],slide.get('calibrated'),slide.get('manual_calibration')])):
        raise ValueError('工程视口或标定字段无效。')
    layers = value.get('layers')
    if not isinstance(layers,list) or not 1 <= len(layers) <= 128:
        raise ValueError('工程图层列表无效。')
    identifiers = set()
    fixed = {'base':'BASE','regions':'REGION','cells':'CELLS','round':'ROUND'}
    for layer in layers:
        if (not isinstance(layer,dict) or not isinstance(layer.get('id'),str) or layer['id'] in identifiers
                or not isinstance(layer.get('name'),str) or type(layer.get('visible')) is not bool
                or type(layer.get('opacity')) is not int or not 0 <= layer['opacity'] <= 100
                or layer.get('kind') not in [kind.name for kind in LayerKind]):
            raise ValueError('工程图层属性无效或图层 ID 重复。')
        identifiers.add(layer['id'])
        expected = fixed.get(layer['id'])
        if (expected is not None and layer['kind'] != expected
                or layer['kind'] in ('BASE','REGION','CELLS') and expected != layer['kind']
                or layer['kind'] == 'ROUND' and 'path' not in layer and layer['id'] != 'round'):
            raise ValueError('固定图层与图层角色不一致。')
    if (sum(layer['kind'] == 'BASE' for layer in layers) != 1
            or sum(layer['kind'] == 'ROUND' and 'path' in layer for layer in layers) > 3
            or not isinstance(value.get('extensions'),dict) or not isinstance(value.get('color_adjust'),dict)
            or not isinstance(value.get('annotations'),dict)
            or value.get('dataset') is not None and not isinstance(value['dataset'],dict)):
        raise ValueError('工程缺少有效的主图层、色彩、标注或扩展字段。')


def read_project(path: Path) -> dict[str, Any]:
    value = _read_json(path)
    _validate(value)
    return value


def write_project(path: Path, value: dict[str, Any]) -> None:
    _validate(value)
    _write_json(path,value)


def write_raster(path: Path, raster: SpatialRaster) -> None:
    with path.open('xb') as stream:
        Image.fromarray(raster.rgba).save(stream,format='PNG')


def read_raster(path: Path, extent: object, y_down: bool) -> SpatialRaster:
    x0,y0,x1,y1 = numbers(extent,4)
    with Image.open(path,formats=['PNG']) as image:
        if image.width * image.height > 8_000_000:
            raise ValueError('工程热图超过 800 万像素。')
        return SpatialRaster(np.array(image.convert('RGBA')), (x0,y0,x1,y1), y_down)


def write_heat_data(path: Path, data: HeatmapLayerData) -> dict[str, Any]:
    """Standard non-pickled NPY; masked cells are encoded as NaN."""
    with path.open('xb') as stream:
        np.lib.format.write_array(stream,data.values,version=(1,0),allow_pickle=False)
    return {
        'title':data.title,'layer_id':data.layer_id,'source_kind':data.source_kind,'unit_label':data.unit_label,
        'scope_label':data.scope_label,'grid_step_um':data.grid_step_um,'colormap_name':data.colormap_name,
        'use_percentile_clip':data.use_percentile_clip,'vmin':data.vmin,'vmax':data.vmax,
        'transparency_cutoff':data.transparency_cutoff,
        'clip_geometry':mapping(data.clip_geometry) if data.clip_geometry is not None else None,
    }


def read_heat_data(path: Path, metadata: dict[str, Any], extent: object, y_down: bool) -> HeatmapLayerData:
    if not isinstance(metadata,dict):
        raise ValueError('数值热图元数据无效。')
    with path.open('rb') as stream:
        if np.lib.format.read_magic(stream) != (1,0):
            raise ValueError('数值热图需为标准 NPY v1。')
        dims,ordered,dtype = np.lib.format.read_array_header_1_0(stream)
        if (len(dims) != 2 or min(dims) <= 0 or dims[0]*dims[1] > MAX_HEAT_PIXELS or ordered
                or dtype.kind != 'f' or dtype.itemsize not in (4,8)
                or path.stat().st_size - stream.tell() != dims[0]*dims[1]*dtype.itemsize):
            raise ValueError('数值热图大小或数据类型无效。')
        stream.seek(0)
        values = np.load(stream,allow_pickle=False).astype(dtype.newbyteorder('='),copy=False)
    x0,y0,x1,y1 = numbers(extent,4)
    name = metadata.get('colormap_name')
    clip,step = metadata.get('clip_geometry'),metadata.get('grid_step_um')
    text_fields = ('title','layer_id','source_kind','unit_label','scope_label')
    if not all(isinstance(metadata.get(field),str) for field in text_fields):
        raise ValueError('数值热图描述字段无效。')
    if type(metadata.get('use_percentile_clip')) is not bool or not isinstance(name,str):
        raise ValueError('数值热图显示配置无效。')
    vmin, vmax = metadata.get('vmin'), metadata.get('vmax')
    cutoff, = numbers([metadata.get('transparency_cutoff',.05)], 1)
    dx,dy = numbers(step,2) if step is not None else (0.,0.)
    return HeatmapLayerData(
        layer_id=metadata['layer_id'],title=metadata['title'],source_kind=metadata['source_kind'],
        values=values,bounds_um=(x0,y0,x1,y1),y_axis_down=y_down,
        unit_label=metadata['unit_label'],scope_label=metadata['scope_label'],
        grid_step_um=(dx,dy) if step is not None else None,clip_geometry=_display_geometry(clip),
        colormap_name=name,use_percentile_clip=metadata['use_percentile_clip'],
        vmin=numbers([vmin],1)[0] if vmin is not None else None,
        vmax=numbers([vmax],1)[0] if vmax is not None else None,transparency_cutoff=cutoff,
    )


def _display_geometry(value: Any) -> Any:
    if value is None:
        return None
    try:
        geometry = shape(value)
    except (KeyError,ShapelyError,TypeError,AttributeError,IndexError) as error:
        raise ValueError('图层包含无效微米轮廓。') from error
    if (geometry.geom_type not in ('Polygon','MultiPolygon') or geometry.has_z or not geometry.is_valid):
        raise ValueError('图层轮廓须为二维有效 Polygon/MultiPolygon。')
    return geometry


def encode_cell_display(mode: str, point_size: float, width: float, hidden: set[str],
                        data: CellSegmentationLayerData | None) -> dict[str, Any]:
    value: dict[str, Any] = {'mode':mode,'point_size_px':point_size,'outline_width_px':width,'hidden_types':sorted(hidden)}
    if data is not None and (data.cell_polygons_um is not None or data.nucleus_polygons_um is not None
                             or data.source_kind == 'module3_segmentation'):
        def encode(outlines: Any) -> Any:
            return None if outlines is None else [None if poly is None else mapping(poly) for poly in outlines]
        value['contours'] = {'centroids_um':data.centroids_um.tolist(),'class_labels':data.class_labels.tolist(),
                             'class_colors':data.class_colors,'source_kind':data.source_kind,
                             'cells':encode(data.cell_polygons_um),'nuclei':encode(data.nucleus_polygons_um)}
    return value


def decode_cell_display(value: dict[str, Any]) -> tuple[str,float,float,set[str],CellSegmentationLayerData | None]:
    if not isinstance(value,dict):
        raise ValueError('细胞分割层显示设置无效。')
    mode,hidden = value.get('mode','points'),value.get('hidden_types',[])
    size,width = numbers((value.get('point_size_px',2.4),value.get('outline_width_px',1.)),2)
    if (mode not in CELL_RENDER_MODES or not isinstance(hidden,list)
            or not all(isinstance(x,str) for x in hidden) or not .2 <= size <= 20 or not .2 <= width <= 12):
        raise ValueError('细胞分割层显示设置无效。')
    data = None
    payload = value.get('contours')
    if payload is not None:
        def decode(items: Any) -> Any:
            if items is not None and not isinstance(items, list):
                raise ValueError('细胞轮廓须为列表。')
            return None if items is None else tuple(map(_display_geometry,items))
        if not isinstance(payload,dict) or not isinstance(payload.get('class_colors'),dict):
            raise ValueError('细胞分割层轮廓格式无效。')
        if not all(isinstance(color, str) for color in payload['class_colors'].values()):
            raise ValueError('细胞分类颜色须为字符串。')
        source = payload.get('source_kind')
        if source not in ('roi_auto_extract','imported_table','module3_segmentation'):
            raise ValueError('细胞分割层来源无效。')
        points = np.asarray(payload.get('centroids_um'),dtype=float)
        data = CellSegmentationLayerData(
            points.reshape(0,2) if points.shape == (0,) else points,np.asarray(payload.get('class_labels')),
            payload['class_colors'],decode(payload.get('cells')),decode(payload.get('nuclei')),source,
        )
    return mode,size,width,set(hidden),data
