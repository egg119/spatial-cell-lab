"""Bridge between the open project format and an existing WSI window."""

from dataclasses import asdict
from uuid import uuid4

from PIL.Image import DecompressionBombError
from PySide6.QtCore import QPointF, QSignalBlocker

from spatial_protein_app.io.tabular_importer import TabularDataImporter
from spatial_protein_app.models.import_config import ImportConfig, MissingValueStrategy
from spatial_protein_app.models.regions import RegionRole, RegionSource
from spatial_protein_app.wsi.brain_atlas import AtlasLibrary
from spatial_protein_app.wsi.heatmap_layer import HeatmapLayerData
from spatial_protein_app.wsi.layer_manager import LayerKind
from spatial_protein_app.wsi.marker_counter import MarkerCounterManager
from spatial_protein_app.wsi.project_io import (
    SCHEMA_VERSION,
    annotation_geojson,
    annotations_from_geojson,
    decode_atlas,
    decode_cell_display,
    decode_display,
    encode_atlas,
    encode_cell_display,
    encode_display,
    load_annotation_file,
    numbers,
    read_heat_data,
    read_project,
    read_raster,
    relative_reference,
    resolve_reference,
    write_heat_data,
    write_project,
    write_raster,
)
from spatial_protein_app.wsi.readers import SlideCoordinateSystem, open_slide
from spatial_protein_app.wsi.tiles import initial_display


def capture_dataset(main,path):
    dataset = main.analysis.state.dataset if main.analysis is not None else None
    if dataset is None:
        return None
    accepted = main.analysis.import_configuration
    config = accepted[1] if accepted is not None and accepted[0] is dataset else None
    if config is None:
        mapping = dict(dataset.field_mapping)
        sample = mapping.get('sample_id')
        if (sample and sample.startswith('sample_id') and dataset.frame[sample].nunique() == 1
                and dataset.frame[sample].iloc[0] in (dataset.source_path.stem,'sample_001')):
            mapping.pop('sample_id',None)
        config = ImportConfig(
            dataset.source_path,sheet_name=dataset.sheet_name,field_mapping=mapping,
            expression_columns=dataset.expression_columns,morphology_columns=dataset.morphology_columns,
            coordinate_unit=dataset.coordinate_unit,profile_id=dataset.profile_id,
            source_format=dataset.metadata.get('source_format'),encoding=dataset.metadata.get('encoding'),
            delimiter=dataset.metadata.get('delimiter'),
            region_sources=tuple(RegionSource(p,r.role) for r in dataset.regions.values() for p in r.source_paths),
        )
    data = asdict(config)
    data['path'] = relative_reference(path,config.path)
    data['region_sources'] = [{'path':relative_reference(path,r.path),'role':str(r.role)} for r in config.region_sources]
    data['linked_to_slide'] = main.linked
    return data


def save_session(main,path):
    reader,view,controller = main.reader,main.view,main.layer_controller
    if reader is None:
        raise ValueError('请先打开主切片。')
    if path.resolve() == reader.path.resolve():
        raise ValueError('工程不得覆盖主切片。')
    center = view.mapToScene(view.viewport().rect().center())
    coordinates = view.coordinates
    annotations = annotation_geojson(main.annotation_state.records.values())
    annotations['dataset_annotation_ids'] = sorted(main.annotation_state.imported)
    annotations['active_analysis_annotation_id'] = main.active_analysis_annotation_id
    value = {
        'schema_version': SCHEMA_VERSION,
        'primary_slide': {'path':relative_reference(path,reader.path),'pixel_size_um':[coordinates.x_um,coordinates.y_um],
                          'calibrated':coordinates.calibrated,'manual_calibration':view.manually_calibrated,
                          'center_px':[center.x(),center.y()],'zoom':view.zoom,'rotation_deg':view.angle,
                          'flips':[view.flip_x,view.flip_y]},
        'color_adjust':encode_display(main.lut,reader.info.white,main.gray_index,main._background_strength()),
        'layers': [], 'annotations': annotations,
        'dataset': capture_dataset(main,path), 'extensions':main.project_extensions,
        'marker_counter':main.marker_counter.manager.to_json(),
    }
    # A new sidecar generation never overwrites assets required by an older JSON.
    # Keep previous PNGs on disk until the user decides to retire their backups.
    assets = None
    created = []
    try:
        for layer in controller.stack.layers():
            key = layer.key
            item = {'id':key,'name':layer.name,'kind':layer.kind.name,'visible':layer.visible,'opacity':layer.opacity}
            if layer.kind == LayerKind.ROUND:
                engine = controller.engines.get(key)
                if engine is not None and engine.reader is not None:
                    source = engine.reader
                    item.update(path=relative_reference(path,source.path),affine_px=controller.scan_offsets[key],
                                registered=key in controller.registered_scans, blend=engine.blend_mode,
                                color_adjust=encode_display(engine.display,source.info.white,engine.gray_channel))
            elif layer.kind == LayerKind.ATLAS:
                if key in controller.builtin:
                    item["builtin_atlas"] = encode_atlas(controller.builtin[key][0])
                else:
                    item.update(path=relative_reference(path,controller.atlas_paths[key]),transform_um=controller.atlas[key])
            elif layer.kind == LayerKind.HEAT:
                if assets is None:
                    assets = path.parent / f'{path.name}.assets-{uuid4().hex[:12]}'
                    assets.mkdir()
                raster,_ = controller.heat[key]
                image = assets / f'heat-{len(created)+1}.png'
                created.append(image)
                write_raster(image,raster)
                item.update(path=relative_reference(path,image),extent_um=raster.extent_um,y_down=raster.y_down,
                            provenance='saved-result-display')
                if key in controller.heat_data:
                    numeric = image.with_suffix('.npy')
                    created.append(numeric)
                    item['numeric'] = write_heat_data(numeric,controller.heat_data[key])
                    item['numeric']['path'] = relative_reference(path,numeric)
            elif layer.kind == LayerKind.CELLS:
                child = controller.cell_item()
                item['cell_display'] = encode_cell_display(controller.cell_mode,controller.cell_point_size,
                    controller.cell_outline_width,controller.hidden_cell_types,child.data_layer if child is not None else None)
            value['layers'].append(item)
        write_project(path,value)
    except Exception:
        for file in created:
            file.unlink(missing_ok=True)
        if assets is not None:
            assets.rmdir()
        raise


class PreparedSession:
    """Own readers until accepted by the GUI, including discarded queued results."""

    def __init__(self):
        self.readers = {}
        self.overlays = {}
        self.warnings = []
        self.dataset = None
        self.config = None

    def close(self):
        owners,self.readers = self.readers,{}
        for reader in owners.values():
            reader.close()

    def __del__(self):
        self.close()


def _reference(path,value):
    if not isinstance(value,str):
        raise ValueError('缺少外部文件路径。')
    result = resolve_reference(path,value)
    if not result.is_file():
        raise ValueError(f'找不到外部文件：{result}')
    return result


def _display(value,reader):
    if not isinstance(value,dict):
        raise ValueError('通道调整设置无效。')
    return decode_display(value,reader.info.white,len(initial_display(reader)))


def _dataset(path,data,warnings):
    config_fields = ('sheet_name','profile_id','source_format','encoding','delimiter','coordinate_unit')
    strings = {key:data[key] for key in config_fields if data.get(key) is not None}
    if any(not isinstance(s,str) for s in strings.values()):
        raise ValueError('导入配置中的名称、格式或坐标单位无效。')
    mappings = {key:data.get(key,{}) for key in ('field_mapping','expression_columns','qc_columns')}
    for mapping in mappings.values():
        if not isinstance(mapping,dict) or not all(isinstance(v,str) for v in mapping.values()):
            raise ValueError('导入字段映射无效。')
    header = data.get('header_row',0)
    anonymize = data.get('anonymize_sample_ids',False)
    morphology = data.get('morphology_columns',[])
    sources = data.get('region_sources',[])
    if (type(header) is not int or not 0 <= header <= 1_000_000 or type(anonymize) is not bool
            or not isinstance(morphology,list) or not all(isinstance(v,str) for v in morphology)
            or not isinstance(sources,list) or len(sources) > 128 or any(not isinstance(r,dict) for r in sources)):
        raise ValueError('细胞表的导入配置无效。')
    regions = []
    for region in sources:
        try:
            regions.append(RegionSource(_reference(path,region.get('path')),RegionRole(region.get('role'))))
        except (OSError,ValueError) as error:
            warnings.append(f'跳过原始分析 ROI：{error}')
    return ImportConfig(
        _reference(path,data.get('path')),**strings,**mappings,header_row=header,anonymize_sample_ids=anonymize,
        morphology_columns=morphology,region_sources=tuple(regions),
        missing_value_strategy=MissingValueStrategy(data.get('missing_value_strategy','keep_exclude_from_analysis')),
    )


def prepare_session(path,cancel,progress):
    prepared = PreparedSession()
    try:
        data = prepared.data = read_project(path)
        progress(5,'读取工程及主切片。')
        base = prepared.readers['base'] = open_slide(_reference(path,data['primary_slide']['path']))
        prepared.markers = None
        if 'marker_counter' in data:
            try:
                markers = MarkerCounterManager.from_json(data['marker_counter'],base.path.stem)
                scale_x,scale_y = data['primary_slide']['pixel_size_um']
                w,h = base.info.sizes[0]
                if any(r.x_um > w*scale_x or r.y_um > h*scale_y for r in markers.records.values()):
                    raise ValueError('点位超出切片范围。')
                prepared.markers = markers
            except ValueError as error:
                prepared.warnings.append(f'跳过单点标注：{error}')
        prepared.display = _display(data['color_adjust'],base)
        annotations = data['annotations']
        if 'path' in annotations:
            try:
                prepared.annotations = load_annotation_file(_reference(path,annotations['path']))
            except (OSError,ValueError) as error:
                prepared.warnings.append(f'跳过外部标注：{error}')
                prepared.annotations = ()
        else:
            prepared.annotations = annotations_from_geojson(annotations)
        imported = annotations.get('dataset_annotation_ids',[])
        if not isinstance(imported,list) or not all(isinstance(key,str) for key in imported):
            raise ValueError('工程中的细胞表标注映射无效。')
        prepared.imported = imported
        active = annotations.get('active_analysis_annotation_id')
        prepared.active_roi_id = active if isinstance(active,str) else None
        library = None
        for ordinal,layer in enumerate(data['layers']):
            if cancel.is_set():
                return prepared
            key,kind = layer['id'],layer['kind']
            progress(10+60*ordinal//len(data['layers']),f'打开图层：{layer["name"]}')
            try:
                if kind == 'ROUND' and 'path' in layer:
                    offsets = numbers(layer.get('affine_px'),4)
                    registered,blend = layer.get('registered'),layer.get('blend','alpha')
                    if not .0001 <= offsets[3] <= 1000 or type(registered) is not bool or blend not in ('alpha','additive','curtain'):
                        raise ValueError('多轮图层的配准或混合参数无效。')
                    scan = open_slide(_reference(path,layer['path']))
                    try:
                        settings = _display(layer['color_adjust'],scan) if 'color_adjust' in layer else (initial_display(scan),None,0.)
                    except Exception:
                        scan.close()
                        raise
                    prepared.readers[key] = scan
                    prepared.overlays[key] = offsets,registered,blend,settings
                elif kind == 'ATLAS':
                    if 'builtin_atlas' in layer:
                        library = library or AtlasLibrary()
                        registration = decode_atlas(layer['builtin_atlas'],library)
                        prepared.overlays[key] = registration,registration.render()
                        continue
                    transform = numbers(layer.get('transform_um'),5)
                    if min(transform[3:]) <= 0:
                        raise ValueError('模板缩放须为正值。')
                    prepared.overlays[key] = _reference(path,layer.get('path')),transform
                elif kind == 'HEAT':
                    y_down = layer.get('y_down',True)
                    if type(y_down) is not bool:
                        raise ValueError('热图轴方向无效。')
                    if 'numeric' in layer:
                        try:
                            meta = layer['numeric']
                            prepared.overlays[key] = read_heat_data(_reference(path,meta.get('path')),meta,layer.get('extent_um'),y_down)
                            continue
                        except (OSError,ValueError,TypeError,AttributeError,EOFError) as error:
                            prepared.warnings.append(f'「{layer["name"]}」无法恢复数值，改读原 PNG：{error}')
                    prepared.overlays[key] = read_raster(_reference(path,layer.get('path')),layer.get('extent_um'),y_down)
                elif kind == 'CELLS' and 'cell_display' in layer:
                    prepared.overlays[key] = decode_cell_display(layer['cell_display'])
            except (OSError,RuntimeError,TypeError,ValueError,DecompressionBombError) as error:
                prepared.warnings.append(f'跳过图层「{layer["name"]}」：{error}')
        if data.get('dataset') is not None and not cancel.is_set():
            progress(75,'重新读取细胞表；不执行分析。')
            try:
                prepared.config = _dataset(path,data['dataset'],prepared.warnings)
                prepared.dataset = TabularDataImporter().load(prepared.config)
            except (OSError,ValueError,RuntimeError,TypeError) as error:
                prepared.warnings.append(f'跳过细胞表：{error}')
        progress(100,'准备恢复工程。')
        return prepared
    except Exception:
        prepared.close()
        raise
    finally:
        if cancel.is_set():
            prepared.close()


def restore_session(main,prepared):
    data = prepared.data
    try:
        primary = data['primary_slide']
        controls,gray,strength = prepared.display
        controller,view = main.layer_controller,main.view
        if main.analysis is not None:
            previous = main.analysis
            main.analysis = None
            previous.shutdown = True
            previous.close()
            previous.deleteLater()
        main.roi_scope_token = None
        main.set_slide(prepared.readers.pop('base'),controls)
        view.coordinates = SlideCoordinateSystem(*primary['pixel_size_um'],primary['calibrated'])
        view.manually_calibrated = primary['manual_calibration']
        if main.segmentation is not None:
            main.segmentation.update_scope()
        if prepared.markers is not None:
            main.marker_counter.manager = prepared.markers
        main.marker_counter.refresh(notify=False)
        if main.lens.engine.reader is main.reader:
            main.lens.view.coordinates = view.coordinates
        main.lut_menu.background.setValue(round(strength))
        main.lut_menu.actions['filter'].setChecked(bool(strength))
        main._replace_display(controls,gray)
        if prepared.dataset is not None:
            # Warning dialogs for coordinates are grouped with other restore warnings, not
            # shown mid-restore before registration and annotations are ready.
            prepared.warnings.extend(issue.message for issue in prepared.dataset.validation_report.warnings
                                     if issue.code == 'region_coordinate_no_overlap')
            main.analysis_window().accept_table_import(prepared.dataset,prepared.config,warn_regions=False)
        requested = data.get('dataset') or {}
        main.linked = (prepared.dataset is not None and requested.get('linked_to_slide') is True
                       and view.coordinates.calibrated and prepared.dataset.coordinate_unit.casefold() in ('um','µm','μm'))
        main.annotation_state.set_records(prepared.annotations,dataset=prepared.dataset if main.linked else None,
                                          imported=prepared.imported)
        main.refresh_dataset()
        if view.coordinates.calibrated and prepared.active_roi_id in main.annotation_state.records:
            main.annotation_state.set_active(prepared.active_roi_id)
        restored_order = []
        for item in data['layers']:
            identifier,kind = item['id'],item['kind']
            key = identifier
            try:
                if kind == 'ROUND' and identifier in prepared.readers:
                    offsets,registered,blend,(display,gray,strength) = prepared.overlays[identifier]
                    source = prepared.readers.pop(identifier)
                    key = controller.mount_scan(source,display)
                    engine = controller.engines[key]
                    engine.gray_channel = gray
                    engine.set_background(strength)
                    engine.set_display(display)
                    controller.apply_scan(key,offsets,registered=registered)
                    controller.blend(key,blend)
                    if key == 'round':
                        with QSignalBlocker(main.round_x), QSignalBlocker(main.round_y):
                            main.round_x.setValue(offsets[0])
                            main.round_y.setValue(offsets[1])
                elif kind == 'ATLAS' and identifier in prepared.overlays:
                    if 'builtin_atlas' in item:
                        key = controller.mount_builtin(*prepared.overlays[identifier])
                    else:
                        reference,transform = prepared.overlays[identifier]
                        key = controller.mount_atlas(reference)
                        controller.apply_atlas(key,transform)
                elif kind == 'HEAT' and identifier in prepared.overlays:
                    payload = prepared.overlays[identifier]
                    key = (controller.add_numeric_heat(payload) if isinstance(payload,HeatmapLayerData)
                           else controller.add_heat(item['name'],payload,None))
                elif kind == 'CELLS' and identifier in prepared.overlays:
                    (controller.cell_mode,controller.cell_point_size,controller.cell_outline_width,
                     controller.hidden_cell_types,segmentation) = prepared.overlays[identifier]
                    if segmentation is not None:
                        controller.mount_cell_segmentation(segmentation)
                    else:
                        controller.sync_cell_style()
                elif identifier not in ('base','cells','regions') and not (identifier == 'round' and 'path' not in item):
                    continue
                controller.stack.set(key,name=item['name'],visible=item['visible'],opacity=item['opacity'])
                controller.display(key)
                restored_order.append(key)
            except (ValueError,OSError,RuntimeError) as error:
                prepared.warnings.append(f'跳过图层「{item["name"]}」：{error}')
        for layer in controller.stack.layers():
            if layer.key not in restored_order and layer.key != 'base':
                controller.remove(layer.key)
        controller.stack.reorder(restored_order)
        controller.reorder()
        controller.panel.rebuild()
        view.set_camera(zoom=primary['zoom'],angle=primary['rotation_deg'],flips=tuple(primary['flips']),
                        center=QPointF(*primary['center_px']))
        main.project_extensions = data['extensions']
        return prepared.warnings
    finally:
        prepared.close()
