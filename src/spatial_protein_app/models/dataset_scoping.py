"""Non-destructive analysis scope in original slide micrometre coordinates."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely import intersects_xy
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from spatial_protein_app.io.validation import IssueSeverity
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.regions import RegionAnnotation, RegionRole
from spatial_protein_app.wsi.drawing_tools import polygonal

if TYPE_CHECKING:
    from spatial_protein_app.wsi.extensions import AnnotationRecord

MICROMETRE_UNITS = frozenset(('um','µm','μm'))


def covered_xy(geometry: BaseGeometry, xy: np.ndarray[Any, Any]) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """Vectorized boundary-inclusive XY selection; retain row order and holes."""
    x0,y0,x1,y1 = geometry.bounds
    x,y = xy[:,0],xy[:,1]
    candidates = np.asarray((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & np.isfinite(x) & np.isfinite(y),dtype=np.bool_)
    candidates[candidates] = intersects_xy(geometry,x[candidates],y[candidates])
    return candidates


def scope_dataset_to_roi(dataset: SpatialDataset, annotation: AnnotationRecord, *,
                         drawn_regions: Iterable[AnnotationRecord] = ()) -> SpatialDataset:
    """Return an independent view of the selected cells/original regions; never modify the import."""
    if dataset.coordinate_unit.lower() not in MICROMETRE_UNITS or annotation.area_um2 <= 0:
        raise ValueError('分析区域与细胞表须为同一原点的物理微米坐标。')
    roi = annotation.geometry
    xcol,ycol = dataset.x_column,dataset.y_column
    frame = dataset.frame
    xy = frame[[xcol,ycol]].to_numpy(dtype=float)
    frame = frame.loc[covered_xy(roi,xy)].copy(deep=True)
    report = replace(dataset.validation_report,total_rows=len(frame),valid_coordinate_rows=len(frame),
                     issues=list(dataset.validation_report.issues),sample_counts={},coordinate_ranges={})
    sample = dataset.field_mapping.get('sample_id')
    if sample is not None:
        report.sample_counts = {str(k):int(v) for k,v in frame[sample].value_counts().items()}
    elif not frame.empty:
        report.sample_counts = {'sample_001':len(frame)}
    if not frame.empty:
        for col in dict.fromkeys((xcol,ycol)):
            report.coordinate_ranges[col] = float(frame[col].min()),float(frame[col].max())

    extra: dict[str, list[BaseGeometry]] = {}
    for record in drawn_regions:
        if record.drawn and record.role in ('Tumor','ECM') and record.area_um2 > 0:
            extra.setdefault(record.role.lower(),[]).append(record.geometry)
    regions = {}
    dropped = []
    for key in dict.fromkeys((*dataset.regions,'tissue',*extra)):
        original = dataset.regions.get(key)
        shapes = ([] if original is None else [original.geometry]) + extra.get(key,[])
        geometry = polygonal(unary_union(shapes).intersection(roi)) if shapes else roi
        if geometry is None:
            dropped.append(key)
            report.add(IssueSeverity.WARNING,'active_roi_no_region_overlap',f'分析框与 {key} 没有面交集；已移除该分区。')
            continue
        role = original.role if original is not None else RegionRole(key)
        bounds = geometry.bounds
        meta = {**(deepcopy(original.metadata) if original else {}),'clipped_to_annotation':annotation.annotation_id}
        meta['overlaps_cell_bounds'] = not frame.empty and bool(covered_xy(geometry,frame[[xcol,ycol]].to_numpy(float)).any())
        regions[key] = RegionAnnotation(role,geometry,original.source_paths if original else (),
                                        (original.feature_count if original else 0)+len(extra.get(key,[])) or 1,
                                        (bounds[0],bounds[1],bounds[2],bounds[3]),meta)
    metadata = {**deepcopy(dataset.metadata),'active_roi_id':annotation.annotation_id,'active_roi_name':annotation.name,
                'active_roi_area_um2':annotation.area_um2,'total_slide_cells':len(dataset.frame),
                'roi_cell_count':len(frame),'active_roi_dropped_region_roles':dropped}
    return replace(dataset,frame=frame,metadata=metadata,regions=regions,validation_report=report,
                   expression_columns=dict(dataset.expression_columns),field_mapping=dict(dataset.field_mapping),
                   sample_id_mapping=dict(dataset.sample_id_mapping),morphology_columns=list(dataset.morphology_columns),
                   column_roles=dict(dataset.column_roles))
