"""Adapters from accepted analysis grids and bounded raw slide reads."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from math import ceil, floor, isfinite
from threading import Event
from typing import Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.analysis.heatmap import (
    GridAggregation,
    GridAggregationResult,
    aggregate_expression_grid,
    create_point_expression_data,
    smooth_expression_grid,
)
from spatial_protein_app.analysis.kernel_density import run_kernel_density
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.dataset_scoping import MICROMETRE_UNITS
from spatial_protein_app.models.kernel_density_results import KernelDensityConfig, KernelDensityResult
from spatial_protein_app.models.regions import RegionAnnotation, RegionRole
from spatial_protein_app.wsi.drawing_tools import polygonal
from spatial_protein_app.wsi.heatmap_layer import MAX_HEAT_PIXELS, Bounds, HeatmapLayerData, grid_roi_mask
from spatial_protein_app.wsi.readers import MAX_DECODE_BYTES, SlideCoordinateSystem, SlideReader


def expression_grid_layer(
    grid: GridAggregationResult, title: str, scope: str, clip: BaseGeometry | None,
    *, source: Literal['protein_grid', 'module_push'],
) -> HeatmapLayerData:
    x, y = grid.x_edges, grid.y_edges
    dx, dy = float(x[1]-x[0]), float(y[1]-y[0])
    if not np.allclose(np.diff(x), dx) or not np.allclose(np.diff(y), dy):
        raise ValueError('只有均匀网格可按物理坐标直接叠加。')
    bounds = (float(x[0]), float(y[0]), float(x[-1]), float(y[-1]))
    values = np.where(grid.counts > 0, grid.values, np.nan)
    unit = f'{grid.aggregation.title()} Intensity'
    if grid.parameters.get('log1p'):
        unit += ' (log1p)'
    return HeatmapLayerData(
        layer_id=uuid4().hex, title=title, source_kind=source, values=values, bounds_um=bounds,
        y_axis_down=True, unit_label=unit, scope_label=scope, grid_step_um=(dx,dy),
        roi_mask=grid_roi_mask(bounds, values.shape, clip) if clip is not None else None, clip_geometry=clip,
    )


def protein_layer(dataset: SpatialDataset, column: str, sample: str, step: float, aggregation: GridAggregation,
                  sigma: float, log1p: bool, scope: str, clip: BaseGeometry | None) -> HeatmapLayerData:
    if dataset.coordinate_unit.casefold() not in MICROMETRE_UNITS:
        raise ValueError('细胞表必须使用与切片相同原点的物理微米坐标。')
    if not isfinite(step) or step <= 0 or not 0 <= sigma <= 20:
        raise ValueError('无效的蛋白网格边长或平滑尺度。')
    points = create_point_expression_data(dataset, x_column=dataset.x_column, y_column=dataset.y_column,
                                          expression_column=column, sample_ids=[sample], log1p=log1p)
    if not points.frame.empty:
        ranges = np.ptp(points.frame[['_plot_x','_plot_y']].to_numpy(dtype=float), axis=0) / step
        if not np.isfinite(ranges).all() or np.prod(np.ceil(ranges)+2) > MAX_HEAT_PIXELS:
            raise ValueError('蛋白热图超过像素预算，请增大网格边长或缩小分析区域。')
    grid = aggregate_expression_grid(points, aggregation=aggregation, bin_size=step)
    if sigma:
        grid = smooth_expression_grid(grid, sigma)
    return expression_grid_layer(grid, f'蛋白表达 ({column})', scope, clip, source='protein_grid')


def density_grid_layer(
    result: KernelDensityResult, label: str, scope: str, clip: BaseGeometry | None,
    *, source: Literal['cell_density_kde', 'module_push'],
) -> HeatmapLayerData:
    step = result.config.grid_step
    x, y = result.x, result.y
    bounds = (float(x[0]-step/2), float(y[0]-step/2), float(x[-1]+step/2), float(y[-1]+step/2))
    # Index by the captured physical centres, not assumptions about table ordering.
    series = result.table.loc[result.table.cell_type.eq(label)].set_index(['y','x']).kde_intensity
    values = series.reindex(pd.MultiIndex.from_product([y, x])).to_numpy(dtype=float).reshape(len(y), len(x))
    geometry = polygonal(result.window if clip is None else result.window.intersection(clip))
    if geometry is None:
        raise ValueError('密度网格与裁剪范围没有相交的面。')
    return HeatmapLayerData(
        layer_id=uuid4().hex, title=f'细胞密度 ({label})', source_kind=source, values=values, bounds_um=bounds,
        y_axis_down=True, unit_label='Cells/mm²', scope_label=scope, grid_step_um=(step,step),
        roi_mask=grid_roi_mask(bounds, values.shape, geometry), clip_geometry=geometry,
    )


def density_layer(dataset: SpatialDataset, category: str | None, sample: str, step: float, scope: str,
                  clip: BaseGeometry | None, *, cancel_event: Event | None = None,
                  progress: Callable[[int,str],None] | None = None) -> HeatmapLayerData:
    cell_type = dataset.field_mapping.get('classification_raw', 'CellType')
    if category is None:
        cell_type = '__wsi_heatmap_all_cells__'
        while cell_type in dataset.frame:
            cell_type += '_'
        category = '全部细胞'
        dataset = replace(dataset, frame=dataset.frame.assign(**{cell_type: category}))
    roi = None
    if clip is not None:
        roi = RegionAnnotation(RegionRole.TISSUE, clip, (), 1, tuple(clip.bounds))
    result = run_kernel_density(dataset, KernelDensityConfig(
        sample_id=sample, cell_type_column=cell_type, selected_types=(category,), grid_step=step,
        observation_roi=roi, roi_sample_id=sample if roi is not None else None,
    ), cancel_event=cancel_event, progress=progress)
    return density_grid_layer(result, category, scope, clip, source='cell_density_kde')


def channel_layer(reader: SlideReader, coordinates: SlideCoordinateSystem, channel: int | None,
                  black: float, sigma: float, scope: str, clip: BaseGeometry | None,
                  cancel: Event) -> HeatmapLayerData | None:
    if not coordinates.calibrated:
        raise ValueError('请先校准切片的微米像素尺寸。')
    if not 0 <= sigma <= 20:
        raise ValueError('无效的通道平滑尺度。')
    full_w, full_h = reader.info.sizes[0]
    bounds = tuple(clip.bounds) if clip is not None else (0.,0.,*coordinates.pixel_to_um(full_w,full_h))
    x0,y0,x1,y1 = bounds
    read_plane = getattr(reader, 'read_plane', None)
    use_plane = channel is not None and callable(read_plane)
    bytes_per_pixel = reader.info.dtype.itemsize * (1 if use_plane else len(reader.info.channels))
    for level, ((width,height),(sx,sy)) in enumerate(zip(reader.info.sizes,reader.info.scales,strict=True)):
        dx,dy = sx*coordinates.x_um,sy*coordinates.y_um
        left,top = max(0,floor(x0/dx)),max(0,floor(y0/dy))
        right,bottom = min(width,ceil(x1/dx)),min(height,ceil(y1/dy))
        w,h = right-left,bottom-top
        if 0 < min(w,h) and max(w,h) <= 1024 and w*h*bytes_per_pixel <= MAX_DECODE_BYTES:
            selected = level
            break
    else:
        raise ValueError('该范围不与切片相交，或所有金字塔层均超过 1024 px。请缩小选区或转换为分块金字塔 TIFF。')
    if cancel.is_set():
        return None
    mask = None
    if use_plane:
        assert callable(read_plane)
        values = read_plane(selected,left,top,w,h,channel).astype(np.float32)
    else:
        raw = reader.read_region(selected,left,top,w,h)
        if channel is None and raw.shape[-1] < 3:
            values = raw.mean(axis=2, dtype=np.float32)
        elif channel is None:
            values = np.einsum('ijk,k->ij',raw[...,:3],np.array([.2126,.7152,.0722],dtype=np.float32),dtype=np.float32)
            if raw.shape[-1] == 4:
                mask = raw[...,3] > 0
        else:
            values = raw[...,channel].astype(np.float32)
    if cancel.is_set():
        return None
    np.maximum(values - black, 0, out=values)
    extent: Bounds = (left*dx,top*dy,right*dx,bottom*dy)
    if clip is not None:
        inside = grid_roi_mask(extent, values.shape, clip)
        mask = inside if mask is None else mask & inside
    if sigma:
        if mask is None:
            values = gaussian_filter(values,sigma)
        else:
            signal = gaussian_filter(np.where(mask,values,0),sigma)
            support = gaussian_filter(mask.astype(np.float32),sigma)
            values = np.divide(signal,support,out=np.zeros_like(signal),where=support > 1e-6)
    name = reader.info.channels[channel] if channel is not None else 'RGB 灰度'
    return HeatmapLayerData(
        layer_id=uuid4().hex, title=f'原始通道 ({name})', source_kind='channel_intensity',
        values=values, bounds_um=extent, y_axis_down=True, unit_label='Intensity (raw)',
        scope_label=f'{scope} · 金字塔 L{selected}', grid_step_um=(dx,dy), roi_mask=mask, clip_geometry=clip,
    )
