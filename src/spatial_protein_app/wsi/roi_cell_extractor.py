"""Bounded local nuclei detection and raw channel measurements for research QA."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import blake2b
from math import ceil, floor, isfinite
from threading import Event
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from shapely import box, intersects_xy
from shapely.ops import unary_union

from spatial_protein_app.io.schema_detector import build_column_roles
from spatial_protein_app.io.validation import IssueSeverity, ValidationReport
from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.models.regions import RegionAnnotation, RegionRole
from spatial_protein_app.wsi.drawing_tools import polygonal
from spatial_protein_app.wsi.extensions import AnnotationRecord
from spatial_protein_app.wsi.readers import MAX_DECODE_BYTES, SlideCoordinateSystem, SlideReader
from spatial_protein_app.wsi.tiles import ChannelDisplay

MAX_SIDE = 2048
MAX_CELLS = 150_000
FWHM_NEIGHBOR_UM = 4.5
CELL_RADIUS_UM = 5.75
FIELDS = {'x':'X_um','y':'Y_um','cell_id':'CellID','sample_id':'SampleID','classification_raw':'CellType','roi':'ROI'}


def black_levels(reader: SlideReader, states: Sequence[ChannelDisplay] | None) -> tuple[float, ...]:
    embedded = getattr(reader,'channel_adjustments',())
    count = 1 if reader.info.composite else len(reader.info.channels)
    values = []
    for i in range(count):
        if states is not None and i < len(states):
            value = states[i].low * reader.info.white
        else:
            value = embedded[i][0] if i < len(embedded) and embedded[i] is not None else 0.
        values.append(float(value) if isfinite(value) else 0.)
    return tuple(values)


def _crop(reader: SlideReader, co: SlideCoordinateSystem, annotation: AnnotationRecord) -> tuple[int,int,int,int,int,float,float]:
    """Highest admissible sampling, preferring levels in the 0.5–0.8 µm band."""
    x0,y0,x1,y1 = annotation.geometry.bounds
    options = []
    for level,((width,height),(sx,sy)) in enumerate(zip(reader.info.sizes,reader.info.scales,strict=True)):
        px,py = sx*co.x_um,sy*co.y_um
        left,top = max(0,floor(x0/px)),max(0,floor(y0/py))
        right,bottom = min(width,ceil(x1/px)),min(height,ceil(y1/py))
        w,h = right-left,bottom-top
        if min(w,h) > 0 and max(w,h) <= MAX_SIDE:
            options.append((level,left,top,w,h,px,py))
    if not options:
        raise ValueError('分析框不在切片内，或它在所有金字塔层均超过 2048 px；请缩小分析框。')
    return min(options,key=lambda v:(not (.5 <= min(v[5:]) and max(v[5:]) <= .8),
                                    max(0.,.5-min(v[5:]),max(v[5:])-.8),v[0]))


def _read(reader: SlideReader, crop: tuple[int,int,int,int,int,float,float], stop: Callable[[], None]) -> np.ndarray[Any, Any]:
    level,left,top,w,h,_,_ = crop
    planes = len(reader.info.channels)
    # Decode strips only if the combined crop would exceed the existing reader budget.
    rows = max(1,MAX_DECODE_BYTES//(w*planes*reader.info.dtype.itemsize))
    if h <= rows:
        return reader.read_region(level,left,top,w,h)
    image = np.empty((h,w,planes),dtype=reader.info.dtype)
    for i in range(0,h,rows):
        stop()
        n = min(rows,h-i)
        image[i:i+n] = reader.read_region(level,left,top+i,w,n)
    return image


def _threshold(values: np.ndarray[Any, Any], minimum: float, *, quantile: float) -> float:
    """Robust range and Otsu; thresholds never fall below the requested black level."""
    if not values.size:
        return float('inf')
    low,high = (float(v) for v in np.quantile(values,(.02,.995)))
    if high <= low:
        return max(minimum,high)
    counts,edges = np.histogram(values,bins=128,range=(low,high))
    centers = (edges[:-1]+edges[1:])*.5
    weights = counts.cumsum(dtype='float64')
    total = weights[-1]
    sums = (counts*centers).cumsum()
    score = (sums*total-weights*sums[-1])**2 / np.maximum(weights*(total-weights),1)
    return max(minimum,float(centers[int(score.argmax())]),float(np.quantile(values,quantile)))


def _population_names(means: np.ndarray[Any, Any], names: tuple[str, ...], nucleus: int,
                      blacks: tuple[float, ...], composite: bool) -> tuple[np.ndarray[Any, Any], dict[str,float]]:
    n = len(means)
    if not n:
        return np.empty(0,dtype=object),{}
    if composite:
        intensity = means[:,-1]
        lo,hi = np.quantile(intensity,(1/3,2/3))
        return np.where(intensity>hi,'High',np.where(intensity<lo,'Low','Medium')),{'intensity_low':float(lo),'intensity_high':float(hi)}
    scores = np.zeros(n)
    labels = np.full(n,f'{names[nucleus]}+ (Other)',dtype=object)
    gates = {}
    for i,name in enumerate(names):
        if i == nucleus:
            continue
        values = means[:,i]
        cutoff = _threshold(values,blacks[i],quantile=.55)
        upper = float(np.quantile(values,.99))
        gates[name] = cutoff
        if upper <= cutoff:
            continue
        strength = (values-cutoff)/(upper-cutoff)
        better = strength > scores
        labels[better] = f'{name}+'
        scores[better] = strength[better]
    return labels,gates


def _regions(annotation: AnnotationRecord, annotations: Iterable[AnnotationRecord], count: int) -> dict[str,RegionAnnotation]:
    def make(role: RegionRole, records: Sequence[AnnotationRecord]) -> RegionAnnotation | None:
        geometry = (annotation.geometry if role == RegionRole.TISSUE
                    else polygonal(unary_union([r.geometry for r in records]).intersection(annotation.geometry)))
        if geometry is None:
            return None
        a,b,c,d = geometry.bounds
        return RegionAnnotation(role,geometry,(),len(records),(a,b,c,d),
                                {'source_names':[r.name for r in records],'overlaps_cell_bounds':count > 0})
    tissue = make(RegionRole.TISSUE,[annotation])
    assert tissue is not None
    result = {'tissue':tissue}
    tumor = [r for r in annotations if r.drawn and r.role == 'Tumor' and r.area_um2 > 0]
    if annotation.drawn and annotation.role == 'Tumor' and all(r.annotation_id != annotation.annotation_id for r in tumor):
        tumor.append(annotation)
    if tumor:
        clipped = make(RegionRole.TUMOR,tumor)
        if clipped is not None:
            result['tumor'] = clipped
    return result


def _expand(seeds: np.ndarray[Any, Any], mask: np.ndarray[Any, Any], px: float, py: float) -> np.ndarray[Any, Any]:
    """Exact physical nearest-seed assignment inside a radius, using haloed EDT blocks."""
    height,width = seeds.shape
    hx,hy = ceil(CELL_RADIUS_UM/px),ceil(CELL_RADIUS_UM/py)
    labels = np.zeros_like(seeds)

    def block(bounds: tuple[int,int,int,int]) -> None:
        x0,y0,x1,y1 = bounds
        a,b,c,d = max(x0-hx,0),max(y0-hy,0),min(x1+hx,width),min(y1+hy,height)
        window = seeds[b:d,a:c]
        if not window.any():
            return
        indices = ndi.distance_transform_edt(window == 0,sampling=(py,px),return_distances=False,return_indices=True)
        ix = indices[1,y0-b:y1-b,x0-a:x1-a]
        iy = indices[0,y0-b:y1-b,x0-a:x1-a]
        dx = np.square((ix-np.arange(x0-a,x1-a,dtype=np.int32))*np.float32(px),dtype=np.float32)
        dy = np.square((iy-np.arange(y0-b,y1-b,dtype=np.int32)[:,None])*np.float32(py),dtype=np.float32)
        dest = labels[y0:y1,x0:x1]
        dest[:] = window[iy,ix]
        dest[((dx+dy) > CELL_RADIUS_UM**2) | ~mask[y0:y1,x0:x1]] = 0

    if height*width < 512**2:
        block((0,0,width,height))
    else:
        boxes = [(x,y,min(x+512,width),min(y+512,height)) for y in range(0,height,512) for x in range(0,width,512)]
        with ThreadPoolExecutor(max_workers=4,thread_name_prefix='roi-edt') as pool:
            for _ in pool.map(block,boxes):
                pass
    return labels


def extract_roi_spatial_dataset(
    reader: SlideReader, coord_system: SlideCoordinateSystem, annotation: AnnotationRecord,
    all_annotations: Iterable[AnnotationRecord] = (), channel_states: Sequence[ChannelDisplay] | None = None,
    cancel_event: Event | None = None, progress: Callable[[int,str],None] | None = None,
) -> SpatialDataset:
    started = perf_counter()

    def check() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError('已取消图像提取。')

    def step(pct: int, message: str) -> None:
        check()
        if progress is not None:
            progress(pct,message)

    if not coord_system.calibrated or annotation.area_um2 <= 0:
        raise ValueError('需要已校准的切片和有效面标注，才能自动提取。')
    bounds = box(0, 0, *coord_system.pixel_to_um(*reader.info.sizes[0]))
    clipped = polygonal(annotation.geometry.intersection(bounds))
    if clipped is None or clipped.area <= 0:
        raise ValueError('分析框不在切片内。')
    annotation = replace(annotation, geometry=clipped)
    crop = _crop(reader,coord_system,annotation)
    level,left,top,w,h,px,py = crop
    step(5,'读取分析框内的原始像素…')
    image = _read(reader,crop,check)
    if image.shape[:2] != (h,w) or image.ndim != 3:
        raise ValueError('切片没有返回有效的原始通道数据。')
    x = (left+np.arange(w)+.5)*px
    y = (top+np.arange(h)+.5)*py
    geometry = annotation.geometry
    if geometry.equals(geometry.envelope):
        # Identical inclusive centre-point test for an axis-aligned rectangle.
        x0,y0,x1,y1 = geometry.bounds
        mask = ((y>=y0)&(y<=y1))[:,None] & ((x>=x0)&(x<=x1))[None,:]
    else:
        mask = np.asarray(intersects_xy(geometry,x[None,:],y[:,None]),dtype=bool)
    composite = reader.info.composite
    names: tuple[str,...]
    blacks = black_levels(reader,channel_states)
    white = reader.info.white
    if composite:
        if image.shape[2] < 3:
            raise ValueError('复合切片必须提供 RGB 像素。')
        names = ('R','G','B','Intensity')
        if image.shape[2] == 4:
            mask &= image[...,3] > 0
        plane = white-(.299*image[...,0].astype('float32')+.587*image[...,1]+.114*image[...,2])
        nucleus = 3
        black = 0.  # RGB display black level does not describe inverse nuclear staining.
    else:
        names = reader.info.channels
        if image.shape[2] != len(names):
            raise ValueError('切片通道数量与元数据不一致。')
        nucleus = next((i for i,n in enumerate(names) if any(t in n.upper() for t in ('DAPI','HOECHST','NUCLE'))),0)
        plane = image[...,nucleus].astype('float32')
        if getattr(reader,'miniswhite',False):
            plane = white-plane
        black = blacks[nucleus]
    step(35,'定位细胞核质心…')
    smooth = ndi.gaussian_filter(plane,sigma=(.65/py,.65/px))
    values = smooth[mask & (plane > 0)]
    if len(values) > 262_144:
        values = values[::ceil(len(values)/262_144)]
    boundary = _threshold(values,black,quantile=.48)
    window = (2*max(1,floor(FWHM_NEIGHBOR_UM/py))+1,2*max(1,floor(FWHM_NEIGHBOR_UM/px))+1)
    maxima = (smooth > boundary) & mask & (smooth == ndi.maximum_filter(smooth,size=window))
    components,n = ndi.label(maxima,structure=np.ones((3,3),np.uint8))
    if n > MAX_CELLS:
        raise ValueError('候选细胞超过 150,000；请缩小分析框，不自动抽样。')
    if n and np.count_nonzero(maxima)==n:
        # One pixel per component: no full-image sort and no possible tie.
        rows,cols = np.nonzero(maxima)
        order = np.argsort(components[rows,cols])
        yy,xx = rows[order],cols[order]
    elif n:
        ij = np.asarray(ndi.maximum_position(smooth,labels=components,index=np.arange(1,n+1)),dtype=np.intp)
        yy,xx = ij[:,0],ij[:,1]
    else:
        yy = xx = np.empty(0,dtype=np.intp)
    del components,values,smooth,maxima
    step(60,'计算受限胞体区域与全部原始通道均值…')
    expansion_started = perf_counter()
    ids = np.arange(1,n+1,dtype=np.int32)
    means = np.empty((n,len(names)),dtype=float)
    if n:
        seeds = np.zeros((h,w),dtype=np.int32)
        seeds[yy,xx] = ids
        labels = _expand(seeds,mask,px,py)
        del seeds
        expansion_ms = (perf_counter()-expansion_started)*1000
        counts = np.bincount(labels.ravel(),minlength=n+1)[1:]
        for i in range(len(names)):
            check()
            values = plane if composite and i == 3 else image[...,i]
            means[:,i] = np.bincount(labels.ravel(),weights=values.ravel(),minlength=n+1)[1:] / counts
    else:
        expansion_ms = 0.
    step(90,'装配数据预检与组织范围…')
    types,gates = _population_names(means,names,nucleus,blacks,composite)
    sample = 'slide_'+blake2b(reader.path.name.encode('utf-8'),digest_size=5).hexdigest()
    frame = pd.DataFrame({'CellID':[f'{annotation.annotation_id}:{i:06d}' for i in ids],
                          'SampleID':np.repeat(sample,n),'ROI':np.repeat(annotation.name,n),
                          'X_um':x[xx],'Y_um':y[yy],'CellType':types})
    expression = {}
    for i,name in enumerate(names):
        label = name
        while label in expression:
            label += f' ({i+1})'
        expression[label] = column = f'CellMean_{label}'
        frame[column] = means[:,i]
    validation = ValidationReport(n,n)
    if n:
        validation.sample_counts[sample] = n
        for column in ('X_um','Y_um'):
            validation.coordinate_ranges[column] = (float(frame[column].min()),float(frame[column].max()))
    validation.add(IssueSeverity.INFO,'auto_roi_phenotype',
                   '自动核候选与强度门槛分型；胞体为距离近似，不等同于人工或模型分割，不作临床判读。')
    metadata = {'source_format':'SLIDE_ROI_AUTO','auto_extracted_from_slide':True,'active_roi_id':annotation.annotation_id,
                'active_roi_name':annotation.name,'active_roi_area_um2':annotation.area_um2,'roi_cell_count':n,
                'extraction_level':level,'extraction_pixel_size_um':[px,py],'extraction_pixel_bounds':[left,top,w,h],
                'nucleus_channel':names[nucleus],'nucleus_threshold':boundary if isfinite(boundary) else None,
                'channel_black_levels':list(blacks),'phenotype_gates':gates,'cell_expansion_ms':expansion_ms,
                'slide_name':reader.path.name,
                'column_count':len(frame.columns)}
    dataset = SpatialDataset(frame,dict(FIELDS),expression,'µm',reader.path,None,validation,
                             column_roles=build_column_roles(list(frame.columns),FIELDS,expression,[]),
                             metadata=metadata,regions=_regions(annotation,all_annotations,n))
    metadata['extraction_elapsed_ms'] = (perf_counter()-started)*1000
    step(100,'选中区域数据已提取。')
    return dataset
