"""Optical intercellular gap proxy; not histological ECM classification."""

from __future__ import annotations

from collections.abc import Callable
from math import ceil

import numpy as np
from scipy import ndimage as ndi
from shapely import build_area, is_ccw, make_valid
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from spatial_protein_app.wsi.drawing_tools import polygonal

from .models import Array, ECMAnalysisResult, SampledROI, SegmentationConfig
from .traditional import otsu


def mask_geometry(mask: Array, origin: tuple[float,float], px: float, *, tolerance_um: float = .35) -> BaseGeometry:
    from skimage.measure import find_contours

    if not mask.any():
        return Polygon()
    paths = find_contours(np.pad(mask,1),.5,fully_connected="low")  # type: ignore[no-untyped-call]
    lines = [LineString(np.column_stack((origin[0]+(p[:,1]-.5)*px,origin[1]+(p[:,0]-.5)*px))) for p in paths]
    # Only simple rings bound a single face without noding or hole detection.
    if len(lines) == 1 and lines[0].is_ring:
        ring = lines[0]
        # Match build_area's clockwise shell before topology-preserving simplification.
        geometry = Polygon(ring.coords[::-1] if is_ccw(ring) else ring.coords)
    else:
        geometry = build_area(unary_union(lines))
    geometry = make_valid(geometry.simplify(tolerance_um,preserve_topology=True))
    return polygonal(geometry) or Polygon()


def _noop() -> None:
    pass


def tissue_mask(sample: SampledROI, stop: Callable[[], None] = _noop) -> Array:
    stop()
    raw,roi,px = sample.image,sample.mask,sample.pixel_size_um
    if sample.modality == "brightfield":
        limit = sample.white
        score = 1-np.min(raw[...,:3],axis=2).astype(np.float32)/limit
        minimum = .035
    else:
        score = np.zeros(roi.shape,np.float32)
        for i,black in enumerate(sample.black):
            stop()
            plane = np.maximum(raw[...,i].astype(np.float32)-black,0)
            values = plane[roi]
            scale = float(np.quantile(values[::max(1,len(values)//200_000)],.99))
            if scale > 0:
                np.maximum(score,np.minimum(plane/scale,1),out=score)
        minimum = .065
    values = score[roi]
    # Use a low optical foreground gate: a nucleus threshold would classify
    # dim intercellular tissue as glass before the gap calculation.
    gate = max(minimum,.35*otsu(values))
    sig = (score >= gate)&roi
    size = max(1,ceil(3/px))
    stop()
    closed = ndi.binary_closing(np.pad(sig,size),iterations=size)[size:-size,size:-size] | sig
    stop()
    holes, _ = ndi.label(ndi.binary_fill_holes(closed) & ~closed)
    fills = np.bincount(holes.ravel()) <= ceil(130/px**2)
    fills[0] = False
    return np.asarray((closed | fills[holes])&roi,dtype=bool)


def estimate_ecm_region(
    tissue: Array, cell_labels: Array, pixel_size_um: float, *,
    origin_um: tuple[float,float] = (0.,0.), min_area_um2: float = 50.,
    channel: Array | None = None, threshold: float | None = None, stop: Callable[[], None] = _noop,
) -> ECMAnalysisResult:
    """Area uses raster counts, widths sample a zero-padded EDT on the skeleton."""
    stop()
    from skimage.morphology import skeletonize

    if (tissue.ndim != 2 or tissue.shape != cell_labels.shape or not np.isfinite(pixel_size_um)
            or pixel_size_um <= 0 or not np.isfinite(min_area_um2) or min_area_um2 < 0):
        raise ValueError("ECM 掩膜或物理尺度无效。")
    tissue = np.asarray(tissue,dtype=bool)
    area_per_pixel = pixel_size_um**2
    occupied = tissue & (cell_labels != 0)
    gap = tissue & ~occupied
    if channel is not None:
        if channel.shape != gap.shape:
            raise ValueError("ECM 通道尺寸须匹配 ROI。")
        if threshold is None:
            threshold = otsu(channel[gap])
            gap &= channel > threshold
        else:
            gap &= channel >= threshold
    stop()
    labels,_ = ndi.label(gap)
    keep = np.bincount(labels.ravel())*area_per_pixel >= min_area_um2
    keep[0] = False
    gap = keep[labels]
    width = np.empty(0,dtype=np.float64)
    if gap.any():
        stop()
        dist = ndi.distance_transform_edt(np.pad(gap,1),sampling=pixel_size_um)[1:-1,1:-1]
        stop()
        width = 2.*dist[skeletonize(gap)]  # type: ignore[no-untyped-call]
    stop()
    width.setflags(write=False)
    tissue_area = float(tissue.sum()*area_per_pixel)
    gap_area = float(gap.sum()*area_per_pixel)
    return ECMAnalysisResult(
        mask_geometry(gap,origin_um,pixel_size_um,tolerance_um=min(.35,.25*pixel_size_um)),
        tissue_area,float(occupied.sum()*area_per_pixel),
        gap_area,gap_area/tissue_area if tissue_area else 0.,
        float(width.mean()) if width.size else 0.,float(np.median(width)) if width.size else 0.,
        float(np.quantile(width,.9)) if width.size else 0.,float(width.max()) if width.size else 0.,width,
    )


def sample_ecm(sample: SampledROI, cells: Array, config: SegmentationConfig, stop: Callable[[], None] = _noop) -> ECMAnalysisResult:
    stop()
    channel = None
    if config.ecm_mode == "channel_assisted":
        i = config.ecm_channel_index
        if i is None or not 0 <= i < len(sample.names):
            raise ValueError("通道辅助 ECM 模式需要选择有效的原始通道。")
        channel = sample.image[...,i]
    return estimate_ecm_region(tissue_mask(sample,stop),cells,sample.pixel_size_um,stop=stop,origin_um=sample.origin_um,
                               min_area_um2=config.min_ecm_region_area_um2,channel=channel,threshold=config.ecm_channel_threshold)
