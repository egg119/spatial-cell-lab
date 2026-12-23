"""Deterministic watershed and physical, nonoverlapping cell expansion."""

from __future__ import annotations

from collections.abc import Callable
from math import ceil, floor

import numpy as np
from scipy import ndimage as ndi

from .models import Array, SampledROI, SegmentationConfig


def otsu(values: Array, minimum: float = 0.) -> float:
    from skimage.filters import threshold_otsu

    if not values.size:
        return float("inf")
    values = values[::max(1,ceil(len(values)/262_144))]
    lo,hi = np.quantile(values,(.01,.998))
    # Sparse signal can legitimately be above the upper quantile.
    hi = hi if hi > lo else values.max()
    return max(minimum,float(threshold_otsu(np.clip(values,lo,hi))))  # type: ignore[no-untyped-call]


def nuclear_channel(sample: SampledROI, config: SegmentationConfig) -> int:
    if config.nuclear_channel_index is not None:
        if not 0 <= config.nuclear_channel_index < len(sample.names):
            raise ValueError("核通道索引超出原通道范围。")
        return config.nuclear_channel_index
    return next((i for i,name in enumerate(sample.names) if any(s in name.upper() for s in ("DAPI","HOECHST","NUCLE"))),0)


def expand_cells(nuclei: Array, roi: Array, radius_um: float, px: float,
                 stop: Callable[[],None] = lambda: None) -> Array:
    if not radius_um or not nuclei.any():
        return nuclei.copy()
    result = np.zeros_like(nuclei)
    h,w = nuclei.shape
    halo = ceil(radius_um/px)
    for y in range(0,h,512):
        for x in range(0,w,512):
            stop()
            b,r = min(y+512,h),min(x+512,w)
            y0,x0 = max(0,y-halo),max(0,x-halo)
            part = nuclei[y0:min(h,b+halo),x0:min(w,r+halo)]
            if not part.any():
                continue
            dist,ij = ndi.distance_transform_edt(part == 0,sampling=px,return_indices=True)
            cy,cx = slice(y-y0,b-y0),slice(x-x0,r-x0)
            result[y:b,x:r] = np.where((dist[cy,cx] <= radius_um) & roi[y:b,x:r],part[ij[0,cy,cx],ij[1,cy,cx]],0)
    return result


def watershed_labels(sample: SampledROI, config: SegmentationConfig, stop: Callable[[],None]) -> tuple[Array,Array]:
    from skimage.color import rgb2hed
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    raw,roi,px = sample.image,sample.mask,sample.pixel_size_um
    i = nuclear_channel(sample,config)
    if sample.modality == "brightfield":
        plane = (rgb2hed(raw[...,:3])[...,0] if raw.shape[2] >= 3
                 else raw[...,0].max()-raw[...,0]).astype(np.float32)
    else:
        signal = raw[...,i]
        levels = signal[roi & (signal > 0)]
        baseline = float(np.quantile(levels[::max(1,len(levels)//200_000)],.1)) if levels.size else 0.
        plane = np.maximum(signal.astype(np.float32)-max(sample.black[i],baseline),0)
    stop()
    plane[~roi] = 0
    smooth = ndi.gaussian_filter(plane,config.gaussian_sigma_um/px)
    threshold = config.intensity_threshold
    if threshold is None:
        threshold = otsu(smooth[roi])
    mask = ndi.binary_fill_holes((smooth > threshold)&roi) & roi
    mask = ndi.binary_opening(mask) if px <= 1.2 else mask
    dist = ndi.distance_transform_edt(mask,sampling=px)
    seeds = np.zeros(mask.shape,dtype=np.int32)
    peaks = peak_local_max(dist,labels=mask,min_distance=max(1,floor(3.5/px)),exclude_border=False)  # type: ignore[no-untyped-call]
    seeds[peaks[:,0],peaks[:,1]] = np.arange(1,len(peaks)+1,dtype=np.int32)
    stop()
    labels = watershed(-dist,seeds,mask=mask)  # type: ignore[no-untyped-call]
    areas = np.bincount(labels.ravel())*px**2
    keep = (areas >= config.min_nucleus_area_um2)&(areas <= config.max_nucleus_area_um2)
    keep[0] = False
    index = np.cumsum(keep,dtype=np.int32)*keep
    nuclei = index[labels]
    return nuclei,expand_cells(nuclei,roi,config.cell_expansion_um,px,stop)
