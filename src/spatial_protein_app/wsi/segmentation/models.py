"""Module 3 contracts and bounded sampling on a physical, isotropic grid."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, floor, isfinite
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi
from shapely import intersects_xy
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from spatial_protein_app.models.dataset import SpatialDataset
from spatial_protein_app.wsi.extensions import CellSegmentationLayerData
from spatial_protein_app.wsi.readers import MAX_DECODE_BYTES, SlideCoordinateSystem, SlideReader

Array = NDArray[Any]
Progress = Callable[[int, str], None]
Modality = Literal["fluorescence", "brightfield"]
MAX_PIXELS = 8_000_000
MAX_RAW_BYTES = 160 * 1024**2


@dataclass(frozen=True, slots=True)
class SegmentationConfig:
    engine: Literal["traditional", "instanseg"] = "instanseg"
    modality: Literal["auto", "fluorescence", "brightfield"] = "auto"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    nuclear_channel_index: int | None = None
    intensity_threshold: float | None = None
    min_nucleus_area_um2: float = 12.
    max_nucleus_area_um2: float = 500.
    gaussian_sigma_um: float = .8
    cell_expansion_um: float = 4.
    model_name: Literal["auto", "fluorescence_nuclei_and_cells", "brightfield_nuclei"] = "auto"
    target_pixel_size_um: float = .5
    brightfield_cell_expansion_um: float = 4.
    tile_size: int = 512
    overlap: int = 64
    enable_ecm: bool = True
    ecm_mode: Literal["intercellular_gap", "channel_assisted"] = "intercellular_gap"
    ecm_channel_index: int | None = None
    ecm_channel_threshold: float | None = None
    min_ecm_region_area_um2: float = 50.
    add_ecm_to_annotations: bool = True
    membrane_channel_indices: tuple[int, ...] | None = None
    min_cell_area_um2: float | None = None
    max_cell_area_um2: float | None = None
    extra_cell_expansion_um: float = 0.0

    def __post_init__(self) -> None:
        membrane = self.membrane_channel_indices
        if membrane is not None and (not isinstance(membrane, tuple) or any(
            isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in membrane
        )):
            raise ValueError("膜通道索引须为非负整数元组。")
        low, high = self.min_cell_area_um2, self.max_cell_area_um2
        if any(v is not None and (not isfinite(v) or v < 0) for v in (low, high)):
            raise ValueError("细胞面积上下限须为有限非负值。")
        if low is not None and high is not None and low > high:
            raise ValueError("细胞面积上限不能小于下限。")
        if not isfinite(self.extra_cell_expansion_um) or not 0 <= self.extra_cell_expansion_um <= 40:
            raise ValueError("额外细胞外扩距离须为 0–40 µm。")
        lengths = (self.gaussian_sigma_um,self.cell_expansion_um,self.brightfield_cell_expansion_um,
                   self.min_ecm_region_area_um2,self.min_nucleus_area_um2,self.max_nucleus_area_um2)
        if any(not isfinite(v) or v < 0 for v in lengths) or not self.min_nucleus_area_um2 <= self.max_nucleus_area_um2:
            raise ValueError("分割的物理参数须为有限非负值，面积上限不能小于下限。")
        if not .1 <= self.target_pixel_size_um <= 2 or self.tile_size not in (256,512) or self.overlap != 64:
            raise ValueError("像素尺度须为 0.1–2 µm；滑窗须为 256 或 512，重叠固定 64 px。")
        for threshold in (self.intensity_threshold,self.ecm_channel_threshold):
            if threshold is not None and (not isfinite(threshold) or threshold < 0):
                raise ValueError("手动阈值须为有限非负值。")
        if (self.engine not in ("traditional","instanseg") or self.modality not in ("auto","fluorescence","brightfield")
                or self.device not in ("auto","cpu","cuda") or self.ecm_mode not in ("intercellular_gap","channel_assisted")
                or self.model_name not in ("auto","fluorescence_nuclei_and_cells","brightfield_nuclei")):
            raise ValueError("分割模式或设备选项无效。")


@dataclass(frozen=True, slots=True)
class SampledROI:
    image: Array  # HWC, raw channel units, no LUT/normalization
    mask: Array
    origin_um: tuple[float,float]  # upper-left pixel edge, not its center
    pixel_size_um: float
    names: tuple[str,...]
    modality: Modality
    black: tuple[float,...]
    level: int = 0
    white: float = 255.


@dataclass(frozen=True, slots=True)
class ECMAnalysisResult:
    ecm_geometry: BaseGeometry
    tissue_area_um2: float
    cell_total_area_um2: float
    ecm_area_um2: float
    ecm_area_fraction: float
    mean_width_um: float
    median_width_um: float
    p90_width_um: float
    max_width_um: float
    width_samples_um: Array


@dataclass(frozen=True, slots=True)
class SegmentationResult:
    layer_data: CellSegmentationLayerData
    dataset: SpatialDataset
    ecm: ECMAnalysisResult | None
    summary: dict[str,Any]


def sample_roi(
    reader: SlideReader, co: SlideCoordinateSystem, geometry: BaseGeometry, config: SegmentationConfig,
    stop: Callable[[],None],
) -> SampledROI:
    if not co.calibrated or geometry.area <= 0:
        raise ValueError("分割需要已校准的切片及有效面区域。")
    full_w,full_h = reader.info.sizes[0]
    bounded = geometry.intersection(box(0,0,full_w*co.x_um,full_h*co.y_um))
    if not bounded.area:
        raise ValueError("分割范围不在切片内。")
    ax,ay,bx,by = bounded.bounds
    px = config.target_pixel_size_um
    width,height = ceil((bx-ax)/px),ceil((by-ay)/px)
    channels = len(reader.info.channels)
    if width*height > MAX_PIXELS or width*height*channels*reader.info.dtype.itemsize > MAX_RAW_BYTES:
        raise ValueError("分割范围超过 800 万工作像素或通道内存预算；请缩小 ROI 或提高像素尺度。")
    level = min(range(len(reader.info.sizes)),key=lambda i: (
        max(co.x_um*reader.info.scales[i][0],co.y_um*reader.info.scales[i][1]) > px*1.12,
        abs(np.log(max(co.x_um*reader.info.scales[i][0],co.y_um*reader.info.scales[i][1])/px))))
    sx,sy = reader.info.scales[level]
    dx,dy = sx*co.x_um,sy*co.y_um
    lw,lh = reader.info.sizes[level]
    x0,y0 = max(0,floor(ax/dx)-1),max(0,floor(ay/dy)-1)
    x1,y1 = min(lw,ceil(bx/dx)+1),min(lh,ceil(by/dy)+1)
    w,h = x1-x0,y1-y0
    item_bytes = reader.info.dtype.itemsize * channels
    if min(w,h) <= 0 or w*h*item_bytes > MAX_RAW_BYTES:
        raise ValueError("原始切片区域超过读取内存预算；请缩小 ROI 或提高像素尺度。")
    raw = np.empty((h,w,channels),dtype=reader.info.dtype)
    step = max(1,MAX_DECODE_BYTES//(w*item_bytes))
    if w*item_bytes > MAX_DECODE_BYTES:
        raise ValueError("分割区域一行超过读取内存预算。")
    for row in range(0,h,step):
        stop()
        count = min(step,h-row)
        raw[row:row+count] = reader.read_region(level,x0,y0+row,w,count)
    image = np.empty((height,width,channels),dtype=raw.dtype)
    for i in range(channels):
        stop()
        ndi.affine_transform(raw[...,i],(px/dy,px/dx),offset=((ay+px/2)/dy-y0-.5,(ax+px/2)/dx-x0-.5),
                             output=image[...,i],order=1,mode="nearest",prefilter=False)
    xx,yy = ax+(np.arange(width)+.5)*px,ay+(np.arange(height)+.5)*px
    mask = np.asarray(intersects_xy(bounded,xx[None,:],yy[:,None]),dtype=bool)
    names = reader.info.channels
    if reader.info.composite and channels == 4:
        mask &= image[...,3] > 0
        image,names = image[...,:3],names[:3]
    if not mask.any():
        raise ValueError("区域没有可分析像素；请扩大 ROI 或降低像素尺度。")
    modality: Modality = ("brightfield" if reader.info.composite else "fluorescence") if config.modality=="auto" else config.modality
    embedded = getattr(reader,"channel_adjustments",())
    black = tuple(float(embedded[i][0]) if i < len(embedded) and embedded[i] is not None else 0.
                  for i in range(len(names)))
    return SampledROI(image,mask,(ax,ay),px,names,modality,black,level,float(reader.info.white))
