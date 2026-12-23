"""Immutable calibrated scalar fields and display-only RGBA mapping."""

from __future__ import annotations

from copy import copy
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from math import isfinite
from typing import Any, Literal

import numpy as np
from matplotlib import colormaps
from numpy.typing import NDArray
from PySide6.QtGui import QImage
from shapely import intersects_xy
from shapely.geometry.base import BaseGeometry

SourceKind = Literal['protein_grid', 'channel_intensity', 'cell_density_kde', 'module_push']
Bounds = tuple[float, float, float, float]
COLORMAPS = ('inferno', 'turbo', 'viridis', 'magma', 'jet')
MAX_HEAT_PIXELS = 1024**2


@dataclass(slots=True)
class _DisplayCache:
    """One normalized plane per layer, shared when only palette/cutoff changes."""

    item: tuple[tuple[float,float], NDArray[np.uint8]] | None = None


@dataclass(frozen=True, slots=True)
class HeatmapStyle:
    colormap_name: str = 'inferno'
    use_percentile_clip: bool = True
    vmin: float | None = None
    vmax: float | None = None
    transparency_cutoff: float = .05

    def __post_init__(self) -> None:
        if self.colormap_name not in COLORMAPS or not 0 <= self.transparency_cutoff <= .5:
            raise ValueError('无效色带或低值透明阈值。')
        if (any(v is not None and not isfinite(v) for v in (self.vmin, self.vmax))
                or (self.vmin is not None and self.vmax is not None and self.vmin >= self.vmax)):
            raise ValueError('Min / Max 必须是有限值且 Min < Max。')


@dataclass(frozen=True, slots=True)
class HeatmapLayerData(HeatmapStyle):
    """Raw scalar data; row 0 is ymin iff y_axis_down. Bounds describe pixel edges."""

    layer_id: str = field(kw_only=True)
    title: str = field(kw_only=True)
    source_kind: SourceKind = field(kw_only=True)
    values: NDArray[Any] = field(kw_only=True, repr=False, compare=False)
    bounds_um: Bounds = field(kw_only=True)
    y_axis_down: bool = field(kw_only=True)
    unit_label: str = field(kw_only=True)
    roi_mask: NDArray[np.bool_] | None = field(default=None, repr=False, compare=False, kw_only=True)
    scope_label: str = field(default='', kw_only=True)
    grid_step_um: tuple[float, float] | None = field(default=None, kw_only=True)
    clip_geometry: BaseGeometry | None = field(default=None, repr=False, compare=False, kw_only=True)
    _prepared: tuple[NDArray[np.bool_], tuple[float, float], tuple[float, float]] = field(
        init=False, repr=False, compare=False)
    _display: _DisplayCache = field(default_factory=_DisplayCache,init=False,repr=False,compare=False)

    def __post_init__(self) -> None:
        HeatmapStyle.__post_init__(self)
        x0, y0, x1, y1 = self.bounds_um
        if not all(map(isfinite, self.bounds_um)) or x1 <= x0 or y1 <= y0:
            raise ValueError('热图需要有效的微米坐标边界。')
        values = np.asarray(self.values)
        if (values.ndim != 2 or not values.size or values.size > MAX_HEAT_PIXELS
                or values.dtype not in (np.float32, np.float64)):
            raise ValueError('热图需要非空二维 float32/64 数值网格（最多 1,048,576 像素）。')
        if (self.source_kind not in ('protein_grid','channel_intensity','cell_density_kde','module_push')
                or type(self.y_axis_down) is not bool or not self.layer_id
                or self.grid_step_um is not None and (len(self.grid_step_um) != 2
                    or not all(isfinite(n) and n > 0 for n in self.grid_step_um))):
            raise ValueError('热图来源、方向或步长无效。')
        values = values.copy(order='C')
        valid = np.isfinite(values)
        if self.roi_mask is not None:
            mask = np.array(self.roi_mask, dtype=bool, copy=True, order='C')
            if mask.shape != values.shape:
                raise ValueError('ROI 掩膜形状与数值网格不匹配。')
            mask.setflags(write=False)
            valid &= mask
            values[~mask] = np.nan
            object.__setattr__(self, 'roi_mask', mask)
        valid.setflags(write=False)
        values.setflags(write=False)
        object.__setattr__(self, 'values', values)
        finite = values[valid]
        full = (float(finite.min()), float(finite.max())) if finite.size else (0., 1.)
        clipped = tuple(map(float, np.percentile(finite, (1, 99)))) if finite.size else full
        object.__setattr__(self, '_prepared', (valid, full, clipped))

    def with_style(self, **changes: Any) -> HeatmapLayerData:
        """Replace display fields only; preserve the validated immutable samples and cached ranges."""
        style = replace(HeatmapStyle(self.colormap_name,self.use_percentile_clip,self.vmin,self.vmax,
                                    self.transparency_cutoff),**changes)
        data = copy(self)
        for name,value in asdict(style).items():
            object.__setattr__(data,name,value)
        return data

    @property
    def limits(self) -> tuple[float, float]:
        full, clipped = self._prepared[1:]
        lo, hi = clipped if self.use_percentile_clip and clipped[1] > clipped[0] else full
        if hi <= lo:
            lo, hi = (0., hi) if hi > 0 else (hi - max(1., abs(hi) * .01), hi) if hi < 0 else (0., 1.)
        lower = lo if self.vmin is None else self.vmin
        upper = hi if self.vmax is None else self.vmax
        if lower >= upper:
            raise ValueError('显示上限必须高于下限。')
        return lower, upper


def grid_roi_mask(bounds: Bounds, shape: tuple[int, int], geometry: BaseGeometry) -> NDArray[np.bool_]:
    x0, y0, x1, y1 = bounds
    h, w = shape
    return np.asarray(intersects_xy(geometry, x0 + (np.arange(w)[None, :] + .5) * (x1-x0)/w,
                                   y0 + (np.arange(h)[:, None] + .5) * (y1-y0)/h), dtype=bool)


@lru_cache(maxsize=len(COLORMAPS))
def color_lut(name: str) -> NDArray[np.uint8]:
    lut = colormaps[name](np.linspace(0, 1, 256), bytes=True)
    lut.setflags(write=False)
    return lut


def heatmap_pixels(data: HeatmapLayerData) -> NDArray[np.uint8]:
    lo, hi = data.limits
    valid = data._prepared[0]
    cached = data._display.item
    if cached is None or cached[0] != (lo,hi):
        # Keep raw float64 data intact. Quantization is for colour only;
        # background rejection is evaluated separately in raw-value space.
        with np.errstate(over='ignore', invalid='ignore'):
            scaled = np.subtract(data.values, lo, dtype=data.values.dtype)
            scaled *= 255 / (hi - lo)
            np.clip(scaled, 0, 255, out=scaled)
            indices = scaled.astype(np.uint8)
        cached = ((lo,hi),indices)
        data._display.item = cached
    _,indices = cached
    hidden = (~valid | (data.values < lo + (hi-lo)*data.transparency_cutoff)
              if data.transparency_cutoff > 0 else ~valid)
    # Gather each RGBA pixel as one packed word. Gathering 4 separate bytes
    # through 2-D fancy indexing is substantially slower for 1024² view tiles.
    packed = color_lut(data.colormap_name).view(np.uint32).ravel()
    pixels = packed[indices]
    pixels[hidden] = 0
    rgba: NDArray[np.uint8] = pixels.view(np.uint8).reshape((*data.values.shape,4))
    return rgba


def render_heatmap_frame(data: HeatmapLayerData) -> tuple[QImage,NDArray[np.uint8]]:
    rgba = heatmap_pixels(data)
    h, w = rgba.shape[:2]
    image = QImage(rgba.data, w, h, 4*w, QImage.Format.Format_RGBA8888).copy()
    return image,rgba


def render_heatmap_rgba(data: HeatmapLayerData) -> QImage:
    return render_heatmap_frame(data)[0]
