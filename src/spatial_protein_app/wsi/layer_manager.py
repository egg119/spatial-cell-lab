"""Presentation-only ordered layer descriptions and physical raster metadata."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from math import isfinite
from typing import Any

import numpy as np


class LayerKind(StrEnum):
    BASE = '原始图像'
    ROUND = '多轮扫描'
    HEAT = '热图'
    CELLS = '细胞'
    REGION = '标注 / ROI'
    ATLAS = '脑图谱参考'


@dataclass(frozen=True, slots=True)
class Layer:
    key: str
    kind: LayerKind
    name: str
    visible: bool = True
    opacity: int = 100
    deletable: bool = True


class LayerStack:
    """Bottom-to-top stack; never stores a flattened dataset or slide."""

    def __init__(self) -> None:
        self._items: dict[str,Layer] = {}

    def layers(self) -> tuple[Layer,...]:
        return tuple(self._items.values())

    def __getitem__(self, key: str) -> Layer:
        return self._items[key]

    def add(self, layer: Layer) -> None:
        if layer.key in self._items:
            raise ValueError('同名图层 ID 已存在。')
        self._items[layer.key] = layer

    def remove(self, key: str) -> None:
        if not self._items[key].deletable:
            raise ValueError('不能删除当前原始切片层。')
        del self._items[key]

    def set(self, key: str, *, name: str | None = None, visible: bool | None = None, opacity: int | None = None) -> None:
        old = self._items[key]
        self._items[key] = replace(
            old, name=(name.strip()[:120] or old.name) if name is not None else old.name,
            visible=old.visible if visible is None else visible,
            opacity=old.opacity if opacity is None else min(100,max(0,opacity)),
        )

    def reorder(self, keys: list[str]) -> None:
        if len(keys) != len(self._items) or set(keys) != set(self._items):
            raise ValueError('图层顺序必须包含所有当前图层一次。')
        self._items = {key:self._items[key] for key in keys}


@dataclass(frozen=True, slots=True)
class SpatialRaster:
    """RGBA raster mapped to real (xmin, ymin, xmax, ymax) micrometres."""

    rgba: np.ndarray[Any, Any]
    extent_um: tuple[float,float,float,float]
    y_down: bool = True

    def __post_init__(self) -> None:
        x0,y0,x1,y1 = self.extent_um
        if (self.rgba.ndim != 3 or self.rgba.shape[-1] != 4 or self.rgba.dtype != np.uint8
                or min(self.rgba.shape[:2]) <= 0 or not all(map(isfinite,self.extent_um)) or x0 >= x1 or y0 >= y1):
            raise ValueError('物理图层需要有限、非空的 XY 范围和 RGBA 像素。')

    @property
    def bbox_um(self) -> tuple[float,float,float,float]:
        x0,y0,x1,y1 = self.extent_um
        return x0,x1,y0,y1
