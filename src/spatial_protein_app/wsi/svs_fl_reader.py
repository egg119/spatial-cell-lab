"""Read LG-FS80 fluorescence SVS: one triplet of sensor planes per RGB IFD."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import tifffile
from PIL import Image

from spatial_protein_app.wsi.readers import MAX_DECODE_BYTES, Pixels, SlideCoordinateSystem, SlideInfo, SlideReader, positive


class NotFluorescenceSvs(ValueError):
    """Only a negative structure probe should redirect to OpenSlide."""


def _color(value: object) -> str | None:
    if isinstance(value, str) and re.fullmatch(r'#[\da-fA-F]{6}(?:[\da-fA-F]{2})?', value):
        return '#' + value[-6:].upper()
    return None


def _metadata(description: str) -> tuple[list[dict[str, Any]], SlideCoordinateSystem, float | None, dict[str, str]]:
    marker = re.search(r'\bMETADATA_JSON\s*=\s*', description)
    if not marker or len(description) > 4_000_000:
        raise NotFluorescenceSvs
    meta, _ = json.JSONDecoder().raw_decode(description, marker.end())
    filters = meta.get('Fluorescence_parameters', {}).get('Filter_params')
    # A camera flag alone does not tell us how many trailing slots are padding.
    if not isinstance(filters, list) or not 1 <= len(filters) <= 32:
        raise NotFluorescenceSvs
    filters.sort(key=lambda f: int(f['Filter_index']))
    indices = [int(f['Filter_index']) for f in filters]
    if len(set(indices)) != len(indices) or indices[0] < 0:
        raise NotFluorescenceSvs
    optics = meta.get('Optical_parameters') or {}
    match = re.search(r'\bMPP\s*=\s*([\d.eE+-]+)', description)
    fallback = positive(match[1]) if match else None
    x, y = (positive(optics.get('Micrometer_per_pixel_' + axis)) or fallback for axis in 'XY')
    co = SlideCoordinateSystem(x, y, True) if x and y else SlideCoordinateSystem()
    objective = positive(str(optics.get('Objective_magnification', '')).lower().rstrip('x× '))
    scan = meta.get('Scan_information') or {}
    props = {k: str(scan[k]) for k in ('Scan_camera', 'Scanner_hardware_version', 'Scanner_software_version') if k in scan}
    return filters, co, objective, props


class SvsFluorescenceReader(SlideReader):
    """Native tiled IFD reads, serialized with close; no TIFF series stacking."""

    prefer_scanner_colors = True

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self._tiles: OrderedDict[tuple[int, int], Pixels] = OrderedDict()
        self._overview: Pixels | None = None
        self._bytes = 0
        self.associated_pages: dict[str, int] = {}
        try:
            self._file = tifffile.TiffFile(path, mode='r')
        except (ValueError, tifffile.TiffFileError) as exc:
            raise NotFluorescenceSvs from exc
        try:
            self._probe()
        except (ValueError, KeyError, AttributeError, TypeError, IndexError, OverflowError, RecursionError) as exc:
            self.close()
            raise NotFluorescenceSvs from exc
        except BaseException:
            self.close()
            raise

    def _probe(self) -> None:
        pages = self._file.pages
        first = pages[0]
        if not isinstance(first, tifffile.TiffPage):
            raise NotFluorescenceSvs
        filters, coords, objective, self._properties = _metadata(first.description)
        names = tuple(f['Filter_name'].strip() for f in filters)
        if not all(names) or len(set(names)) != len(names):
            raise NotFluorescenceSvs
        self.channel_colors = tuple(_color(f.get('Pseudo_color')) for f in filters)
        self.channel_adjustments = (None,) * len(names)
        groups = (len(names) + 2) // 3
        dtype = np.dtype(pages[0].dtype)
        if dtype.kind != 'u' or dtype.itemsize not in (1, 2):
            raise NotFluorescenceSvs
        starts: list[int] = []
        sizes: list[tuple[int, int]] = []
        remaining = 0
        for i, page in enumerate(pages):
            if not isinstance(page, tifffile.TiffPage):
                raise NotFluorescenceSvs
            aux = re.search(r'(?:^|[\r\n|])\s*(thumbnail|label|macro)\b', page.description, re.I)
            if aux and not remaining:
                self.associated_pages[aux[1].lower()] = i
                continue
            if (aux or not page.is_tiled or page.samplesperpixel != 3 or page.dtype != dtype or
                    int(page.planarconfig) != 1 or int(page.photometric) != 2 or
                    int(page.tags.valueof('Orientation', 1)) != 1):
                raise NotFluorescenceSvs
            size = int(page.imagewidth), int(page.imagelength)
            tw, th = page.tilewidth, page.tilelength
            count = ((size[0] + tw - 1) // tw) * ((size[1] + th - 1) // th)
            if (len(page.dataoffsets) != count or len(page.databytecounts) != count or
                    max(tw * th * 3 * dtype.itemsize, max(page.databytecounts, default=0)) > MAX_DECODE_BYTES):
                raise NotFluorescenceSvs
            if not remaining:
                if sizes and (size[0] >= sizes[-1][0] or size[1] >= sizes[-1][1]):
                    raise NotFluorescenceSvs
                sizes.append(size)
                starts.append(i)
                remaining = groups
            if size != sizes[-1]:
                raise NotFluorescenceSvs
            remaining -= 1
        if remaining or not sizes or starts[0] != 0:
            raise NotFluorescenceSvs
        self.level_pages = tuple(tuple(range(i, i + groups)) for i in starts)
        w, h = sizes[0]
        scales = tuple((float(2**i), float(2**i)) if (a, b) == (w >> i, h >> i) else (w / a, h / b)
                       for i, (a, b) in enumerate(sizes))
        self.info = SlideInfo(tuple(sizes), scales, coords, objective, names, False, dtype)

    def scan_properties(self) -> dict[str, str]:
        return self._properties.copy()

    def sampled_overview(self, cancel: Event | None = None) -> Pixels:
        """Decimate the coarsest native level by tiles, keeping raw planes for the LUT."""
        with self.lock:
            if self.closed:
                raise ValueError('切片已关闭。')
            if self._overview is not None:
                return self._overview
        level = len(self.level_pages) - 1
        width, height = self.info.sizes[level]
        step = max(1, (max(width, height) + 511) // 512)
        result = np.empty(((height+step-1)//step, (width+step-1)//step, len(self.info.channels)), dtype=self.info.dtype)
        if step > 512:
            raise ValueError('最粗金字塔层过大，请先生成更小的概览层。')
        stride = 512 // step
        for j in range(0, result.shape[0], stride):
            for i in range(0, result.shape[1], stride):
                if cancel is not None and cancel.is_set():
                    raise InterruptedError('已取消切片概览读取。')
                w, h = min(width-i*step, stride*step), min(height-j*step, stride*step)
                block = self.read_region(level, i*step, j*step, w, h)
                result[j:j+stride, i:i+stride] = block[::step, ::step]
        result.setflags(write=False)
        with self.lock:
            if not self.closed:
                self._overview = result
        return result

    def associated_images(self) -> dict[str, Image.Image]:
        with self.lock:
            if self.closed:
                raise ValueError('切片已关闭。')
            result = {}
            for name, index in self.associated_pages.items():
                page = self._file.pages[index]
                if not isinstance(page, tifffile.TiffPage):
                    continue
                if (page.imagewidth * page.imagelength <= 8_000_000 and page.nbytes <= MAX_DECODE_BYTES
                        and max(page.databytecounts, default=0) <= MAX_DECODE_BYTES):
                    result[name] = Image.fromarray(page.asarray(maxworkers=1)).convert('RGBA')
            return result

    def _tile(self, page: Any, index: int) -> Pixels:
        key = page.index, index
        if key in self._tiles:
            self._tiles.move_to_end(key)
            return self._tiles[key]
        stream = self._file.filehandle
        offset, count = page.dataoffsets[index], page.databytecounts[index]
        if offset <= 0 or count <= 0 or offset + count > stream.size:
            raise ValueError('荧光 SVS 瓦片缺失或文件不完整。')
        stream.seek(offset)
        block, _, _ = page.decode(stream.read(count), index, jpegtables=page.jpegtables)
        if block is None or block.shape != (1, page.tilelength, page.tilewidth, 3) or block.dtype != self.info.dtype:
            raise ValueError('荧光 SVS 瓦片尺寸或位深异常。')
        tile = np.asarray(block[0])
        # Adjacent 256 px viewport requests often share the same 512 px JPEG2000 tile.
        while self._tiles and self._bytes + tile.nbytes > MAX_DECODE_BYTES:
            self._bytes -= self._tiles.popitem(last=False)[1].nbytes
        self._tiles[key] = tile
        self._bytes += tile.nbytes
        return tile

    def _read(self, level: int, x: int, y: int, w: int, h: int) -> Pixels:
        return self._read_planes(level, x, y, w, h, None)

    def read_plane(self, level: int, x: int, y: int, w: int, h: int, plane: int, *, native: bool = False) -> Pixels:
        with self.lock:
            self._check_plane(level, x, y, w, h, plane)
            return self._read_planes(level, x, y, w, h, plane)[..., 0]

    def _read_planes(self, level: int, x: int, y: int, w: int, h: int, plane: int | None) -> Pixels:
        channels = len(self.info.channels) if plane is None else 1
        result = np.empty((h, w, channels), dtype=self.info.dtype)
        for group, index in enumerate(self.level_pages[level]):
            if plane is not None and plane // 3 != group:
                continue
            page = self._file.pages[index]
            if not isinstance(page, tifffile.TiffPage):
                raise ValueError('荧光 SVS 缺少独立的通道页。')
            tw, th = page.tilewidth, page.tilelength
            stride = (page.imagewidth + tw - 1) // tw
            start = 3 * group if plane is None else 0
            offset = 0 if plane is None else plane % 3
            length = min(3, channels - start)
            for row in range(y // th, (y + h - 1) // th + 1):
                top, bottom = max(y, row * th), min(y + h, (row + 1) * th)
                for col in range(x // tw, (x + w - 1) // tw + 1):
                    left, right = max(x, col * tw), min(x + w, (col + 1) * tw)
                    tile = self._tile(page, row * stride + col)
                    result[top-y:bottom-y, left-x:right-x, start:start+length] = tile[
                        top-row*th:bottom-row*th, left-col*tw:right-col*tw, offset:offset+length]
        return result

    def _close(self) -> None:
        self._overview = None
        self._tiles.clear()
        self._bytes = 0
        self._file.close()
